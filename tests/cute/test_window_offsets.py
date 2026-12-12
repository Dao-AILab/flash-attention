"""Window sides other than None / -1 are offsets from the bottom-right-aligned diagonal, negative
ones included, and a window may be empty. Forward and backward against an FP64 reference."""

import math
import os

import pytest
import torch

from flash_attn.cute.interface import flash_attn_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
USE_FAKE_TENSOR = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"


def _inputs(sq, sk, b=2, h=2, d=64):
    gen = torch.Generator(device="cuda").manual_seed(0)
    return tuple(
        torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16, generator=gen)
        for s in (sq, sk, sk, sq)  # q, k, v, dO
    )


def _ref(q, k, v, window):
    """O and LSE in FP64 for (b, s, h, d) inputs; an empty row gives O = 0 and LSE = -inf."""
    q, k, v = q.double(), k.double(), v.double()
    sq, sk = q.shape[1], k.shape[1]
    left, right = (None if w == -1 else w for w in window)
    s = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(q.shape[-1])
    i = torch.arange(sq, device=q.device)[:, None] + sk - sq
    j = torch.arange(sk, device=q.device)[None, :]
    keep = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
    if left is not None:
        keep &= j >= i - left
    if right is not None:
        keep &= j <= i + right
    s = s.masked_fill(~keep, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m).detach()
    e = torch.exp(s - m)
    out = torch.einsum("bhqk,bkhd->bqhd", e / e.sum(-1, keepdim=True).clamp_min(1e-30), v)
    return out, (e.sum(-1).log() + m[..., 0]).detach()


def _check_fwd(q, k, v, window):
    out, lse = flash_attn_func(q, k, v, window_size=window, return_lse=True)
    if is_fake_mode():
        return
    out_ref, lse_ref = _ref(q, k, v, window)
    assert (out.double() - out_ref).abs().max().item() < 2e-2
    assert torch.equal(torch.isneginf(lse), torch.isneginf(lse_ref))
    finite = torch.isfinite(lse_ref)
    assert (lse.double() - lse_ref)[finite].abs().max().item() < 1e-2 if finite.any() else True


@pytest.mark.parametrize("window", [(3, -2), (7, -8), (None, -2)], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_contract(window):
    q, k, v, _ = _inputs(64, 200)
    _check_fwd(q, k, v, window)


@pytest.mark.parametrize("window", [(-(2**31), None), (None, -(2**31))], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_extreme_offsets_are_clamped(window):
    """A side far below -seqlen empties the window; unclamped it would wrap in the kernels."""
    q, k, v, _ = _inputs(128, 128)
    _check_fwd(q, k, v, window)


@pytest.mark.parametrize("window", [(3, -2), (7, -8)], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_offsets_backward(window):
    """dQ, dK, dV for an offset window and an empty one (all zero)."""
    q, k, v, dout = _inputs(64, 200)
    q, k, v = (t.requires_grad_(True) for t in (q, k, v))
    out, _ = flash_attn_func(q, k, v, window_size=window)
    grads = torch.autograd.grad(out, (q, k, v), dout)
    if is_fake_mode():
        return
    qr, kr, vr = (t.detach().double().requires_grad_(True) for t in (q, k, v))
    grads_ref = torch.autograd.grad(_ref(qr, kr, vr, window)[0], (qr, kr, vr), dout.double())
    for name, a, r in zip(("dQ", "dK", "dV"), grads, grads_ref):
        err = (a.double() - r).abs().max().item()
        assert err < 3e-2 * max(1.0, r.abs().max().item()), f"{name}: {err}"
    if window == (7, -8):
        assert all(t.abs().max().item() == 0 for t in grads)
