"""The forward detaches only the operands that require grad (GPU): outputs and gradients must
match the reference when requires_grad is mixed, under no_grad, and for a strided view."""

import os
from contextlib import nullcontext

import pytest
import torch

from flash_attn.cute import flash_attn_func
from flash_attn.cute.testing import attention_ref, is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("case", ["kv", "no_grad", "view"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_forward_operands_autograd(case):
    gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    q, k, v = (rand(2, 128, 4, 64) for _ in range(3))
    if case == "view":  # q is a strided view of a larger buffer
        q = rand(2, 128, 8, 64)[:, :, 4:]
    for t in {"kv": (k, v), "no_grad": (q,), "view": ()}[case]:
        t.requires_grad_()
    with torch.no_grad() if case == "no_grad" else nullcontext():
        out, _ = flash_attn_func(q, k, v, causal=True)
    if is_fake_mode():  # two-pass CI: pass 1 only compiles (the backward too)
        if out.requires_grad:
            out.backward(torch.randn_like(out))
        return
    assert out.requires_grad == (case == "kv")
    ref_in = [t.detach().float().requires_grad_(t.requires_grad) for t in (q, k, v)]
    ref, _ = attention_ref(*ref_in, causal=True)
    assert (out.float() - ref).abs().max() < 2e-2
    if case == "kv":
        g = rand(*out.shape)
        out.backward(g)
        ref.backward(g.float())
        assert q.grad is None
        for t, r in zip((k, v), ref_in[1:]):
            assert (t.grad.float() - r.grad).abs().max() < 5e-2
