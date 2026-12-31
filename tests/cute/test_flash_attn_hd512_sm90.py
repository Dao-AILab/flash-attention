"""Hopper D512. Compare both PV halves and the shared normalization to FP32."""

import math
import os

import cutlass
import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute import flash_attn_func, flash_attn_varlen_func, utils
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.config import FwdHeuristicInputs, select_fwd_config
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper only",
)
FAKE = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"


@cute.jit
def mm_prefix(b, h, q, k, seqlen_info, aux_tensors):
    # The last Q tile includes padding even on interior K blocks.
    end = utils.scalar_to_ssa(aux_tensors[0][q[0]], cutlass.Int32)
    return (k <= q) | (k < end)


@cute.jit
def _score(score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return score * 0.625


def _kwargs(mode, length):
    if mode == "local":
        return dict(window_size=(29, 7))
    if mode == "causal":
        return dict(causal=True)
    if mode == "prefix":
        end = torch.full((length,), 49, device="cuda", dtype=torch.int32)
        return dict(mask_mod=mm_prefix, causal=True, aux_tensors=[end])
    if mode == "softcap":
        return dict(softcap=1.5)
    if mode == "score":
        return dict(score_mod=_score)
    return {}


def _reference(q, k, v, mode, sink=None):
    m, n = len(q), len(k)
    g = q.shape[1] // k.shape[1]
    k, v = (x.float().repeat_interleave(g, 1).transpose(0, 1) for x in (k, v))
    s = q.float().transpose(0, 1) @ k.transpose(-2, -1) / math.sqrt(512)
    i = torch.arange(m, device=q.device)[:, None]
    j = torch.arange(n, device=q.device)
    if mode == "causal":
        s = s.masked_fill(j > i + n - m, -torch.inf)
    if mode == "local":
        s = s.masked_fill((j < i + n - m - 29) | (j > i + n - m + 7), -torch.inf)
    if mode == "prefix":
        s = s.masked_fill((j > i) & (j >= 49), -torch.inf)
    if mode == "score":
        s = s * 0.625
    if mode == "softcap":
        s = 1.5 * torch.tanh(s / 1.5)
    if sink is not None:
        s = torch.cat([s, sink.float()[:, None, None].expand(-1, m, 1)], -1)
    lse = s.logsumexp(-1)
    p = (s[..., :n] - lse.masked_fill(lse.isneginf(), 0)[..., None]).exp()
    return (p @ v).transpose(0, 1), lse


def _check(out, lse, ref):
    atol = 0.008 if out.dtype == torch.bfloat16 else 0.001
    for x, y in zip(out.float().chunk(2, -1), ref[0].chunk(2, -1)):
        torch.testing.assert_close(x, y, rtol=atol, atol=atol)
    torch.testing.assert_close(lse, ref[1], rtol=2e-5, atol=3e-5)


def _inputs(dtype, g, m=65, n=129, batch=1, kv_heads=2):
    torch.manual_seed(512)
    q = torch.randn(batch, m, kv_heads * g, 512, device="cuda", dtype=dtype)
    k = torch.randn(batch, n, kv_heads, 512, device="cuda", dtype=dtype)
    return q, k, torch.randn_like(k)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize(
    "g,mode",
    [
        (1, "plain"),
        (2, "causal"),
        (3, "prefix"),
        (4, "score"),
        (7, "local"),
        (8, "softcap"),
        (16, "causal"),
    ],
)
@maybe_fake_tensor_mode(FAKE)
def test_forward(dtype, pack, g, mode):
    q, k, v = _inputs(dtype, g)
    out, lse = flash_attn_func(
        q, k, v, pack_gqa=pack, return_lse=True, **_kwargs(mode, 65)
    )
    if is_fake_mode():
        return
    _check(out[0], lse[0], _reference(q[0], k[0], v[0], mode))


@pytest.mark.parametrize("n", [16, 32, 48])
@maybe_fake_tensor_mode(FAKE)
def test_smaller_k_tiles(n):
    q, k, v = _inputs(torch.float16, 1)
    config = select_fwd_config(
        FwdHeuristicInputs(
            device_arch=90,
            num_sms=132,
            dtype=str(q.dtype),
            head_dim=512,
            head_dim_v=512,
            num_heads=2,
            num_heads_kv=2,
            batch_size=1,
            total_q=65,
            total_k=129,
            max_seqlen_q=65,
            max_seqlen_k=129,
            requested_tile_n=n,
        )
    )
    out, lse = flash_attn_func(q, k, v, config=config, return_lse=True)
    if is_fake_mode():
        return
    _check(out[0], lse[0], _reference(q[0], k[0], v[0], "plain"))


@pytest.mark.parametrize("layout", ["packed", "used", "both"])
@pytest.mark.parametrize("with_sink", [False, True])
@maybe_fake_tensor_mode(FAKE)
def test_empty_and_partial_tiles(layout, with_sink):
    q, k, v = _inputs(torch.bfloat16, 3, 129, 97, 3, 1)
    lengths = [(129, 0), (129, 33), (65, 75)]
    for b, (m, n) in enumerate(lengths):
        q[b, m:] = k[b, n:] = v[b, n:] = torch.nan
    sink = torch.tensor([100.0, 0.0, -2.0], device="cuda") if with_sink else None

    def meta(xs):
        return torch.tensor(xs, device="cuda", dtype=torch.int32)

    kw = {}
    if layout != "packed":
        kw.update(seqused_q=meta([129, 129, 65]), seqused_k=meta([0, 33, 75]))
    if layout != "used":
        if layout == "packed":
            q = torch.cat([q[b, :m] for b, (m, n) in enumerate(lengths)])
            k, v = (
                torch.cat([x[b, :n] for b, (m, n) in enumerate(lengths)])
                for x in (k, v)
            )
            oq, ok = [0, 129, 258, 323], [0, 0, 33, 108]
        else:
            q, k, v = (x.flatten(0, 1) for x in (q, k, v))
            oq, ok = [0, 129, 258, 387], [0, 97, 194, 291]
        kw.update(cu_seqlens_q=meta(oq), cu_seqlens_k=meta(ok))
    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        max_seqlen_q=129,
        max_seqlen_k=97,
        causal=True,
        pack_gqa=True,
        learnable_sink=sink,
        return_lse=True,
        **kw,
    )
    if is_fake_mode():
        return
    for b, (m, n) in enumerate(lengths):
        if layout == "used":
            x, y, z = q[b, :m], k[b, :n], v[b, :n]
            o, l = out[b, :m], lse[b, :, :m]
        else:
            qs, ks = slice(oq[b], oq[b] + m), slice(ok[b], ok[b] + n)
            x, y, z = q[qs], k[ks], v[ks]
            o, l = out[qs], lse[:, qs]
        _check(o, l, _reference(x, y, z, "causal", sink))
        if n == 0:
            assert (o == 0).all()


@maybe_fake_tensor_mode(FAKE)
def test_sparse_empty_and_full():
    q, k, v = _inputs(torch.float16, 1, 128, 128, kv_heads=1)
    cnt = torch.tensor([[[0, 2]]], device="cuda", dtype=torch.int32)
    idx = torch.tensor([[[[0, 0], [0, 1]]]], device="cuda", dtype=torch.int32)
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=torch.zeros_like(cnt),
        mask_block_idx=torch.zeros_like(idx),
        full_block_cnt=cnt,
        full_block_idx=idx,
        block_size=(64, 64),
    )
    out, lse = flash_attn_func(
        q, k, v, block_sparse_tensors=sparse, return_lse=True, score_mod=_score
    )
    if is_fake_mode():
        return
    assert (out[0, :64] == 0).all() and lse[0, :, :64].isneginf().all()
    _check(out[0, 64:], lse[0, :, 64:], _reference(q[0, 64:], k[0], v[0], "score"))


def test_backward_unavailable():
    q, k, v = _inputs(torch.float16, 1)
    with pytest.raises(
        ValueError, match="head_dim=512 backward is not yet supported on SM90"
    ):
        flash_attn_func(q.requires_grad_(), k, v)
