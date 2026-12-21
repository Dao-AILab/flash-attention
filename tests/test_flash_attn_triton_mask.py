"""Regression test for Dao-AILab/flash-attention#3404.

Bug: in flash_attn/flash_attn_triton.py, _fwd_kernel initializes lse_i = m_i = -inf
and updates the online softmax over K-blocks without guarding the -inf - (-inf)
sites. When a query row's leading BLOCK_N keys are masked to -inf via an additive
bias (left-padding / sliding-window / document mask), the first tile yields
m_ij = -inf, and:
    p            = tl.exp(qk - m_ij)        = exp(-inf - -inf) = NaN
    acc_o_scale  = tl.exp(m_i - m_ij)       = exp(-inf - -inf) = NaN
    l_i_new      = tl.exp(lse_i - m_ij) + l = exp(-inf - -inf) + l = NaN
poisoning acc_o and lse_i for all subsequent valid K-blocks, so the entire output
row becomes NaN (whereas F.scaled_dot_product_attention returns finite outputs).

The fix guards all three -inf - (-inf) sites with tl.where.
"""

import pytest
import torch
import torch.nn.functional as F

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


def _make_inputs(seqlen_q=128, seqlen_k=256, nheads=2, headdim=64, dtype=torch.float16):
    torch.manual_seed(0)
    q = torch.randn(1, seqlen_q, nheads, headdim, device="cuda", dtype=dtype)
    k = torch.randn(1, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)
    v = torch.randn(1, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)
    # Leading all-(-inf) bias tile: mask the first BLOCK_N (=128) keys.
    bias = torch.zeros(1, nheads, 1, seqlen_k, device="cuda", dtype=dtype)
    bias[..., :128] = float("-inf")
    return q, k, v, bias


def test_triton_fully_masked_leading_tile_no_nan():
    from flash_attn.flash_attn_triton import flash_attn_func

    q, k, v, bias = _make_inputs()
    out_ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=bias
    ).transpose(1, 2)
    out_triton = flash_attn_func(q, k, v, bias, False)

    # Reference must be finite (sanity check on the test itself).
    assert not torch.isnan(out_ref).any(), "reference SDPA produced NaN"
    # The Triton kernel must not produce NaN on the fully-masked leading tile.
    assert not torch.isnan(out_triton).any(), (
        f"Triton output has {torch.isnan(out_triton).sum().item()} NaN values "
        "(leading all-(-inf) bias tile poisoned the online softmax)"
    )
    # Output must match the reference (both attend only over valid keys [128:256]).
    assert torch.allclose(out_ref.float(), out_triton.float(), atol=1e-2, rtol=1e-2), (
        f"Triton output diverges from reference: "
        f"max abs diff = {(out_ref.float() - out_triton.float()).abs().max().item()}"
    )


def test_triton_fully_masked_leading_tile_no_nan_fp32_bias():
    # Same bug, but with a float32 bias (also accepted by the kernel:
    # assert bias.dtype in [q.dtype, torch.float]).
    from flash_attn.flash_attn_triton import flash_attn_func

    q, k, v, _ = _make_inputs(dtype=torch.float16)
    bias = torch.zeros(1, 2, 1, 256, device="cuda", dtype=torch.float32)
    bias[..., :128] = float("-inf")

    out_ref = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
        attn_mask=bias,
    ).transpose(1, 2)
    out_triton = flash_attn_func(q, k, v, bias, False)

    assert not torch.isnan(out_ref).any(), "reference SDPA produced NaN"
    assert not torch.isnan(out_triton).any(), (
        f"Triton output has {torch.isnan(out_triton).sum().item()} NaN values "
        "(fp32 bias, leading all-(-inf) tile)"
    )
    assert torch.allclose(out_ref.float(), out_triton.float(), atol=1e-2, rtol=1e-2), (
        f"Triton output diverges from reference: "
        f"max abs diff = {(out_ref.float() - out_triton.float()).abs().max().item()}"
    )


def test_triton_no_bias_still_correct():
    # Guard against regressions: the no-bias path (which never hits -inf - (-inf)
    # with finite inputs) must remain correct after the fix.
    from flash_attn.flash_attn_triton import flash_attn_func

    torch.manual_seed(1)
    q = torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 256, 2, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 256, 2, 64, device="cuda", dtype=torch.float16)

    out_ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    out_triton = flash_attn_func(q, k, v, None, False)

    assert not torch.isnan(out_triton).any()
    assert torch.allclose(out_ref.float(), out_triton.float(), atol=1e-2, rtol=1e-2), (
        f"no-bias Triton output diverges from reference: "
        f"max abs diff = {(out_ref.float() - out_triton.float()).abs().max().item()}"
    )
