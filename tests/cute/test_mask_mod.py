# mask mod test script
# REFACTORED to use _flash_attn_fwd as the kernel entrypoint
#
# Test Organization:
# - test_static_masks: Fast tests for masks that don't need per-seqlen compilation
#   (identity, document, block_diagonal, etc.) with comprehensive seqlen coverage
# - test_parameterized_masks: Slower tests for masks that require recompilation per
#   seqlen pair (causal, block_causal, sliding_window) with reduced seqlen coverage
#
# Usage:
#   pytest test_mask_mod.py::test_static_masks         # Run only fast tests
#   pytest test_mask_mod.py::test_parameterized_masks  # Run only slow tests
#   pytest test_mask_mod.py                            # Run all tests

import math
import os
from functools import partial
from unittest import mock

import pytest
import torch
import cutlass
import cutlass.cute as cute
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
import torch.nn.functional as F

from flash_attn.cute.interface import (
    _flash_attn_fwd,
    _flash_attn_bwd,
    flash_attn_func,
    flash_attn_varlen_func,
)
from flash_attn.cute.block_sparsity import (
    BlockSparseTensorsTorch,
    fast_sampling,
    normalize_block_sparse_config_bwd,
    compute_dq_write_order,
    compute_dq_write_order_from_block_mask,
)
from flash_attn.cute.cache_utils import get_jit_cache
from flash_attn.cute.config import (
    BwdHeuristicInputs,
    bwd_kv_subtile_factor,
    config_kv_subtile_factor,
    select_bwd_config,
)
from flash_attn.cute.compute_block_sparsity import compute_block_sparsity
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode
from flash_attn.cute import utils
from mask_mod_definitions import (
    get_mask_pair,
    get_vec_mask,
    random_doc_id_tensor,
    EXTRA_SCALAR_MASKS,
    make_packed_mask_aux_tensor,
)
COMPUTE_CAPABILITY = torch.cuda.get_device_capability()[0]
USE_FAKE_TENSOR = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"


@cute.jit
def scalar_limit_mask(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return (q_idx >= kv_idx) & (kv_idx < cutlass.Int32(aux_scalars[0]))


def flex_scalar_limit_mask(limit: int):
    def mask_mod(b_idx, h_idx, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (kv_idx < limit)

    return mask_mod


@pytest.fixture(autouse=True)
def reset_torch_state():
    """Reset torch dynamo/compile state between tests to avoid state pollution."""
    torch._dynamo.reset()
    torch.cuda.empty_cache()

    yield

    torch._dynamo.reset()
    torch.cuda.empty_cache()


def create_tensors(
    batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, headdim, headdim_v, dtype
):
    device = "cuda"
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, device=device, dtype=dtype)
    k = torch.randn(
        batch_size, seqlen_k, nheads_kv, headdim, device=device, dtype=dtype
    )
    v = torch.randn(
        batch_size, seqlen_k, nheads_kv, headdim_v, device=device, dtype=dtype
    )
    out = torch.empty(
        batch_size, seqlen_q, nheads, headdim_v, device=device, dtype=dtype
    )
    lse = torch.empty(batch_size, nheads, seqlen_q, device=device, dtype=torch.float32)

    return {
        "q": q,
        "k": k,
        "v": v,
        "out": out,
        "lse": lse,
    }


def compute_reference_flex_attn(tensors, mask_mod_flex, block_size: tuple[int, int] | None = None):
    """Compute reference using flex_attention for custom mask_mods"""
    batch_size, seqlen_q, nheads, headdim = tensors["q"].shape
    _, seqlen_k, nheads_kv, _ = tensors["k"].shape

    q = tensors["q"].transpose(1, 2)
    k = tensors["k"].transpose(1, 2)
    v = tensors["v"].transpose(1, 2)

    if nheads != nheads_kv:
        repeat_factor = nheads // nheads_kv
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)

    scale = 1.0 / math.sqrt(headdim)

    # Handle identity (no masking) case
    if mask_mod_flex is None:
        out_ref = F.scaled_dot_product_attention(q, k, v, scale=scale)
        return out_ref.transpose(1, 2).contiguous()

    block_mask_kwargs = {}
    if block_size is not None:
        block_mask_kwargs["BLOCK_SIZE"] = block_size

    block_mask = create_block_mask(
        mask_mod_flex,
        B=batch_size,
        H=nheads,
        Q_LEN=seqlen_q,
        KV_LEN=seqlen_k,
        device=q.device,
        **block_mask_kwargs,
    )
    out_ref = flex_attention(q, k, v, block_mask=block_mask, scale=scale, enable_gqa=True)
    return out_ref.transpose(1, 2).contiguous()


def assert_fwd_matches_reference(out_cute, out_ref_fp32, out_pt, test_desc: str | None = None):
    assert out_cute.shape == out_ref_fp32.shape == out_pt.shape
    assert not torch.isnan(out_cute).any()
    assert not torch.isnan(out_ref_fp32).any()
    assert torch.isfinite(out_cute).all()
    assert torch.isfinite(out_ref_fp32).all()

    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2

    pt_error = (out_pt - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()

    if test_desc is not None:
        print(f"\n{test_desc}")
        print("  Reference implementation: FlexAttention")
        print(f"  PyTorch vs FP32: {pt_error:.2e}")
        print(f"  Kernel vs FP32: {cute_error:.2e}")
        print(f"  Tolerance: rtol={rtol} * {pt_error:.2e} + {fwd_atol:.2e}")

    assert cute_error <= rtol * pt_error + fwd_atol, (
        f"Kernel error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}"
    )


def assert_bwd_matches_reference(
    dq_cute,
    dk_cute,
    dv_cute,
    dq_ref_fp32,
    dk_ref_fp32,
    dv_ref_fp32,
    dq_pt,
    dk_pt,
    dv_pt,
    dtype,
    min_seqlen: int,
):
    assert not torch.isnan(dq_cute).any(), "dQ contains NaN"
    assert not torch.isnan(dk_cute).any(), "dK contains NaN"
    assert not torch.isnan(dv_cute).any(), "dV contains NaN"

    bwd_rtol = 2
    bwd_atol_floor = 1e-5 if min_seqlen >= 64 else 3e-5
    if dk_cute.shape[-1] >= 256:
        # dPsum from the bf16-rounded O: the residual dS grows with the head dim
        bwd_atol_floor *= 2
    dq_atol = max(bwd_atol_floor, 2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item())
    dk_atol = max(bwd_atol_floor, 2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item())
    dv_atol = max(bwd_atol_floor, 2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item())

    dq_ref = dq_ref_fp32.to(dtype)
    dk_ref = dk_ref_fp32.to(dtype)
    dv_ref = dv_ref_fp32.to(dtype)

    pt_dq_err = (dq_pt - dq_ref).abs().max().item()
    pt_dk_err = (dk_pt - dk_ref).abs().max().item()
    pt_dv_err = (dv_pt - dv_ref).abs().max().item()

    cute_dq_err = (dq_cute - dq_ref).abs().max().item()
    cute_dk_err = (dk_cute - dk_ref).abs().max().item()
    cute_dv_err = (dv_cute - dv_ref).abs().max().item()

    print("  Backward comparison:")
    print(f"    dQ: PT err={pt_dq_err:.2e}, CuTE err={cute_dq_err:.2e}, atol={dq_atol:.2e}")
    print(f"    dK: PT err={pt_dk_err:.2e}, CuTE err={cute_dk_err:.2e}, atol={dk_atol:.2e}")
    print(f"    dV: PT err={pt_dv_err:.2e}, CuTE err={cute_dv_err:.2e}, atol={dv_atol:.2e}")

    assert cute_dq_err <= bwd_rtol * pt_dq_err + dq_atol, f"dQ error too large: {cute_dq_err:.2e}"
    assert cute_dk_err <= bwd_rtol * pt_dk_err + dk_atol, f"dK error too large: {cute_dk_err:.2e}"
    assert cute_dv_err <= bwd_rtol * pt_dv_err + dv_atol, f"dV error too large: {cute_dv_err:.2e}"


def get_coarse_block_mask_pair(sparse_tile_m: int, tile_n: int, last_block: int):
    @fast_sampling
    @cute.jit
    def _cute_coarse_block_mask(
        batch: cute.TensorSSA,
        head: cute.TensorSSA,
        m_idx: cute.TensorSSA,
        n_idx: cute.TensorSSA,
        seqlen_info,
        aux_tensors,
    ) -> cute.TensorSSA:
        sparse_tile_m_ssa = utils.scalar_to_ssa(sparse_tile_m, cutlass.Int32)
        tile_n_ssa = utils.scalar_to_ssa(tile_n, cutlass.Int32)
        q_block = m_idx // sparse_tile_m_ssa
        n_block = n_idx // tile_n_ssa
        zero = utils.scalar_to_ssa(0, cutlass.Int32)
        one = utils.scalar_to_ssa(1, cutlass.Int32)
        last = utils.scalar_to_ssa(last_block, cutlass.Int32)
        return ((q_block == zero) & (n_block == zero)) | ((q_block == one) & (n_block == last))

    def _flex_coarse_block_mask(b, h, q_idx, kv_idx):
        q_block = q_idx // sparse_tile_m
        n_block = kv_idx // tile_n
        return ((q_block == 0) & (n_block == 0)) | ((q_block == 1) & (n_block == last_block))

    return _cute_coarse_block_mask, _flex_coarse_block_mask


SEQLEN_PAIRS_COMPREHENSIVE = [
    (1, 1),
    (64, 128),
    (128, 192),
    (256, 256),
    (239, 1),
    (799, 3),
    (113, 203),
    (113, 128),
    (128, 217),
    (113, 211),
    (108, 256),
    (256, 512),
    (384, 256),
    (640, 128),
    (512, 256),
    (1024, 1024),
    (1023, 1024),
    (1024, 1023),
    (4096, 4096),
    (4224, 4224),
]

SEQLEN_PAIRS_SMOKE = [
    (128, 128),
    (256, 256),
    (113, 203),
    (1024, 1024),
    (128, 8192)
]


def _run_mask_test(
    seqlen_q,
    seqlen_k,
    nheads,
    kv_mode,
    headdim,
    dtype,
    mask_name,
    window_size,
    window_left,
    window_right,
    tile_m,
    tile_n,
    use_block_sparsity,
    needs_backward=False,
    use_autograd=False,
):
    torch.manual_seed(42)

    if mask_name == "sliding_window":
        assert window_size is not None, (
            "window_size must be specified for sliding_window"
        )
        if seqlen_q > seqlen_k:
            pytest.skip(
                f"seqlen_q={seqlen_q} > seqlen_k={seqlen_k} not supported for sliding_window"
            )

    # Determine nheads_kv based on mode
    if kv_mode == "mha":
        nheads_kv = nheads
        pack_gqa = False
    elif kv_mode == "gqa":
        if COMPUTE_CAPABILITY < 9:
            pytest.xfail("pack_gqa requires SM90+")
        nheads_kv = nheads // 4
        pack_gqa = True
    elif kv_mode == "mqa":
        nheads_kv = 1
        pack_gqa = False
    else:
        raise ValueError(f"Unknown kv_mode: {kv_mode}")

    batch_size = 1
    headdim_v = headdim

    aux_tensors_arg = None
    mask_mod_cute, mask_mod_flex = get_mask_pair(
        mask_name, seqlen_q=seqlen_q, seqlen_k=seqlen_k, window_size=window_size
    )
    if mask_name == "document":
        doc_len = max(seqlen_q, seqlen_k)
        doc_ids = random_doc_id_tensor(nheads, batch_size, doc_len, device="cuda").to(
            dtype=torch.int32, device="cuda"
        )
        doc_ids.__leading_dim__ = 2 
        doc_row = doc_ids[0, 0]  # (doc_len,); batch_size=1, all heads identical

        def mask_mod_flex(b, h, q_idx, kv_idx):
            return doc_row[q_idx] == doc_row[kv_idx]

        aux_tensors_arg = [doc_ids]
    elif mask_name == "ima":
        bias_threshold = (seqlen_k // 4) * 3
        bias = torch.full((seqlen_k,), bias_threshold, dtype=torch.int32, device="cuda")
        original_flex_mask = mask_mod_flex

        def mask_mod_flex(b, h, q_idx, kv_idx, bias=bias):
            return original_flex_mask(b, h, q_idx, kv_idx, bias)

        aux_tensors_arg = [bias]
    causal = False

    if causal and seqlen_k < seqlen_q:
        pytest.skip("causal masking requires seqlen_k >= seqlen_q")

    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, headdim, headdim_v, dtype
    )

    # SM100 uses sparse_tile_m = 2*tile_m to match forward q_stage=2 pipelining
    if COMPUTE_CAPABILITY == 10:
        sparse_tile_m = 2 * tile_m
    else:
        sparse_tile_m = tile_m

    block_mask_nheads = 1 if pack_gqa else nheads
    bm = create_block_mask(
        mask_mod_flex,
        batch_size,
        block_mask_nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(sparse_tile_m, tile_n),
    )
    (
        _seq_q,
        _seq_k,
        kv_mask_cnt,
        kv_mask_idx,
        full_kv_cnt,
        full_kv_idx,
        q_mask_cnt,
        q_mask_idx,
        full_q_cnt,
        full_q_idx,
        *_,
    ) = bm.as_tuple()

    # SM90 block-sparse backward expects BlockMask granularity (128, 128) regardless of fwd tiling.
    sparse_tile_m_bwd = sparse_tile_m
    tile_n_bwd = tile_n
    if COMPUTE_CAPABILITY == 9 and use_block_sparsity and (sparse_tile_m, tile_n) != (128, 128):
        bm_bwd = create_block_mask(
            mask_mod_flex,
            batch_size,
            nheads,
            seqlen_q,
            seqlen_k,
            device="cuda",
            BLOCK_SIZE=(128, 128),
        )
        (
            _seq_q,
            _seq_k,
            _kv_mask_cnt,
            _kv_mask_idx,
            _full_kv_cnt,
            _full_kv_idx,
            q_mask_cnt,
            q_mask_idx,
            full_q_cnt,
            full_q_idx,
            *_,
        ) = bm_bwd.as_tuple()
        sparse_tile_m_bwd = 128
        tile_n_bwd = 128

    softmax_scale = 1.0 / math.sqrt(headdim)

    block_sparse_mask_fwd = (
        BlockSparseTensorsTorch(
            mask_block_cnt=kv_mask_cnt,
            mask_block_idx=kv_mask_idx,
            full_block_cnt=full_kv_cnt,
            full_block_idx=full_kv_idx,
            block_size=(sparse_tile_m, tile_n),
        )
        if use_block_sparsity
        else None
    )

    # Backward uses Q-direction (transposed) sparse tensors
    block_sparse_mask_bwd = (
        BlockSparseTensorsTorch(
            mask_block_cnt=q_mask_cnt,
            mask_block_idx=q_mask_idx,
            full_block_cnt=full_q_cnt,
            full_block_idx=full_q_idx,
            block_size=(sparse_tile_m_bwd, tile_n_bwd),
        )
        if use_block_sparsity
        else None
    )

    if use_autograd:
        q_ag = tensors["q"].detach().requires_grad_(True)
        k_ag = tensors["k"].detach().requires_grad_(True)
        v_ag = tensors["v"].detach().requires_grad_(True)

        out_cute, lse_cute = flash_attn_func(
            q_ag,
            k_ag,
            v_ag,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=(window_left, window_right),
            pack_gqa=pack_gqa,
            mask_mod=mask_mod_cute,
            aux_tensors=aux_tensors_arg,
            block_sparse_tensors=block_sparse_mask_fwd,
            block_sparse_tensors_bwd=block_sparse_mask_bwd,
            return_lse=True,
        )
    else:
        out_tuple = _flash_attn_fwd(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            out=tensors["out"],
            lse=tensors["lse"],
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=None,
            page_table=None,
            softmax_scale=softmax_scale,
            causal=causal,
            softcap=None,
            window_size_left=window_left,
            window_size_right=window_right,
            learnable_sink=None,
            tile_mn=(tile_m, tile_n),
            pack_gqa=pack_gqa,
            _arch=None,
            score_mod=None,
            mask_mod=mask_mod_cute,
            block_sparse_tensors=block_sparse_mask_fwd,
            return_lse=True,
            aux_tensors=aux_tensors_arg,
        )

        out_cute = out_tuple[0]
        lse_cute = out_tuple[1]
    tensors_fp32 = {
        k: v.float() if v.dtype in [torch.float16, torch.bfloat16] else v
        for k, v in tensors.items()
    }

    block_size = (tile_m, tile_n)
    out_ref_fp32 = compute_reference_flex_attn(tensors_fp32, mask_mod_flex, block_size)
    out_ref = compute_reference_flex_attn(tensors, mask_mod_flex, block_size)
    out_pt = out_ref.clone()
    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2
    ref_error = (out_ref - out_ref_fp32).abs().max().item()
    pt_error = (out_pt - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()

    mask_desc = f"mask_mod={mask_name}"
    if mask_name == "sliding_window" and window_size is not None:
        mask_desc += f"(w={window_size})"

    print(
        f"\n{mask_desc} @ Q={seqlen_q}, K={seqlen_k}, H={nheads}/{nheads_kv} ({kv_mode}), "
        f"D={headdim}, M={tile_m}, N={tile_n}"
    )
    print("  Reference implementation: FlexAttention")
    print(f"  Reference vs FP32: {ref_error:.2e}")
    print(f"  PyTorch vs FP32: {pt_error:.2e}")
    print(f"  Kernel vs FP32: {cute_error:.2e}")
    print(f"  Tolerance: rtol={rtol} * {pt_error:.2e} + {fwd_atol:.2e}")
    print(f"  Error ratio: {cute_error / max(pt_error, 1e-10):.2f}")

    # Debug: show some sample values if error is large
    if cute_error > 1e-2:
        print(f"  DEBUG: Sample kernel output: {out_cute[0, 0, 0, :5]}")
        print(f"  DEBUG: Sample reference output: {out_ref_fp32[0, 0, 0, :5]}")
        print(f"  DEBUG: Max diff location: {(out_cute - out_ref_fp32).abs().argmax()}")
        max_diff_idx = (out_cute - out_ref_fp32).abs().argmax()
        max_diff_coords = torch.unravel_index(max_diff_idx, out_cute.shape)
        print(f"  DEBUG: Max diff at coords: {max_diff_coords}")
        print(f"  DEBUG: Kernel value: {out_cute[max_diff_coords]:.6f}")
        print(f"  DEBUG: Reference value: {out_ref_fp32[max_diff_coords]:.6f}")

    assert_fwd_matches_reference(out_cute, out_ref_fp32, out_pt, mask_desc)

    if needs_backward:
        q = tensors["q"]
        k = tensors["k"]
        v = tensors["v"]

        # Create grad_out once and reuse
        grad_out = torch.randn_like(out_cute)

        # Create block_mask for flex reference
        flex_block_mask = create_block_mask(
            mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k,
            device="cuda", BLOCK_SIZE=(tile_m, tile_n),
        )

        if use_autograd:
            dq_cute, dk_cute, dv_cute = torch.autograd.grad(
                out_cute, (q_ag, k_ag, v_ag), grad_out
            )
        else:
            dq_cute, dk_cute, dv_cute = run_cute_mask_bwd(
                q, k, v, out_cute, lse_cute, grad_out, mask_mod_cute,
                block_sparse_mask_bwd=block_sparse_mask_bwd, tile_m=tile_m, tile_n=tile_n,
                aux_tensors=aux_tensors_arg,
            )
        _, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
            q, k, v, flex_block_mask, grad_out, dtype=torch.float32
        )
        _, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(
            q, k, v, flex_block_mask, grad_out
        )

        assert_bwd_matches_reference(
            dq_cute,
            dk_cute,
            dv_cute,
            dq_ref_fp32,
            dk_ref_fp32,
            dv_ref_fp32,
            dq_pt,
            dk_pt,
            dv_pt,
            dtype,
            min(seqlen_q, seqlen_k),
        )


def test_mask_mod_ima_partial_block():
    _run_mask_test(
        seqlen_q=257,
        seqlen_k=257,
        nheads=1,
        kv_mode="mha",
        headdim=128,
        dtype=torch.bfloat16,
        mask_name="ima",
        window_size=None,
        window_left=None,
        window_right=None,
        tile_m=128,
        tile_n=128,
        use_block_sparsity=True,
        needs_backward=True,
    )


# Q boundary seqlens: NOT multiples of tile_m (128)
# These exercise the fix for is_full_block tiles not masking OOB Q rows in backward
Q_BOUNDARY_SEQLEN_PAIRS = [
    (200, 200),    # Last m_block: rows 128-199 valid, 200-255 should be masked
    (300, 300),    # Last m_block: rows 256-299 valid, 300-383 should be masked
    (129, 129),    # Just 1 element into second tile
    (255, 255),    # Just 1 element short of 2 full tiles
    (500, 512),    # Q boundary only (K aligned)
    (512, 500),    # K boundary only (Q aligned)
    (333, 444),    # Both non-aligned
]


@pytest.mark.parametrize("seqlen_q,seqlen_k", Q_BOUNDARY_SEQLEN_PAIRS)
@pytest.mark.parametrize("mask_name", ["block_diagonal", "document"])
def test_q_boundary_masking_block_sparse_bwd(seqlen_q, seqlen_k, mask_name):
    """Test Q boundary masking for block-sparse backward pass.

    This test specifically exercises the fix for the bug where Q rows beyond seqlen_q
    were not masked in backward pass for is_full_block=True tiles.

    The bug occurred because:
    - In forward, apply_mask_sm100 always checks both Q and K bounds
    - In backward, apply_mask_sm100_transposed with is_full_block=True only checked K bounds
    - Result: partial last m_blocks had unmasked garbage Q rows contributing to gradients

    Key conditions:
    - seqlen_q NOT a multiple of tile_m (128): creates partial last m_block
    - Block-sparse with mask_mod: exercises is_full_block=True path
    - Backward pass: where the bug manifested
    """
    _run_mask_test(
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        nheads=4,
        kv_mode="mha",
        headdim=128,
        dtype=torch.bfloat16,
        mask_name=mask_name,
        window_size=None,
        window_left=None,
        window_right=None,
        tile_m=128,
        tile_n=128,
        use_block_sparsity=True,
        needs_backward=True,
    )


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="Test uses SM100 block mask conventions (2*tile_m)")
def test_single_doc_bwd_minimal():
    """Minimal test to isolate single-document backward pass bug.

    This test uses batch=1, nheads=1, and a single document (all same doc_id)
    to make debugging easier. The bug manifests as large numerical errors
    in dQ, dK, dV when blocks are classified as "full blocks" due to
    the mask returning True for all positions.

    Run with: pytest tests/cute/test_mask_mod.py::test_single_doc_bwd_minimal -v -s
    """
    import random
    random.seed(42)
    torch.manual_seed(42)

    seqlen_q = 384
    seqlen_k = 300
    batch_size = 1
    nheads = 1
    headdim = 128
    tile_m = 128
    tile_n = 128
    dtype = torch.bfloat16

    # Create single-document doc_ids (all same doc_id = 0)
    doc_ids = torch.zeros(batch_size, nheads, max(seqlen_q, seqlen_k), dtype=torch.int32, device="cuda")

    from mask_mod_definitions import get_mask_pair
    mask_mod_cute, mask_mod_flex = get_mask_pair("document", seqlen_q=seqlen_q, seqlen_k=seqlen_k)

    original_flex_mask = mask_mod_flex
    def mask_mod_flex(b, h, q_idx, kv_idx, doc_ids=doc_ids):
        return original_flex_mask(b, h, q_idx, kv_idx, doc_ids)

    aux_tensors_arg = [doc_ids]

    # Create tensors
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)
    out = torch.empty(batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype)
    lse = torch.empty(batch_size, nheads, seqlen_q, device="cuda", dtype=torch.float32)

    sparse_tile_m = 2 * tile_m
    bm = create_block_mask(
        mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k,
        device="cuda", BLOCK_SIZE=(sparse_tile_m, tile_n),
    )
    (
        _seq_q, _seq_k,
        kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx,
        q_mask_cnt, q_mask_idx, full_q_cnt, full_q_idx, *_,
    ) = bm.as_tuple()

    block_sparse_mask_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, tile_n),
    )
    block_sparse_mask_bwd = BlockSparseTensorsTorch(
        mask_block_cnt=q_mask_cnt,
        mask_block_idx=q_mask_idx,
        full_block_cnt=full_q_cnt,
        full_block_idx=full_q_idx,
        block_size=(sparse_tile_m, tile_n),
    )
    dq_write_order = compute_dq_write_order_from_block_mask(bm, spt=False)
    block_sparse_mask_bwd = block_sparse_mask_bwd._replace(
        dq_write_order=dq_write_order[0],
        dq_write_order_full=dq_write_order[1],
        spt=False,
    )
    out_tuple = _flash_attn_fwd(
        q=q, k=k, v=v, out=out, lse=lse,
        cu_seqlens_q=None, cu_seqlens_k=None,
        seqused_q=None, seqused_k=None, page_table=None,
        causal=False, softcap=None,
        window_size_left=-1, window_size_right=-1,
        tile_mn=(tile_m, tile_n), pack_gqa=False,
        _arch=None, score_mod=None,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True, aux_tensors=aux_tensors_arg,
    )
    out_cute = out_tuple[0]
    lse_cute = out_tuple[1]

    # Backward pass
    grad_out = torch.randn_like(out_cute)

    dq_cute, dk_cute, dv_cute = run_cute_mask_bwd(
        q, k, v, out_cute, lse_cute, grad_out, mask_mod_cute,
        block_sparse_mask_bwd=block_sparse_mask_bwd,
        tile_m=tile_m, tile_n=tile_n,
        aux_tensors=aux_tensors_arg,
    )

    flex_block_mask = create_block_mask(
        mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k,
        device="cuda", BLOCK_SIZE=(tile_m, tile_n),
    )
    out_ref, dq_ref, dk_ref, dv_ref = run_flex_reference_bwd(
        q, k, v, flex_block_mask, grad_out, dtype=torch.float32
    )

    # Compare
    dq_err = (dq_cute - dq_ref.to(dtype)).abs().max().item()
    dk_err = (dk_cute - dk_ref.to(dtype)).abs().max().item()
    dv_err = (dv_cute - dv_ref.to(dtype)).abs().max().item()

    print(f"dQ error: {dq_err:.2e}")
    print(f"dK error: {dk_err:.2e}")
    print(f"dV error: {dv_err:.2e}")

    # Assert gradients are correct (this will fail, demonstrating the bug)
    assert dq_err < 0.05, f"dQ error too large: {dq_err:.2e}"
    assert dk_err < 0.05, f"dK error too large: {dk_err:.2e}"
    assert dv_err < 0.05, f"dV error too large: {dv_err:.2e}"


@pytest.mark.parametrize("seqlen_q,seqlen_k", SEQLEN_PAIRS_COMPREHENSIVE)
@pytest.mark.parametrize("nheads", [16])
@pytest.mark.parametrize("kv_mode", ["mha", "gqa", "mqa"])
@pytest.mark.parametrize("headdim", [128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("use_block_sparsity", [True, False])
@pytest.mark.parametrize(
    "mask_name",
    ["block_diagonal", "mini_causal"],
)
@pytest.mark.parametrize("tile_m,tile_n", [(128, 128), (128, 112)])
def test_static_masks(
    seqlen_q, seqlen_k, nheads, kv_mode, headdim, dtype, use_block_sparsity, mask_name, tile_m, tile_n
):
    """Test static masks that don't require recompilation per seqlen pair.

    Known good masks:
    - block_diagonal: Masks by 64-element diagonal blocks
    - mini_causal: Local causal within 128-element tiles
    """
    if COMPUTE_CAPABILITY == 10 and (tile_m, tile_n) != (128, 128):
        pytest.skip("TODO: Non-128x128 tiles currently not supported on SM 10.0. due to TMEM")

    _run_mask_test(
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        nheads=nheads,
        kv_mode=kv_mode,
        headdim=headdim,
        dtype=dtype,
        mask_name=mask_name,
        window_size=None,
        window_left=None,
        window_right=None,
        tile_m=tile_m,
        tile_n=tile_n,
        use_block_sparsity=use_block_sparsity,
        needs_backward=True,
    )


@pytest.mark.parametrize("seqlen_q,seqlen_k", SEQLEN_PAIRS_SMOKE)
@pytest.mark.parametrize("nheads", [16])
@pytest.mark.parametrize("kv_mode", ["mha", "gqa"])
@pytest.mark.parametrize("headdim", [128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("use_block_sparsity", [True, False])
@pytest.mark.parametrize(
    "mask_name,window_size",
    [
        ("causal", None),
        ("block_causal", None),
        ("sliding_window", 128),
        ("sliding_window", 256),
        ("sliding_window", 512),
        ("document", None),
    ],
)
@pytest.mark.parametrize("tile_m,tile_n", [(128, 128), (128, 112), (64, 128)])
@pytest.mark.parametrize("use_autograd", [True, False])
def test_parameterized_masks(
    seqlen_q, seqlen_k, nheads, kv_mode, headdim, dtype, use_block_sparsity, mask_name, window_size, tile_m, tile_n, use_autograd,
):
    """Test parameterized masks that require recompilation per seqlen pair.

    Uses fewer seqlen combinations to reduce test time.

    Masks tested:
    - causal, block_causal: Require offset = seqlen_k - seqlen_q
    - sliding_window: Requires window size and offset parameters
    - document: Slower to check
    """
    if COMPUTE_CAPABILITY == 10 and (tile_m, tile_n) != (128, 128):
        pytest.skip("TODO: Non-128x128 tiles currently not supported on SM 10.0. due to TMEM")

    _run_mask_test(
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        nheads=nheads,
        kv_mode=kv_mode,
        headdim=headdim,
        dtype=dtype,
        mask_name=mask_name,
        window_size=window_size,
        window_left=None,
        window_right=None,
        tile_m=tile_m,
        tile_n=tile_n,
        use_block_sparsity=use_block_sparsity,
        needs_backward=True,
        use_autograd=use_autograd,
    )


# =============================================================================
# Vectorized mask_mod equality tests
# Pattern: scalar mask is reference; vec mask at multiple __vec_size__ values
# must produce bit-identical output.
# =============================================================================

# (mask_name, window_size, needs_aux)
VEC_MASK_TEST_CASES = [
    ("causal", None, False),
    ("block_causal", None, False),
    ("sliding_window", 128, False),
    ("block_diagonal", None, False),
    ("prefix_lm", None, False),
    ("packed_aux", None, True),
]

# Vectorized mask_mod application is currently implemented for SM100/SM110 forward.
# vec_size > 32 is only supported by packed_aux (other vec mods return shape-(1,) Uint32).
VEC_MASK_SIZES_TO_CHECK_EQUALITY = [2, 8, 32, 128]


def _run_mask_mod_only(q, k, v, mask_mod, aux_tensors, pack_gqa):
    out = torch.empty_like(q)
    _flash_attn_fwd(
        q=q,
        k=k,
        v=v,
        out=out,
        lse=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        page_table=None,
        softmax_scale=1.0 / math.sqrt(q.shape[-1]),
        causal=False,
        softcap=None,
        window_size_left=-1,
        window_size_right=-1,
        learnable_sink=None,
        tile_mn=(128, 128),
        pack_gqa=pack_gqa,
        _arch=None,
        score_mod=None,
        mask_mod=mask_mod,
        block_sparse_tensors=None,
        return_lse=False,
        aux_tensors=aux_tensors,
    )
    return out


@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [(128, 128), (256, 256), (113, 203), (256, 512), (1024, 1024)],
)
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(1, 4), (4, 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask_case", VEC_MASK_TEST_CASES)
def test_cute_mask_mod_vectorized(
    seqlen_q, seqlen_k, qhead_per_kvhead, num_kv_heads, dtype, mask_case
):
    """Tests equality between scalar and vectorized versions of mask mods."""
    if COMPUTE_CAPABILITY not in (10, 11):
        pytest.skip("vectorized mask_mod application is SM100/SM110-only")
    mask_name, window_size, needs_aux = mask_case
    torch.manual_seed(42)

    num_heads = num_kv_heads * qhead_per_kvhead
    pack_gqa = qhead_per_kvhead > 1
    head_dim = 128
    batch_size = 2

    q = torch.randn(
        batch_size, seqlen_q, num_heads, head_dim, device="cuda", dtype=dtype
    )
    k = torch.randn(
        batch_size, seqlen_k, num_kv_heads, head_dim, device="cuda", dtype=dtype
    )
    v = torch.randn(
        batch_size, seqlen_k, num_kv_heads, head_dim, device="cuda", dtype=dtype
    )

    if needs_aux:
        aux_tensors = [make_packed_mask_aux_tensor(batch_size, seqlen_q, seqlen_k)]
        scalar_mod = EXTRA_SCALAR_MASKS[mask_name]
    else:
        aux_tensors = None
        scalar_mod, _ = get_mask_pair(
            mask_name,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            window_size=window_size,
        )

    out_ref = _run_mask_mod_only(q, k, v, scalar_mod, aux_tensors, pack_gqa)

    for vec_size in VEC_MASK_SIZES_TO_CHECK_EQUALITY:
        if vec_size > 32 and mask_name != "packed_aux":
            continue
        vec_mod = get_vec_mask(
            mask_name,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            window_size=window_size,
            vec_size=vec_size,
        )
        if vec_mod is None:
            pytest.skip(f"no vec mask for {mask_name}")
        vec_mod.__vec_size__ = vec_size
        out = _run_mask_mod_only(q, k, v, vec_mod, aux_tensors, pack_gqa)
        assert torch.equal(out, out_ref), (
            f"{mask_name} vec_size={vec_size}: output mismatch vs scalar reference"
        )


@cute.jit
def even_key_mask(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    return kv_idx % 2 == 0


@cute.jit
def record_sparse_mask_keys(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    if q_idx[0] == 0:
        utils.atomic_add_i32(1, utils.elem_pointer(aux_tensors[0], kv_idx[0]))
    return kv_idx >= 0


@pytest.mark.parametrize("used_k", [129, 0])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sparse_mask_callback_respects_used_keys(used_k):
    if COMPUTE_CAPABILITY not in (8, 12):
        pytest.skip("SM80/SM120 forward kernel")
    q = torch.zeros(1, 128, 1, 64, device="cuda", dtype=torch.float16)
    k = torch.zeros(4, 64, 1, 64, device="cuda", dtype=q.dtype)
    v = torch.ones_like(k)
    index = partial(torch.tensor, device="cuda", dtype=torch.int32)
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=index([[[1]]]), mask_block_idx=index([[[[1]]]]), block_size=(128, 128),
    )
    # The selected block spans keys 128..255, but only key 128 can be valid.
    visited = torch.zeros(256, device="cuda", dtype=torch.int32)
    out, lse, *_ = _flash_attn_fwd(
        q, k, v, page_table=index([[0, 1, 2, 3]]), seqused_k=index([used_k]),
        block_sparse_tensors=sparse, mask_mod=record_sparse_mask_keys, aux_tensors=[visited],
        tile_mn=(128, 64), return_lse=True,
    )
    if not is_fake_mode():
        assert visited.nonzero().flatten().tolist() == ([128] if used_k else [])
        torch.testing.assert_close(out, torch.full_like(out, 1 if used_k else 0), rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.full_like(lse, 0 if used_k else -torch.inf), rtol=0, atol=0)


@pytest.mark.parametrize("paged", [False, True], ids=["packed-heads", "paged-per-head"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm80_sparse_attention_skips_blocks(paged):
    if COMPUTE_CAPABILITY not in (8, 12):
        pytest.skip("SM80/SM120 forward kernel")
    torch.manual_seed(42)
    qlen, klen, capacity, dim = 529, 427, 448, 64
    q = torch.randn((1, qlen, 2, dim), dtype=torch.float16, device="cuda")
    k, v = torch.randn((2, 1, capacity, 1, dim), dtype=q.dtype, device=q.device)
    indices = partial(torch.tensor, dtype=torch.int32, device=q.device)
    # Full blocks bypass mask_mod. Only their indices, not counts, vary by head when paged.
    full_indices = [[[3], [0], [0]]]
    if paged:
        full_indices.append([[3], [1], [0]])
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=indices([[[2, 0, 0]]]),
        mask_block_idx=indices([[[[2, 0], [0, 0], [0, 0]]]]),
        full_block_cnt=indices([[[1, 1, 0]]]),
        full_block_idx=indices([full_indices]),
        block_size=(256, 128),
    )
    qi = torch.arange(qlen, device=q.device)[:, None]
    ki = torch.arange(klen, device=q.device)[None, :]
    second_block = torch.arange(2, device=q.device)[:, None, None] if paged else 0
    visible = ((qi < 256) & ((ki >= 384) | ((ki // 128 != 1) & (ki % 2 == 0)))) | (
        (qi >= 256) & (qi < 512) & (ki // 128 == second_block)
    )
    scores = (q[0].transpose(0, 1).float() @ k[0, :klen, 0].float().T) / math.sqrt(dim)
    scores = scores.masked_fill(~visible, -torch.inf)
    out_ref = (scores.softmax(-1).nan_to_num() @ v[0, :klen, 0].float()).transpose(0, 1)
    lse_ref = scores.logsumexp(-1)
    v[:, klen:] = torch.nan
    page_table = None
    if paged:
        page_size = 16
        perm = torch.randperm(capacity // page_size, device=q.device)
        k, v = [x.reshape(-1, page_size, 1, dim)[perm] for x in (k, v)]
        page_table = perm.argsort().int()[None]
    out, lse = flash_attn_varlen_func(
        q, k, v, page_table=page_table, seqused_k=indices([klen]), block_sparse_tensors=sparse,
        mask_mod=even_key_mask, return_lse=True,
    )
    if is_fake_mode():
        return
    torch.testing.assert_close(out[0].float(), out_ref, rtol=1e-3, atol=3e-4)
    torch.testing.assert_close(lse[0], lse_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("attention", [flash_attn_func, flash_attn_varlen_func])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm80_sparse_backward_rejected(attention):
    if COMPUTE_CAPABILITY not in (8, 12):
        pytest.skip("SM80/SM120 forward kernel")
    q = torch.zeros((1, 32, 1, 64), device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    counts = torch.ones((1, 1, 1), device=q.device, dtype=torch.int32)
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=counts, mask_block_idx=torch.zeros_like(counts[..., None]),
        block_size=(128, 128),
    )
    with torch.no_grad():
        inference, _ = attention(q, k, v, block_sparse_tensors=sparse)
    out, _ = attention(q, k, v, block_sparse_tensors=sparse)
    with pytest.raises(NotImplementedError, match="block sparsity supports forward only"):
        out.sum().backward()
    if attention is flash_attn_func:
        out_bwd_only, _ = attention(q, k, v, block_sparse_tensors_bwd=sparse)
        with pytest.raises(NotImplementedError, match="block sparsity supports forward only"):
            out_bwd_only.sum().backward()
    if not is_fake_mode():
        torch.testing.assert_close(inference, v)


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm80_sparse_varlen_batch_offsets():
    if COMPUTE_CAPABILITY not in (8, 12):
        pytest.skip("SM80/SM120 forward kernel")
    torch.manual_seed(43)
    indices = partial(torch.tensor, dtype=torch.int32, device="cuda")

    q = torch.zeros((73 + 139, 1, 64), dtype=torch.float16, device="cuda")
    k = q.new_zeros((55 + 257, 1, 64))
    v = torch.randn_like(k)
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=indices([[1, 1, 1]]),
        mask_block_idx=indices([[0, 4, 0, 0, 0, 0, 2, 0, 0, 0, 0]]),
        cu_total_m_blocks=indices([0, 1, 3]),
        cu_block_idx_offsets=indices([0, 1, 11]),
    )
    out, lse = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=indices([0, 73, 212]), cu_seqlens_k=indices([0, 55, 312]),
        block_sparse_tensors=sparse, return_lse=True,
    )
    if is_fake_mode():
        return
    # Zero logits give uniform attention over precisely the selected logical tokens.
    groups = ((slice(0, 73), v[:55]), (slice(73, 201), v[-1:]), (slice(201, 212), v[183:247]))
    for q_rows, v_rows in groups:
        expected = v_rows.float().mean(0).expand_as(out[q_rows])
        torch.testing.assert_close(out[q_rows].float(), expected, rtol=6e-4, atol=1e-6)
        torch.testing.assert_close(lse[0, q_rows], torch.full_like(lse[0, q_rows], math.log(len(v_rows))))


@pytest.mark.parametrize(
    "use_mask_mod,num_splits",
    [(False, 1), (True, 1), (True, 2)],
    ids=["lists-only", "mask-mod", "mask-mod-splitkv"],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_block_sparse_mask_only_lists_fwd(use_mask_mod, num_splits):
    """Forward with mask block lists only (full_block_cnt / full_block_idx are None)."""
    if COMPUTE_CAPABILITY not in (10, 11):
        pytest.skip("SM100/SM110 block-sparse forward")
    torch.manual_seed(44)
    # Two Q tiles per CTA for these inputs, so a row block is 2 * 128 rows.
    block_m, block_n = 256, 128
    qlen, klen, nheads, dim = 3 * block_m - 56, 4 * block_n - 40, 2, 64
    q = torch.randn((1, qlen, nheads, dim), dtype=torch.bfloat16, device="cuda")
    k, v = torch.randn((2, 1, klen, nheads, dim), dtype=q.dtype, device=q.device)
    indices = partial(torch.tensor, dtype=torch.int32, device=q.device)
    # KV blocks per (head, row block). Head 0 has no block for row block 1; head 1 for row block 0.
    rows = [[[0, 2], [], [1, 3]], [[], [0, 1, 2, 3], [3]]]
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=indices([[[len(blocks) for blocks in head] for head in rows]]),
        mask_block_idx=indices(
            [[[blocks + [0] * (4 - len(blocks)) for blocks in head] for head in rows]]
        ),
        block_size=(block_m, block_n),
    )
    out, lse = flash_attn_func(
        q, k, v, block_sparse_tensors=sparse, mask_mod=even_key_mask if use_mask_mod else None,
        num_splits=num_splits, return_lse=True,
    )
    if is_fake_mode():
        return
    visible = torch.zeros((nheads, qlen, klen), dtype=torch.bool, device=q.device)
    for head, head_rows in enumerate(rows):
        for m_block, blocks in enumerate(head_rows):
            for n_block in blocks:
                visible[
                    head,
                    m_block * block_m : (m_block + 1) * block_m,
                    n_block * block_n : (n_block + 1) * block_n,
                ] = True
    if use_mask_mod:
        visible &= torch.arange(klen, device=q.device) % 2 == 0
    scores = torch.einsum("qhd,khd->hqk", q[0].float(), k[0].float()) / math.sqrt(dim)
    scores = scores.masked_fill(~visible, -torch.inf)
    out_ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1).nan_to_num(), v[0].float())
    lse_ref = scores.logsumexp(-1)
    empty = ~visible.any(-1)
    assert empty.any(1).all() and not empty.all(1).any()
    # Rows without any block: output 0 and LSE -inf, exactly.
    assert (out[0].transpose(0, 1)[empty] == 0).all()
    assert (lse[0][empty] == -torch.inf).all()
    # Measured on SM100: output within 3.3e-3 (BF16), LSE within 2e-5.
    torch.testing.assert_close(out[0].float(), out_ref, rtol=0, atol=1e-2)
    torch.testing.assert_close(lse[0], lse_ref, rtol=0, atol=1e-4)


@cute.jit
def upper_block_mask_128(batch, head, q_idx, kv_idx, seqlen_info, aux_data):
    return kv_idx // 128 >= q_idx // 128


@cute.jit
def upper_block_mask_256(batch, head, q_idx, kv_idx, seqlen_info, aux_data):
    return kv_idx // 256 >= q_idx // 256


def _make_asymmetric_block_sparse_problem(varlen: bool):
    """Build an asymmetric 2x2 upper-triangular block-sparse problem (kv_blk >= q_blk).

    Forward lists keep KV blocks [0, 1] for Q block 0 and [1] for Q block 1.
    Transposed backward lists keep Q blocks [0] for KV block 0 and [0, 1] for KV block 1.
    Because the layout is asymmetric, reusing forward lists in backward or falling back to
    dense backward both leak a non-zero gradient into KV block 0 when only Q block 1 has
    non-zero dO.
    """
    block = 256 if COMPUTE_CAPABILITY in (10, 11) else 128
    seqlen = 2 * block
    shape = (seqlen,) if varlen else (1, seqlen)
    labels = partial(torch.tensor, device="cuda", dtype=torch.int32)

    q = torch.zeros((*shape, 4, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((*shape, 1, 128), dtype=torch.bfloat16, device="cuda")
    v = torch.full_like(k, 2.0)
    v.view(seqlen, 1, 128)[block:] = -4.0
    v.requires_grad_()

    fwd_counts, fwd_indices = labels([2, 1]), labels([[0, 1], [1, 0]])
    if varlen:
        fwd_counts, fwd_indices = fwd_counts.view(1, 2), fwd_indices.view(1, 4)
        cu = labels([0, seqlen])
        fwd_sparse = BlockSparseTensorsTorch(
            mask_block_cnt=torch.zeros_like(fwd_counts),
            mask_block_idx=torch.zeros_like(fwd_indices),
            full_block_cnt=fwd_counts,
            full_block_idx=fwd_indices,
            block_size=(block, block),
            cu_total_m_blocks=labels([0, 2]),
            cu_block_idx_offsets=labels([0, 4]),
        )
        bwd_sparse = None
        varlen_kwargs = dict(
            cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=seqlen, max_seqlen_k=seqlen,
        )
    else:
        fwd_counts, fwd_indices = fwd_counts.view(1, 1, 2), fwd_indices.view(1, 1, 2, 2)
        bwd_counts = labels([1, 2]).view(1, 1, 2)
        bwd_indices = labels([[0, 0], [0, 1]]).view(1, 1, 2, 2)
        fwd_sparse = BlockSparseTensorsTorch(
            mask_block_cnt=torch.zeros_like(fwd_counts),
            mask_block_idx=torch.zeros_like(fwd_indices),
            full_block_cnt=fwd_counts,
            full_block_idx=fwd_indices,
            block_size=(block, block),
        )
        bwd_sparse = BlockSparseTensorsTorch(
            mask_block_cnt=torch.zeros_like(bwd_counts),
            mask_block_idx=torch.zeros_like(bwd_indices),
            full_block_cnt=bwd_counts,
            full_block_idx=bwd_indices,
            block_size=(block, block),
        )
        varlen_kwargs = {}

    complete_mask = upper_block_mask_256 if block == 256 else upper_block_mask_128
    return block, q, k, v, fwd_sparse, bwd_sparse, complete_mask, varlen_kwargs


@pytest.mark.parametrize(
    "varlen,mode,causal,expected_msg",
    [
        (False, "fwd_only", False, "forward-only block_sparse_tensors"),
        (False, "fwd_only", True, "forward-only block_sparse_tensors"),
        (False, "bwd_only", False, "backward-only block_sparse_tensors_bwd"),
        (True, "fwd_only", False, "Varlen block-sparse backward requires a mask_mod"),
        (True, "fwd_only", True, "Varlen block-sparse backward requires a mask_mod"),
    ],
    ids=[
        "fixed-fwd-only",
        "fixed-fwd-only-causal",
        "fixed-bwd-only",
        "varlen-fwd-only",
        "varlen-fwd-only-causal",
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_block_sparse_backward_requires_mask_or_paired_metadata(varlen, mode, causal, expected_msg):
    if COMPUTE_CAPABILITY not in (9, 10, 11):
        pytest.skip("SM90/SM100/SM110 block-sparse backward contract")

    block, q, k, v, fwd_sparse, bwd_sparse, _, varlen_kwargs = _make_asymmetric_block_sparse_problem(varlen)
    attention = flash_attn_varlen_func if varlen else flash_attn_func
    kwargs = dict(varlen_kwargs, causal=causal)
    if mode == "fwd_only":
        kwargs["block_sparse_tensors"] = fwd_sparse
    else:
        kwargs["block_sparse_tensors_bwd"] = bwd_sparse

    if mode == "fwd_only" and not causal:
        # Forward-only inference under torch.no_grad() remains valid without backward metadata.
        with torch.no_grad():
            infer_out, _ = attention(q, k, v, **kwargs)
        if not is_fake_mode():
            infer_rows = infer_out.view(2 * block, 4, 128)
            torch.testing.assert_close(infer_rows[:block], torch.full_like(infer_rows[:block], -1.0), rtol=0, atol=1e-3)
            torch.testing.assert_close(infer_rows[block:], torch.full_like(infer_rows[block:], -4.0), rtol=0, atol=1e-3)

    out, _ = attention(q, k, v, **kwargs)
    with pytest.raises(ValueError, match=expected_msg):
        out.sum().backward()


@pytest.mark.parametrize(
    "varlen,mode",
    [
        (False, "paired_asymmetric"),
        (False, "fwd_with_mask"),
        (False, "bwd_with_mask"),
        (True, "fwd_with_mask"),
    ],
    ids=[
        "fixed-paired-asymmetric",
        "fixed-fwd-with-mask",
        "fixed-bwd-with-mask",
        "varlen-fwd-with-mask",
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_block_sparse_backward_valid_contract_matches_exact_grad(varlen, mode):
    if COMPUTE_CAPABILITY not in (9, 10, 11):
        pytest.skip("SM90/SM100/SM110 block-sparse backward contract")

    block, q, k, v, fwd_sparse, bwd_sparse, complete_mask, varlen_kwargs = _make_asymmetric_block_sparse_problem(varlen)
    attention = flash_attn_varlen_func if varlen else flash_attn_func
    kwargs = dict(varlen_kwargs)
    if mode == "paired_asymmetric":
        kwargs["block_sparse_tensors"] = fwd_sparse
        kwargs["block_sparse_tensors_bwd"] = bwd_sparse
    elif mode == "fwd_with_mask":
        kwargs["block_sparse_tensors"] = fwd_sparse
        kwargs["mask_mod"] = complete_mask
    elif mode == "bwd_with_mask":
        kwargs["block_sparse_tensors_bwd"] = bwd_sparse
        kwargs["mask_mod"] = complete_mask

    out, _ = attention(q, k, v, **kwargs)
    dout = torch.zeros_like(out)
    dout.view(2 * block, 4, 128)[block:] = 1.0
    (dv,) = torch.autograd.grad(out, v, dout)

    if is_fake_mode():
        return

    out_rows = out.view(2 * block, 4, 128)
    torch.testing.assert_close(out_rows[:block], torch.full_like(out_rows[:block], -1.0), rtol=0, atol=1e-3)
    torch.testing.assert_close(out_rows[block:], torch.full_like(out_rows[block:], -4.0), rtol=0, atol=1e-3)

    dv_rows = dv.float().view(2 * block, 1, 128)
    # Only Q block 1 has dO=1, and Q block 1 attends exclusively to KV block 1 (4 Q heads per KV head).
    torch.testing.assert_close(dv_rows[:block], torch.zeros_like(dv_rows[:block]), rtol=0, atol=5e-3)
    torch.testing.assert_close(dv_rows[block:], torch.full_like(dv_rows[block:], 4.0), rtol=0, atol=5e-3)


def test_sm100_block_sparse_sink_all_masked():
    """Block-sparse regression for the sink path"""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-only test")
    device = "cuda"
    dtype = torch.bfloat16
    batch_size = 1
    seqlen_q = 256
    seqlen_k = 128
    nheads = 8
    headdim = 128
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, dtype=dtype, device=device)
    k = torch.randn(batch_size, seqlen_k, nheads, headdim, dtype=dtype, device=device)
    v = torch.randn(batch_size, seqlen_k, nheads, headdim, dtype=dtype, device=device)
    learnable_sink = torch.full((nheads,), 0.5, dtype=torch.bfloat16, device=device)
    zero_cnt = torch.zeros((batch_size, nheads, 1), dtype=torch.int32, device=device)
    zero_idx = torch.zeros((batch_size, nheads, 1, 1), dtype=torch.int32, device=device)
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=zero_cnt,
        mask_block_idx=zero_idx,
        full_block_cnt=zero_cnt,
        full_block_idx=zero_idx,
        block_size=(256, 128),
    )
    softmax_scale = 1.0 / math.sqrt(headdim)
    _, lse, *_ = _flash_attn_fwd(
        q=q,
        k=k,
        v=v,
        softmax_scale=softmax_scale,
        causal=False,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=learnable_sink,
        tile_mn=(128, 128),
        pack_gqa=False,
        block_sparse_tensors=sparse,
        return_lse=True,
    )
    # Fully masked tile ⇒ probability mass sits entirely on the sink, so LSE equals sink logit.
    expected = learnable_sink.float()[None, :, None].expand_as(lse)
    assert torch.allclose(lse, expected, atol=0.0, rtol=0.0)


def test_sm100_block_sparse_empty_tile_writes_real_zeros():
    """Regression for #2906: an empty block-sparse Q tile must write real zeros,
    not scale unread TMEM residue (0.0 * inf = NaN)."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-only test")
    device = "cuda"
    dtype = torch.bfloat16
    batch_size, nheads, headdim = 2, 16, 128
    tile_m, tile_n = 128, 128
    sparse_tile_m = 2 * tile_m  # SM100 block-sparse metadata is 2-CTA-grouped
    num_m_groups = 32
    seqlen_q = num_m_groups * sparse_tile_m
    seqlen_k = tile_n

    torch.manual_seed(0)
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, dtype=dtype, device=device)
    # K == 0 ⇒ uniform attention; V at bf16-max then overflows the O accumulator.
    k = torch.zeros(batch_size, seqlen_k, nheads, headdim, dtype=dtype, device=device)
    v = torch.full(
        (batch_size, seqlen_k, nheads, headdim),
        torch.finfo(torch.bfloat16).max,
        dtype=dtype,
        device=device,
    )

    full_cnt = torch.zeros((batch_size, nheads, num_m_groups), dtype=torch.int32, device=device)
    full_idx = torch.zeros((batch_size, nheads, num_m_groups, 1), dtype=torch.int32, device=device)
    mask_cnt = torch.zeros_like(full_cnt)
    mask_idx = torch.zeros_like(full_idx)
    full_cnt[:, :, 0] = 1  # only the first Q tile of each (batch, head) is live

    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=mask_cnt,
        mask_block_idx=mask_idx,
        full_block_cnt=full_cnt,
        full_block_idx=full_idx,
        block_size=(sparse_tile_m, tile_n),
    )
    out, *_ = _flash_attn_fwd(
        q=q,
        k=k,
        v=v,
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=None,
        tile_mn=(tile_m, tile_n),
        pack_gqa=False,
        block_sparse_tensors=sparse,
    )
    empty = out[:, sparse_tile_m:]
    assert torch.equal(empty, torch.zeros_like(empty)), (
        "empty block-sparse tile must write real zeros, not NaN leaked from a "
        "reused tcgen05 buffer"
    )


@pytest.mark.parametrize(
    "sparse_block_size_kv,expected_factor,expected_2cta",
    [
        (None, 1, True),
        (128, 1, False),
        (256, 2, True),
        (384, 3, False),
        (512, 4, True),
    ],
)
def test_sm100_block_sparse_bwd_kv_subtile_selects_cta_policy(
    sparse_block_size_kv, expected_factor, expected_2cta
):
    inputs = BwdHeuristicInputs(
        device_arch=100, head_dim=128, head_dim_v=128, num_heads=4, num_heads_kv=4,
        dtype="torch.bfloat16", use_block_sparsity=sparse_block_size_kv is not None,
        sparse_block_size_q=None if sparse_block_size_kv is None else 256,
        sparse_block_size_kv=sparse_block_size_kv,
    )
    config = select_bwd_config(inputs)

    assert config.tile_n == 128
    assert config_kv_subtile_factor(config, inputs) == expected_factor
    assert config.use_2cta_instrs is expected_2cta


def test_sm100_block_sparse_bwd_kv_subtile_rejects_non_multiple():
    with pytest.raises(ValueError, match=r"multiple of tile_n=128; got 192"):
        bwd_kv_subtile_factor(192, 128)


def test_block_sparse_bwd_normalize_accepts_odd_kv_subtile_for_1cta():
    tensors = BlockSparseTensorsTorch(
        mask_block_cnt=torch.zeros((1, 1, 1), device="cuda", dtype=torch.int32),
        mask_block_idx=torch.zeros((1, 1, 1, 1), device="cuda", dtype=torch.int32),
        block_size=(256, 384),
    )
    normalized, _ = normalize_block_sparse_config_bwd(
        tensors,
        batch_size=1,
        num_head=1,
        seqlen_q=256,
        seqlen_k=384,
        block_size=(128, 128),
        q_subtile_factor=2,
        kv_subtile_factor=3,
    )

    assert normalized.block_size == (256, 384)


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="SM100-only test")
@pytest.mark.parametrize(
    "headdim,headdim_v,seqlen_q,seqlen_k,sparse_tile_m,sparse_tile_n,expected_use_2cta",
    [
        (128, 128, 384, 768, 256, 384, False),
        (128, 128, 384, 768, 256, 512, True),
        (192, 128, 384, 384, 256, 256, True),
        (192, 128, 1024, 1024, 512, 512, True),
    ],
)
def test_sm100_block_sparse_bwd_kv_subtile_actual_kernel(
    headdim,
    headdim_v,
    seqlen_q,
    seqlen_k,
    sparse_tile_m,
    sparse_tile_n,
    expected_use_2cta,
):
    from flash_attn.cute import flash_bwd_sm100

    torch.manual_seed(124)
    batch_size = 1
    nheads = 1
    dtype = torch.bfloat16
    tile_m = 128
    tile_n = 128

    mask_mod_cute, mask_mod_flex = get_mask_pair(
        "causal", seqlen_q=seqlen_q, seqlen_k=seqlen_k, window_size=None
    )
    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads, headdim, headdim_v, dtype
    )
    block_sparse_mask_fwd, block_sparse_mask_bwd, block_mask = _build_block_sparse_masks_for_bwd(
        mask_mod_flex=mask_mod_flex,
        batch_size=batch_size,
        nheads=nheads,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        tile_m=tile_m,
        tile_n=tile_n,
        spt=False,
        sparse_tile_m=sparse_tile_m,
        sparse_tile_n=sparse_tile_n,
        return_block_mask=True,
    )

    out_cute, lse_cute, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"],
        lse=tensors["lse"],
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        page_table=None,
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        softcap=None,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=None,
        tile_mn=(tile_m, tile_n),
        pack_gqa=False,
        _arch=None,
        score_mod=None,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )
    grad_out = torch.randn_like(out_cute)
    observed = {}
    original_init = flash_bwd_sm100.FlashAttentionBackwardSm100.__init__

    def wrapped_init(self, *args, **kwargs):
        observed["use_2cta_instrs"] = kwargs.get("use_2cta_instrs")
        observed["kernel_q_subtile_factor"] = kwargs.get("q_subtile_factor")
        observed["kernel_kv_subtile_factor"] = kwargs.get("kv_subtile_factor")
        return original_init(self, *args, **kwargs)

    def wrapped_normalize(*args, **kwargs):
        observed["q_subtile_factor"] = kwargs.get("q_subtile_factor")
        observed["kv_subtile_factor"] = kwargs.get("kv_subtile_factor")
        return normalize_block_sparse_config_bwd(*args, **kwargs)

    compile_cache = _flash_attn_bwd.compile_cache
    _flash_attn_bwd.compile_cache = get_jit_cache("test_mask_mod.kv_subtile_bwd")
    try:
        with (
            mock.patch.object(flash_bwd_sm100.FlashAttentionBackwardSm100, "__init__", wrapped_init),
            mock.patch(
                "flash_attn.cute.interface.normalize_block_sparse_config_bwd",
                side_effect=wrapped_normalize,
            ),
        ):
            dq_cute, dk_cute, dv_cute = run_cute_mask_bwd(
                tensors["q"],
                tensors["k"],
                tensors["v"],
                out_cute,
                lse_cute,
                grad_out,
                mask_mod_cute,
                block_sparse_mask_bwd=block_sparse_mask_bwd,
                tile_m=tile_m,
                tile_n=tile_n,
            )
    finally:
        _flash_attn_bwd.compile_cache.clear()
        _flash_attn_bwd.compile_cache = compile_cache

    expected_q_subtile_factor = sparse_tile_m // tile_m
    expected_kv_subtile_factor = sparse_tile_n // tile_n
    assert observed == {
        "kernel_q_subtile_factor": expected_q_subtile_factor,
        "kernel_kv_subtile_factor": expected_kv_subtile_factor,
        "q_subtile_factor": expected_q_subtile_factor,
        "kv_subtile_factor": expected_kv_subtile_factor,
        "use_2cta_instrs": expected_use_2cta,
    }
    out_ref_fp32, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
        tensors["q"], tensors["k"], tensors["v"], block_mask, grad_out, dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(
        tensors["q"], tensors["k"], tensors["v"], block_mask, grad_out
    )

    assert_fwd_matches_reference(out_cute, out_ref_fp32, out_pt)
    assert_bwd_matches_reference(
        dq_cute,
        dk_cute,
        dv_cute,
        dq_ref_fp32,
        dk_ref_fp32,
        dv_ref_fp32,
        dq_pt,
        dk_pt,
        dv_pt,
        dtype,
        min(seqlen_q, seqlen_k),
    )


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="SM100-only test")
def test_sm100_block_sparse_q_stage1():
    from flash_attn.cute import flash_fwd_sm100
    from flash_attn.cute.interface import _flash_attn_fwd

    observed = {}
    original_init = flash_fwd_sm100.FlashAttentionForwardSm100.__init__

    def wrapped_init(self, *args, **kwargs):
        observed["q_stage"] = kwargs["config"].q_stage
        return original_init(self, *args, **kwargs)

    with mock.patch.object(
        flash_fwd_sm100.FlashAttentionForwardSm100,
        "__init__",
        wrapped_init,
    ):
        compile_cache = _flash_attn_fwd.compile_cache
        _flash_attn_fwd.compile_cache = get_jit_cache("test_mask_mod.fwd")
        try:
            _run_mask_test(
                seqlen_q=128,
                seqlen_k=128,
                nheads=4,
                kv_mode="mha",
                headdim=128,
                dtype=torch.bfloat16,
                mask_name="block_diagonal",
                window_size=None,
                window_left=None,
                window_right=None,
                tile_m=128,
                tile_n=128,
                use_block_sparsity=True,
                needs_backward=False,
            )
        finally:
            _flash_attn_fwd.compile_cache.clear()
            _flash_attn_fwd.compile_cache = compile_cache
    assert observed.get("q_stage") == 1


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="SM100-only test")
def test_sm100_block_sparse_coarse_blocks():
    torch.manual_seed(42)
    seqlen_q = 512
    seqlen_k = 512
    nheads = 4
    headdim = 128
    dtype = torch.bfloat16
    tile_m = 128
    tile_n = 128
    sparse_tile_m = 512
    batch_size = 1

    mask_mod_cute, mask_mod_flex = get_mask_pair(
        "block_diagonal", seqlen_q=seqlen_q, seqlen_k=seqlen_k, window_size=None
    )
    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads, headdim, headdim, dtype
    )

    bm = create_block_mask(
        mask_mod_flex,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(sparse_tile_m, tile_n),
    )
    (
        _seq_q,
        _seq_k,
        kv_mask_cnt,
        kv_mask_idx,
        full_kv_cnt,
        full_kv_idx,
        *_,
    ) = bm.as_tuple()

    block_sparse_mask_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, tile_n),
    )

    out_cute, _, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"],
        lse=tensors["lse"],
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        page_table=None,
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        softcap=None,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=None,
        tile_mn=(tile_m, tile_n),
        pack_gqa=False,
        _arch=None,
        score_mod=None,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )

    tensors_fp32 = {
        k: v.float() if v.dtype in [torch.float16, torch.bfloat16] else v
        for k, v in tensors.items()
    }
    out_ref_fp32 = compute_reference_flex_attn(
        tensors_fp32, mask_mod_flex, (sparse_tile_m, tile_n)
    )
    out_ref = compute_reference_flex_attn(tensors, mask_mod_flex, (sparse_tile_m, tile_n))

    assert out_cute.shape == out_ref_fp32.shape == out_ref.shape
    assert not torch.isnan(out_cute).any()
    assert not torch.isnan(out_ref_fp32).any()
    assert torch.isfinite(out_cute).all()
    assert torch.isfinite(out_ref_fp32).all()

    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2
    pt_error = (out_ref - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()
    assert cute_error <= rtol * pt_error + fwd_atol, (
        f"Kernel error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}"
    )


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="SM100-only test")
@pytest.mark.parametrize("headdim", [128, 192])
def test_sm100_block_sparse_coarse_kv_masks_tail_subtiles(headdim):
    """Exercise ragged coarse-KV blocks whose expanded physical subtiles include K padding."""
    torch.manual_seed(13005)
    seqlen_q = 257
    seqlen_k = 513
    nheads = 1
    headdim_v = 128
    dtype = torch.bfloat16
    tile_m = 128
    tile_n = 128
    sparse_tile_m = 256
    sparse_tile_n = 256
    batch_size = 1

    mask_mod_cute, mask_mod_flex = get_mask_pair(
        "mini_causal", seqlen_q=seqlen_q, seqlen_k=seqlen_k, window_size=None
    )
    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads, headdim, headdim_v, dtype
    )

    bm = create_block_mask(
        mask_mod_flex,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(sparse_tile_m, sparse_tile_n),
    )
    (
        _seq_q,
        _seq_k,
        kv_mask_cnt,
        kv_mask_idx,
        full_kv_cnt,
        full_kv_idx,
        *_,
    ) = bm.as_tuple()

    block_sparse_mask_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, sparse_tile_n),
    )

    out_cute, _, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"],
        lse=tensors["lse"],
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        tile_mn=(tile_m, tile_n),
        pack_gqa=False,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )
    out_ref_fp32 = compute_reference_flex_attn(
        {name: tensor.float() for name, tensor in tensors.items()},
        mask_mod_flex,
        (sparse_tile_m, sparse_tile_n),
    )
    out_ref = compute_reference_flex_attn(
        tensors, mask_mod_flex, (sparse_tile_m, sparse_tile_n)
    )
    assert_fwd_matches_reference(out_cute, out_ref_fp32, out_ref)


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="SM100-only test")
def test_sm100_block_sparse_coarse_blocks_mismatch():
    torch.manual_seed(0)
    seqlen_q = 1024
    seqlen_k = 512
    nheads = 2
    headdim = 128
    dtype = torch.bfloat16
    tile_m = 128
    tile_n = 128
    sparse_tile_m = 512
    batch_size = 1

    mask_mod_cute, mask_mod_flex = get_coarse_block_mask_pair(
        sparse_tile_m, tile_n, last_block=3
    )
    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads, headdim, headdim, dtype
    )

    bm = create_block_mask(
        mask_mod_flex,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(sparse_tile_m, tile_n),
    )
    (
        _seq_q,
        _seq_k,
        kv_mask_cnt,
        kv_mask_idx,
        full_kv_cnt,
        full_kv_idx,
        *_,
    ) = bm.as_tuple()

    block_sparse_mask_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, tile_n),
    )

    out_cute, _, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"],
        lse=tensors["lse"],
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        page_table=None,
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        softcap=None,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=None,
        tile_mn=(tile_m, tile_n),
        pack_gqa=False,
        _arch=None,
        score_mod=None,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )

    tensors_fp32 = {
        k: v.float() if v.dtype in [torch.float16, torch.bfloat16] else v
        for k, v in tensors.items()
    }
    out_ref_fp32 = compute_reference_flex_attn(
        tensors_fp32, mask_mod_flex, (sparse_tile_m, tile_n)
    )
    out_ref = compute_reference_flex_attn(tensors, mask_mod_flex, (sparse_tile_m, tile_n))

    assert out_cute.shape == out_ref_fp32.shape == out_ref.shape
    assert not torch.isnan(out_cute).any()
    assert not torch.isnan(out_ref_fp32).any()
    assert torch.isfinite(out_cute).all()
    assert torch.isfinite(out_ref_fp32).all()

    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2
    pt_error = (out_ref - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()
    assert cute_error <= rtol * pt_error + fwd_atol, (
        f"Kernel error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}"
    )


# =============================================================================
# Backward Helper Functions
# =============================================================================

def run_cute_mask_bwd(
    q, k, v, out, lse, grad_out, mask_mod_cute,
    block_sparse_mask_bwd=None, tile_m=128, tile_n=128,
    aux_tensors=None, deterministic=False, causal=False, window_size_left=None, window_size_right=None,
):
    """Run flash attention backward with mask_mod.

    Args:
        q, k, v: Input tensors in BSHD format
        out: Forward output tensor
        lse: Log-sum-exp from forward pass
        grad_out: Gradient of output
        mask_mod_cute: CuTE mask modification function
        block_sparse_mask_bwd: Block sparse tensors for backward pass
        tile_m, tile_n: Tile sizes
        aux_tensors: Auxiliary tensors for mask_mod (e.g., doc_ids for document masking)
        deterministic: Whether to enable deterministic backward

    Returns (dq, dk, dv) all in BSHD format.
    """
    dq, dk, dv = _flash_attn_bwd(
        q=q,
        k=k,
        v=v,
        out=out,
        dout=grad_out,
        lse=lse,
        causal=causal,
        m_block_size=tile_m,
        n_block_size=tile_n,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_mask_bwd,
        aux_tensors=aux_tensors,
        deterministic=deterministic,
    )

    return dq, dk, dv


def run_flex_reference_bwd(q, k, v, block_mask, grad_out, dtype=None):
    """Run flex_attention forward + backward for reference.

    Args:
        q, k, v: Input tensors in BSHD format
        block_mask: Pre-created block mask for flex_attention
        grad_out: Gradient of output in BSHD format
        dtype: Optional dtype to cast inputs to (e.g., torch.float32 for reference)

    Returns (out, dq, dk, dv) all in BSHD format.
    """
    # Transpose to BHSD for flex_attention
    if dtype is not None:
        q_ref = q.transpose(1, 2).to(dtype).requires_grad_(True)
        k_ref = k.transpose(1, 2).to(dtype).requires_grad_(True)
        v_ref = v.transpose(1, 2).to(dtype).requires_grad_(True)
        grad_out_ref = grad_out.transpose(1, 2).to(dtype)
    else:
        q_ref = q.transpose(1, 2).requires_grad_(True)
        k_ref = k.transpose(1, 2).requires_grad_(True)
        v_ref = v.transpose(1, 2).requires_grad_(True)
        grad_out_ref = grad_out.transpose(1, 2)

    # Use flex_attention directly without torch.compile for backward tests
    # torch.compile can hang on certain mask patterns (e.g., mini_causal with float32)
    out_ref = flex_attention(q_ref, k_ref, v_ref, block_mask=block_mask, enable_gqa=True)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), grad_out_ref)

    # Transpose back to BSHD
    return (
        out_ref.transpose(1, 2),
        dq_ref.transpose(1, 2),
        dk_ref.transpose(1, 2),
        dv_ref.transpose(1, 2),
    )


def test_sm90_block_sparse_bwd_mismatched_q_block_granularity_error_message():
    if COMPUTE_CAPABILITY != 9:
        pytest.skip("SM90-only test")

    batch_size = 1
    seqlen_q = 256
    seqlen_k = 256
    nheads = 4
    nheads_kv = nheads
    headdim = 128
    dtype = torch.bfloat16
    tile_m = 80
    tile_n = 128

    tensors = create_tensors(batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, headdim, headdim, dtype)
    mask_mod_cute, mask_mod_flex = get_mask_pair("block_diagonal", seqlen_q=seqlen_q, seqlen_k=seqlen_k)

    # Use a block_size whose Q dimension doesn't divide m_block_size (100 % 80 != 0)
    bad_block_size_q = 100
    bm = create_block_mask(
        mask_mod_flex,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(bad_block_size_q, tile_n),
    )
    (
        _seq_q,
        _seq_k,
        _kv_mask_cnt,
        _kv_mask_idx,
        _full_kv_cnt,
        _full_kv_idx,
        q_mask_cnt,
        q_mask_idx,
        full_q_cnt,
        full_q_idx,
        *_,
    ) = bm.as_tuple()

    block_sparse_mask_bwd = BlockSparseTensorsTorch(
        mask_block_cnt=q_mask_cnt,
        mask_block_idx=q_mask_idx,
        full_block_cnt=full_q_cnt,
        full_block_idx=full_q_idx,
        block_size=(bad_block_size_q, tile_n),
    )

    softmax_scale = 1.0 / math.sqrt(headdim)
    out = torch.empty(batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype)
    lse = torch.empty(batch_size, nheads, seqlen_q, device="cuda", dtype=torch.float32)
    grad_out = torch.randn_like(out)

    with pytest.raises(
        ValueError,
        match=r"sparse_block_size",
    ):
        _flash_attn_bwd(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            out=out,
            dout=grad_out,
            lse=lse,
            softmax_scale=softmax_scale,
            causal=False,
            m_block_size=tile_m,
            n_block_size=tile_n,
            mask_mod=mask_mod_cute,
            block_sparse_tensors=block_sparse_mask_bwd,
        )


@pytest.mark.skipif(COMPUTE_CAPABILITY != 9, reason="SM90-only test")
def test_sm90_block_sparse_infers_block_size():
    torch.manual_seed(0)

    batch_size = 1
    nheads = 4
    seqlen_q = 128
    seqlen_k = 128
    headdim = 64
    tile_m = 128
    tile_n = 128
    dtype = torch.bfloat16
    softmax_scale = 1.0 / math.sqrt(headdim)

    q = torch.randn(batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)

    def block_causal(batch, head, q_idx, kv_idx):
        return kv_idx // tile_n <= q_idx // tile_m

    bm = create_block_mask(
        block_causal,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(tile_m, tile_n),
    )
    (
        _seq_q,
        _seq_k,
        kv_mask_cnt,
        kv_mask_idx,
        full_kv_cnt,
        full_kv_idx,
        q_mask_cnt,
        q_mask_idx,
        full_q_cnt,
        full_q_idx,
        *_,
    ) = bm.as_tuple()

    block_sparse_mask_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=None,
    )
    block_sparse_mask_bwd = BlockSparseTensorsTorch(
        mask_block_cnt=q_mask_cnt,
        mask_block_idx=q_mask_idx,
        full_block_cnt=full_q_cnt,
        full_block_idx=full_q_idx,
        block_size=None,
    )

    out, lse, *_ = _flash_attn_fwd(
        q=q,
        k=k,
        v=v,
        softmax_scale=softmax_scale,
        causal=False,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )
    grad_out = torch.randn_like(out)
    dq, dk, dv = run_cute_mask_bwd(
        q,
        k,
        v,
        out,
        lse,
        grad_out,
        None,
        block_sparse_mask_bwd=block_sparse_mask_bwd,
        tile_m=tile_m,
        tile_n=tile_n,
    )

    out_ref, dq_ref, dk_ref, dv_ref = run_flex_reference_bwd(
        q, k, v, bm, grad_out, dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(q, k, v, bm, grad_out)
    assert_fwd_matches_reference(out, out_ref, out_pt)
    assert_bwd_matches_reference(
        dq,
        dk,
        dv,
        dq_ref,
        dk_ref,
        dv_ref,
        dq_pt,
        dk_pt,
        dv_pt,
        dtype,
        min(seqlen_q, seqlen_k),
    )


@pytest.mark.skipif(COMPUTE_CAPABILITY != 9, reason="SM90-only test")
def test_sm90_block_sparse_explicit_192_block_size():
    torch.manual_seed(0)

    batch_size = 1
    nheads = 4
    seqlen_q = 384
    seqlen_k = 384
    headdim = 96
    block_size_q = 192
    block_size_kv = 128
    dtype = torch.bfloat16
    softmax_scale = 1.0 / math.sqrt(headdim)

    q = torch.randn(batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)

    def block_causal(batch, head, q_idx, kv_idx):
        return (q_idx >= block_size_q) & (kv_idx < block_size_kv)

    bm = create_block_mask(
        block_causal,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(block_size_q, block_size_kv),
    )
    (
        _seq_q,
        _seq_k,
        kv_mask_cnt,
        kv_mask_idx,
        full_kv_cnt,
        full_kv_idx,
        q_mask_cnt,
        q_mask_idx,
        full_q_cnt,
        full_q_idx,
        *_,
    ) = bm.as_tuple()

    block_sparse_mask_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(block_size_q, block_size_kv),
    )
    block_sparse_mask_bwd = BlockSparseTensorsTorch(
        mask_block_cnt=q_mask_cnt,
        mask_block_idx=q_mask_idx,
        full_block_cnt=full_q_cnt,
        full_block_idx=full_q_idx,
        block_size=(block_size_q, block_size_kv),
    )

    out, lse, *_ = _flash_attn_fwd(
        q=q,
        k=k,
        v=v,
        softmax_scale=softmax_scale,
        causal=True,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )
    grad_out = torch.randn_like(out)
    dq, dk, dv = _flash_attn_bwd(
        q=q,
        k=k,
        v=v,
        out=out,
        dout=grad_out,
        lse=lse,
        softmax_scale=softmax_scale,
        causal=True,
        block_sparse_tensors=block_sparse_mask_bwd,
    )

    out_ref, dq_ref, dk_ref, dv_ref = run_flex_reference_bwd(
        q, k, v, bm, grad_out, dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(q, k, v, bm, grad_out)
    assert_fwd_matches_reference(out, out_ref, out_pt)
    assert_bwd_matches_reference(
        dq,
        dk,
        dv,
        dq_ref,
        dk_ref,
        dv_ref,
        dq_pt,
        dk_pt,
        dv_pt,
        dtype,
        min(seqlen_q, seqlen_k),
    )


@pytest.mark.skipif(COMPUTE_CAPABILITY != 9, reason="SM90-only test")
@pytest.mark.parametrize(
    "headdim,block_size,check_bwd",
    [
        (64, (64, 128), False),  # sparse Q block smaller than the default tile_m
        (64, (128, 64), False),  # sparse KV block smaller than the default tile_n
        (128, (64, 128), True),
        (128, (128, 112), False),
        (192, (128, 96), True),  # default fwd tile_n=112, bwd tile_n=96
        (256, (128, 64), True),  # default fwd tile_n=80, bwd tile_n=64
        (256, (64, 64), True),
    ],
)
def test_sm90_block_sparse_fwd_tile_fits_block_size(headdim, block_size, check_bwd):
    """flash_attn_func takes no tile sizes, so the SM90 forward must pick a tile that
    matches the block-sparse block size instead of rejecting it."""
    _run_sm90_block_sparse_tile_fit(headdim, block_size, check_bwd)


@pytest.mark.skipif(COMPUTE_CAPABILITY != 9, reason="SM90-only test")
@pytest.mark.parametrize(
    "headdim,block_size",
    [
        (64, (64, 128)),  # sparse Q block smaller than the default tile_m=128
        (64, (128, 64)),  # sparse KV block smaller than the default tile_n=128
        (64, (128, 96)),
        (96, (128, 112)),
        (128, (128, 80)),
        (128, (64, 48)),
        (192, (128, 64)),  # default tile_n=96
        (192, (64, 32)),
        (256, (128, 48)),  # default block-sparse tile_n=64
        (256, (64, 32)),
    ],
)
@pytest.mark.parametrize("use_mask_mod", [False, True])
def test_sm90_block_sparse_bwd_tile_fits_block_size(headdim, block_size, use_mask_mod):
    """Same as the forward test: the SM90 backward must fit its tile to the block-sparse
    block size instead of rejecting it."""
    _run_sm90_block_sparse_tile_fit(headdim, block_size, True, use_mask_mod)


def _run_sm90_block_sparse_tile_fit(headdim, block_size, check_bwd, use_mask_mod=False):
    torch.manual_seed(0)
    batch_size, nheads, seqlen = 1, 4, 512
    dtype = torch.bfloat16
    block_q, block_kv = block_size

    def block_causal(b, h, q_idx, kv_idx):
        # Block-aligned: every block is fully kept or fully dropped, so no mask_mod is needed.
        return (kv_idx // block_kv) * block_kv <= (q_idx // block_q) * block_q + block_q - 1

    mask_mod_cute, mask_mod_flex = None, block_causal
    if use_mask_mod:
        # Partial diagonal blocks run mask_mod inside the kernel.
        mask_mod_cute, mask_mod_flex = get_mask_pair("causal", seqlen_q=seqlen, seqlen_k=seqlen)
    bm = create_block_mask(
        mask_mod_flex, batch_size, nheads, seqlen, seqlen, device="cuda", BLOCK_SIZE=block_size
    )
    (
        _seq_q,
        _seq_k,
        kv_mask_cnt,
        kv_mask_idx,
        full_kv_cnt,
        full_kv_idx,
        q_mask_cnt,
        q_mask_idx,
        full_q_cnt,
        full_q_idx,
        *_,
    ) = bm.as_tuple()
    block_sparse_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=block_size,
    )
    block_sparse_bwd = BlockSparseTensorsTorch(
        mask_block_cnt=q_mask_cnt,
        mask_block_idx=q_mask_idx,
        full_block_cnt=full_q_cnt,
        full_block_idx=full_q_idx,
        block_size=block_size,
    )

    q, k, v = [
        torch.randn(batch_size, seqlen, nheads, headdim, device="cuda", dtype=dtype, requires_grad=True)
        for _ in range(3)
    ]
    out, _ = flash_attn_func(
        q,
        k,
        v,
        softmax_scale=1.0 / math.sqrt(headdim),
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_fwd,
        block_sparse_tensors_bwd=block_sparse_bwd,
        return_lse=True,
    )
    grad_out = torch.randn_like(out)
    out_ref, dq_ref, dk_ref, dv_ref = run_flex_reference_bwd(
        q, k, v, bm, grad_out, dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(q, k, v, bm, grad_out)
    assert_fwd_matches_reference(out, out_ref, out_pt)
    if check_bwd:
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
        assert_bwd_matches_reference(
            dq, dk, dv, dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt, dtype, seqlen
        )


def test_gqa_block_sparse_broadcast_pattern_recompilation():
    """Test that different block sparse broadcast patterns trigger recompilation.

    This is a regression test for a bug where:
    1. First call with block_mask H=1 (broadcasts across all query heads)
    2. Second call with block_mask H=nheads (no broadcast)
    3. Second call incorrectly reused cached kernel from first call

    The fix adds block_sparse_broadcast_pattern to the compile key so that
    kernels are recompiled when broadcast patterns change. CuTe's
    mark_layout_dynamic() keeps stride=0 as static, so different broadcast
    patterns require different compiled kernels.
    """
    torch.manual_seed(42)

    batch_size = 2
    nheads = 8
    nheads_kv = 2
    seqlen = 257
    headdim = 64
    dtype = torch.bfloat16
    tile_m = 128
    tile_n = 128

    sparse_tile_m = 2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m

    def causal_mask(b, h, q, kv):
        return q >= kv

    mask_mod_cute, _ = get_mask_pair("causal", seqlen_q=seqlen, seqlen_k=seqlen)

    tensors = create_tensors(batch_size, seqlen, seqlen, nheads, nheads_kv, headdim, headdim, dtype)
    q, k, v = tensors["q"], tensors["k"], tensors["v"]
    grad_out = torch.randn_like(tensors["out"])
    softmax_scale = 1.0 / math.sqrt(headdim)

    def run_with_block_mask_nheads(block_mask_nheads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bm = create_block_mask(
            causal_mask, batch_size, block_mask_nheads, seqlen, seqlen,
            device="cuda", BLOCK_SIZE=(sparse_tile_m, tile_n),
        )
        (
            _seq_q, _seq_k,
            kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx,
            q_mask_cnt, q_mask_idx, full_q_cnt, full_q_idx, *_,
        ) = bm.as_tuple()

        block_sparse_fwd = BlockSparseTensorsTorch(
            mask_block_cnt=kv_mask_cnt,
            mask_block_idx=kv_mask_idx,
            full_block_cnt=full_kv_cnt,
            full_block_idx=full_kv_idx,
            block_size=(sparse_tile_m, tile_n),
        )
        block_sparse_bwd = BlockSparseTensorsTorch(
            mask_block_cnt=q_mask_cnt,
            mask_block_idx=q_mask_idx,
            full_block_cnt=full_q_cnt,
            full_block_idx=full_q_idx,
            block_size=(sparse_tile_m, tile_n),
        )

        out = torch.empty_like(tensors["out"])
        lse = torch.empty_like(tensors["lse"])

        out_tuple = _flash_attn_fwd(
            q=q, k=k, v=v, out=out, lse=lse,
            softmax_scale=softmax_scale, causal=False,
            window_size_left=-1, window_size_right=-1,
            tile_mn=(tile_m, tile_n), pack_gqa=False,
            mask_mod=mask_mod_cute, block_sparse_tensors=block_sparse_fwd,
            return_lse=True,
        )
        out_cute, lse_cute = out_tuple[0], out_tuple[1]

        dq, dk, dv = run_cute_mask_bwd(
            q, k, v, out_cute, lse_cute, grad_out, mask_mod_cute,
            block_sparse_mask_bwd=block_sparse_bwd, tile_m=tile_m, tile_n=tile_n,
        )
        return dq, dk, dv

    flex_block_mask = create_block_mask(
        causal_mask, batch_size, nheads, seqlen, seqlen,
        device="cuda", BLOCK_SIZE=(tile_m, tile_n),
    )
    _, dq_ref, dk_ref, dv_ref = run_flex_reference_bwd(q, k, v, flex_block_mask, grad_out, dtype=torch.float32)
    dq_ref, dk_ref, dv_ref = dq_ref.to(dtype), dk_ref.to(dtype), dv_ref.to(dtype)

    dq_broadcast, dk_broadcast, dv_broadcast = run_with_block_mask_nheads(1)
    dq_no_broadcast, dk_no_broadcast, dv_no_broadcast = run_with_block_mask_nheads(nheads)

    err_broadcast_dq = (dq_broadcast - dq_ref).abs().max().item()
    err_no_broadcast_dq = (dq_no_broadcast - dq_ref).abs().max().item()

    print("\nGQA block sparse broadcast pattern test:")
    print(f"  dQ error (H=1 broadcast): {err_broadcast_dq:.2e}")
    print(f"  dQ error (H={nheads} no broadcast): {err_no_broadcast_dq:.2e}")

    assert err_broadcast_dq < 0.1, f"Broadcast dQ error too large: {err_broadcast_dq:.2e}"
    assert err_no_broadcast_dq < 0.1, f"No-broadcast dQ error too large: {err_no_broadcast_dq:.2e}"


def test_gqa_expand_stride_zero_bug():
    """Test that GQA with expand()-created K/V tensors works correctly.

    This is a regression test for bugs with expand()-created tensors:

    Forward bug: cute.assume() fails when tensor strides are Python int 0
    (from expand()) instead of MLIR values.
    Error: AttributeError: 'int' object has no attribute 'type'

    Backward bug: mark_layout_dynamic fails with expanded tensors.
    Error: RuntimeError: Expected strides[leading_dim] == 1, but got N.

    Trigger: expand() + transpose() creates stride=0 dimensions (GQA pattern).
    """
    torch.manual_seed(42)

    batch_size = 1
    seqlen = 2048
    headdim = 128
    n_heads = 4
    n_kv_heads = 1
    dtype = torch.bfloat16
    device = "cuda"

    q = torch.randn(batch_size, seqlen, n_heads, headdim, device=device, dtype=dtype)
    k_orig = torch.randn(batch_size, seqlen, n_kv_heads, headdim, device=device, dtype=dtype)
    v_orig = torch.randn(batch_size, seqlen, n_kv_heads, headdim, device=device, dtype=dtype)

    k = k_orig.expand(batch_size, seqlen, n_heads, headdim)
    v = v_orig.expand(batch_size, seqlen, n_heads, headdim)

    assert k.stride()[2] == 0, "K should have stride=0 in head dim from expand()"
    assert v.stride()[2] == 0, "V should have stride=0 in head dim from expand()"

    out = torch.empty_like(q)
    lse = torch.empty(batch_size, n_heads, seqlen, device=device, dtype=torch.float32)
    softmax_scale = 1.0 / math.sqrt(headdim)

    out_tuple = _flash_attn_fwd(
        q=q, k=k, v=v, out=out, lse=lse,
        softmax_scale=softmax_scale,
        causal=True,
        tile_mn=(128, 128),
        return_lse=True,
    )
    out_fwd, lse_fwd = out_tuple[0], out_tuple[1]

    assert not torch.isnan(out_fwd).any(), "Forward output contains NaN"
    assert torch.isfinite(out_fwd).all(), "Forward output contains non-finite values"

    tensors_for_ref = {"q": q, "k": k, "v": v}
    tensors_fp32 = {"q": q.float(), "k": k.float(), "v": v.float()}

    def causal_mask(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    out_ref = compute_reference_flex_attn(tensors_for_ref, causal_mask)
    out_ref_fp32 = compute_reference_flex_attn(tensors_fp32, causal_mask)

    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2
    pt_error = (out_ref - out_ref_fp32).abs().max().item()
    cute_error = (out_fwd - out_ref_fp32).abs().max().item()

    print("\nGQA expand stride=0 test:")
    print(f"  Forward: kernel err={cute_error:.2e}, ref err={pt_error:.2e}, atol={fwd_atol:.2e}")
    assert cute_error <= rtol * pt_error + fwd_atol, (
        f"Forward error {cute_error:.2e} exceeds {rtol}x ref error {pt_error:.2e} + {fwd_atol:.2e}"
    )

    grad_out = torch.randn_like(out_fwd)
    dq, dk, dv = _flash_attn_bwd(
        q=q, k=k, v=v, out=out_fwd, dout=grad_out, lse=lse_fwd,
        softmax_scale=softmax_scale,
        causal=True,
        m_block_size=128, n_block_size=128,
    )

    assert not torch.isnan(dq).any(), "dQ contains NaN"
    assert not torch.isnan(dk).any(), "dK contains NaN"
    assert not torch.isnan(dv).any(), "dV contains NaN"

    flex_block_mask = create_block_mask(
        causal_mask, batch_size, n_heads, seqlen, seqlen,
        device=device, BLOCK_SIZE=(128, 128),
    )
    _, dq_ref, dk_ref, dv_ref = run_flex_reference_bwd(q, k, v, flex_block_mask, grad_out, dtype=torch.float32)

    bwd_rtol = 2
    bwd_atol_floor = 1e-5

    dq_atol = max(bwd_atol_floor, 2 * (dq_ref + 0.3 - 0.3 - dq_ref).abs().max().item())
    dk_atol = max(bwd_atol_floor, 2 * (dk_ref + 0.3 - 0.3 - dk_ref).abs().max().item())
    dv_atol = max(bwd_atol_floor, 2 * (dv_ref + 0.3 - 0.3 - dv_ref).abs().max().item())

    _, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(q, k, v, flex_block_mask, grad_out)

    pt_dq_err = (dq_pt - dq_ref.to(dtype)).abs().max().item()
    pt_dk_err = (dk_pt - dk_ref.to(dtype)).abs().max().item()
    pt_dv_err = (dv_pt - dv_ref.to(dtype)).abs().max().item()

    cute_dq_err = (dq - dq_ref.to(dtype)).abs().max().item()
    cute_dk_err = (dk - dk_ref.to(dtype)).abs().max().item()
    cute_dv_err = (dv - dv_ref.to(dtype)).abs().max().item()

    print(f"  Backward dQ: kernel err={cute_dq_err:.2e}, ref err={pt_dq_err:.2e}, atol={dq_atol:.2e}")
    print(f"  Backward dK: kernel err={cute_dk_err:.2e}, ref err={pt_dk_err:.2e}, atol={dk_atol:.2e}")
    print(f"  Backward dV: kernel err={cute_dv_err:.2e}, ref err={pt_dv_err:.2e}, atol={dv_atol:.2e}")

    assert cute_dq_err <= bwd_rtol * pt_dq_err + dq_atol, f"dQ error too large: {cute_dq_err:.2e}"
    assert cute_dk_err <= bwd_rtol * pt_dk_err + dk_atol, f"dK error too large: {cute_dk_err:.2e}"
    assert cute_dv_err <= bwd_rtol * pt_dv_err + dv_atol, f"dV error too large: {cute_dv_err:.2e}"


@pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason="SM100/SM110 persistent forward only")
def test_persistent_blocksparse_empty_tiles():
    """Regression test for persistent forward deadlock with highly-sparse block masks.

    When most Q-tiles are empty (no active KV blocks), the persistent kernel
    deadlocked due to barrier phase desync in the empty-tile paths of both the
    softmax and correction warp groups.
    """
    torch.manual_seed(5)
    batch_size, nheads_q, nheads_kv = 2, 16, 1
    seqlen_q, seqlen_k, headdim = 8192, 128, 128
    tile_m, tile_n = 128, 128
    dtype = torch.bfloat16

    sparse_tile_m = 2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m
    window_size = 64
    mask_mod_cute, mask_mod_flex = get_mask_pair(
        "sliding_window", seqlen_q=seqlen_q, seqlen_k=seqlen_k, window_size=window_size,
    )

    bm = create_block_mask(
        mask_mod_flex, batch_size, nheads_q, seqlen_q, seqlen_k,
        device="cuda", BLOCK_SIZE=(sparse_tile_m, tile_n),
    )
    (_, _, kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx, *_) = bm.as_tuple()
    block_sparse_mask_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt, mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt, full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, tile_n),
    )

    q = torch.randn(batch_size, seqlen_q, nheads_q, headdim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads_kv, headdim, device="cuda", dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads_kv, headdim, device="cuda", dtype=dtype)

    out, lse, *_ = _flash_attn_fwd(
        q=q, k=k, v=v,
        out=torch.empty(batch_size, seqlen_q, nheads_q, headdim, device="cuda", dtype=dtype),
        lse=torch.empty(batch_size, nheads_q, seqlen_q, device="cuda", dtype=torch.float32),
        cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None,
        page_table=None, softmax_scale=1.0 / math.sqrt(headdim),
        causal=False, softcap=None,
        window_size_left=None, window_size_right=None,
        learnable_sink=None,
        tile_mn=(tile_m, tile_n),
        pack_gqa=False, _arch=None,
        score_mod=None, mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True, aux_tensors=None,
    )
    torch.cuda.synchronize()
    assert out.shape == (batch_size, seqlen_q, nheads_q, headdim)
    assert not out.isnan().any()


def _build_dense_from_ordered(num_blocks, indices, num_cols):
    """Build dense binary matrix from ordered sparse representation (test helper)."""
    B, H, num_rows, max_entries = indices.shape
    batch_is_broadcast = B == 1 or (indices.stride(0) == 0 and num_blocks.stride(0) == 0)
    head_is_broadcast = H == 1 or (indices.stride(1) == 0 and num_blocks.stride(1) == 0)
    batch_size = 1 if batch_is_broadcast else B
    head_size = 1 if head_is_broadcast else H
    indices_view = indices[:batch_size, :head_size]
    num_blocks_view = num_blocks[:batch_size, :head_size]
    dense = torch.zeros(
        batch_size,
        head_size,
        num_rows,
        num_cols + 1,
        dtype=torch.int32,
        device=indices.device,
    )
    valid = (
        torch.arange(max_entries, device=indices.device)[None, None, None, :]
        < num_blocks_view[:, :, :, None]
    )
    safe_indices = torch.where(valid, indices_view.long(), num_cols)
    dense.scatter_(-1, safe_indices, valid.to(torch.int32))
    dense = dense[:, :, :, :num_cols]
    if batch_size != B or head_size != H:
        return dense.expand(B, H, num_rows, num_cols)
    return dense


def _verify_deadlock_freedom(
    kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx,
    q_mask_cnt, q_mask_idx, full_q_cnt, full_q_idx,
    dq_wo, dq_wo_full, spt=False,
):
    """Verify the critical deadlock-freedom invariant for all m_blocks.

    For non-spt: the lowest n_block contributor to each m_block must have lock_value=0.
    For spt: the highest n_block contributor must have lock_value=0.
    """
    B, H, num_m = kv_mask_cnt.shape
    num_n = kv_mask_idx.shape[-1]

    dense = _build_dense_from_ordered(kv_mask_cnt, kv_mask_idx, num_n)
    if full_kv_cnt is not None:
        dense = dense | _build_dense_from_ordered(full_kv_cnt, full_kv_idx, num_n)

    for b in range(B):
        for h in range(H):
            for m in range(num_m):
                contributors = dense[b, h, m].nonzero(as_tuple=True)[0]
                if len(contributors) == 0:
                    continue
                target_n = contributors[-1].item() if spt else contributors[0].item()

                found = False
                cnt_partial = q_mask_cnt[b, h, target_n].item()
                for i in range(cnt_partial):
                    if q_mask_idx[b, h, target_n, i].item() == m:
                        assert dq_wo[b, h, target_n, i].item() == 0, (
                            f"n_block={target_n} should get lock_value=0 for m_block={m} (spt={spt})"
                        )
                        found = True
                        break
                if not found and full_q_cnt is not None:
                    cnt_full = full_q_cnt[b, h, target_n].item()
                    for i in range(cnt_full):
                        if full_q_idx[b, h, target_n, i].item() == m:
                            assert dq_wo_full[b, h, target_n, i].item() == 0, (
                                f"n_block={target_n} (full) should get lock_value=0 for m_block={m} (spt={spt})"
                            )
                            found = True
                            break
                assert found, f"target n_block={target_n} not found in backward lists for m_block={m}"


def _verify_unique_ranks_per_m_block(
    kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx,
    q_mask_cnt, q_mask_idx, full_q_cnt, full_q_idx,
    dq_wo, dq_wo_full,
):
    """Verify that for each m_block, the lock values form a contiguous 0..N-1 range."""
    B, H, num_m = kv_mask_cnt.shape
    num_n = kv_mask_idx.shape[-1]

    dense = _build_dense_from_ordered(kv_mask_cnt, kv_mask_idx, num_n)
    if full_kv_cnt is not None:
        dense = dense | _build_dense_from_ordered(full_kv_cnt, full_kv_idx, num_n)

    for b in range(B):
        for h in range(H):
            for m in range(num_m):
                contributors = dense[b, h, m].nonzero(as_tuple=True)[0]
                total = len(contributors)
                if total == 0:
                    continue
                lock_vals = set()
                for n in contributors.tolist():
                    cnt_p = q_mask_cnt[b, h, n].item()
                    for i in range(cnt_p):
                        if q_mask_idx[b, h, n, i].item() == m:
                            lock_vals.add(dq_wo[b, h, n, i].item())
                    if full_q_cnt is not None:
                        cnt_f = full_q_cnt[b, h, n].item()
                        for i in range(cnt_f):
                            if full_q_idx[b, h, n, i].item() == m:
                                lock_vals.add(dq_wo_full[b, h, n, i].item())
                assert lock_vals == set(range(total)), (
                    f"m_block={m}: expected ranks {{0..{total-1}}}, got {lock_vals}"
                )


def _run_write_order_test(mask_mod_flex, seqlen_q, seqlen_k, block_size, B=1, H=4, spt=False):
    bm = create_block_mask(
        mask_mod_flex, B, H, seqlen_q, seqlen_k,
        device="cuda", BLOCK_SIZE=(block_size, block_size),
    )
    (
        _, _,
        kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx,
        q_mask_cnt, q_mask_idx, full_q_cnt, full_q_idx, *_,
    ) = bm.as_tuple()

    dq_wo, dq_wo_full = compute_dq_write_order(
        kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx,
        q_mask_cnt, q_mask_idx, full_q_cnt, full_q_idx,
        spt=spt,
    )

    _verify_deadlock_freedom(
        kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx,
        q_mask_cnt, q_mask_idx, full_q_cnt, full_q_idx,
        dq_wo, dq_wo_full, spt=spt,
    )
    if not spt:
        _verify_unique_ranks_per_m_block(
            kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx,
            q_mask_cnt, q_mask_idx, full_q_cnt, full_q_idx,
            dq_wo, dq_wo_full,
        )


def _build_block_sparse_masks_for_bwd(
    mask_mod_flex,
    batch_size,
    nheads,
    seqlen_q,
    seqlen_k,
    tile_m,
    tile_n,
    spt,
    sparse_tile_m=None,
    sparse_tile_n=None,
    return_block_mask=False,
):
    sparse_tile_m = sparse_tile_m or (2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m)
    sparse_tile_n = sparse_tile_n or tile_n
    bm = create_block_mask(
        mask_mod_flex,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(sparse_tile_m, sparse_tile_n),
    )
    (
        _seq_q,
        _seq_k,
        kv_mask_cnt,
        kv_mask_idx,
        full_kv_cnt,
        full_kv_idx,
        q_mask_cnt,
        q_mask_idx,
        full_q_cnt,
        full_q_idx,
        *_,
    ) = bm.as_tuple()

    block_sparse_mask_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, sparse_tile_n),
    )
    block_sparse_mask_bwd = BlockSparseTensorsTorch(
        mask_block_cnt=q_mask_cnt,
        mask_block_idx=q_mask_idx,
        full_block_cnt=full_q_cnt,
        full_block_idx=full_q_idx,
        block_size=(sparse_tile_m, sparse_tile_n),
    )
    dq_write_order = compute_dq_write_order_from_block_mask(bm, spt=spt)
    block_sparse_mask_bwd = block_sparse_mask_bwd._replace(
        dq_write_order=dq_write_order[0],
        dq_write_order_full=dq_write_order[1],
        spt=spt,
    )
    if return_block_mask:
        return block_sparse_mask_fwd, block_sparse_mask_bwd, bm
    return block_sparse_mask_fwd, block_sparse_mask_bwd


@pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason="deterministic bwd only supported on sm100/sm110")
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(256, 256), (512, 512), (383, 769)])
@pytest.mark.parametrize(
    "mask_name,window_size",
    [
        ("block_diagonal", None),
        ("causal", None),
        ("sliding_window", 256),
        ("document", None),
    ],
)
@pytest.mark.parametrize("spt", [False, True])
@pytest.mark.parametrize("kv_mode", ["mha", "gqa"])
def test_block_sparse_bwd_deterministic(seqlen_q, seqlen_k, mask_name, window_size, spt, kv_mode):
    torch.manual_seed(42)
    if mask_name == "sliding_window" and seqlen_q > seqlen_k:
        pytest.skip("sliding_window requires seqlen_q <= seqlen_k")
    if spt and mask_name not in ("sliding_window", "causal"):
        pytest.skip("spt path is only exercised for sliding_window and causal in this test")

    batch_size = 1
    nheads = 4
    nheads_kv = 1 if kv_mode == "gqa" else nheads
    pack_gqa = nheads != nheads_kv
    headdim = 128
    tile_m = 128
    tile_n = 128
    dtype = torch.bfloat16

    mask_mod_cute, mask_mod_flex = get_mask_pair(
        mask_name, seqlen_q=seqlen_q, seqlen_k=seqlen_k, window_size=window_size
    )

    aux_tensors_arg = None
    if mask_name == "document":
        doc_ids = random_doc_id_tensor(nheads, batch_size, max(seqlen_q, seqlen_k), device="cuda").to(
            torch.int32
        )
        original_flex_mask = mask_mod_flex

        def mask_mod_flex(b, h, q_idx, kv_idx, doc_ids=doc_ids):
            return original_flex_mask(b, h, q_idx, kv_idx, doc_ids)

        aux_tensors_arg = [doc_ids]

    tensors = create_tensors(batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, headdim, headdim, dtype)
    q = tensors["q"]
    k = tensors["k"]
    v = tensors["v"]
    block_mask_nheads = 1 if pack_gqa else nheads
    block_sparse_mask_fwd, block_sparse_mask_bwd = _build_block_sparse_masks_for_bwd(
        mask_mod_flex=mask_mod_flex,
        batch_size=batch_size,
        nheads=block_mask_nheads,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        tile_m=tile_m,
        tile_n=tile_n,
        spt=spt,
    )
    causal_arg = spt and mask_name == "causal"
    window_size_left_arg = window_size if spt and mask_name == "sliding_window" else None
    window_size_right_arg = 0 if spt and mask_name == "sliding_window" else None
    mask_mod_arg = mask_mod_cute if not spt else None

    out_cute, lse_cute, *_ = _flash_attn_fwd(
        q=q,
        k=k,
        v=v,
        out=torch.empty(batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype),
        lse=torch.empty(batch_size, nheads, seqlen_q, device="cuda", dtype=torch.float32),
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        page_table=None,
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=causal_arg,
        softcap=None,
        window_size_left=window_size_left_arg,
        window_size_right=window_size_right_arg,
        learnable_sink=None,
        tile_mn=(tile_m, tile_n),
        pack_gqa=pack_gqa,
        _arch=None,
        score_mod=None,
        mask_mod=mask_mod_arg,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
        aux_tensors=aux_tensors_arg,
    )

    grad_out = torch.randn_like(out_cute)
    dq0, dk0, dv0 = run_cute_mask_bwd(
        q,
        k,
        v,
        out_cute,
        lse_cute,
        grad_out,
        mask_mod_arg,
        block_sparse_mask_bwd=block_sparse_mask_bwd,
        tile_m=tile_m,
        tile_n=tile_n,
        aux_tensors=aux_tensors_arg,
        deterministic=True,
        causal=causal_arg,
        window_size_left=window_size_left_arg,
        window_size_right=window_size_right_arg,
    )

    num_repeats = 3 if spt else 50
    for _ in range(num_repeats):
        dq, dk, dv = run_cute_mask_bwd(
            q,
            k,
            v,
            out_cute,
            lse_cute,
            grad_out,
            mask_mod_arg,
            block_sparse_mask_bwd=block_sparse_mask_bwd,
            tile_m=tile_m,
            tile_n=tile_n,
            aux_tensors=aux_tensors_arg,
            deterministic=True,
            causal=causal_arg,
            window_size_left=window_size_left_arg,
            window_size_right=window_size_right_arg,
        )
        assert torch.equal(dq, dq0)
        assert torch.equal(dk, dk0)
        assert torch.equal(dv, dv0)


@pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason="deterministic bwd only supported on sm100/sm110")
def _setup_block_sparse_deterministic_validation_case():
    torch.manual_seed(42)
    batch_size = 1
    nheads = 4
    seqlen_q = 256
    seqlen_k = 256
    headdim = 128
    tile_m = 128
    tile_n = 128
    dtype = torch.bfloat16

    _, mask_mod_flex = get_mask_pair(
        "block_diagonal", seqlen_q=seqlen_q, seqlen_k=seqlen_k
    )

    q = torch.randn(batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype)
    block_sparse_mask_fwd, block_sparse_mask_bwd = _build_block_sparse_masks_for_bwd(
        mask_mod_flex=mask_mod_flex,
        batch_size=batch_size,
        nheads=nheads,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        tile_m=tile_m,
        tile_n=tile_n,
        spt=False,
    )
    out_cute, lse_cute, *_ = _flash_attn_fwd(
        q=q,
        k=k,
        v=v,
        out=torch.empty(batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype),
        lse=torch.empty(batch_size, nheads, seqlen_q, device="cuda", dtype=torch.float32),
        softmax_scale=1.0 / math.sqrt(headdim),
        tile_mn=(tile_m, tile_n),
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )

    return q, k, v, out_cute, lse_cute, torch.randn_like(out_cute), block_sparse_mask_bwd, tile_m, tile_n


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="SM100-only deterministic coarse-KV repro")
def test_block_sparse_bwd_deterministic_kv_subtile_repro():
    torch.manual_seed(42)
    batch_size = 1
    nheads = 1
    seqlen_q = 384
    seqlen_k = 1024
    headdim = 128
    tile_m = 128
    tile_n = 128
    sparse_tile_m = 256
    sparse_tile_n = 512
    dtype = torch.bfloat16

    def mask_mod_flex(b, h, q_idx, kv_idx):
        return q_idx >= 0

    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads, headdim, headdim, dtype
    )
    block_sparse_mask_fwd, block_sparse_mask_bwd, block_mask = _build_block_sparse_masks_for_bwd(
        mask_mod_flex=mask_mod_flex,
        batch_size=batch_size,
        nheads=nheads,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        tile_m=tile_m,
        tile_n=tile_n,
        spt=False,
        sparse_tile_m=sparse_tile_m,
        sparse_tile_n=sparse_tile_n,
        return_block_mask=True,
    )
    out_cute, lse_cute, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"],
        lse=tensors["lse"],
        softmax_scale=1.0 / math.sqrt(headdim),
        tile_mn=(tile_m, tile_n),
        mask_mod=None,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )
    grad_out = torch.randn_like(out_cute)

    dq0, dk0, dv0 = run_cute_mask_bwd(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        out_cute,
        lse_cute,
        grad_out,
        None,
        block_sparse_mask_bwd=block_sparse_mask_bwd,
        tile_m=tile_m,
        tile_n=tile_n,
        deterministic=True,
    )
    dq1, dk1, dv1 = run_cute_mask_bwd(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        out_cute,
        lse_cute,
        grad_out,
        None,
        block_sparse_mask_bwd=block_sparse_mask_bwd,
        tile_m=tile_m,
        tile_n=tile_n,
        deterministic=True,
    )
    dq_ref_kernel, dk_ref_kernel, dv_ref_kernel = run_cute_mask_bwd(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        out_cute,
        lse_cute,
        grad_out,
        None,
        block_sparse_mask_bwd=block_sparse_mask_bwd,
        tile_m=tile_m,
        tile_n=tile_n,
        deterministic=False,
    )
    out_ref_fp32, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
        tensors["q"], tensors["k"], tensors["v"], block_mask, grad_out, dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(
        tensors["q"], tensors["k"], tensors["v"], block_mask, grad_out
    )

    assert_fwd_matches_reference(out_cute, out_ref_fp32, out_pt)
    dq_ref = dq_ref_fp32.to(dtype)
    pt_dq_err = (dq_pt - dq_ref).abs().max().item()
    cute_dq_err = (dq0 - dq_ref).abs().max().item()
    assert cute_dq_err <= 2 * pt_dq_err + 1e-5
    torch.testing.assert_close(dq0, dq_ref_kernel, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dk0, dk_ref_kernel, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dv0, dv_ref_kernel, rtol=2e-2, atol=2e-2)
    assert torch.equal(dq1, dq0)
    assert torch.equal(dk1, dk0)
    assert torch.equal(dv1, dv0)


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="SM100-only deterministic coarse-KV SPT test")
@pytest.mark.parametrize(
    "seqlen,sparse_tile_n",
    [
        (1152, 384),  # f=3 odd -> 1CTA, coarse grid tiles the schedule exactly
        (1024, 512),  # f=4 -> 2CTA, exact cover
        (1023, 384),  # f=3 -> 1CTA, truncated tail sparse block (9 implied vs 8 scheduled)
        (641, 512),  # f=4 -> 2CTA, truncated tail sparse block (4 implied vs 3 cta-groups)
        (1793, 768),  # f=6 -> 2CTA, 3 groups per sparse block, truncated tail (2 of 3)
        (1089, 512),  # f=4 -> 2CTA, odd scheduled tile count (cluster pad) + truncated tail
    ],
)
def test_block_sparse_bwd_deterministic_spt_kv_subtile(seqlen, sparse_tile_n):
    """Deterministic SPT with coarse KV blocks: covers the in-kernel lock expansion
    (local_group reversal within the scheduled group count) and the semaphore bridge
    over unscheduled tail groups, for both 1CTA and 2CTA paths. Asserts run-to-run
    bitwise determinism and closeness to the non-deterministic reference."""
    torch.manual_seed(42)
    batch_size = 1
    nheads = 2
    headdim = 128
    tile_m = tile_n = 128
    dtype = torch.bfloat16

    mask_mod_cute, mask_mod_flex = get_mask_pair("causal", seqlen_q=seqlen, seqlen_k=seqlen)
    tensors = create_tensors(batch_size, seqlen, seqlen, nheads, nheads, headdim, headdim, dtype)
    block_sparse_mask_fwd, block_sparse_mask_bwd, block_mask = _build_block_sparse_masks_for_bwd(
        mask_mod_flex=mask_mod_flex,
        batch_size=batch_size,
        nheads=nheads,
        seqlen_q=seqlen,
        seqlen_k=seqlen,
        tile_m=tile_m,
        tile_n=tile_n,
        spt=True,
        sparse_tile_m=256,
        sparse_tile_n=sparse_tile_n,
        return_block_mask=True,
    )
    out_cute, lse_cute, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"],
        lse=tensors["lse"],
        softmax_scale=1.0 / math.sqrt(headdim),
        tile_mn=(tile_m, tile_n),
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_mask_fwd,
        return_lse=True,
    )
    grad_out = torch.randn_like(out_cute)

    def bwd(deterministic):
        return run_cute_mask_bwd(
            tensors["q"],
            tensors["k"],
            tensors["v"],
            out_cute,
            lse_cute,
            grad_out,
            mask_mod_cute,
            block_sparse_mask_bwd=block_sparse_mask_bwd,
            tile_m=tile_m,
            tile_n=tile_n,
            deterministic=deterministic,
        )

    dq0, dk0, dv0 = bwd(True)
    dq1, dk1, dv1 = bwd(True)
    dq_nd, dk_nd, dv_nd = bwd(False)

    assert torch.equal(dq1, dq0)
    assert torch.equal(dk1, dk0)
    assert torch.equal(dv1, dv0)
    torch.testing.assert_close(dq0, dq_nd, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dk0, dk_nd, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dv0, dv_nd, rtol=2e-2, atol=2e-2)

    _, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
        tensors["q"], tensors["k"], tensors["v"], block_mask, grad_out, dtype=torch.float32
    )
    _, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(
        tensors["q"], tensors["k"], tensors["v"], block_mask, grad_out
    )
    assert_bwd_matches_reference(
        dq0, dk0, dv0,
        dq_ref_fp32, dk_ref_fp32, dv_ref_fp32,
        dq_pt, dk_pt, dv_pt,
        dtype, min_seqlen=seqlen,
    )


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="SM100-only compile-key regression")
def test_sm100_block_sparse_bwd_q_subtile_compile_key():
    """Two bwd calls differing only in sparse_block_size_q must not share a kernel.

    q_subtile_factor is a kernel constexpr; if it is missing from the compile key the
    second call silently reuses the first kernel and produces wrong gradients.
    """
    batch_size = 1
    nheads = 2
    seqlen = 1024
    headdim = 128
    tile_m = tile_n = 128
    dtype = torch.bfloat16

    compile_cache = _flash_attn_bwd.compile_cache
    _flash_attn_bwd.compile_cache = get_jit_cache("test_mask_mod.q_subtile_compile_key")
    try:
        for sparse_tile_m in (256, 512):
            torch.manual_seed(7)
            mask_mod_cute, mask_mod_flex = get_mask_pair(
                "causal", seqlen_q=seqlen, seqlen_k=seqlen
            )
            tensors = create_tensors(
                batch_size, seqlen, seqlen, nheads, nheads, headdim, headdim, dtype
            )
            sparse_fwd, sparse_bwd, block_mask = _build_block_sparse_masks_for_bwd(
                mask_mod_flex=mask_mod_flex,
                batch_size=batch_size,
                nheads=nheads,
                seqlen_q=seqlen,
                seqlen_k=seqlen,
                tile_m=tile_m,
                tile_n=tile_n,
                spt=False,
                sparse_tile_m=sparse_tile_m,
                sparse_tile_n=tile_n,
                return_block_mask=True,
            )
            out_cute, lse_cute, *_ = _flash_attn_fwd(
                q=tensors["q"],
                k=tensors["k"],
                v=tensors["v"],
                out=tensors["out"],
                lse=tensors["lse"],
                softmax_scale=1.0 / math.sqrt(headdim),
                tile_mn=(tile_m, tile_n),
                mask_mod=mask_mod_cute,
                block_sparse_tensors=sparse_fwd,
                return_lse=True,
            )
            grad_out = torch.randn_like(out_cute)
            dq, dk, dv = run_cute_mask_bwd(
                tensors["q"],
                tensors["k"],
                tensors["v"],
                out_cute,
                lse_cute,
                grad_out,
                mask_mod_cute,
                block_sparse_mask_bwd=sparse_bwd,
                tile_m=tile_m,
                tile_n=tile_n,
            )
            _, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
                tensors["q"], tensors["k"], tensors["v"], block_mask, grad_out,
                dtype=torch.float32,
            )
            _, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(
                tensors["q"], tensors["k"], tensors["v"], block_mask, grad_out
            )
            assert_bwd_matches_reference(
                dq, dk, dv,
                dq_ref_fp32, dk_ref_fp32, dv_ref_fp32,
                dq_pt, dk_pt, dv_pt,
                dtype, min_seqlen=seqlen,
            )
    finally:
        _flash_attn_bwd.compile_cache = compile_cache


@pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason="deterministic bwd only supported on sm100/sm110")
def test_block_sparse_bwd_deterministic_missing_dq_write_order_raises():
    q, k, v, out_cute, lse_cute, grad_out, block_sparse_mask_bwd, tile_m, tile_n = (
        _setup_block_sparse_deterministic_validation_case()
    )
    block_sparse_mask_bwd_no_dq_write_order = block_sparse_mask_bwd._replace(
        dq_write_order=None,
        dq_write_order_full=None,
        spt=None,
    )

    with pytest.raises(ValueError, match="requires dq_write_order in block_sparse_tensors"):
        run_cute_mask_bwd(
            q,
            k,
            v,
            out_cute,
            lse_cute,
            grad_out,
            None,
            block_sparse_mask_bwd=block_sparse_mask_bwd_no_dq_write_order,
            tile_m=tile_m,
            tile_n=tile_n,
            deterministic=True,
        )


@pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason="deterministic bwd only supported on sm100/sm110")
def test_block_sparse_bwd_deterministic_missing_dq_write_order_full_raises():
    q, k, v, out_cute, lse_cute, grad_out, block_sparse_mask_bwd, tile_m, tile_n = (
        _setup_block_sparse_deterministic_validation_case()
    )
    block_sparse_mask_bwd_no_dq_write_order_full = block_sparse_mask_bwd._replace(
        full_block_cnt=torch.zeros_like(block_sparse_mask_bwd.mask_block_cnt),
        full_block_idx=torch.zeros_like(block_sparse_mask_bwd.mask_block_idx),
        dq_write_order_full=None,
        spt=False,
    )

    with pytest.raises(ValueError, match="requires dq_write_order_full when full blocks are present"):
        run_cute_mask_bwd(
            q,
            k,
            v,
            out_cute,
            lse_cute,
            grad_out,
            None,
            block_sparse_mask_bwd=block_sparse_mask_bwd_no_dq_write_order_full,
            tile_m=tile_m,
            tile_n=tile_n,
            deterministic=True,
        )


@pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason="deterministic bwd only supported on sm100/sm110")
def test_block_sparse_bwd_deterministic_missing_spt_raises():
    q, k, v, out_cute, lse_cute, grad_out, block_sparse_mask_bwd, tile_m, tile_n = (
        _setup_block_sparse_deterministic_validation_case()
    )
    block_sparse_mask_bwd_no_spt = block_sparse_mask_bwd._replace(spt=None)

    with pytest.raises(ValueError, match="requires block_sparse_tensors.spt"):
        run_cute_mask_bwd(
            q,
            k,
            v,
            out_cute,
            lse_cute,
            grad_out,
            None,
            block_sparse_mask_bwd=block_sparse_mask_bwd_no_spt,
            tile_m=tile_m,
            tile_n=tile_n,
            deterministic=True,
        )


WRITE_ORDER_SEQLENS = [
    (256, 256),
    (512, 512),
    (1024, 1024),
    (2048, 2048),
    (4096, 4096),
    (512, 1024),
    (1024, 512),
    (384, 768),
]


@pytest.mark.parametrize("seqlen_q,seqlen_k", WRITE_ORDER_SEQLENS)
@pytest.mark.parametrize("mask_name", ["block_diagonal", "mini_causal", "prefix_lm", "dilated_sliding_window"])
@pytest.mark.parametrize("spt", [False, True])
def test_dq_write_order_static_masks(seqlen_q, seqlen_k, mask_name, spt):
    torch.manual_seed(42)
    _, mask_mod_flex = get_mask_pair(mask_name, seqlen_q=seqlen_q, seqlen_k=seqlen_k)
    _run_write_order_test(mask_mod_flex, seqlen_q, seqlen_k, block_size=128, spt=spt)


@pytest.mark.parametrize("seqlen_q,seqlen_k", WRITE_ORDER_SEQLENS)
@pytest.mark.parametrize(
    "mask_name,window_size",
    [
        ("causal", None),
        ("block_causal", None),
        ("sliding_window", 128),
        ("sliding_window", 256),
        ("sliding_window", 512),
    ],
)
@pytest.mark.parametrize("spt", [False, True])
def test_dq_write_order_parameterized_masks(seqlen_q, seqlen_k, mask_name, window_size, spt):
    torch.manual_seed(42)
    if mask_name == "sliding_window" and seqlen_q > seqlen_k:
        pytest.skip("sliding_window requires seqlen_q <= seqlen_k")
    _, mask_mod_flex = get_mask_pair(mask_name, seqlen_q=seqlen_q, seqlen_k=seqlen_k, window_size=window_size)
    _run_write_order_test(mask_mod_flex, seqlen_q, seqlen_k, block_size=128, spt=spt)


@pytest.mark.parametrize("seqlen_q,seqlen_k", [(512, 512), (1024, 1024), (2048, 2048)])
@pytest.mark.parametrize("spt", [False, True])
def test_dq_write_order_document_mask(seqlen_q, seqlen_k, spt):
    torch.manual_seed(42)
    B, H = 1, 4
    doc_ids = random_doc_id_tensor(H, B, max(seqlen_q, seqlen_k), device="cuda").to(torch.int32)

    def doc_mask(b, h, q_idx, kv_idx):
        return doc_ids[b, h, q_idx] == doc_ids[b, h, kv_idx]

    _run_write_order_test(doc_mask, seqlen_q, seqlen_k, block_size=128, B=B, H=H, spt=spt)


@pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason="SM100/SM110 SplitKV block sparse forward only")
def test_block_sparse_splitkv_matches_unsplit():
    torch.manual_seed(123)
    batch_size = 1
    nheads = 4
    seqlen_q = 513
    seqlen_k = 769
    headdim = 64
    tile_m = 128
    tile_n = 128
    dtype = torch.bfloat16
    sparse_tile_m = 2 * tile_m
    sparse_tile_n = 2 * tile_n

    mask_mod_cute, mask_mod_flex = get_mask_pair(
        "causal", seqlen_q=seqlen_q, seqlen_k=seqlen_k
    )
    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads, headdim, headdim, dtype
    )

    bm = create_block_mask(
        mask_mod_flex,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(sparse_tile_m, sparse_tile_n),
    )
    (_, _, kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx, *_) = bm.as_tuple()
    block_sparse_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, sparse_tile_n),
    )

    out_unsplit, lse_unsplit, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"].clone(),
        lse=tensors["lse"].clone(),
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_fwd,
        num_splits=1,
        return_lse=True,
    )
    out_split, lse_split, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"].clone(),
        lse=tensors["lse"].clone(),
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_fwd,
        num_splits=5,
        return_lse=True,
    )

    out_ref = compute_reference_flex_attn(
        tensors, mask_mod_flex, block_size=(sparse_tile_m, sparse_tile_n)
    )
    out_ref_fp32 = compute_reference_flex_attn(
        {name: tensor.float() for name, tensor in tensors.items()},
        mask_mod_flex,
        block_size=(sparse_tile_m, sparse_tile_n),
    )

    assert_fwd_matches_reference(out_split, out_ref_fp32, out_ref)
    assert torch.allclose(out_split, out_unsplit, atol=4e-3, rtol=4e-3)
    assert torch.allclose(lse_split, lse_unsplit, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason="SM100/SM110 SplitKV block sparse forward only")
def test_block_sparse_splitkv_oversplit_sparse_blocks():
    torch.manual_seed(321)
    batch_size = 1
    nheads = 4
    seqlen_q = 513
    seqlen_k = 1024
    headdim = 64
    tile_m = 128
    tile_n = 128
    dtype = torch.bfloat16
    sparse_tile_m = 2 * tile_m

    mask_mod_cute, mask_mod_flex = get_mask_pair("block_diagonal", seqlen_q=seqlen_q, seqlen_k=seqlen_k)
    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads, headdim, headdim, dtype
    )
    bm = create_block_mask(
        mask_mod_flex,
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        device="cuda",
        BLOCK_SIZE=(sparse_tile_m, tile_n),
    )
    (_, _, kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx, *_) = bm.as_tuple()
    block_sparse_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, tile_n),
    )

    out_unsplit, _, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"].clone(),
        lse=tensors["lse"].clone(),
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_fwd,
        num_splits=1,
        return_lse=True,
    )
    out_split, _, *_ = _flash_attn_fwd(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        out=tensors["out"].clone(),
        lse=tensors["lse"].clone(),
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False,
        mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_fwd,
        num_splits=8,
        return_lse=True,
    )

    assert not torch.isnan(out_split).any()
    assert torch.isfinite(out_split).all()
    assert torch.allclose(out_split, out_unsplit, atol=4e-3, rtol=4e-3)


def test_compact_block_sparse_indices():
    """Test that compact block sparse index tensors (idx.shape[3] < n_blocks) work correctly.

    FA4 only accesses indices 0..cnt-1 per query tile, so the index tensor's last
    dimension does not need to be as large as ceil(seqlen_k / block_size_n). This
    test verifies that truncated (compact) index tensors produce identical output
    to full-sized ones.
    """
    torch.manual_seed(42)
    batch_size = 1
    nheads = 4
    seqlen_q = 1024
    seqlen_k = 1024
    headdim = 128
    tile_m = 128
    tile_n = 128
    dtype = torch.bfloat16

    sparse_tile_m = 2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m

    mask_mod_cute, mask_mod_flex = get_mask_pair(
        "block_diagonal", seqlen_q=seqlen_q, seqlen_k=seqlen_k, window_size=None
    )
    tensors = create_tensors(
        batch_size, seqlen_q, seqlen_k, nheads, nheads, headdim, headdim, dtype
    )

    bm = create_block_mask(
        mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k,
        device="cuda", BLOCK_SIZE=(sparse_tile_m, tile_n),
    )
    (_, _, kv_mask_cnt, kv_mask_idx, full_kv_cnt, full_kv_idx, *_) = bm.as_tuple()

    # Determine the max count across all query tiles — this is the compact last dim
    max_mask_k = kv_mask_cnt.max().item() if kv_mask_cnt is not None else 0
    max_full_k = full_kv_cnt.max().item() if full_kv_cnt is not None else 0
    max_k = max(max_mask_k, max_full_k, 1)

    # Truncate index tensors to compact size
    kv_mask_idx_compact = kv_mask_idx[:, :, :, :max_k].contiguous()
    full_kv_idx_compact = full_kv_idx[:, :, :, :max_k].contiguous() if full_kv_idx is not None else None

    block_sparse_compact = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx_compact,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx_compact,
        block_size=(sparse_tile_m, tile_n),
    )

    out_compact, _, *_ = _flash_attn_fwd(
        q=tensors["q"], k=tensors["k"], v=tensors["v"],
        out=tensors["out"].clone(), lse=tensors["lse"].clone(),
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False, mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_compact,
        return_lse=True,
    )

    # Reference: use full-sized index tensors
    block_sparse_full = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(sparse_tile_m, tile_n),
    )

    out_full, _, *_ = _flash_attn_fwd(
        q=tensors["q"], k=tensors["k"], v=tensors["v"],
        out=tensors["out"].clone(), lse=tensors["lse"].clone(),
        softmax_scale=1.0 / math.sqrt(headdim),
        causal=False, mask_mod=mask_mod_cute,
        block_sparse_tensors=block_sparse_full,
        return_lse=True,
    )

    assert not torch.isnan(out_compact).any(), "Compact output has NaN"
    assert torch.isfinite(out_compact).all(), "Compact output has Inf"
    # Compact and full should produce bit-identical results
    assert torch.equal(out_compact, out_full), (
        f"Compact and full block sparse outputs differ: "
        f"max diff = {(out_compact - out_full).abs().max().item():.2e}"
    )


@pytest.mark.parametrize("limit", [64, 96])
def test_flash_attn_fwd_mask_mod_aux_scalars_matches_flex(limit):
    torch.manual_seed(0)
    tensors = create_tensors(1, 128, 128, 4, 4, 64, 64, torch.bfloat16)
    out, _, *_ = _flash_attn_fwd(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        softmax_scale=1.0 / math.sqrt(64),
        return_lse=True,
        mask_mod=scalar_limit_mask,
        aux_scalars=[cutlass.Int32(limit)],
    )
    expected = compute_reference_flex_attn(tensors, flex_scalar_limit_mask(limit))
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


def test_flash_attn_bwd_mask_mod_aux_scalars_produces_grads():
    torch.manual_seed(1)
    q, k, v = [
        x.requires_grad_()
        for x in (
            torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16),
        )
    ]
    out, _ = flash_attn_func(
        q,
        k,
        v,
        softmax_scale=1.0 / math.sqrt(q.shape[-1]),
        return_lse=True,
        mask_mod=scalar_limit_mask,
        aux_scalars=[cutlass.Int32(64)],
    )
    out.float().square().mean().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()


def test_compute_block_sparsity_mask_mod_aux_scalars_runs():
    blocks = compute_block_sparsity(
        tile_m=64,
        tile_n=128,
        batch_size=1,
        num_heads=1,
        seqlen_q=128,
        seqlen_k=128,
        mask_mod=scalar_limit_mask,
        aux_tensors=None,
        device="cuda",
        aux_scalars=[cutlass.Int32(64)],
    )
    assert blocks.mask_block_cnt.shape == (1, 1, 2)
    assert blocks.mask_block_idx.shape == (1, 1, 2, 1)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
