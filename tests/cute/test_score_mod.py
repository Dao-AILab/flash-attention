import math

import pytest
import torch
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import math as mlir_math
import operator
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from flash_attn.cute.cache_utils import JITCache
from flash_attn.cute.interface import (
    flash_attn_func,
    _flash_attn_fwd,
    _flash_attn_bwd,
)
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.config import select_sm90_bwd_tile

COMPUTE_CAPABILITY = torch.cuda.get_device_capability()[0]

from score_mod_definitions import (
    # TensorSSA-based score mods
    score_mod_identity as score_mod_1,
    score_mod_causal as score_mod_2,
    score_mod_rel_bias as score_mod_3,
    score_mod_rel_bias_x2 as score_mod_4,
    score_mod_times_two as score_mod_5,
    score_mod_alibi as score_mod_6,
    score_mod_sliding_window as score_mod_7,
    score_mod_block_diagonal as score_mod_8,
    score_mod_causal_v2 as score_mod_9,
    score_mod_batch_bias as score_mod_10,
    score_mod_dual_buffer as score_mod_11,
    score_mod_global_kv_bias,
    score_mod_global_q_and_kv_bias,
)  # isort: split
from score_mod_definitions import (
    score_mod_identity_vectorized as score_mod_1_vectorized,
    score_mod_causal_vectorized as score_mod_2_vectorized,
    score_mod_rel_bias as score_mod_3_vectorized,
    score_mod_rel_bias_x2_vectorized as score_mod_4_vectorized,
    score_mod_times_two_vectorized as score_mod_5_vectorized,
    score_mod_alibi_vectorized as score_mod_6_vectorized,
    score_mod_batch_bias_vectorized as score_mod_10_vectorized,
    score_mod_dual_buffer_vectorized as score_mod_11_vectorized,
)  # isort: split
from score_mod_definitions import (
    # Eager (torch) reference score mods
    identity_eager,
    causal_eager as causal_mask_eager,
    rel_bias_eager as relative_bias_eager,
    rel_bias_x2_eager as relative_bias_v2_eager,
    times_two_eager,
    alibi_eager as alibi_bias_eager,
    sliding_window_eager,
    block_diagonal_eager,
    causal_v2_eager as causal_mask_v2_eager,
    batch_bias_factory as batch_bias,
    dual_buffer_factory as dual_buffer_bias,
    squared_eager as score_squared_eager,
)  # isort: split
from score_mod_definitions import (
    # Backward score mods
    score_mod_squared,
    score_mod_bwd_identity,
    score_mod_bwd_times_two as score_mod_bwd_5,
    score_mod_bwd_rel_bias as score_mod_bwd_3,
    score_mod_bwd_causal,
    score_mod_bwd_squared,
)

COMPUTE_CAPABILITY = torch.cuda.get_device_capability()[0]

# Test pairs: (cute_jit_function, eager_reference_function)
TEST_PAIRS = [
    (score_mod_1, None),
    (score_mod_2, causal_mask_eager),
    (score_mod_3, relative_bias_eager),
    (score_mod_4, relative_bias_v2_eager),
    (score_mod_5, times_two_eager),
    (score_mod_6, alibi_bias_eager),
    (score_mod_7, sliding_window_eager),
    (score_mod_8, block_diagonal_eager),
    (score_mod_9, causal_mask_v2_eager),
]

# Test pairs with aux_tensors: (cute_jit_function, eager_reference_function_factory)
TEST_PAIRS_WITH_AUX_TENSORS = [
    (score_mod_10, batch_bias),
    (score_mod_11, dual_buffer_bias),
]

# Test pairs to compare vectorized score_mods: (cute_jit_function, cute_jit_function_vectorized)
TEST_PAIRS_VECTORIZED = [
    (score_mod_1, score_mod_1_vectorized),
    (score_mod_2, score_mod_2_vectorized),
    (score_mod_3, score_mod_3_vectorized),
    (score_mod_4, score_mod_4_vectorized),
    (score_mod_5, score_mod_5_vectorized),
    (score_mod_6, score_mod_6_vectorized),
]

TEST_PAIRS_WITH_AUX_TENSORS_VECTORIZED = [
    (score_mod_10, score_mod_10_vectorized),
    (score_mod_11, score_mod_11_vectorized),
]

SEQLEN_CONFIGS = [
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

VEC_SIZES_TO_CHECK_EQUALITY = [1, 2, 4] if COMPUTE_CAPABILITY == 10 else [1, 2]


@cute.jit
def scalar_scale_score(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return score * cute.full_like(score, cutlass.Float32(aux_scalars[0]))


@cute.jit
def scalar_scale_score_bwd(grad, score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return grad * cute.full_like(grad, cutlass.Float32(aux_scalars[0]))


@cute.jit
def tensor_bias_and_scalar_scale_score(
    score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars
):
    batch_bias = aux_tensors[0]
    b_frag = cute.make_rmem_tensor(1, cutlass.Int32)
    b_frag.store(b_idx)
    bias_frag = cute.make_rmem_tensor(1, batch_bias.element_type)
    bias_frag[0] = batch_bias[b_frag[0]]
    return score * cute.full_like(score, cutlass.Float32(aux_scalars[0])) + bias_frag.load().to(
        cutlass.Float32
    )


def scalar_scale_score_eager(scale: int):
    def score_mod(score, b_idx, h_idx, q_idx, kv_idx):
        return score * scale

    return score_mod


def tensor_bias_and_scalar_scale_score_eager(batch_bias, scale: int):
    def score_mod(score, b_idx, h_idx, q_idx, kv_idx):
        return score * scale + batch_bias[b_idx]

    return score_mod


def default_scale_score_mod(scale):
    @cute.jit
    def score_mod(
        score,
        b_idx,
        h_idx,
        q_idx,
        kv_idx,
        seqlen_info,
        aux_tensors,
        scale=scale,
    ):
        return score * cutlass.Float32(scale)

    return score_mod


def create_tensors(
    batch_size=2, num_heads=4, seqlen_q=64, seqlen_kv=64, dim=128, dtype=torch.bfloat16
):
    q = torch.randn(batch_size, num_heads, seqlen_q, dim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, num_heads, seqlen_kv, dim, device="cuda", dtype=dtype)
    v = torch.randn(batch_size, num_heads, seqlen_kv, dim, device="cuda", dtype=dtype)
    return q, k, v


def run_cute_flash(
    q, k, v, cute_score_mod, aux_tensors=None, aux_scalars=None, pack_gqa=False
) -> torch.Tensor:
    q_transposed, k_transposed, v_transposed = map(lambda x: x.transpose(1, 2), (q, k, v))
    out = torch.empty_like(q_transposed)
    _flash_attn_fwd(
        q_transposed,
        k_transposed,
        v_transposed,
        return_lse=True,
        score_mod=cute_score_mod,
        out=out,
        lse=None,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        pack_gqa=pack_gqa,
    )
    return out.transpose(1, 2)


def run_flex_reference(q, k, v, eager_score_mod, dtype=None) -> torch.Tensor:
    if dtype is not None:
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    return flex_attention(q, k, v, score_mod=eager_score_mod, enable_gqa=q.shape[1] != k.shape[1])


@pytest.mark.skipif(COMPUTE_CAPABILITY not in [10, 11], reason="SM100/SM110 aux-cache test")
def test_score_mod_aux_cache_separates_dtype_and_layout(monkeypatch):
    torch.manual_seed(0)
    batch, seqlen_q, seqlen_k, heads, head_dim = 2, 65, 129, 4, 64
    q = torch.randn(
        batch, seqlen_q, heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn(
        batch, seqlen_k, heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    bias = torch.randn(seqlen_k, device="cuda", dtype=torch.bfloat16) * 0.1
    aux_tensors = (bias, bias.float(), bias[:1].expand(seqlen_k))
    cache = JITCache()
    monkeypatch.setattr(_flash_attn_fwd, "compile_cache", cache)
    for aux in aux_tensors:
        out = _flash_attn_fwd(
            q, k, v, score_mod=score_mod_global_kv_bias, aux_tensors=[aux]
        )[0]
        scores = q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(-1, -2)
        reference = (
            torch.softmax(scores / math.sqrt(head_dim) + aux.float(), dim=-1)
            @ v.float().transpose(1, 2)
        ).transpose(1, 2)
        torch.testing.assert_close(out.float(), reference, atol=0.04, rtol=0.04)
    assert len(cache.cache) == 3


def test_score_mod_defaults_separate_compile_cache(monkeypatch):
    torch.manual_seed(0)
    head_dim = 64
    q, k, v = create_tensors(
        batch_size=1,
        num_heads=2,
        seqlen_q=64,
        seqlen_kv=64,
        dim=head_dim,
        dtype=torch.bfloat16,
    )
    scales = (1.0, 2.0)
    cache = JITCache()
    monkeypatch.setattr(_flash_attn_fwd, "compile_cache", cache)

    outputs = [
        run_cute_flash(q, k, v, default_scale_score_mod(scale)) for scale in scales
    ]

    scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(head_dim)
    references = [
        (torch.softmax(scores * scale, dim=-1) @ v.float()).to(q.dtype)
        for scale in scales
    ]
    for out, reference in zip(outputs, references):
        torch.testing.assert_close(out, reference, atol=0.025, rtol=0.025)

    assert len(cache.cache) == 2
    assert not torch.equal(outputs[0], outputs[1])


@pytest.mark.parametrize("seqlen_q,seqlen_kv", SEQLEN_CONFIGS)
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(1, 2), (4, 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("score_mod_pair", TEST_PAIRS)
def test_cute_vs_flex_attention(
    seqlen_q, seqlen_kv, qhead_per_kvhead, num_kv_heads, dtype, score_mod_pair
):
    torch.random.manual_seed(42)
    cute_score_mod, eager_score_mod = score_mod_pair

    num_q_heads = num_kv_heads * qhead_per_kvhead
    pack_gqa = qhead_per_kvhead > 1
    q, k, v = create_tensors(
        seqlen_q=seqlen_q, seqlen_kv=seqlen_kv, num_heads=num_q_heads, dtype=dtype
    )
    if pack_gqa:
        k = k[:, :num_kv_heads, :, :].clone()
        v = v[:, :num_kv_heads, :, :].clone()

    out_ref_fp32 = run_flex_reference(q, k, v, eager_score_mod, dtype=torch.float32)

    out_pt = run_flex_reference(q, k, v, eager_score_mod)
    out_cute = run_cute_flash(q, k, v, cute_score_mod, pack_gqa=pack_gqa)

    # Basic shape and NaN checks
    assert out_cute.shape == out_ref_fp32.shape == out_pt.shape
    assert not torch.isnan(out_cute).any()
    assert not torch.isnan(out_ref_fp32).any()
    assert not torch.isnan(out_pt).any()
    assert torch.isfinite(out_cute).all()
    assert torch.isfinite(out_ref_fp32).all()
    assert torch.isfinite(out_pt).all()

    # Numerical error if we just do any arithmetic on out_ref
    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2

    # Calculate actual errors
    pt_error = (out_pt - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()

    print(f"\nNumerical comparison for {cute_score_mod.__name__}:")
    print(f"  PyTorch vs FP32 ref max error: {pt_error:.2e}")
    print(f"  CuTE vs FP32 ref max error: {cute_error:.2e}")
    print(f"  Dynamic absolute tolerance: {fwd_atol:.2e}")
    print(f"  Error ratio (CuTE/PyTorch): {cute_error / max(pt_error, 1e-10):.2f}")

    # Assert that CuTE's error is at most rtol times PyTorch's error + fwd_atol
    assert cute_error <= rtol * pt_error + fwd_atol, (
        f"CuTE error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}"
    )


@pytest.mark.parametrize("seqlen_q,seqlen_kv", SEQLEN_CONFIGS)
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(1, 1), (4, 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("score_mod_vec_pair", TEST_PAIRS_VECTORIZED)
def test_cute_score_mod_vectorized(
    seqlen_q,
    seqlen_kv,
    qhead_per_kvhead,
    num_kv_heads,
    dtype,
    score_mod_vec_pair,
):
    """Tests equality between original and vectorized versions of score mods"""
    torch.random.manual_seed(42)
    cute_score_mod, cute_vectorized_score_mod = score_mod_vec_pair

    num_q_heads = num_kv_heads * qhead_per_kvhead
    pack_gqa = qhead_per_kvhead > 1
    q, k, v = create_tensors(
        seqlen_q=seqlen_q, seqlen_kv=seqlen_kv, num_heads=num_q_heads, dtype=dtype
    )
    if pack_gqa:
        k = k[:, :num_kv_heads, :, :].clone()
        v = v[:, :num_kv_heads, :, :].clone()

    out_ref = run_cute_flash(q, k, v, cute_score_mod, pack_gqa=pack_gqa)

    for vec_size in VEC_SIZES_TO_CHECK_EQUALITY:
        cute_vectorized_score_mod.__vec_size__ = vec_size
        out = run_cute_flash(q, k, v, cute_vectorized_score_mod, pack_gqa=pack_gqa)
        # Vectorized codegen reorders float ops vs the scalar path; softmax amplifies
        # the resulting 1-ulp score differences (measured max 4e-4 fp16 / 2.9e-3 bf16 on sm103).
        rtol, atol = (2e-3, 1e-3) if dtype == torch.float16 else (1.6e-2, 5e-3)
        assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("seqlen_q,seqlen_kv", SEQLEN_CONFIGS)
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(1, 1), (4, 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("score_mod_pair", TEST_PAIRS_WITH_AUX_TENSORS)
def test_cute_vs_flex_attention_with_aux_tensors(
    seqlen_q, seqlen_kv, qhead_per_kvhead, num_kv_heads, dtype, score_mod_pair
):
    torch.random.manual_seed(42)
    cute_score_mod, eager_score_mod_factory = score_mod_pair

    batch_size = 2
    num_q_heads = num_kv_heads * qhead_per_kvhead
    pack_gqa = qhead_per_kvhead > 1
    q, k, v = create_tensors(
        batch_size=batch_size,
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
        num_heads=num_q_heads,
        dtype=dtype,
    )
    if pack_gqa:
        k = k[:, :num_kv_heads, :, :].clone()
        v = v[:, :num_kv_heads, :, :].clone()

    if cute_score_mod == score_mod_10:
        buffer = torch.randn(batch_size, device="cuda", dtype=dtype) * 0.1
        aux_tensors = [buffer]
        eager_score_mod = eager_score_mod_factory(buffer)
        assert buffer.shape == (batch_size,)
    elif cute_score_mod == score_mod_11:
        head_bias = torch.randn(num_q_heads, device="cuda", dtype=dtype) * 0.2
        pos_scale = torch.arange(seqlen_q, device="cuda", dtype=dtype) * 0.01
        aux_tensors = [head_bias, pos_scale]
        eager_score_mod = eager_score_mod_factory(head_bias, pos_scale)
        assert head_bias.shape == (num_q_heads,)
        assert pos_scale.shape == (seqlen_q,)

    out_ref_fp32 = run_flex_reference(q, k, v, eager_score_mod, dtype=torch.float32)

    out_pt = run_flex_reference(q, k, v, eager_score_mod)
    out_cute = run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)

    # Basic shape and NaN checks
    assert out_cute.shape == out_ref_fp32.shape == out_pt.shape
    assert not torch.isnan(out_cute).any()
    assert not torch.isnan(out_ref_fp32).any()
    assert not torch.isnan(out_pt).any()
    assert torch.isfinite(out_cute).all()
    assert torch.isfinite(out_ref_fp32).all()
    assert torch.isfinite(out_pt).all()

    # Numerical error if we just do any arithmetic on out_ref
    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2

    # Calculate actual errors
    pt_error = (out_pt - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()

    print(f"\nNumerical comparison for {cute_score_mod.__name__}:")
    print(f"  PyTorch vs FP32 ref max error: {pt_error:.2e}")
    print(f"  CuTE vs FP32 ref max error: {cute_error:.2e}")
    print(f"  Dynamic absolute tolerance: {fwd_atol:.2e}")
    print(f"  Error ratio (CuTE/PyTorch): {cute_error / max(pt_error, 1e-10):.2f}")

    # Assert that CuTE's error is at most rtol times PyTorch's error + fwd_atol
    assert cute_error <= rtol * pt_error + fwd_atol, (
        f"CuTE error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}"
    )


@pytest.mark.parametrize("seqlen_q,seqlen_kv", SEQLEN_CONFIGS)
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(1, 1), (4, 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("score_mod_vec_pair", TEST_PAIRS_WITH_AUX_TENSORS_VECTORIZED)
def test_cute_score_mod_with_aux_tensors_vectorized(
    seqlen_q,
    seqlen_kv,
    qhead_per_kvhead,
    num_kv_heads,
    dtype,
    score_mod_vec_pair,
):
    """Tests equality between original and vectorized versions of score mods"""
    torch.random.manual_seed(42)
    cute_score_mod, cute_vectorized_score_mod = score_mod_vec_pair
    batch_size = 2

    num_q_heads = num_kv_heads * qhead_per_kvhead
    pack_gqa = qhead_per_kvhead > 1
    q, k, v = create_tensors(
        seqlen_q=seqlen_q, seqlen_kv=seqlen_kv, num_heads=num_q_heads, dtype=dtype
    )
    if pack_gqa:
        k = k[:, :num_kv_heads, :, :].clone()
        v = v[:, :num_kv_heads, :, :].clone()

    if cute_score_mod == score_mod_10:
        buffer = torch.randn(batch_size, device="cuda", dtype=dtype) * 0.1
        aux_tensors = [buffer]
        assert buffer.shape == (batch_size,)
    elif cute_score_mod == score_mod_11:
        head_bias = torch.randn(num_q_heads, device="cuda", dtype=dtype) * 0.2
        pos_scale = torch.arange(seqlen_q, device="cuda", dtype=dtype) * 0.01
        aux_tensors = [head_bias, pos_scale]
        assert head_bias.shape == (num_q_heads,)
        assert pos_scale.shape == (seqlen_q,)

    out_ref = run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)

    for vec_size in VEC_SIZES_TO_CHECK_EQUALITY:
        cute_vectorized_score_mod.__vec_size__ = vec_size
        out = run_cute_flash(
            q,
            k,
            v,
            cute_vectorized_score_mod,
            aux_tensors=aux_tensors,
            pack_gqa=pack_gqa,
        )
        # Vectorized codegen reorders float ops vs the scalar path; softmax amplifies
        # the resulting 1-ulp score differences (measured max 4e-4 fp16 / 2.9e-3 bf16 on sm103).
        rtol, atol = (2e-3, 1e-3) if dtype == torch.float16 else (1.6e-2, 5e-3)
        assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)


def _generate_block_kvcache(seqlen_k, page_size, batch_size, nheads_k, d, device, dtype):
    import math
    from einops import rearrange

    num_blocks = math.ceil(seqlen_k / page_size) * batch_size * 3
    k_cache_paged = torch.randn(num_blocks, page_size, nheads_k, d, device=device, dtype=dtype)
    v_cache_paged = torch.randn(num_blocks, page_size, nheads_k, d, device=device, dtype=dtype)
    page_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks",
        b=batch_size,
    )
    k_cache_bshd = rearrange(
        k_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    v_cache_bshd = rearrange(
        v_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    k_cache = k_cache_bshd.transpose(1, 2)
    v_cache = v_cache_bshd.transpose(1, 2)
    return k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("page_size", [None, 1, 4, 128])
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(1, 2), (4, 2)])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_kv",
    [
        (1, 128),
        (64, 256),
        (64, 800),
        (256, 256),
        (113, 203),
    ],
)
@pytest.mark.parametrize("score_mod_pair", TEST_PAIRS)
@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="Paged KV cache only supported on SM100")
def test_score_mod_with_paged_kvcache(
    seqlen_q,
    seqlen_kv,
    qhead_per_kvhead,
    num_kv_heads,
    page_size,
    dtype,
    score_mod_pair,
):
    if COMPUTE_CAPABILITY == 9:
        pytest.xfail("Paged KV cache only supported on SM100")
    if page_size is not None and seqlen_kv % page_size != 0:
        pytest.skip()

    torch.random.manual_seed(42)
    cute_score_mod, eager_score_mod = score_mod_pair

    batch_size = 2
    num_q_heads = num_kv_heads * qhead_per_kvhead
    pack_gqa = qhead_per_kvhead > 1
    dim = 128
    device = "cuda"

    q = torch.randn(batch_size, num_q_heads, seqlen_q, dim, device=device, dtype=dtype)

    if page_size is None:
        k_cache = torch.randn(batch_size, num_kv_heads, seqlen_kv, dim, device=device, dtype=dtype)
        v_cache = torch.randn(batch_size, num_kv_heads, seqlen_kv, dim, device=device, dtype=dtype)
        page_table = None
        k_cache_paged = None
        v_cache_paged = None
    else:
        (
            k_cache,
            v_cache,
            page_table,
            k_cache_paged,
            v_cache_paged,
            num_blocks,
        ) = _generate_block_kvcache(
            seqlen_kv, page_size, batch_size, num_kv_heads, dim, device, dtype
        )

    cache_seqlens = torch.randint(1, seqlen_kv + 1, (batch_size,), dtype=torch.int32, device=device)

    from einops import rearrange

    arange = rearrange(torch.arange(seqlen_kv, device=device), "s -> 1 s")
    cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
    key_padding_mask = arange < cache_seqlens_expanded

    if pack_gqa:
        k_cache_rep = k_cache.repeat_interleave(qhead_per_kvhead, dim=1)
        v_cache_rep = v_cache.repeat_interleave(qhead_per_kvhead, dim=1)
    else:
        k_cache_rep = k_cache
        v_cache_rep = v_cache

    def make_masked_score_mod(base_score_mod, seqused_k_tensor):
        seqused_k_dev = seqused_k_tensor

        def masked_score_mod(score, b, h, q_idx, kv_idx):
            if base_score_mod is not None:
                score = base_score_mod(score, b, h, q_idx, kv_idx)
            seqlen_limit = torch.gather(seqused_k_dev, 0, b.long())
            valid_mask = kv_idx < seqlen_limit
            return torch.where(valid_mask, score, torch.full_like(score, float("-inf")))

        return masked_score_mod

    masked_score_mod_fp32 = make_masked_score_mod(eager_score_mod, cache_seqlens)
    masked_score_mod = make_masked_score_mod(eager_score_mod, cache_seqlens)

    out_ref_fp32 = run_flex_reference(
        q, k_cache_rep, v_cache_rep, masked_score_mod_fp32, dtype=torch.float32
    )
    out_pt = run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod)

    q_bshd = q.transpose(1, 2)
    out_cute = torch.empty_like(q_bshd)

    if page_size is None:
        k_bshd = k_cache.transpose(1, 2)
        v_bshd = v_cache.transpose(1, 2)
        _flash_attn_fwd(
            q_bshd,
            k_bshd,
            v_bshd,
            seqused_k=cache_seqlens,
            return_lse=True,
            score_mod=cute_score_mod,
            out=out_cute,
            lse=None,
            pack_gqa=pack_gqa,
        )
    else:
        _flash_attn_fwd(
            q_bshd,
            k_cache_paged,
            v_cache_paged,
            seqused_k=cache_seqlens,
            page_table=page_table,
            return_lse=True,
            score_mod=cute_score_mod,
            out=out_cute,
            lse=None,
            pack_gqa=pack_gqa,
        )

    out_cute = out_cute.transpose(1, 2)

    assert out_cute.shape == out_ref_fp32.shape == out_pt.shape
    assert not torch.isnan(out_cute).any()
    assert not torch.isnan(out_ref_fp32).any()
    assert not torch.isnan(out_pt).any()
    assert torch.isfinite(out_cute).all()
    assert torch.isfinite(out_ref_fp32).all()
    assert torch.isfinite(out_pt).all()

    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2

    pt_error = (out_pt - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()

    print(f"\nNumerical comparison for {cute_score_mod.__name__} (paged={page_size is not None}):")
    print(f"  PyTorch vs FP32 ref max error: {pt_error:.2e}")
    print(f"  CuTE vs FP32 ref max error: {cute_error:.2e}")
    print(f"  Dynamic absolute tolerance: {fwd_atol:.2e}")
    print(f"  Error ratio (CuTE/PyTorch): {cute_error / max(pt_error, 1e-10):.2f}")

    assert cute_error <= rtol * pt_error + fwd_atol, (
        f"CuTE error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("page_size", [None, 128])
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(1, 1), (4, 2)])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_kv",
    [
        (64, 128),
        (128, 256),
        (256, 256),
    ],
)
@pytest.mark.parametrize("score_mod_pair", TEST_PAIRS_WITH_AUX_TENSORS)
@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="Paged KV cache only supported on SM100")
def test_score_mod_with_paged_kvcache_aux_tensors(
    seqlen_q,
    seqlen_kv,
    qhead_per_kvhead,
    num_kv_heads,
    page_size,
    dtype,
    score_mod_pair,
):
    if COMPUTE_CAPABILITY == 9:
        pytest.xfail("Paged KV cache only supported on SM100")
    if page_size is not None and seqlen_kv % page_size != 0:
        pytest.skip()

    torch.random.manual_seed(42)
    cute_score_mod, eager_score_mod_factory = score_mod_pair

    batch_size = 2
    num_q_heads = num_kv_heads * qhead_per_kvhead
    pack_gqa = qhead_per_kvhead > 1
    dim = 128
    device = "cuda"

    q = torch.randn(batch_size, num_q_heads, seqlen_q, dim, device=device, dtype=dtype)

    if page_size is None:
        k_cache = torch.randn(batch_size, num_kv_heads, seqlen_kv, dim, device=device, dtype=dtype)
        v_cache = torch.randn(batch_size, num_kv_heads, seqlen_kv, dim, device=device, dtype=dtype)
        page_table = None
        k_cache_paged = None
        v_cache_paged = None
    else:
        (
            k_cache,
            v_cache,
            page_table,
            k_cache_paged,
            v_cache_paged,
            num_blocks,
        ) = _generate_block_kvcache(
            seqlen_kv, page_size, batch_size, num_kv_heads, dim, device, dtype
        )

    cache_seqlens = torch.randint(1, seqlen_kv + 1, (batch_size,), dtype=torch.int32, device=device)

    if cute_score_mod == score_mod_10:
        buffer = torch.randn(batch_size, device=device, dtype=dtype) * 0.1
        aux_tensors = [buffer]
        eager_score_mod = eager_score_mod_factory(buffer)
    elif cute_score_mod == score_mod_11:
        head_bias = torch.randn(num_q_heads, device=device, dtype=dtype) * 0.2
        pos_scale = torch.arange(seqlen_q, device=device, dtype=dtype) * 0.01
        aux_tensors = [head_bias, pos_scale]
        eager_score_mod = eager_score_mod_factory(head_bias, pos_scale)

    from einops import rearrange

    arange = rearrange(torch.arange(seqlen_kv, device=device), "s -> 1 s")
    cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
    key_padding_mask = arange < cache_seqlens_expanded

    if pack_gqa:
        k_cache_rep = k_cache.repeat_interleave(qhead_per_kvhead, dim=1)
        v_cache_rep = v_cache.repeat_interleave(qhead_per_kvhead, dim=1)
    else:
        k_cache_rep = k_cache
        v_cache_rep = v_cache

    def make_masked_score_mod(base_score_mod, seqused_k_tensor):
        seqused_k_dev = seqused_k_tensor

        def masked_score_mod(score, b, h, q_idx, kv_idx):
            if base_score_mod is not None:
                score = base_score_mod(score, b, h, q_idx, kv_idx)
            seqlen_limit = torch.gather(seqused_k_dev, 0, b.long())
            valid_mask = kv_idx < seqlen_limit
            return torch.where(valid_mask, score, torch.full_like(score, float("-inf")))

        return masked_score_mod

    masked_score_mod_fp32 = make_masked_score_mod(eager_score_mod, cache_seqlens)
    masked_score_mod = make_masked_score_mod(eager_score_mod, cache_seqlens)

    out_ref_fp32 = run_flex_reference(
        q, k_cache_rep, v_cache_rep, masked_score_mod_fp32, dtype=torch.float32
    )
    out_pt = run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod)

    q_bshd = q.transpose(1, 2)
    out_cute = torch.empty_like(q_bshd)

    if page_size is None:
        k_bshd = k_cache.transpose(1, 2)
        v_bshd = v_cache.transpose(1, 2)
        _flash_attn_fwd(
            q_bshd,
            k_bshd,
            v_bshd,
            seqused_k=cache_seqlens,
            return_lse=True,
            score_mod=cute_score_mod,
            out=out_cute,
            lse=None,
            aux_tensors=aux_tensors,
            pack_gqa=pack_gqa,
        )
    else:
        _flash_attn_fwd(
            q_bshd,
            k_cache_paged,
            v_cache_paged,
            seqused_k=cache_seqlens,
            page_table=page_table,
            return_lse=True,
            score_mod=cute_score_mod,
            out=out_cute,
            lse=None,
            aux_tensors=aux_tensors,
            pack_gqa=pack_gqa,
        )

    out_cute = out_cute.transpose(1, 2)

    assert out_cute.shape == out_ref_fp32.shape == out_pt.shape
    assert not torch.isnan(out_cute).any()
    assert not torch.isnan(out_ref_fp32).any()
    assert not torch.isnan(out_pt).any()
    assert torch.isfinite(out_cute).all()
    assert torch.isfinite(out_ref_fp32).all()
    assert torch.isfinite(out_pt).all()

    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    rtol = 2

    pt_error = (out_pt - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()

    print(f"\nNumerical comparison for {cute_score_mod.__name__} (paged={page_size is not None}):")
    print(f"  PyTorch vs FP32 ref max error: {pt_error:.2e}")
    print(f"  CuTE vs FP32 ref max error: {cute_error:.2e}")
    print(f"  Dynamic absolute tolerance: {fwd_atol:.2e}")
    print(f"  Error ratio (CuTE/PyTorch): {cute_error / max(pt_error, 1e-10):.2f}")

    assert cute_error <= rtol * pt_error + fwd_atol, (
        f"CuTE error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}"
    )


BWD_TEST_PAIRS = [
    (score_mod_5, score_mod_bwd_5, times_two_eager),
    (score_mod_3, score_mod_bwd_3, relative_bias_eager),
    (score_mod_squared, score_mod_bwd_squared, score_squared_eager),
    (score_mod_2, score_mod_bwd_causal, causal_mask_eager),
]

BWD_TEST_PAIRS_WITH_AUX = [
    (score_mod_10, score_mod_bwd_identity, batch_bias),
    (score_mod_11, score_mod_bwd_identity, dual_buffer_bias),
]

BWD_TEST_PAIRS_PACK_GQA = [
    (score_mod_5, score_mod_bwd_5, times_two_eager),
    (score_mod_3, score_mod_bwd_3, relative_bias_eager),
    # Reads h_idx: GQA must see the Q head, not a packed head index
    (score_mod_6, score_mod_bwd_identity, alibi_bias_eager),
]


def run_cute_flash_bwd(
    q, k, v, cute_score_mod, cute_score_mod_bwd, aux_tensors=None, aux_scalars=None, pack_gqa=False, use_autograd=True,
):
    """Run flash attention forward + backward with score_mod."""
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)

    if use_autograd:
        q_t = q_t.detach().requires_grad_(True)
        k_t = k_t.detach().requires_grad_(True)
        v_t = v_t.detach().requires_grad_(True)
        out, lse = flash_attn_func(
            q_t, 
            k_t, 
            v_t, 
            score_mod=cute_score_mod,
            score_mod_bwd=cute_score_mod_bwd,
            aux_tensors=aux_tensors,
            aux_scalars=aux_scalars,
            pack_gqa=pack_gqa,
        )

        grad_out = torch.randn_like(out)

        dq, dk, dv = torch.autograd.grad(out, (q_t, k_t, v_t), grad_out)
    else:
        out, lse, *_ = _flash_attn_fwd(
            q_t,
            k_t,
            v_t,
            return_lse=True,
            score_mod=cute_score_mod,
            aux_tensors=aux_tensors,
            aux_scalars=aux_scalars,
            pack_gqa=pack_gqa,
        )

        grad_out = torch.randn_like(out)

        dq, dk, dv = _flash_attn_bwd(
            q_t,
            k_t,
            v_t,
            out,
            grad_out,
            lse,
            score_mod=cute_score_mod,
            score_mod_bwd=cute_score_mod_bwd,
            aux_tensors=aux_tensors,
            aux_scalars=aux_scalars,
            pack_gqa=pack_gqa,
        )

    return (
        out.transpose(1, 2),
        grad_out.transpose(1, 2),
        dq.transpose(1, 2),
        dk.transpose(1, 2),
        dv.transpose(1, 2),
    )


def run_flex_reference_bwd(q, k, v, eager_score_mod, grad_out, dtype=None):
    """Run flex_attention forward + backward for reference."""
    if dtype is not None:
        q = q.to(dtype).requires_grad_(True)
        k = k.to(dtype).requires_grad_(True)
        v = v.to(dtype).requires_grad_(True)
        grad_out = grad_out.to(dtype)
    else:
        q = q.requires_grad_(True)
        k = k.requires_grad_(True)
        v = v.requires_grad_(True)

    compiled_flex = torch.compile(flex_attention)
    out = compiled_flex(q, k, v, score_mod=eager_score_mod, enable_gqa=q.shape[1] != k.shape[1])
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)

    return out, dq, dk, dv


@pytest.mark.skipif(COMPUTE_CAPABILITY != 9, reason="SM90-only test")
def test_sm90_block_sparse_score_mod_backward_with_dq_swapab():
    torch.random.manual_seed(42)

    batch_size = 1
    num_heads = 4
    seqlen_q = 640
    seqlen_kv = 640
    dim = 128
    block_size_q = 640
    block_size_kv = 128
    dtype = torch.bfloat16

    tile = select_sm90_bwd_tile(
        dim,
        dim,
        causal=False,
        local=False,
        sparse_block_size_q=block_size_q,
    )
    assert tile["tile_m"] == 80
    assert tile["dQ_swapAB"]

    q, k, v = create_tensors(
        batch_size=batch_size,
        num_heads=num_heads,
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
        dim=dim,
        dtype=dtype,
    )

    def prefix_visible(batch, head, q_idx, kv_idx):
        return kv_idx < 3 * block_size_kv

    block_mask = create_block_mask(
        prefix_visible,
        B=batch_size,
        H=num_heads,
        Q_LEN=seqlen_q,
        KV_LEN=seqlen_kv,
        device=q.device,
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
    ) = block_mask.as_tuple()

    block_sparse_fwd = BlockSparseTensorsTorch(
        mask_block_cnt=kv_mask_cnt,
        mask_block_idx=kv_mask_idx,
        full_block_cnt=full_kv_cnt,
        full_block_idx=full_kv_idx,
        block_size=(block_size_q, block_size_kv),
    )
    block_sparse_bwd = BlockSparseTensorsTorch(
        mask_block_cnt=q_mask_cnt,
        mask_block_idx=q_mask_idx,
        full_block_cnt=full_q_cnt,
        full_block_idx=full_q_idx,
        block_size=(block_size_q, block_size_kv),
    )

    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    out, lse, *_ = _flash_attn_fwd(
        q_t,
        k_t,
        v_t,
        return_lse=True,
        score_mod=score_mod_squared,
        block_sparse_tensors=block_sparse_fwd,
    )
    grad_out = torch.randn_like(out)
    dq, dk, dv = _flash_attn_bwd(
        q_t,
        k_t,
        v_t,
        out,
        grad_out,
        lse,
        score_mod=score_mod_squared,
        score_mod_bwd=score_mod_bwd_squared,
        block_sparse_tensors=block_sparse_bwd,
    )

    def run_flex_block_sparse_score_mod_ref(q_ref, k_ref, v_ref, grad_out_ref, ref_dtype=None):
        if ref_dtype is not None:
            q_ref = q_ref.to(ref_dtype).requires_grad_(True)
            k_ref = k_ref.to(ref_dtype).requires_grad_(True)
            v_ref = v_ref.to(ref_dtype).requires_grad_(True)
            grad_out_ref = grad_out_ref.to(ref_dtype)
        else:
            q_ref = q_ref.requires_grad_(True)
            k_ref = k_ref.requires_grad_(True)
            v_ref = v_ref.requires_grad_(True)

        compiled_flex = torch.compile(flex_attention)
        out_ref = compiled_flex(
            q_ref,
            k_ref,
            v_ref,
            block_mask=block_mask,
            score_mod=score_squared_eager,
            enable_gqa=False,
        )
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), grad_out_ref)
        return out_ref, dq_ref, dk_ref, dv_ref

    out_ref_fp32, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_block_sparse_score_mod_ref(
        q, k, v, grad_out.transpose(1, 2), ref_dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_block_sparse_score_mod_ref(
        q, k, v, grad_out.transpose(1, 2)
    )

    rtol = 2
    out_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    dq_atol = 2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item()
    dk_atol = 2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item()
    dv_atol = 2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item()

    out_ref = out_ref_fp32.to(dtype)
    dq_ref = dq_ref_fp32.to(dtype)
    dk_ref = dk_ref_fp32.to(dtype)
    dv_ref = dv_ref_fp32.to(dtype)

    assert (out.transpose(1, 2) - out_ref).abs().max().item() <= rtol * (
        out_pt - out_ref
    ).abs().max().item() + out_atol
    assert (dq.transpose(1, 2) - dq_ref).abs().max().item() <= rtol * (
        dq_pt - dq_ref
    ).abs().max().item() + dq_atol
    assert (dk.transpose(1, 2) - dk_ref).abs().max().item() <= rtol * (
        dk_pt - dk_ref
    ).abs().max().item() + dk_atol
    assert (dv.transpose(1, 2) - dv_ref).abs().max().item() <= rtol * (
        dv_pt - dv_ref
    ).abs().max().item() + dv_atol


@pytest.mark.parametrize(
    "seqlen_q,seqlen_kv",
    [
        (64, 64),
        (128, 128),
        (256, 256),
        (512, 512),
        (799, 3),
        (3, 799),
        (128, 256),
        (256, 128),
        (113, 203),
    ],
)
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("score_mod_triple", BWD_TEST_PAIRS)
@pytest.mark.parametrize("use_autograd", [True, False])
def test_cute_vs_flex_attention_backward(seqlen_q, seqlen_kv, dim, dtype, score_mod_triple, use_autograd):
    """Test backward pass with score_mod against flex_attention reference."""
    if COMPUTE_CAPABILITY == 9 and dim == 64:
        pytest.skip("head_dim=64 not supported on SM90 for backward")

    torch.random.manual_seed(42)
    cute_fwd, cute_bwd, eager_ref = score_mod_triple

    q, k, v = create_tensors(
        seqlen_q=seqlen_q, seqlen_kv=seqlen_kv, num_heads=4, dim=dim, dtype=dtype
    )

    out_cute, grad_out, dq_cute, dk_cute, dv_cute = run_cute_flash_bwd(q, k, v, cute_fwd, cute_bwd, use_autograd=use_autograd)
    out_ref_fp32, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
        q, k, v, eager_ref, grad_out, dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(q, k, v, eager_ref, grad_out)

    assert not torch.isnan(dq_cute).any(), "dQ contains NaN"
    assert not torch.isnan(dk_cute).any(), "dK contains NaN"
    assert not torch.isnan(dv_cute).any(), "dV contains NaN"

    rtol = 2
    dq_atol = 2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item()
    dk_atol = 2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item()
    dv_atol = 2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item()

    dq_ref = dq_ref_fp32.to(dtype)
    dk_ref = dk_ref_fp32.to(dtype)
    dv_ref = dv_ref_fp32.to(dtype)

    pt_dq_err = (dq_pt - dq_ref).abs().max().item()
    pt_dk_err = (dk_pt - dk_ref).abs().max().item()
    pt_dv_err = (dv_pt - dv_ref).abs().max().item()

    cute_dq_err = (dq_cute - dq_ref).abs().max().item()
    cute_dk_err = (dk_cute - dk_ref).abs().max().item()
    cute_dv_err = (dv_cute - dv_ref).abs().max().item()

    print(f"\nBackward comparison for {cute_fwd.__name__}:")
    print(f"  dQ: PT err={pt_dq_err:.2e}, CuTE err={cute_dq_err:.2e}, atol={dq_atol:.2e}")
    print(f"  dK: PT err={pt_dk_err:.2e}, CuTE err={cute_dk_err:.2e}, atol={dk_atol:.2e}")
    print(f"  dV: PT err={pt_dv_err:.2e}, CuTE err={cute_dv_err:.2e}, atol={dv_atol:.2e}")

    assert cute_dq_err <= rtol * pt_dq_err + dq_atol, f"dQ error too large: {cute_dq_err:.2e}"
    assert cute_dk_err <= rtol * pt_dk_err + dk_atol, f"dK error too large: {cute_dk_err:.2e}"
    assert cute_dv_err <= rtol * pt_dv_err + dv_atol, f"dV error too large: {cute_dv_err:.2e}"


def make_aux_tensors_for_bwd(cute_score_mod, eager_factory, seqlen_q, num_heads, batch_size, dtype):
    if cute_score_mod == score_mod_10:
        buffer = torch.randn(batch_size, device="cuda", dtype=dtype) * 0.1
        return [buffer], eager_factory(buffer)
    head_bias = torch.randn(num_heads, device="cuda", dtype=dtype) * 0.2
    pos_scale = torch.arange(seqlen_q, device="cuda", dtype=dtype) * 0.01
    return [head_bias, pos_scale], eager_factory(head_bias, pos_scale)


@pytest.mark.parametrize(
    "seqlen_q,seqlen_kv",
    [
        (64, 64),
        (128, 128),
        (256, 128),
    ],
)
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("score_mod_triple", BWD_TEST_PAIRS_WITH_AUX)
def test_cute_vs_flex_attention_backward_with_aux(
    seqlen_q, seqlen_kv, dim, dtype, score_mod_triple
):
    if COMPUTE_CAPABILITY == 9 and dim == 64:
        pytest.skip("head_dim=64 not supported on SM90 for backward")

    torch.random.manual_seed(42)
    cute_fwd, cute_bwd, eager_factory = score_mod_triple

    q, k, v = create_tensors(
        seqlen_q=seqlen_q, seqlen_kv=seqlen_kv, num_heads=4, dim=dim, dtype=dtype
    )

    aux_tensors, eager_ref = make_aux_tensors_for_bwd(
        cute_fwd, eager_factory, seqlen_q, q.shape[1], q.shape[0], dtype
    )

    out_cute, grad_out, dq_cute, dk_cute, dv_cute = run_cute_flash_bwd(
        q, k, v, cute_fwd, cute_bwd, aux_tensors=aux_tensors
    )
    out_ref_fp32, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
        q, k, v, eager_ref, grad_out, dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(q, k, v, eager_ref, grad_out)

    assert not torch.isnan(dq_cute).any()
    assert not torch.isnan(dk_cute).any()
    assert not torch.isnan(dv_cute).any()

    rtol = 3
    dq_atol = 2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item()
    dk_atol = 2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item()
    dv_atol = 2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item()

    dq_ref = dq_ref_fp32.to(dtype)
    dk_ref = dk_ref_fp32.to(dtype)
    dv_ref = dv_ref_fp32.to(dtype)

    pt_dq_err = (dq_pt - dq_ref).abs().max().item()
    pt_dk_err = (dk_pt - dk_ref).abs().max().item()
    pt_dv_err = (dv_pt - dv_ref).abs().max().item()

    cute_dq_err = (dq_cute - dq_ref).abs().max().item()
    cute_dk_err = (dk_cute - dk_ref).abs().max().item()
    cute_dv_err = (dv_cute - dv_ref).abs().max().item()

    print(f"\nBackward comparison with aux for {cute_fwd.__name__}:")
    print(f"  dQ: PT err={pt_dq_err:.2e}, CuTE err={cute_dq_err:.2e}, atol={dq_atol:.2e}")
    print(f"  dK: PT err={pt_dk_err:.2e}, CuTE err={cute_dk_err:.2e}, atol={dk_atol:.2e}")
    print(f"  dV: PT err={pt_dv_err:.2e}, CuTE err={cute_dv_err:.2e}, atol={dv_atol:.2e}")

    assert cute_dq_err <= rtol * pt_dq_err + dq_atol, f"dQ error too large: {cute_dq_err:.2e}"
    assert cute_dk_err <= rtol * pt_dk_err + dk_atol, f"dK error too large: {cute_dk_err:.2e}"
    assert cute_dv_err <= rtol * pt_dv_err + dv_atol, f"dV error too large: {cute_dv_err:.2e}"


@pytest.mark.skipif(COMPUTE_CAPABILITY not in [10, 11], reason="SM100/SM110 aux-index bounds test")
# Whole tiles of every size the kernels use, lengths that fill tile_m but not a two-stage or
# 2-CTA work tile, and partial tiles on either side.
@pytest.mark.parametrize(
    "seqlen_q,seqlen_kv",
    [(256, 256), (512, 1024), (384, 384), (640, 128), (128, 384), (255, 256), (256, 257), (113, 203)],
)
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(1, 2), (4, 2)])
def test_score_mod_q_and_kv_aux_loads_backward(seqlen_q, seqlen_kv, qhead_per_kvhead, num_kv_heads):
    """Captured tensors indexed by q_idx and by kv_idx, forward and backward, at lengths on
    both sides of the tile boundaries where the kernels clamp aux-index bounds."""
    torch.random.manual_seed(0)
    dtype = torch.bfloat16
    num_heads = num_kv_heads * qhead_per_kvhead
    q, k, v = create_tensors(seqlen_q=seqlen_q, seqlen_kv=seqlen_kv, num_heads=num_heads, dtype=dtype)
    k, v = k[:, :num_kv_heads].clone(), v[:, :num_kv_heads].clone()
    q_bias = torch.randn(seqlen_q, device="cuda", dtype=dtype)
    kv_bias = torch.randn(seqlen_kv, device="cuda", dtype=dtype)

    def eager_score_mod(score, b, h, q_idx, kv_idx):
        return score + q_bias[q_idx] + kv_bias[kv_idx]

    out_cute, grad_out, dq_cute, dk_cute, dv_cute = run_cute_flash_bwd(
        q, k, v, score_mod_global_q_and_kv_bias, score_mod_bwd_identity,
        aux_tensors=[q_bias, kv_bias], pack_gqa=qhead_per_kvhead > 1,
    )
    ref_fp32 = run_flex_reference_bwd(q, k, v, eager_score_mod, grad_out, dtype=torch.float32)
    ref_pt = run_flex_reference_bwd(q, k, v, eager_score_mod, grad_out)
    for name, cute_t, ref, pt in zip(
        ("out", "dq", "dk", "dv"), (out_cute, dq_cute, dk_cute, dv_cute), ref_fp32, ref_pt
    ):
        assert torch.isfinite(cute_t).all(), f"{name} is not finite"
        atol = 2 * (ref + 0.3 - 0.3 - ref).abs().max().item()
        pt_err = (pt - ref.to(dtype)).abs().max().item()
        cute_err = (cute_t - ref.to(dtype)).abs().max().item()
        assert cute_err <= 2 * pt_err + atol, f"{name}: CuTE error {cute_err:.2e}, PyTorch error {pt_err:.2e}"


@pytest.mark.parametrize("seqlen_q,seqlen_kv", [(128, 128), (128, 256)])
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("qhead_per_kvhead,num_kv_heads", [(4, 2)])
@pytest.mark.parametrize("score_mod_triple", BWD_TEST_PAIRS_PACK_GQA)
def test_cute_vs_flex_attention_backward_pack_gqa(
    seqlen_q, seqlen_kv, dim, dtype, qhead_per_kvhead, num_kv_heads, score_mod_triple
):
    torch.random.manual_seed(42)
    cute_fwd, cute_bwd, eager_ref = score_mod_triple

    num_q_heads = num_kv_heads * qhead_per_kvhead
    q, k, v = create_tensors(
        seqlen_q=seqlen_q, seqlen_kv=seqlen_kv, num_heads=num_q_heads, dim=dim, dtype=dtype
    )
    k = k[:, :num_kv_heads, :, :].clone()
    v = v[:, :num_kv_heads, :, :].clone()

    out_cute, grad_out, dq_cute, dk_cute, dv_cute = run_cute_flash_bwd(
        q, k, v, cute_fwd, cute_bwd, pack_gqa=True
    )
    out_ref_fp32, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
        q, k, v, eager_ref, grad_out, dtype=torch.float32
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(q, k, v, eager_ref, grad_out)

    assert not torch.isnan(dq_cute).any()
    assert not torch.isnan(dk_cute).any()
    assert not torch.isnan(dv_cute).any()

    rtol = 3
    dq_atol = 2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item()
    dk_atol = 2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item()
    dv_atol = 2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item()

    dq_ref = dq_ref_fp32.to(dtype)
    dk_ref = dk_ref_fp32.to(dtype)
    dv_ref = dv_ref_fp32.to(dtype)

    pt_dq_err = (dq_pt - dq_ref).abs().max().item()
    pt_dk_err = (dk_pt - dk_ref).abs().max().item()
    pt_dv_err = (dv_pt - dv_ref).abs().max().item()

    cute_dq_err = (dq_cute - dq_ref).abs().max().item()
    cute_dk_err = (dk_cute - dk_ref).abs().max().item()
    cute_dv_err = (dv_cute - dv_ref).abs().max().item()

    print(f"\nBackward Pack-GQA comparison for {cute_fwd.__name__}:")
    print(f"  dQ: PT err={pt_dq_err:.2e}, CuTE err={cute_dq_err:.2e}, atol={dq_atol:.2e}")
    print(f"  dK: PT err={pt_dk_err:.2e}, CuTE err={cute_dk_err:.2e}, atol={dk_atol:.2e}")
    print(f"  dV: PT err={pt_dv_err:.2e}, CuTE err={cute_dv_err:.2e}, atol={dv_atol:.2e}")

    assert cute_dq_err <= rtol * pt_dq_err + dq_atol, f"dQ error too large: {cute_dq_err:.2e}"
    assert cute_dk_err <= rtol * pt_dk_err + dk_atol, f"dK error too large: {cute_dk_err:.2e}"
    assert cute_dv_err <= rtol * pt_dv_err + dv_atol, f"dV error too large: {cute_dv_err:.2e}"


@pytest.mark.parametrize("score_scale", [2, 3])
def test_cute_score_mod_aux_scalars_matches_flex(score_scale):
    torch.manual_seed(0)
    q, k, v = create_tensors(batch_size=1, num_heads=4, seqlen_q=128, seqlen_kv=128, dim=64)
    out_ref_fp32 = run_flex_reference(
        q, k, v, scalar_scale_score_eager(score_scale), dtype=torch.float32
    )
    out_pt = run_flex_reference(q, k, v, scalar_scale_score_eager(score_scale))
    out_cute = run_cute_flash(
        q,
        k,
        v,
        scalar_scale_score,
        aux_scalars=[cutlass.Int32(score_scale)],
    )
    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    pt_error = (out_pt - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()
    assert cute_error <= 2 * pt_error + fwd_atol


def test_cute_score_mod_aux_tensors_and_scalars_match_flex():
    torch.manual_seed(0)
    score_scale = 2
    batch_bias = torch.randn(2, device="cuda", dtype=torch.bfloat16) * 0.1
    q, k, v = create_tensors(
        batch_size=2,
        num_heads=4,
        seqlen_q=128,
        seqlen_kv=128,
        dim=64,
        dtype=torch.bfloat16,
    )
    eager_score_mod = tensor_bias_and_scalar_scale_score_eager(batch_bias, score_scale)
    out_ref_fp32 = run_flex_reference(q, k, v, eager_score_mod, dtype=torch.float32)
    out_pt = run_flex_reference(q, k, v, eager_score_mod)
    out_cute = run_cute_flash(
        q,
        k,
        v,
        tensor_bias_and_scalar_scale_score,
        aux_tensors=[batch_bias],
        aux_scalars=[cutlass.Int32(score_scale)],
    )
    fwd_atol = 2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()
    pt_error = (out_pt - out_ref_fp32).abs().max().item()
    cute_error = (out_cute - out_ref_fp32).abs().max().item()
    assert cute_error <= 2 * pt_error + fwd_atol


@pytest.mark.parametrize("use_autograd", [True, False])
def test_cute_score_mod_bwd_aux_scalars_matches_flex(use_autograd):
    torch.manual_seed(0)
    q, k, v = create_tensors(
        batch_size=1,
        num_heads=4,
        seqlen_q=128,
        seqlen_kv=128,
        dim=128,
        dtype=torch.bfloat16,
    )
    score_scale = 2
    out_cute, grad_out, dq_cute, dk_cute, dv_cute = run_cute_flash_bwd(
        q,
        k,
        v,
        scalar_scale_score,
        scalar_scale_score_bwd,
        aux_scalars=[cutlass.Int32(score_scale)],
        use_autograd=use_autograd,
    )
    out_ref_fp32, dq_ref_fp32, dk_ref_fp32, dv_ref_fp32 = run_flex_reference_bwd(
        q,
        k,
        v,
        scalar_scale_score_eager(score_scale),
        grad_out,
        dtype=torch.float32,
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_flex_reference_bwd(
        q, k, v, scalar_scale_score_eager(score_scale), grad_out
    )

    rtol = 2
    for cute_out, ref_fp32, pt in (
        (out_cute, out_ref_fp32, out_pt),
        (dq_cute, dq_ref_fp32, dq_pt),
        (dk_cute, dk_ref_fp32, dk_pt),
        (dv_cute, dv_ref_fp32, dv_pt),
    ):
        atol = 2 * (ref_fp32 + 0.3 - 0.3 - ref_fp32).abs().max().item()
        ref = ref_fp32.to(cute_out.dtype)
        assert (cute_out - ref).abs().max().item() <= rtol * (pt - ref).abs().max().item() + atol


@cute.jit
def _scalar_offset_mask(b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return kv_idx <= q_idx + aux_scalars[0]


@cute.jit
def _recip_score_mod(score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return 1.0 / score


@cute.jit
def _recip_score_mod_bwd(grad, score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return -grad / (score * score)


def test_cute_softcap_with_mask_mod_aux_scalars():
    """softcap score_mod/score_mod_bwd must accept aux_scalars when mask_mod uses it (#3421)."""
    torch.manual_seed(0)
    batch_size, seqlen_q, seqlen_kv, num_heads, dim = 1, 64, 64, 2, 128
    softcap = 1.5
    offset = 4

    q = torch.randn(
        batch_size, seqlen_q, num_heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)

    out_cute, _ = flash_attn_func(
        q,
        k,
        v,
        softcap=softcap,
        mask_mod=_scalar_offset_mask,
        aux_scalars=(cutlass.Int32(offset),),
    )

    q_ref = q.detach().float().transpose(1, 2)
    k_ref = k.detach().float().transpose(1, 2)
    v_ref = v.detach().float().transpose(1, 2)
    scores = torch.matmul(q_ref, k_ref.transpose(-1, -2)) / math.sqrt(dim)
    scores = softcap * torch.tanh(scores / softcap)
    q_idx = torch.arange(seqlen_q, device="cuda")[:, None]
    kv_idx = torch.arange(seqlen_kv, device="cuda")[None, :]
    scores = scores.masked_fill(kv_idx > q_idx + offset, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out_ref = torch.matmul(probs, v_ref).transpose(1, 2).to(torch.bfloat16)
    torch.testing.assert_close(out_cute, out_ref, atol=2e-2, rtol=2e-2)

    if COMPUTE_CAPABILITY >= 9:
        grad_out = torch.randn_like(out_cute)
        dq_cute, dk_cute, dv_cute = torch.autograd.grad(out_cute, (q, k, v), grad_out)
        assert not dq_cute.isnan().any()
        assert not dk_cute.isnan().any()
        assert not dv_cute.isnan().any()


@pytest.mark.skipif(COMPUTE_CAPABILITY < 9, reason="Custom score_mod requires SM90+")
def test_cute_singular_score_mod_padded_q_bwd():
    """Singular score_mod mapping 0 -> +inf must not form exp2(+inf - inf) = NaN on padded Q rows (#3421)."""
    q = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.linspace(0.25, 1.0, 32 * 128, device="cuda", dtype=torch.bfloat16).view(1, 32, 1, 128)
    q[..., 0] = 1.0
    k[..., 0] = 1.0
    for x in (q, k, v):
        x.requires_grad_()

    out, _ = flash_attn_func(
        q, k, v, softmax_scale=1.0, score_mod=_recip_score_mod, score_mod_bwd=_recip_score_mod_bwd
    )
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
    assert not dq.isnan().any()
    assert not dk.isnan().any()
    assert not dv.isnan().any()
    torch.testing.assert_close(
        dv, torch.full_like(dv, 1.0 / 32.0), atol=1e-2, rtol=1e-2
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
