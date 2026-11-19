"""scales= argument guards (CPU tensors, no kernel launch)."""

import pytest
import torch

from flash_attn.cute import BlockScales, TensorwiseScales, flash_attn_func, flash_attn_varlen_func


def fp8_inputs(dtype=torch.float8_e4m3fn):
    return [torch.zeros(2, 128, heads, 64, dtype=dtype) for heads in (4, 2, 2)]


@pytest.mark.parametrize("entry", [flash_attn_func, flash_attn_varlen_func])
def test_public_entries_forward_scales(entry):
    q, k, v = fp8_inputs(torch.bfloat16)
    with pytest.raises(AssertionError, match="only supported for FP8"):
        entry(q, k, v, scales=TensorwiseScales(q=torch.ones(2, 2)))


@pytest.mark.parametrize("entry", [flash_attn_func, flash_attn_varlen_func])
def test_shared_kv_requires_one_kv_scale(entry):
    q = torch.zeros(2, 128, 4, 512, dtype=torch.float8_e4m3fn)
    kv = torch.zeros(2, 128, 1, 512, dtype=torch.float8_e4m3fn)
    with pytest.raises(AssertionError, match="k is v: scales.k and scales.v"):
        entry(q, kv, kv, scales=TensorwiseScales(v=torch.ones(2, 1)))


def test_tensorwise_scales_are_per_batch_and_kv_head():
    q, k, v = fp8_inputs()
    with pytest.raises(AssertionError, match=r"scales.k shape .* != expected \(2, 2\)"):
        flash_attn_func(q, k, v, scales=TensorwiseScales(k=torch.ones(2, 4)))


def test_scales_format_is_the_type():
    q, k, v = fp8_inputs()
    with pytest.raises(TypeError, match="scales must be"):
        flash_attn_func(q, k, v, scales=(torch.ones(2, 2),) * 3)


def test_block_scales_are_dense_only():
    q, k, v = fp8_inputs()
    sf = torch.ones(512).to(torch.float8_e8m0fnu)
    with pytest.raises(NotImplementedError, match="use flash_attn_func"):
        flash_attn_varlen_func(q, k, v.to(torch.bfloat16), scales=BlockScales(sf, sf))


@pytest.mark.parametrize("softmax_scale", [0.0, -0.125, float("nan")])
def test_block_scales_require_positive_softmax_scale(softmax_scale):
    q, k, v = fp8_inputs()
    sf = torch.ones(512).to(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="softmax_scale > 0"):
        flash_attn_func(
            q, k, v.to(torch.bfloat16), softmax_scale=softmax_scale, scales=BlockScales(sf, sf)
        )

def test_block_scales_require_both_qk_scales():
    q, k, v = fp8_inputs()
    sf = torch.ones(512).to(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="QK MXFP8 requires both scales.q and scales.k"):
        flash_attn_func(q, k, v.to(torch.bfloat16), scales=BlockScales(sf, None))


@pytest.mark.parametrize("head_dims", [(256, 128), (128, 256), (192, 192)])
def test_block_scales_head_dims(head_dims):
    head_dim, head_dim_v = head_dims
    q, k = (torch.zeros(2, 128, heads, head_dim, dtype=torch.float8_e4m3fn) for heads in (4, 2))
    v = torch.zeros(2, 128, 2, head_dim_v, dtype=torch.bfloat16)
    sf = torch.ones(512).to(torch.float8_e8m0fnu)
    with pytest.raises(NotImplementedError, match="head dimensions 64 and 128, or 256 and 256"):
        flash_attn_func(q, k, v, scales=BlockScales(sf, sf))


@pytest.mark.parametrize("invalid", ["dtype", "shape", "contiguity", "alignment", "zero_stride", "device", "softcap"])
def test_block_scales_validate_stats_out(invalid):
    q, k, v = fp8_inputs()
    sfq, sfk = (torch.ones(2 * heads * 512).to(torch.float8_e8m0fnu) for heads in (4, 2))
    stats, kwargs, error = torch.empty(2, 4, 128, 2), {}, ValueError
    if invalid == "dtype":
        stats = stats.double()
    elif invalid == "shape":
        stats = torch.empty(2, 128, 4, 2)
    elif invalid == "contiguity":
        stats = torch.empty(2, 4, 2, 128).transpose(-1, -2)
    elif invalid == "alignment":
        stats = torch.empty(stats.numel() + 1)[1:].view(stats.shape)
    elif invalid == "zero_stride":  # contiguous to torch, but a static stride to CuTe
        q, k, v, sfq, sfk = q[:1], k[:1], v[:1], sfq[: 4 * 512], sfk[: 2 * 512]
        stats = torch.empty_strided((1, 4, 128, 2), (0, 256, 2, 1))
        assert stats.is_contiguous()
    elif invalid == "device":
        stats = torch.empty(stats.shape, device="meta")
    else:
        kwargs, error = {"softcap": 5.0}, NotImplementedError
    with pytest.raises(error, match="stats_out"):
        flash_attn_func(
            q, k, v.to(torch.bfloat16), scales=BlockScales(sfq, sfk, stats_out=stats), **kwargs
        )
