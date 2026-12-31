"""scales= argument guards (CPU tensors, no kernel launch)."""

import math

import pytest
import torch

from flash_attn.cute import BlockScales, TensorwiseScales, flash_attn_func, flash_attn_varlen_func
from flash_attn.cute import interface
from flash_attn.cute.blockscaled_utils import interleave_sf, quantize_to_fp8_with_sf


def fp8_inputs(dtype=torch.float8_e4m3fn):
    return [torch.zeros(2, 128, heads, 64, dtype=dtype) for heads in (4, 2, 2)]


@pytest.mark.parametrize("entry", [flash_attn_func, flash_attn_varlen_func])
def test_public_entries_forward_scales(entry):
    q, k, v = fp8_inputs(torch.bfloat16)
    with pytest.raises(AssertionError, match="only supported for FP8"):
        entry(q, k, v, scales=TensorwiseScales(q=torch.ones(2, 2)))


@pytest.mark.parametrize("entry", [flash_attn_func, flash_attn_varlen_func])
def test_shared_kv_requires_one_kv_scale(entry, monkeypatch):
    monkeypatch.setattr(interface, "_get_device_arch", lambda: 100)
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


@pytest.mark.parametrize("softmax_scale", [0.0, -0.125, float("nan"), float("inf"), float("-inf")])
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


def test_sm120_block_scales_arch_guards():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():

        def sf(n=512):
            return torch.full((n,), 127, dtype=torch.uint8, device="cuda").view(
                torch.float8_e8m0fnu
            )

        q = torch.empty((1, 128, 1, 64), dtype=torch.float8_e4m3fn, device="cuda")
        k = torch.empty((1, 128, 1, 64), dtype=torch.float8_e4m3fn, device="cuda")
        v = torch.empty((1, 128, 1, 64), dtype=torch.bfloat16, device="cuda")
        v8 = torch.empty((1, 128, 1, 64), dtype=torch.float8_e4m3fn, device="cuda")
        with pytest.raises(
            NotImplementedError, match="QK MXFP8 requires SM100-family or SM120-family hardware"
        ):
            interface._flash_attn_fwd(q, k, v, scales=BlockScales(sf(), sf()), _arch=90)
        with pytest.raises(
            NotImplementedError, match="Native MXFP8 PV requires SM100-family hardware"
        ):
            interface._flash_attn_fwd(q, k, v8, scales=BlockScales(sf(), sf(), sf()), _arch=120)


def _raw_scale_bytes(shape, offset=0):
    count = math.prod(shape)
    values = ((torch.arange(count, dtype=torch.int64) + offset) % 253 + 1).to(torch.uint8)
    return values.view(shape).view(torch.float8_e8m0fnu)


def _host_block_scale_case(*, batch=1, sq=130, sk=129, hq=2, hk=1, dim=128):
    q = torch.zeros(batch, sq, hq, dim, dtype=torch.float8_e4m3fn)
    k = torch.zeros(batch, sk, hk, dim, dtype=torch.float8_e4m3fn)
    v = torch.zeros(batch, sk, hk, dim, dtype=torch.bfloat16)
    raw_q = _raw_scale_bytes((batch, sq, hq, math.ceil(dim / 32)))
    raw_k = _raw_scale_bytes((batch, sk, hk, math.ceil(dim / 32)), offset=17)
    return q, k, v, interleave_sf(raw_q), interleave_sf(raw_k), raw_q, raw_k


def _validate_host_block_scales(q, k, v, sfq, sfk, *, sfv=None, softmax_scale=None):
    return interface._validate_block_scales(
        BlockScales(sfq, sfk, sfv),
        q,
        k,
        v,
        None,
        requires_grad=False,
        causal=False,
        window_size_left=None,
        window_size_right=None,
        num_splits=1,
        softcap=None,
        softmax_scale=softmax_scale,
        gather_kv_indices=None,
        layout_inputs=(),
        pv_unsupported=(),
    )


@pytest.mark.parametrize("operand", ["q", "k"])
def test_block_scales_reject_raw_rank4_even_when_element_count_matches(operand):
    q, k, v, sfq, sfk, raw_q, raw_k = _host_block_scale_case(sq=128, sk=128, hq=1, hk=1)
    assert (raw_q if operand == "q" else raw_k).numel() == 512
    bad = raw_q if operand == "q" else raw_k
    with pytest.raises(ValueError, match="rank-7.*32-element"):
        _validate_host_block_scales(
            q, k, v, bad if operand == "q" else sfq, bad if operand == "k" else sfk
        )


@pytest.mark.parametrize("invalid", ["dtype", "device", "contiguity", "count", "layout"])
def test_block_scales_reject_invalid_buffer(invalid):
    q, k, v, sfq, sfk, _, _ = _host_block_scale_case(sq=128, sk=128, hq=1, hk=1)
    if invalid == "dtype":
        bad = sfq.view(torch.uint8)
    elif invalid == "device":
        bad = sfq.to("meta")
    elif invalid == "contiguity":
        bad = sfq.transpose(-1, -2)
    elif invalid == "count":
        bad = sfq.reshape(-1)[:-1]
    else:
        bad = sfq.transpose(4, 5).contiguous()
        assert bad.is_contiguous()
    match = "layout.*32-element" if invalid == "layout" else "scales.q"
    with pytest.raises(ValueError, match=match):
        _validate_host_block_scales(q, k, v, bad, sfk)


@pytest.mark.parametrize("group_size", [8, 16])
def test_block_scales_reject_non_32_interleaved_layout(group_size):
    q, k, v, sfq, sfk, _, _ = _host_block_scale_case(sq=128, sk=128, hq=1, hk=1)
    _, raw, _ = quantize_to_fp8_with_sf(torch.zeros(1, 128, 1, 128), sf_vec_size=group_size)
    bad = interleave_sf(raw)
    assert bad.shape != sfq.shape
    with pytest.raises(ValueError, match="layout.*32-element"):
        _validate_host_block_scales(q, k, v, bad, sfk)


@pytest.mark.parametrize("flat", [False, True], ids=["rank7", "flat"])
def test_block_scales_accept_full_tile_and_nonzero_padding(flat):
    q, k, v, sfq, sfk, _, _ = _host_block_scale_case(sq=128, sk=128, hq=1, hk=1, dim=128)
    if flat:
        sfq, sfk = sfq.reshape(-1), sfk.reshape(-1)
    validated = _validate_host_block_scales(q, k, v, sfq, sfk)
    assert validated.q.ndim == validated.k.ndim == 1

    q_pad, k_pad, v_pad, sfq_pad, sfk_pad, _, _ = _host_block_scale_case(
        sq=130, sk=129, hq=1, hk=1, dim=64
    )
    sfq_pad = sfq_pad.clone()
    sfk_pad = sfk_pad.clone()
    sfq_pad.view(torch.uint8)[0, 0, 0, 0, 0, 0, 2] = 201
    sfq_pad.view(torch.uint8)[0, 0, 1, 0, 2, 0, 0] = 201
    sfk_pad.view(torch.uint8)[0, 0, 0, 0, 0, 0, 2] = 127
    sfk_pad.view(torch.uint8)[0, 0, 1, 0, 1, 0, 0] = 127
    if flat:
        sfq_pad, sfk_pad = sfq_pad.reshape(-1), sfk_pad.reshape(-1)
    validated_pad = _validate_host_block_scales(q_pad, k_pad, v_pad, sfq_pad, sfk_pad)
    assert validated_pad.q.ndim == validated_pad.k.ndim == 1


@pytest.mark.parametrize("flat", [False, True], ids=["rank7", "flat"])
def test_block_scales_accept_native_pv_interleaved_and_flat(flat):
    q = torch.zeros(1, 130, 2, 128, dtype=torch.float8_e4m3fn)
    k = torch.zeros(1, 129, 1, 128, dtype=torch.float8_e4m3fn)
    v = torch.zeros(1, 129, 1, 128, dtype=torch.float8_e4m3fn)
    sfq = interleave_sf(_raw_scale_bytes((1, 130, 2, 4)))
    sfk = interleave_sf(_raw_scale_bytes((1, 129, 1, 4), offset=17))
    sfv = interleave_sf(_raw_scale_bytes((1, 128, 1, 5), offset=31))
    if flat:
        sfq, sfk, sfv = sfq.reshape(-1), sfk.reshape(-1), sfv.reshape(-1)
    validated = _validate_host_block_scales(q, k, v, sfq, sfk, sfv=sfv)
    assert validated.q.ndim == validated.k.ndim == validated.v.ndim == 1
