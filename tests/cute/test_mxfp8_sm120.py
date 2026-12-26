"""SM120/SM121 MXFP8 QK forward: BF16 PV, dequantized FP64 oracle."""

import math
import os

import pytest
import torch

pytest.importorskip("cutlass.utils.blockscaled_layout")
import cutlass
import cutlass.cute as cute
from flash_attn.cute.blockscaled_utils import (
    dequantize_fp8_with_sf,
    interleave_sf,
    quantize_to_fp8_with_sf,
    quantize_v_to_fp8_with_sf,
)
from flash_attn.cute import interface
from flash_attn.cute.interface import BlockScales, flash_attn_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.environ.get("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"
SM120 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12

pytestmark = pytest.mark.skipif(
    not SM120 and not USE_FAKE_TENSOR, reason="SM120/SM121 GPU required"
)


@pytest.fixture(autouse=True)
def _driverless_sm120(monkeypatch):
    if USE_FAKE_TENSOR:
        monkeypatch.setattr(interface, "_get_device_arch", lambda: 120)
        monkeypatch.setenv("FLASH_ATTENTION_NUM_SMS", "128")


def _decode_ue8m0(raw_bytes):
    scales = torch.exp2(raw_bytes.to(torch.float64) - 127)
    return torch.where(raw_bytes == 255, torch.full_like(scales, float("nan")), scales)


def _dequantize_raw_fp64(x, raw):
    scales = _decode_ue8m0(raw.view(torch.uint8))
    scales = scales.repeat_interleave(32, dim=-1)[..., : x.shape[-1]]
    return x.double() * scales


def _scale_float_from_raw(raw):
    return _decode_ue8m0(raw.view(torch.uint8)).float()


def _oracle_dequantize(x, raw, scale_float):
    expected_scales = _decode_ue8m0(raw.view(torch.uint8))
    torch.testing.assert_close(
        scale_float.double(), expected_scales, rtol=0, atol=0, equal_nan=True
    )
    independent = _dequantize_raw_fp64(x, raw)
    acquired = dequantize_fp8_with_sf(x, scale_float).double()
    torch.testing.assert_close(acquired, independent, rtol=1e-6, atol=0, equal_nan=True)
    return independent


def _inputs(batch, sq, sk, hq, hk, dim, dim_v=None, seed=0, with_raw=False):
    dim_v = dim if dim_v is None else dim_v
    if is_fake_mode():

        def sf(mn, heads):
            return torch.empty(
                batch * heads * math.ceil(mn / 128) * math.ceil(dim / 128) * 512,
                dtype=torch.float8_e8m0fnu,
                device="cuda",
            )

        result = (
            torch.empty(batch, sq, hq, dim, dtype=torch.float8_e4m3fn, device="cuda"),
            torch.empty(batch, sk, hk, dim, dtype=torch.float8_e4m3fn, device="cuda"),
            torch.empty(batch, sk, hk, dim_v, dtype=torch.bfloat16, device="cuda"),
            sf(sq, hq),
            sf(sk, hk),
            torch.empty(batch, sq, hq, dim, dtype=torch.float32, device="cuda"),
            torch.empty(batch, sk, hk, dim, dtype=torch.float32, device="cuda"),
        )
        if with_raw:
            raw_shape_q = (batch, sq, hq, math.ceil(dim / 32))
            raw_shape_k = (batch, sk, hk, math.ceil(dim / 32))
            result += (
                torch.empty(raw_shape_q, dtype=torch.float8_e8m0fnu, device="cuda"),
                torch.empty(raw_shape_k, dtype=torch.float8_e8m0fnu, device="cuda"),
                torch.empty(raw_shape_q, dtype=torch.float32, device="cuda"),
                torch.empty(raw_shape_k, dtype=torch.float32, device="cuda"),
            )
        return result
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, sq, hq, dim, generator=generator, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, sk, hk, dim, generator=generator, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(batch, sk, hk, dim_v, generator=generator, device="cuda", dtype=torch.bfloat16)
    # Different scales across rows and K-groups catch permuted/duplicated SF bytes.
    q *= torch.tensor([0.5, 2.0, 1.0, 0.25], device="cuda").repeat_interleave(32)[:dim]
    k *= torch.tensor([2.0, 0.25, 0.5, 1.0], device="cuda").repeat_interleave(32)[:dim]
    q *= torch.exp2((torch.arange(sq, device="cuda") % 5 - 3).float()).view(1, sq, 1, 1)
    k *= torch.exp2(((torch.arange(sk, device="cuda") // 7) % 4 - 2).float()).view(1, sk, 1, 1)
    q8, raw_q, qs = quantize_to_fp8_with_sf(q)
    k8, raw_k, ks = quantize_to_fp8_with_sf(k)
    qd = _oracle_dequantize(q8, raw_q, qs)
    kd = _oracle_dequantize(k8, raw_k, ks)
    result = (
        q8,
        k8,
        v,
        interleave_sf(raw_q),
        interleave_sf(raw_k),
        qd,
        kd,
    )
    if with_raw:
        result += (raw_q, raw_k, qs, ks)
    return result


def _reference(
    q,
    k,
    v,
    causal=False,
    window_size=(None, None),
    softmax_scale=None,
    softcap=None,
    learnable_sink=None,
    score_mod=None,
    mask_mod=None,
):
    k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2)
    v = v.repeat_interleave(q.shape[2] // v.shape[2], dim=2)
    scale = 1.0 / math.sqrt(q.shape[-1]) if softmax_scale is None else softmax_scale
    scores = torch.einsum("bqhd,bkhd->bhqk", q.double(), k.double()) * scale
    if score_mod is not None or mask_mod is not None:
        batch = torch.arange(q.shape[0], device=q.device)[:, None, None, None]
        head = torch.arange(q.shape[2], device=q.device)[None, :, None, None]
        q_idx = torch.arange(q.shape[1], device=q.device)[None, None, :, None]
        kv_idx = torch.arange(k.shape[1], device=q.device)[None, None, None, :]
    if score_mod is not None:
        scores = score_mod(scores, batch, head, q_idx, kv_idx)
    if softcap:
        scores = softcap * torch.tanh(scores / softcap)
    left, right = window_size
    if causal:
        right = 0
    if causal or left is not None or right is not None:
        qp = torch.arange(q.shape[1], device=q.device) + k.shape[1] - q.shape[1]
        kv = torch.arange(k.shape[1], device=q.device)
        mask = None
        if left is not None:
            mask = kv[None, :] < qp[:, None] - left
        if right is not None:
            right_mask = kv[None, :] > qp[:, None] + right
            mask = right_mask if mask is None else mask | right_mask
        if mask is not None:
            scores.masked_fill_(mask, -math.inf)
    if mask_mod is not None:
        keep = mask_mod(batch, head, q_idx, kv_idx)
        scores = scores.masked_fill(~keep, -math.inf)
    if learnable_sink is not None:
        scores = torch.cat(
            [
                scores,
                learnable_sink.float()[None, :, None, None]
                .expand(scores.shape[0], scores.shape[1], scores.shape[2], 1)
                .double(),
            ],
            dim=-1,
        )
    lse = torch.logsumexp(scores, -1)
    probs = torch.softmax(scores, -1).nan_to_num()
    real_probs = probs[..., :-1] if learnable_sink is not None else probs
    out = torch.einsum("bhqk,bkhd->bqhd", real_probs, v.double())
    eager = torch.einsum("bhqk,bkhd->bqhd", real_probs.to(torch.bfloat16).double(), v.double()).to(
        torch.bfloat16
    )
    return out, lse, eager


def _reference_sampled(
    q, k, v, rows, *, causal=False, window_size=(None, None), softmax_scale=None
):
    rows = torch.as_tensor(rows, dtype=torch.long, device=q.device)
    sq, sk = q.shape[1], k.shape[1]
    k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2).double()
    v = v.repeat_interleave(q.shape[2] // v.shape[2], dim=2).double()
    scale = 1.0 / math.sqrt(q.shape[-1]) if softmax_scale is None else softmax_scale
    scores = torch.einsum("brhd,bkhd->bhrk", q[:, rows].double(), k) * scale
    left, right = window_size
    if causal:
        right = 0
    if causal or left is not None or right is not None:
        qp = rows + sk - sq
        kv = torch.arange(sk, device=q.device)
        mask = None
        if left is not None:
            mask = kv[None, :] < qp[:, None] - left
        if right is not None:
            right_mask = kv[None, :] > qp[:, None] + right
            mask = right_mask if mask is None else mask | right_mask
        if mask is not None:
            scores.masked_fill_(mask[None, None], -math.inf)
    lse = torch.logsumexp(scores, -1)
    probs = torch.softmax(scores, -1).nan_to_num()
    out = torch.einsum("bhrk,bkhd->brhd", probs, v)
    eager = torch.einsum("bhrk,bkhd->brhd", probs.to(torch.bfloat16).double(), v).to(torch.bfloat16)
    return out, lse, eager


def _flat_scale_index(raw, b, mn, h, j):
    _, _, heads, groups = raw.shape
    rest_m = math.ceil(raw.shape[1] / 128)
    rest_k = math.ceil(groups / 4)
    chunk_m = mn // 128
    chunk_k = j // 4
    r = mn % 32
    band = (mn % 128) // 32
    c = j % 4
    return (((((b * heads + h) * rest_m + chunk_m) * rest_k + chunk_k) * 32 + r) * 4 + band) * 4 + c


def _mutate_raw_byte(raw, b, mn, h, j):
    mutated = raw.clone()
    byte = int(raw.view(torch.uint8)[b, mn, h, j])
    new_byte = byte + 1 if byte < 254 else byte - 1
    mutated.view(torch.uint8)[b, mn, h, j] = new_byte
    return mutated


def _relative_l2(actual, expected):
    """Return relative L2, falling back to absolute L2 for a zero reference."""
    difference = torch.linalg.vector_norm(actual.double() - expected.double())
    reference = torch.linalg.vector_norm(expected.double())
    denominator = torch.where(reference == 0, torch.ones_like(reference), reference)
    return difference / denominator


def _check(actual, lse, expected, lse_ref, eager, *, causal=False, sq=None, sk=None, sink=None):
    error = _relative_l2(actual, expected)
    eager_error = _relative_l2(eager, expected)
    assert torch.isfinite(actual).all()
    if causal and sq > sk:
        assert torch.count_nonzero(actual[:, : sq - sk]) == 0
        if sink is None:
            assert torch.isneginf(lse[..., : sq - sk]).all()
        else:
            torch.testing.assert_close(
                lse[..., : sq - sk].double(),
                sink[None, :, None].expand(actual.shape[0], actual.shape[2], sq - sk).double(),
                atol=2e-4,
                rtol=0,
            )
    assert error <= eager_error + 2e-3, (error.item(), eager_error.item())
    assert (actual.double() - expected).abs().max() <= expected.abs().max() * 0.015 + 1e-5
    torch.testing.assert_close(lse.double(), lse_ref, atol=2e-4, rtol=0)


@cute.jit
def _head_q_score_mod(scores, batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    head_bias = head.to(cutlass.Float32) * cute.full_like(scores, 0.25)
    q_bias = q_idx.to(cutlass.Float32) * cute.full_like(scores, 0.03125)
    return scores + head_bias + q_bias


def _head_q_score_mod_eager(scores, batch, head, q_idx, kv_idx):
    return scores + 0.25 * head + 0.03125 * q_idx


@cute.jit
def _strided_mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    return ((q_idx + kv_idx) % 3 != 0) & (kv_idx % 4 == 0)


def _strided_mask_mod_eager(batch, head, q_idx, kv_idx):
    return ((q_idx + kv_idx) % 3 != 0) & (kv_idx % 4 == 0)


@cute.jit
def _all_masked_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    return (q_idx >= 0) & (kv_idx < 0)


def _all_masked_mod_eager(batch, head, q_idx, kv_idx):
    return (q_idx >= 0) & (kv_idx < 0)


@pytest.mark.parametrize("hq,hk", [(4, 2), (4, 1)], ids=["gqa", "mqa"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_score_mod_gqa_mqa_coordinates(hq, hk):
    q, k, v, sfq, sfk, qd, kd = _inputs(1, 128, 128, hq, hk, 64, seed=10)
    actual, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(sfq, sfk),
        score_mod=_head_q_score_mod,
        return_lse=True,
    )
    if is_fake_mode():
        return
    expected, lse_ref, eager = _reference(qd, kd, v, score_mod=_head_q_score_mod_eager)
    _check(actual, lse, expected, lse_ref, eager)


@pytest.mark.parametrize("mask_case", ["strided", "all_masked"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_mask_mod_reference(mask_case):
    q, k, v, sfq, sfk, qd, kd = _inputs(1, 130, 129, 2, 1, 64, seed=11)
    if mask_case == "strided":
        kernel_mask = _strided_mask_mod
        reference_mask = _strided_mask_mod_eager
    else:
        kernel_mask = _all_masked_mod
        reference_mask = _all_masked_mod_eager
    actual, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(sfq, sfk),
        mask_mod=kernel_mask,
        causal=True,
        window_size=(0, 0),
        return_lse=True,
    )
    if is_fake_mode():
        return
    expected, lse_ref, eager = _reference(
        qd,
        kd,
        v,
        mask_mod=reference_mask,
    )
    _check(actual, lse, expected, lse_ref, eager)
    if mask_case == "all_masked":
        assert torch.count_nonzero(actual) == 0
        assert torch.isneginf(lse).all()


@pytest.mark.parametrize("softmax_scale", [0.25, 2.0])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_non_default_softmax_scale(softmax_scale):
    q, k, v, sfq, sfk, qd, kd = _inputs(1, 128, 129, 2, 1, 64, seed=12)
    actual, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(sfq, sfk),
        softmax_scale=softmax_scale,
        return_lse=True,
    )
    if is_fake_mode():
        return
    expected, lse_ref, eager = _reference(qd, kd, v, softmax_scale=softmax_scale)
    _check(actual, lse, expected, lse_ref, eager)


@pytest.mark.parametrize(
    "dim,dim_v,causal,sq,sk,hq,hk,batch",
    [
        (64, 64, False, 128, 128, 2, 2, 2),
        (64, 64, True, 257, 385, 4, 2, 2),
        (64, 64, False, 257, 385, 4, 1, 2),
        (64, 64, True, 128, 128, 2, 2, 2),
        (128, 128, False, 128, 128, 2, 2, 2),
        (128, 128, False, 257, 385, 4, 1, 2),
        (128, 128, True, 257, 385, 2, 2, 2),
        (128, 128, True, 257, 129, 4, 1, 2),
        (128, 128, True, 513, 129, 4, 1, 2),
        (128, 128, True, 1025, 1025, 24, 8, 1),
        (128, 128, False, 17, 19, 4, 2, 2),
        (64, 128, False, 257, 385, 4, 2, 2),
        (128, 64, True, 257, 385, 4, 2, 2),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_core(dim, dim_v, causal, sq, sk, hq, hk, batch):
    q, k, v, sfq, sfk, qd, kd = _inputs(batch, sq, sk, hq, hk, dim, dim_v)
    actual, lse = flash_attn_func(
        q, k, v, scales=BlockScales(sfq, sfk), causal=causal, return_lse=True
    )
    actual2, lse2 = flash_attn_func(
        q, k, v, scales=BlockScales(sfq, sfk), causal=causal, return_lse=True
    )
    if is_fake_mode():
        return
    expected, lse_ref, eager = _reference(qd, kd, v, causal=causal)
    _check(actual, lse, expected, lse_ref, eager, causal=causal, sq=sq, sk=sk)
    assert torch.equal(actual.view(torch.uint8), actual2.view(torch.uint8))
    assert torch.equal(lse.view(torch.uint8), lse2.view(torch.uint8))


@pytest.mark.parametrize(
    "seed,hq,hk,seqlen,window_left",
    [
        (80, 24, 8, 1025, None),
        (80, 24, 8, 1025, 1023),
        (81, 32, 2, 2049, None),
        (81, 32, 2, 2049, 2047),
    ],
    ids=["gqa-24-8-full", "gqa-24-8-swa", "gqa-32-2-full", "gqa-32-2-swa"],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_gqa_full_and_swa(seed, hq, hk, seqlen, window_left):
    causal = True
    window = (window_left, 0)
    q, k, v, sfq, sfk, _, _, raw_q, raw_k, qs, ks = _inputs(
        1,
        seqlen,
        seqlen,
        hq,
        hk,
        128,
        with_raw=True,
        seed=seed,
    )
    actual, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(sfq, sfk),
        causal=causal,
        window_size=window,
        return_lse=True,
    )
    if is_fake_mode():
        return
    rows = torch.tensor([0, 127, 128, seqlen - 2, seqlen - 1], device=q.device)
    expected, lse_ref, eager = _reference_sampled(
        _oracle_dequantize(q, raw_q, qs),
        _oracle_dequantize(k, raw_k, ks),
        v,
        rows,
        causal=causal,
        window_size=window,
    )
    _check(actual[:, rows], lse.index_select(2, rows), expected, lse_ref, eager)


@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,window_left",
    [(640, 640, 191), (1025, 1025, 255)],
    ids=["swa-640-191", "swa-1025-255"],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_multitile_causal_swa(seqlen_q, seqlen_k, window_left):
    """Exercise multiple left-window KV tiles against the full FP64 oracle."""
    q, k, v, sfq, sfk, qd, kd = _inputs(1, seqlen_q, seqlen_k, 4, 2, 128, seed=82)
    window = (window_left, 0)
    actual, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(sfq, sfk),
        causal=True,
        window_size=window,
        return_lse=True,
    )
    if is_fake_mode():
        return
    expected, lse_ref, eager = _reference(qd, kd, v, causal=True, window_size=window)
    _check(
        actual,
        lse,
        expected,
        lse_ref,
        eager,
        causal=True,
        sq=seqlen_q,
        sk=seqlen_k,
    )


@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 128), (256, 256), (257, 385)])
@pytest.mark.parametrize("hq,hk", [(24, 8), (32, 2)], ids=["gqa-24-8", "gqa-32-2"])
@pytest.mark.parametrize("scale_operand", ["q", "k"])
@pytest.mark.parametrize("lane_case", ["first", "middle", "last", "band"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_scale_lane(seqlen_q, seqlen_k, hq, hk, scale_operand, lane_case):
    """Mutate one scale lane on OOB-free and tail-tile shapes.

    The 128 case uses only chunk 0; the 256 case exercises chunks 0 and 1.
    The 257/385 case covers a tail tile. Each case checks exact interleaved byte
    movement, FP64 oracle agreement, output/LSE sensitivity, and immutability.
    """
    seed = 71 if (seqlen_q, seqlen_k) == (257, 385) else 94
    q, k, v, sfq, sfk, _, _, raw_q, raw_k, qs, ks = _inputs(
        2, seqlen_q, seqlen_k, hq, hk, 128, with_raw=True, seed=seed
    )
    if is_fake_mode():
        flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
        return
    raw = raw_q if scale_operand == "q" else raw_k
    original_sf = sfq if scale_operand == "q" else sfk
    other_sf = sfk if scale_operand == "q" else sfq
    if lane_case == "first":
        b, mn, h, j = 0, 0, 0, 0
    elif lane_case == "middle":
        mn = 128 if raw.shape[1] > 128 else 64
        b, h, j = 1, raw.shape[2] - 1, 1
    elif lane_case == "last":
        b, mn, h, j = 1, raw.shape[1] - 1, raw.shape[2] - 1, raw.shape[3] - 1
    else:
        b, mn, h, j = 0, 32, 0, raw.shape[3] - 1
    mutated_raw = _mutate_raw_byte(raw, b, mn, h, j)
    mutated_sf = interleave_sf(mutated_raw)
    index = _flat_scale_index(raw, b, mn, h, j)
    changed = torch.nonzero(
        original_sf.view(torch.uint8).reshape(-1) != mutated_sf.view(torch.uint8).reshape(-1)
    ).flatten()
    assert changed.numel() == 1 and int(changed[0]) == index
    raw_changed = torch.nonzero(raw.view(torch.uint8) != mutated_raw.view(torch.uint8))
    assert raw_changed.shape == (1, 4)
    assert raw_changed[0].tolist() == [b, mn, h, j]
    other_before = other_sf.view(torch.uint8).clone()
    original_sf_before = original_sf.view(torch.uint8).clone()
    mutated_sf_before = mutated_sf.view(torch.uint8).clone()
    q_payload = q.view(torch.uint8).clone()
    k_payload = k.view(torch.uint8).clone()
    mutated_scale = _scale_float_from_raw(mutated_raw)
    scale_q = qs.clone()
    scale_k = ks.clone()
    if scale_operand == "q":
        scale_q[b, mn, h, j] = mutated_scale[b, mn, h, j]
    else:
        scale_k[b, mn, h, j] = mutated_scale[b, mn, h, j]
    qd = _oracle_dequantize(q, mutated_raw if scale_operand == "q" else raw_q, scale_q)
    kd = _oracle_dequantize(k, mutated_raw if scale_operand == "k" else raw_k, scale_k)
    expected, lse_ref, eager = _reference(qd, kd, v)
    actual, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(
            mutated_sf if scale_operand == "q" else sfq,
            mutated_sf if scale_operand == "k" else sfk,
        ),
        return_lse=True,
    )
    plain, plain_lse = flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
    _check(actual, lse, expected, lse_ref, eager)
    assert not torch.equal(lse.view(torch.uint8), plain_lse.view(torch.uint8))
    assert not torch.equal(actual.view(torch.uint8), plain.view(torch.uint8))
    assert torch.equal(q.view(torch.uint8), q_payload)
    assert torch.equal(k.view(torch.uint8), k_payload)
    assert torch.equal(other_sf.view(torch.uint8), other_before)
    assert torch.equal(original_sf.view(torch.uint8), original_sf_before)
    assert torch.equal(mutated_sf.view(torch.uint8), mutated_sf_before)


@pytest.mark.parametrize("scale_operand", ["q", "k"])
@pytest.mark.parametrize("dim,padding", [(64, "row"), (64, "column"), (128, "row")])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_sm120_padding_scale_invariance(scale_operand, padding, dim):
    q, k, v, sfq, sfk, _, _, raw_q, raw_k, _, _ = _inputs(
        1, 130, 129, 2, 1, dim, with_raw=True, seed=72
    )
    raw = raw_q if scale_operand == "q" else raw_k
    original_sf = sfq if scale_operand == "q" else sfk
    other_sf = sfk if scale_operand == "q" else sfq
    raw_before = raw.view(torch.uint8).clone()
    other_before = other_sf.view(torch.uint8).clone()
    q_payload = q.view(torch.uint8).clone()
    k_payload = k.view(torch.uint8).clone()
    baseline, baseline_lse = flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
    if is_fake_mode():
        return
    if padding == "row":
        mn, j = raw.shape[1], 0
    else:
        mn, j = 0, raw.shape[3]
    index = _flat_scale_index(raw, 0, mn, 0, j)
    flat = original_sf.view(torch.uint8).reshape(-1)
    assert int(flat[index]) == 0
    mutated_sf = original_sf.clone()
    mutated_sf.view(torch.uint8).reshape(-1)[index] = 201
    changed = torch.nonzero(flat != mutated_sf.view(torch.uint8).reshape(-1)).flatten()
    assert changed.numel() == 1 and int(changed[0]) == index
    actual, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(
            mutated_sf if scale_operand == "q" else sfq,
            mutated_sf if scale_operand == "k" else sfk,
        ),
        return_lse=True,
    )
    assert torch.equal(actual.view(torch.uint8), baseline.view(torch.uint8))
    assert torch.equal(lse.view(torch.uint8), baseline_lse.view(torch.uint8))
    assert torch.equal(raw.view(torch.uint8), raw_before)
    assert torch.equal(other_sf.view(torch.uint8), other_before)
    assert torch.equal(q.view(torch.uint8), q_payload)
    assert torch.equal(k.view(torch.uint8), k_payload)


@pytest.mark.parametrize("scale_operand", ["q", "k"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_sm120_masked_scale_invariance(scale_operand):
    if scale_operand == "q":
        sq, sk, mn = 257, 129, 0
    else:
        sq, sk, mn = 128, 257, 200
    q, k, v, sfq, sfk, _, _, raw_q, raw_k, _, _ = _inputs(
        1, sq, sk, 4, 2, 128, with_raw=True, seed=73
    )
    baseline, baseline_lse = flash_attn_func(
        q, k, v, scales=BlockScales(sfq, sfk), causal=True, return_lse=True
    )
    if is_fake_mode():
        return
    raw = raw_q if scale_operand == "q" else raw_k
    original_sf = sfq if scale_operand == "q" else sfk
    mutated_raw = _mutate_raw_byte(raw, 0, mn, 0, 0)
    mutated_sf = interleave_sf(mutated_raw)
    index = _flat_scale_index(raw, 0, mn, 0, 0)
    changed = torch.nonzero(
        original_sf.view(torch.uint8).reshape(-1) != mutated_sf.view(torch.uint8).reshape(-1)
    ).flatten()
    assert changed.numel() == 1 and int(changed[0]) == index
    actual, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(
            mutated_sf if scale_operand == "q" else sfq,
            mutated_sf if scale_operand == "k" else sfk,
        ),
        causal=True,
        return_lse=True,
    )
    if scale_operand == "q":
        assert torch.equal(
            actual[:, sq - sk :].view(torch.uint8), baseline[:, sq - sk :].view(torch.uint8)
        )
        assert torch.equal(
            lse[..., sq - sk :].view(torch.uint8), baseline_lse[..., sq - sk :].view(torch.uint8)
        )
        assert torch.count_nonzero(actual[:, : sq - sk]) == 0
        assert torch.isneginf(lse[..., : sq - sk]).all()
    else:
        masked_rows = mn - (sk - sq)
        assert torch.equal(
            actual[:, :masked_rows].view(torch.uint8),
            baseline[:, :masked_rows].view(torch.uint8),
        )
        assert torch.equal(
            lse[..., :masked_rows].view(torch.uint8),
            baseline_lse[..., :masked_rows].view(torch.uint8),
        )


@pytest.mark.parametrize("scale_operand", ["q", "k"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_scale_sensitivity(scale_operand):
    q, k, v, sfq, sfk, _, _, raw_q, raw_k, qs, ks = _inputs(
        1, 257, 385, 4, 2, 128, with_raw=True, seed=7
    )
    raw = raw_q if scale_operand == "q" else raw_k
    if not is_fake_mode():
        assert (raw.view(torch.uint8) <= 253).all()
    mutated_raw = raw.clone()
    mutated_raw.view(torch.uint8).add_(1)
    scaled_sf = interleave_sf(mutated_raw)
    if is_fake_mode():
        qd2 = kd2 = None
    else:
        scale_q = qs * 2 if scale_operand == "q" else qs
        scale_k = ks * 2 if scale_operand == "k" else ks
        qd2 = _oracle_dequantize(q, mutated_raw if scale_operand == "q" else raw_q, scale_q)
        kd2 = _oracle_dequantize(k, mutated_raw if scale_operand == "k" else raw_k, scale_k)
    actual, _ = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(
            scaled_sf if scale_operand == "q" else sfq, scaled_sf if scale_operand == "k" else sfk
        ),
        return_lse=True,
    )
    plain, _ = flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
    if is_fake_mode():
        return
    expected, _, eager = _reference(qd2, kd2, v)
    error = _relative_l2(actual, expected)
    eager_error = _relative_l2(eager, expected)
    assert error <= eager_error + 2e-3, (error.item(), eager_error.item())
    assert _relative_l2(actual, plain) > 1e-2


@pytest.mark.parametrize(
    "case",
    ["window_left", "window_two_sided", "sink", "sink_all_masked", "softcap", "no_lse"],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_local_sink_softcap(case):
    if case == "window_left":
        q, k, v, sfq, sfk, qd, kd = _inputs(1, 257, 385, 4, 2, 128, seed=1)
        actual, lse = flash_attn_func(
            q, k, v, scales=BlockScales(sfq, sfk), window_size=(255, 0), return_lse=True
        )
        if is_fake_mode():
            return
        expected, lse_ref, eager = _reference(qd, kd, v, window_size=(255, 0))
        _check(actual, lse, expected, lse_ref, eager)
    elif case == "window_two_sided":
        q, k, v, sfq, sfk, qd, kd = _inputs(1, 257, 385, 4, 2, 128, seed=2)
        actual, lse = flash_attn_func(
            q, k, v, scales=BlockScales(sfq, sfk), window_size=(127, 63), return_lse=True
        )
        if is_fake_mode():
            return
        expected, lse_ref, eager = _reference(qd, kd, v, window_size=(127, 63))
        _check(actual, lse, expected, lse_ref, eager)
    elif case == "sink":
        q, k, v, sfq, sfk, qd, kd = _inputs(1, 257, 385, 4, 2, 128, seed=3)
        sink = torch.randn(4, device="cuda", dtype=torch.float32)
        actual, lse = flash_attn_func(
            q, k, v, scales=BlockScales(sfq, sfk), causal=True, learnable_sink=sink, return_lse=True
        )
        if is_fake_mode():
            return
        expected, lse_ref, eager = _reference(qd, kd, v, causal=True, learnable_sink=sink)
        _check(actual, lse, expected, lse_ref, eager)
    elif case == "sink_all_masked":
        q, k, v, sfq, sfk, qd, kd = _inputs(1, 513, 129, 4, 1, 128, seed=4)
        sink = torch.randn(4, device="cuda", dtype=torch.float32)
        actual, lse = flash_attn_func(
            q, k, v, scales=BlockScales(sfq, sfk), causal=True, learnable_sink=sink, return_lse=True
        )
        if is_fake_mode():
            return
        expected, lse_ref, eager = _reference(qd, kd, v, causal=True, learnable_sink=sink)
        _check(actual, lse, expected, lse_ref, eager, causal=True, sq=513, sk=129, sink=sink)
    elif case == "softcap":
        q, k, v, sfq, sfk, qd, kd = _inputs(1, 257, 385, 4, 2, 128, seed=5)
        actual, lse = flash_attn_func(
            q, k, v, scales=BlockScales(sfq, sfk), softcap=50.0, return_lse=True
        )
        plain, _ = flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
        if is_fake_mode():
            return
        expected, lse_ref, eager = _reference(qd, kd, v, softcap=50.0)
        _check(actual, lse, expected, lse_ref, eager)
        assert _relative_l2(actual, plain) > 1e-3
    else:
        q, k, v, sfq, sfk, qd, kd = _inputs(1, 128, 128, 2, 2, 128, seed=6)
        actual, lse = flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=False)
        assert lse is None
        if is_fake_mode():
            return
        expected, _, eager = _reference(qd, kd, v)
        error = _relative_l2(actual, expected)
        eager_error = _relative_l2(eager, expected)
        assert error <= eager_error + 2e-3


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_cuda_graph():
    q, k, v, sfq, sfk, _, _, raw_q, raw_k, _, _ = _inputs(
        1, 128, 128, 2, 2, 128, seed=8, with_raw=True
    )
    if is_fake_mode():
        flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
        return
    scale_sets = [
        (sfq, sfk),
        (
            interleave_sf(_mutate_raw_byte(raw_q, 0, 0, 0, 0)),
            interleave_sf(_mutate_raw_byte(raw_k, 0, 0, 0, 0)),
        ),
    ]
    eager = [
        flash_attn_func(q, k, v, scales=BlockScales(sfq_i, sfk_i), return_lse=True)
        for sfq_i, sfk_i in scale_sets
    ]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captures = []
    for (sfq_i, sfk_i), (eager_i, eager_lse_i) in zip(scale_sets, eager):
        with torch.cuda.stream(stream):
            flash_attn_func(q, k, v, scales=BlockScales(sfq_i, sfk_i), return_lse=True)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            graphed, graphed_lse = flash_attn_func(
                q, k, v, scales=BlockScales(sfq_i, sfk_i), return_lse=True
            )
        torch.cuda.synchronize()
        captures.append((graph, graphed, graphed_lse, eager_i, eager_lse_i))
    for index in (0, 1, 0, 1, 1, 0):
        graph, graphed, graphed_lse, eager_i, eager_lse_i = captures[index]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(eager_i.view(torch.uint8), graphed.view(torch.uint8))
        assert torch.equal(eager_lse_i.view(torch.uint8), graphed_lse.view(torch.uint8))


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_sm120_rejects_native_pv():
    q, k, v, sfq, sfk, _, _ = _inputs(1, 128, 128, 2, 2, 128, seed=9)
    v8, sfv, _ = quantize_v_to_fp8_with_sf(v)
    with pytest.raises(NotImplementedError, match="Native MXFP8 PV requires SM100-family hardware"):
        flash_attn_func(q, k, v8, scales=BlockScales(sfq, sfk, sfv))


def _uniform_scale_inputs(batch, sq, sk, hq, hk, dim, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, sq, hq, dim, generator=generator, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, sk, hk, dim, generator=generator, device="cuda", dtype=torch.bfloat16)
    q8 = q.to(torch.float8_e4m3fn).contiguous()
    k8 = k.to(torch.float8_e4m3fn).contiguous()

    def uniform_sf(mn, heads):
        raw = torch.full(
            (batch, mn, heads, math.ceil(dim / 32)), 127, dtype=torch.uint8, device="cuda"
        ).view(torch.float8_e8m0fnu)
        return interleave_sf(raw)

    return q8, k8, uniform_sf(sq, hq), uniform_sf(sk, hk), q8.double(), k8.double()


def _one_hot_v(batch, sk, hk, dim):
    v = torch.zeros(batch, sk, hk, dim, device="cuda", dtype=torch.bfloat16)
    for key in range(sk):
        v[:, key, :, key % dim] = 1.0
    return v


def _last_only_v(batch, sk, hk, dim):
    v = torch.zeros(batch, sk, hk, dim, device="cuda", dtype=torch.bfloat16)
    v[:, -1, :, 0] = 1.0
    return v


@pytest.mark.parametrize("sk", [384, 385])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_one_hot_v_tail_tile(sk):
    """Compare one-hot V at seqlen_k 384 (no tail tile) and 385 (tail tile).

    Uniform Q/K scales isolate V masking / stale SMEM from scale routing. Full-row
    checks require five bit-identical repeats.
    """
    if is_fake_mode():
        q, k, v, sfq, sfk, _, _ = _inputs(1, 257, sk, 4, 2, 128, seed=90)
        flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
        return
    q, k, sfq, sfk, qd, kd = _uniform_scale_inputs(1, 257, sk, 4, 2, 128, seed=90)
    v = _one_hot_v(1, sk, 2, 128)
    expected, lse_ref, eager = _reference(qd, kd, v)
    first = None
    for _ in range(5):
        actual, lse = flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
        _check(actual, lse, expected, lse_ref, eager)
        if first is None:
            first = (actual, lse)
        else:
            assert torch.equal(actual.view(torch.uint8), first[0].view(torch.uint8))
            assert torch.equal(lse.view(torch.uint8), first[1].view(torch.uint8))


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_qk_sm120_last_valid_row_only_v():
    """Check that only the last valid key row carries V after a poison call.

    The poison call (V all 100) fills SMEM with a distinct value; a leak from a
    previous tile or CTA into the tail tile would appear in five repeats.
    """
    if is_fake_mode():
        q, k, v, sfq, sfk, _, _ = _inputs(1, 257, 385, 4, 2, 128, seed=91)
        flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
        return
    q, k, sfq, sfk, qd, kd = _uniform_scale_inputs(1, 257, 385, 4, 2, 128, seed=91)
    poison_v = torch.full((1, 385, 2, 128), 100.0, device="cuda", dtype=torch.bfloat16)
    flash_attn_func(q, k, poison_v, scales=BlockScales(sfq, sfk), return_lse=True)
    v = _last_only_v(1, 385, 2, 128)
    expected, lse_ref, eager = _reference(qd, kd, v)
    first = None
    for _ in range(5):
        actual, lse = flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
        _check(actual, lse, expected, lse_ref, eager)
        if first is None:
            first = (actual, lse)
        else:
            assert torch.equal(actual.view(torch.uint8), first[0].view(torch.uint8))
            assert torch.equal(lse.view(torch.uint8), first[1].view(torch.uint8))


@pytest.mark.parametrize("seqlen", [128, 256])
@pytest.mark.parametrize("hq,hk", [(24, 8), (32, 2)], ids=["gqa-24-8", "gqa-32-2"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mxfp8_sm120_oob_free_uniform_scales_control(seqlen, hq, hk):
    """Check constant-scale control on OOB-free shapes with distinct Q/K data."""
    if is_fake_mode():
        q, k, v, sfq, sfk, _, _ = _inputs(1, seqlen, seqlen, hq, hk, 128, seed=92)
        flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
        return
    q, k, sfq, sfk, qd, kd = _uniform_scale_inputs(1, seqlen, seqlen, hq, hk, 128, seed=92)
    v = torch.randn(
        1,
        seqlen,
        hk,
        128,
        generator=torch.Generator(device="cuda").manual_seed(93),
        device="cuda",
        dtype=torch.bfloat16,
    )
    actual, lse = flash_attn_func(q, k, v, scales=BlockScales(sfq, sfk), return_lse=True)
    expected, lse_ref, eager = _reference(qd, kd, v)
    _check(actual, lse, expected, lse_ref, eager)
