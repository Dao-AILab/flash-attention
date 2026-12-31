# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao, Siyu Wang, Shengbin Di, Yuxi Chi, Johnsonms, Linfeng Zheng, Haoyan Huang, Lanbo Li, Yun Zhong, Man Yuan, Minmin Sun, Yong Li, Wei Lin.

import math
import itertools
import os
import random
import re
import gc
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from unittest import mock

import pytest
import torch

from einops import rearrange, repeat

try:
    from flash_attn.layers.rotary import apply_rotary_emb
except ImportError:
    apply_rotary_emb = None

from decode_test_utils import require_swapab
from flash_attn.cute.cache_utils import JITCache
from flash_attn.cute.config import (
    FwdConfig,
    Sm100Registers,
    derive_fwd_config,
    select_fwd_config,
    with_clc_scheduler,
)
from flash_attn.cute.testing import (
    check_dsink_vs_ref,
    check_tensor_vs_ref,
    attention_ref,
    generate_qkv,
    generate_random_padding_mask,
    pad_input,
    unpad_input,
    maybe_fake_tensor_mode,
    is_fake_mode,
)
from flash_attn.cute.interface import (
    TensorwiseScales,
    flash_attn_func,
    flash_attn_varlen_func,
    _get_device_arch,
    get_scheduler_metadata,
    _bwd_preprocess,
    _bwd_postprocess_convert,
    _flash_attn_fwd,
    _flash_attn_fwd_combine,
    _flash_attn_bwd,
)

def retry_on_oom(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except torch.OutOfMemoryError as e:
            if "out of memory" in str(e).lower():
                if hasattr(_flash_attn_fwd, "compile_cache"):
                    JITCache.clear(_flash_attn_fwd.compile_cache)
                if hasattr(_flash_attn_bwd, "compile_cache"):
                    JITCache.clear(_flash_attn_bwd.compile_cache)
                gc.collect()
                torch.cuda.empty_cache()
                return func(*args, **kwargs)
            else:
                raise
    return wrapper


# torch FakeTensorMode would enable fast cutedsl kernel compilation without allocating the actual GPU memory or running the kernel
# When operating fake tensors, we cannot perform data-dependent operations (e.g., `tensor.max()`).
USE_FAKE_TENSOR = int(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", 0)) == 1
DISABLE_SPLIT = os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"
# Routes MLA-absorbed (qv) calls to the 1CTA kernel where it applies. Sparse (top-k) MLA
# goes to 1CTA for <= 64 heads (training: only with recompute-P); every other
# sparse case falls back to the 2CTA kernel, so the sparse tests run under either setting.
MLA_1CTA = os.environ.get("FLASH_ATTENTION_MLA_1CTA", "0") == "1"
# SplitKV is not supported on SM90 or SM120
IS_SM90 = torch.cuda.get_device_capability()[0] == 9
IS_SM100 = torch.cuda.get_device_capability()[0] == 10
IS_SM110 = torch.cuda.get_device_capability()[0] == 11
IS_SM120 = torch.cuda.get_device_capability()[0] == 12
TEST_BWD_ONLY = False
VERBOSE = True


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 SplitKV heuristic")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_auto_splits_more_tiles_than_sms(monkeypatch):
    """num_splits=0 asks for the heuristic; with more tiles than SMs it must pick one split."""
    # The standard kernel's heuristic; SwapAB decode would otherwise take this call.
    monkeypatch.setenv("FLASH_ATTENTION_SM100_BACKEND", "standard")
    torch.manual_seed(0)
    q = torch.randn(256, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(256, 2048, 16, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    out, _ = flash_attn_func(q, k, v, num_splits=0)
    ref, _ = flash_attn_func(q, k, v, num_splits=1)
    if is_fake_mode():
        return
    assert torch.equal(out, ref)


@contextmanager
def capture_selected_fwd_config():
    """Record the config that _flash_attn_fwd selects."""
    selected = {}

    def capture(inputs):
        selected["config"] = select_fwd_config(inputs)
        selected["inputs"] = inputs
        return selected["config"]

    with mock.patch("flash_attn.cute.interface.select_fwd_config", side_effect=capture):
        yield selected


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 CLC with 2CTA")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_clc_2cta_matches_default():
    """CLC must assign both CTAs of a cluster the same m block."""

    def clc_config(selected):
        """Force CLC onto the selected default 2CTA config."""
        config, inputs = selected["config"], selected["inputs"]
        assert config.use_2cta_instrs and not config.use_clc_scheduler
        return with_clc_scheduler(config, inputs, True)

    torch.manual_seed(0)
    # Dense Q and K use the non-varlen scheduler.
    q_dense = torch.randn(2, 512, 16, 128, device="cuda", dtype=torch.bfloat16)
    k_dense = torch.randn_like(q_dense)
    v_dense = torch.randn_like(q_dense)
    with capture_selected_fwd_config() as selected:
        dense_ref = _flash_attn_fwd(q_dense, k_dense, v_dense)[0]
    dense_out = _flash_attn_fwd(q_dense, k_dense, v_dense, config=clc_config(selected))[0]
    # Varlen K allows CLC with dense hd128 Q. 900 rows give 15 packed tiles per KV head,
    # leaving the last cluster half full.
    lens_k = [1500, 2600]
    q = torch.randn(2, 900, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(sum(lens_k), 4, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cu_seqlens_k = torch.tensor([0, lens_k[0], sum(lens_k)], device="cuda", dtype=torch.int32)
    kwargs = dict(cu_seqlens_k=cu_seqlens_k, max_seqlen_k=max(lens_k), pack_gqa=True)
    with capture_selected_fwd_config() as selected:
        ref = _flash_attn_fwd(q, k, v, **kwargs)[0]
    out = _flash_attn_fwd(q, k, v, config=clc_config(selected), **kwargs)[0]
    if is_fake_mode():
        return
    assert torch.equal(dense_out, dense_ref)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 CLC")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_clc_lpt_global_reorders_only():
    """lpt_global (NOTE [global LPT]) only reorders tiles: every row is written, bitwise as the
    per-section order writes it."""
    torch.manual_seed(0)
    # 3 x 12 heads give one full L2 section of 32 heads and a partial one; 288 tiles.
    q = torch.randn(3, 2048, 12, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    with capture_selected_fwd_config() as selected:
        _flash_attn_fwd(q, k, v, causal=True)
    config, inputs = selected["config"], selected["inputs"]
    # Default on BF16 hd128 causal CLC cells (sm_100 and sm_103 families) with enough SMs.
    if inputs.device_arch in (100, 103) and 288 <= 2.25 * inputs.num_sms:
        assert config.use_clc_scheduler and config.lpt_global
    config = derive_fwd_config(
        config, inputs, use_clc_scheduler=True, is_static_persistent=False, lpt_global=True
    )
    outs = []
    for lpt_global in (True, False):
        out = torch.full_like(q, float("nan"))
        lse = torch.full((3, 12, 2048), float("nan"), device="cuda", dtype=torch.float32)
        _flash_attn_fwd(
            q, k, v, causal=True, out=out, lse=lse, return_lse=True,
            config=replace(config, lpt_global=lpt_global),
        )
        outs.append((out, lse))
    if is_fake_mode():
        return
    (out, lse), (ref, ref_lse) = outs
    assert not out.isnan().any() and not lse.isnan().any()
    assert torch.equal(out, ref) and torch.equal(lse, ref_lse)


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 forward work tiles")
@pytest.mark.parametrize(
    "use_tma_o,qhead_per_kvhead",
    [(False, 1), (False, 3), (True, 1)],
    ids=["corr_epi", "corr_epi_packed_gqa", "tma_o"],
)
@pytest.mark.parametrize("policy", ["grid", "static_persistent", "clc"])
@pytest.mark.parametrize("q_stage", [1, 2])
@pytest.mark.parametrize("use_2cta", [False, True], ids=["1cta", "2cta"])
@pytest.mark.parametrize("causal", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_work_tiles_cover_q(
    causal, use_2cta, q_stage, policy, use_tma_o, qhead_per_kvhead
):
    """Each scheduling policy writes every valid Q row once (NOTE [SM100 forward work coordinates])."""
    if causal and (use_2cta or policy == "static_persistent"):
        pytest.skip("hd128 causal supports neither 2CTA nor static persistence")
    if use_2cta and qhead_per_kvhead == 3:
        pytest.skip("3-way packed GQA forces the correction epilogue but disables TMA Q")
    torch.manual_seed(0)
    # 1000 rows leave a partial last work tile; 4 * 32 heads give several waves of work tiles.
    # 3 packed Q heads per KV head do not divide tile_m, so packed rows straddle work tiles.
    batch, seqlen_q, seqlen_k, d = 4, 1000, 1024, 128
    nheads, nheads_kv = (24, 8) if qhead_per_kvhead == 3 else (32, 32)
    q = torch.randn(batch, seqlen_q, nheads, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seqlen_k, nheads_kv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    with capture_selected_fwd_config() as selected:
        _flash_attn_fwd(q, k, v, causal=causal)
    # derive_fwd_config re-derives the dependent fields for the forced choices.
    config = derive_fwd_config(
        selected["config"], selected["inputs"], tile_m=128, tile_n=128, q_stage=q_stage,
        pack_gqa=qhead_per_kvhead > 1, use_clc_scheduler=policy == "clc",
        is_static_persistent=policy == "static_persistent", use_tma_o=use_tma_o,
        use_s_ping_pong=False, num_splits=1, use_2cta_instrs=use_2cta,
    )
    # NaN sentinels expose rows that no CTA writes.
    out = torch.full_like(q, float("nan"))
    lse = torch.full((batch, nheads, seqlen_q), float("nan"), device="cuda", dtype=torch.float32)
    _flash_attn_fwd(q, k, v, causal=causal, out=out, lse=lse, return_lse=True, config=config)
    if is_fake_mode():
        return
    out_ref, _ = attention_ref(q, k, v, causal=causal)
    out_pt, _ = attention_ref(q, k, v, causal=causal, upcast=False, reorder_ops=True)
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    assert not out.isnan().any() and not lse.isnan().any()
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + fwd_atol
    kr = repeat(k, "b s h d -> b s (h g) d", g=qhead_per_kvhead)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), kr.float()) / math.sqrt(d)
    if causal:
        q_idx = torch.arange(seqlen_q, device="cuda")[:, None] + seqlen_k - seqlen_q
        scores.masked_fill_(torch.arange(seqlen_k, device="cuda")[None, :] > q_idx, float("-inf"))
    torch.testing.assert_close(lse, scores.logsumexp(dim=-1), atol=1e-3, rtol=1e-4)


@pytest.mark.skipif(not IS_SM120, reason="SM120-only SplitKV unsupported behavior")
@pytest.mark.parametrize("num_splits", [0, -1])
def test_flash_attn_sm120_num_splits(num_splits):
    q = torch.randn(1, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 16, 1, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 16, 1, 64, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, k, v)
    out_auto = flash_attn_func(q, k, v, num_splits=num_splits)
    torch.testing.assert_close(out_auto, out)
    with pytest.raises(ValueError, match="SM120 forward only supports num_splits=1"):
        flash_attn_func(q, k, v, num_splits=3)


@pytest.mark.skipif(not IS_SM120, reason="SM120-only fp16-accumulate backward")
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nheads_kv", [4, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize(
    ("dtype", "dout_scale"),
    [(torch.bfloat16, 1.0), (torch.bfloat16, 1e-7), (torch.float16, 1.0)],
    ids=["bf16-unit_do", "bf16-tiny_do", "fp16-unit_do"],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm120_bwd_fp16_acc(
    dtype, causal, nheads_kv, dout_scale, monkeypatch
):
    from flash_attn.cute import utils

    torch.manual_seed(0)
    q = torch.randn(2, 130, 4, 128, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(2, 130, nheads_kv, 128, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    out, _ = flash_attn_func(q, k, v, causal=causal)
    dout = torch.randn_like(out) * dout_scale
    try:
        monkeypatch.setenv("FLASH_ATTENTION_BWD_FP16_ACC", "0")
        utils._get_bwd_fp16_acc_override.cache_clear()
        grads_stock = torch.autograd.grad(out, (q, k, v), dout, retain_graph=True)

        monkeypatch.setenv("FLASH_ATTENTION_BWD_FP16_ACC", "1")
        utils._get_bwd_fp16_acc_override.cache_clear()
        grads = torch.autograd.grad(out, (q, k, v), dout)
    finally:
        monkeypatch.delenv("FLASH_ATTENTION_BWD_FP16_ACC", raising=False)
        utils._get_bwd_fp16_acc_override.cache_clear()
    if is_fake_mode():
        return
    q_ref = q.detach().float().requires_grad_()
    k_ref = k.detach().float().requires_grad_()
    v_ref = v.detach().float().requires_grad_()
    out_ref = torch.nn.functional.scaled_dot_product_attention(
        q_ref.transpose(1, 2),
        k_ref.transpose(1, 2),
        v_ref.transpose(1, 2),
        is_causal=causal,
        enable_gqa=(nheads_kv != 4),
    ).transpose(1, 2)
    grads_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), dout.float())
    eps = torch.finfo(dtype).eps
    stock_mult = 2 if dtype == torch.bfloat16 else 4
    for g, g_stock, g_ref in zip(grads, grads_stock, grads_ref, strict=True):
        stock_err = (g_stock.float() - g_ref).abs().max().item()
        atol = 2 * eps * g_ref.abs().max().item()
        assert (g.float() - g_ref).abs().max().item() <= stock_mult * stock_err + atol


@pytest.mark.skipif(not IS_SM120, reason="SM120-only fp16-accumulate backward")
@pytest.mark.parametrize("with_dlse", [False, True], ids=["do", "do_dlse"])
@pytest.mark.parametrize("nheads_kv", [4, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm120_bwd_fp16_acc_block_scale(
    varlen, nheads_kv, with_dlse, monkeypatch
):
    """dO is scaled per m block of 64 query rows: its size here differs by row and by sequence
    (1 down to 1e-5), so a partial multiplied back by another block's scale shows. dLSE joins
    dPsum in dO's units and has to enter the scale: it is 1e3 times dO, and head 0 has no dO
    at all (a loss through LSE only)."""
    from flash_attn.cute import utils

    torch.manual_seed(0)
    dtype, nheads, d = torch.bfloat16, 4, 128
    lens_q, lens_k = (130, 64, 77), (100, 70, 90)
    if varlen:
        total_q, total_k = sum(lens_q), sum(lens_k)
        q = torch.randn(total_q, nheads, d, device="cuda", dtype=dtype, requires_grad=True)
        k = torch.randn(total_k, nheads_kv, d, device="cuda", dtype=dtype, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        cu_q, cu_k = (
            torch.tensor([0, *itertools.accumulate(lens)], device="cuda", dtype=torch.int32)
            for lens in (lens_q, lens_k)
        )
        out, lse = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            max_seqlen_q=max(lens_q), max_seqlen_k=max(lens_k), return_lse=True,
        )
        # one sequence each
        bounds = [
            (slice(sq, sq + lq), slice(sk, sk + lk))
            for sq, lq, sk, lk in zip(
                itertools.accumulate((0,) + lens_q), lens_q,
                itertools.accumulate((0,) + lens_k), lens_k,
            )
        ]
        row_scale = torch.cat(
            [10.0 ** (-seq - 3 * torch.arange(lq) / lq) for seq, lq in enumerate(lens_q)]
        ).to("cuda")
        dout = torch.randn_like(out) * row_scale[:, None, None]
        dlse = torch.randn_like(lse) * 1e3 * row_scale[None, :]
    else:
        batch, seqlen_q, seqlen_k = 2, 200, 130
        q = torch.randn(batch, seqlen_q, nheads, d, device="cuda", dtype=dtype, requires_grad=True)
        k = torch.randn(batch, seqlen_k, nheads_kv, d, device="cuda", dtype=dtype, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        out, lse = flash_attn_func(q, k, v, return_lse=True)
        row_scale = torch.stack(
            [10.0 ** (-2 * b - 3 * torch.arange(seqlen_q) / seqlen_q) for b in range(batch)]
        ).to("cuda")
        dout = torch.randn_like(out) * row_scale[:, :, None, None]
        dlse = torch.randn_like(lse) * 1e3 * row_scale[:, None, :]
    if with_dlse:
        dout[..., 0, :] = 0
    outputs, grad_outputs = ((out, lse), (dout, dlse)) if with_dlse else (out, dout)
    try:
        monkeypatch.setenv("FLASH_ATTENTION_BWD_FP16_ACC", "0")
        utils._get_bwd_fp16_acc_override.cache_clear()
        grads_stock = torch.autograd.grad(outputs, (q, k, v), grad_outputs, retain_graph=True)

        monkeypatch.setenv("FLASH_ATTENTION_BWD_FP16_ACC", "1")
        utils._get_bwd_fp16_acc_override.cache_clear()
        grads = torch.autograd.grad(outputs, (q, k, v), grad_outputs)
    finally:
        monkeypatch.delenv("FLASH_ATTENTION_BWD_FP16_ACC", raising=False)
        utils._get_bwd_fp16_acc_override.cache_clear()
    if is_fake_mode():
        return

    # fp32 reference, one sequence at a time
    q_ref, k_ref, v_ref = (t.detach().float().requires_grad_() for t in (q, k, v))
    k_rep, v_rep = (t.repeat_interleave(nheads // nheads_kv, dim=-2) for t in (k_ref, v_ref))
    if not varlen:
        bounds = [(b, b) for b in range(batch)]
    loss = 0.0
    for rows_q, rows_k in bounds:
        # (seqlen, nheads, d) -> (nheads, seqlen_q, seqlen_k)
        scores = torch.einsum("shd,thd->hst", q_ref[rows_q], k_rep[rows_k]) / math.sqrt(d)
        out_ref = torch.einsum("hst,thd->shd", scores.softmax(dim=-1), v_rep[rows_k])
        loss = loss + (out_ref * dout[rows_q].float()).sum()
        if with_dlse:
            dlse_seq = dlse[:, rows_q] if varlen else dlse[rows_q]
            loss = loss + (scores.logsumexp(dim=-1) * dlse_seq).sum()
    grads_ref = torch.autograd.grad(loss, (q_ref, k_ref, v_ref))
    eps = torch.finfo(dtype).eps
    for name, g, g_stock, g_ref in zip("qkv", grads, grads_stock, grads_ref, strict=True):
        assert torch.isfinite(g).all(), f"d{name} is not finite"
        stock_err = (g_stock.float() - g_ref).abs().max().item()
        atol = 2 * eps * g_ref.abs().max().item()
        err = (g.float() - g_ref).abs().max().item()
        assert err <= 2 * stock_err + atol, f"d{name}: {err=} against {stock_err=}"


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11] or USE_FAKE_TENSOR,
    reason="SM100/SM110 runtime layout-cache test",
)
def test_flash_attn_cache_separates_broadcast_layouts(monkeypatch):
    torch.manual_seed(0)
    q = torch.randn(1, 65, 4, 64, device="cuda", dtype=torch.bfloat16)
    k_base = torch.randn(1, 129, 1, 64, device="cuda", dtype=torch.bfloat16)
    v_base = torch.randn_like(k_base)
    layouts = (
        (k_base.expand(-1, -1, 4, -1), v_base.expand(-1, -1, 4, -1)),
        (
            torch.randn(1, 129, 4, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 129, 4, 64, device="cuda", dtype=torch.bfloat16),
        ),
    )
    cache = JITCache()
    monkeypatch.setattr(_flash_attn_fwd, "compile_cache", cache)
    for k, v in layouts:
        out = _flash_attn_fwd(q, k, v)[0]
        reference = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            k.float().transpose(1, 2),
            v.float().transpose(1, 2),
        ).transpose(1, 2)
        torch.testing.assert_close(out.float(), reference, atol=0.04, rtol=0.04)
    assert len(cache.cache) == 2


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11] or USE_FAKE_TENSOR,
    reason="SM100/SM110 runtime input-alignment test",
)
@pytest.mark.parametrize("layout", ["padded_stride", "unaligned_offset"])
def test_flash_attn_canonicalizes_unaligned_inputs(layout):
    torch.manual_seed(0)
    shape = (1, 65, 4, 64)
    if layout == "padded_stride":
        inputs = tuple(
            torch.randn(*shape[:-1], 65, device="cuda", dtype=torch.bfloat16)[..., :64]
            for _ in range(3)
        )
    else:
        inputs = tuple(
            torch.as_strided(
                torch.randn(math.prod(shape) + 1, device="cuda", dtype=torch.bfloat16),
                shape,
                (65 * 4 * 64, 4 * 64, 64, 1),
                1,
            )
            for _ in range(3)
        )

    q, k, v = (tensor.detach().requires_grad_() for tensor in inputs)
    q_ref, k_ref, v_ref = (
        tensor.detach().float().requires_grad_() for tensor in (q, k, v)
    )
    out, _ = flash_attn_func(q, k, v)
    reference = torch.nn.functional.scaled_dot_product_attention(
        q_ref.transpose(1, 2),
        k_ref.transpose(1, 2),
        v_ref.transpose(1, 2),
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), reference, atol=0.04, rtol=0.04)

    dout = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), dout)
    grads_ref = torch.autograd.grad(reference, (q_ref, k_ref, v_ref), dout.float())
    for grad, grad_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(grad.float(), grad_ref, atol=0.05, rtol=0.05)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11] or USE_FAKE_TENSOR,
    reason="SM100/SM110 runtime value-dimension shared-memory test",
)
def test_flash_attn_value_dim_larger_than_query_dim():
    torch.manual_seed(0)
    q = torch.randn(1, 129, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 769, 8, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 769, 8, 128, device="cuda", dtype=torch.bfloat16)

    out = _flash_attn_fwd(q, k, v)[0]
    reference = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), reference, atol=0.04, rtol=0.04)


def check_sm90_hdim_padding(
    d: int,
    seqlen_q: int = 257,
    seqlen_k: int = 513,
    mask: str = "causal",
    varlen: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    d_v: int = 128,
    nheads_kv: int = 4,
) -> None:
    """Check the public forward/backward path against FP64 and low-precision eager."""
    torch.manual_seed(0)
    q = torch.randn(2, seqlen_q, 4, d, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(
        2, seqlen_k, nheads_kv, d, device="cuda", dtype=dtype, requires_grad=True
    )
    v = torch.randn(
        2, seqlen_k, nheads_kv, d_v, device="cuda", dtype=dtype, requires_grad=True
    )
    causal = mask == "causal"
    window = (32, 16) if mask == "local" else (None, None)
    q_mask = k_mask = None
    if varlen:
        q_mask = (
            torch.arange(seqlen_q, device="cuda")[None, :]
            < torch.tensor([seqlen_q - 17, seqlen_q], device="cuda")[:, None]
        )
        k_mask = (
            torch.arange(seqlen_k, device="cuda")[None, :]
            < torch.tensor([seqlen_k - 23, seqlen_k], device="cuda")[:, None]
        )
        q_packed = torch.cat((q[0, : seqlen_q - 17], q[1]))
        k_packed = torch.cat((k[0, : seqlen_k - 23], k[1]))
        v_packed = torch.cat((v[0, : seqlen_k - 23], v[1]))
        out, _ = flash_attn_varlen_func(
            q_packed,
            k_packed,
            v_packed,
            cu_seqlens_q=torch.tensor(
                [0, seqlen_q - 17, 2 * seqlen_q - 17], device="cuda", dtype=torch.int32
            ),
            cu_seqlens_k=torch.tensor(
                [0, seqlen_k - 23, 2 * seqlen_k - 23], device="cuda", dtype=torch.int32
            ),
            max_seqlen_q=seqlen_q,
            max_seqlen_k=seqlen_k,
            causal=causal,
            window_size=window,
        )
    else:
        out, _ = flash_attn_func(q, k, v, causal=causal, window_size=window)
    dout = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), dout)
    if is_fake_mode():
        return

    q_ref, k_ref, v_ref = [x.detach().double().requires_grad_() for x in (q, k, v)]
    out_ref, _ = attention_ref(
        q_ref,
        k_ref,
        v_ref,
        q_mask,
        k_mask,
        causal=causal,
        window_size=window,
        upcast=False,
    )
    out_pt, _ = attention_ref(
        q,
        k,
        v,
        q_mask,
        k_mask,
        causal=causal,
        window_size=window,
        upcast=False,
        reorder_ops=True,
    )
    if varlen:
        out_ref = torch.cat((out_ref[0, : seqlen_q - 17], out_ref[1]))
        out_pt = torch.cat((out_pt[0, : seqlen_q - 17], out_pt[1]))
    grads_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), dout.double())
    grads_pt = torch.autograd.grad(out_pt, (q, k, v), dout)
    for name, actual, reference, eager in zip(
        ("out", "dq", "dk", "dv"),
        (out, *grads),
        (out_ref, *grads_ref),
        (out_pt, *grads_pt),
    ):
        assert actual.isfinite().all(), name
        error = (actual.double() - reference).abs()
        eager_error = (eager.double() - reference).abs()
        # Follow the attention tests' 2x eager-error allowance, including output rounding.
        rounding = 2 * torch.finfo(dtype).eps * reference.abs()
        check_tensor_vs_ref(
            name, actual.double(), reference, eager.double(), atol=rounding.max().item()
        )
        assert error.mean() <= 2 * eager_error.mean() + rounding.mean(), name


@pytest.mark.skipif(not IS_SM90, reason="SM90 backward padding regression")
@pytest.mark.parametrize("d", [136, 144, 152, 160, 168, 176, 184, 192, 200, 224, 240])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(113, 211), (257, 513)])
@pytest.mark.parametrize("mask", ["dense", "causal", "local"])
@pytest.mark.parametrize("varlen", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm90_hdim_padding(d, seqlen_q, seqlen_k, mask, varlen):
    check_sm90_hdim_padding(d, seqlen_q, seqlen_k, mask, varlen)


@pytest.mark.skipif(not IS_SM90, reason="SM90 backward padding regression")
@pytest.mark.parametrize("d", [160, 192, 224])
@pytest.mark.parametrize("mask", ["dense", "causal"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm90_hdim_padding_gqa(d, mask):
    """GQA goes through the fp32 dK/dV accumulators and the swapped-layout postprocess."""
    check_sm90_hdim_padding(d, mask=mask, d_v=d, nheads_kv=2)


@pytest.mark.skipif(not IS_SM90, reason="SM90 backward padding regression")
@pytest.mark.parametrize("d,d_v", [(144, 64), (160, 96)])
@pytest.mark.parametrize("varlen", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm90_hdim_padding_value_dim(d, d_v, varlen):
    check_sm90_hdim_padding(d, varlen=varlen, d_v=d_v)


@pytest.mark.skipif(not IS_SM90, reason="SM90 backward padding regression")
@pytest.mark.parametrize(
    "d_first,d_second",
    [(144, 160), (160, 144), (144, 176), (176, 144), (128, 144), (144, 192)],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm90_hdim_padding_reuse(d_first, d_second):
    """Dimensions sharing padded storage must remain correct back-to-back."""
    check_sm90_hdim_padding(d_first)
    check_sm90_hdim_padding(d_second)


@pytest.mark.skipif(not IS_SM90, reason="SM90 backward padding regression")
@pytest.mark.parametrize("d", [144, 176])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm90_hdim_padding_fp16(d):
    check_sm90_hdim_padding(d, dtype=torch.float16)


@pytest.mark.parametrize("head_dim", [72, 104])
@pytest.mark.parametrize("causal", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_varlen_backward_non_aligned_head_dim(head_dim, causal):
    torch.manual_seed(0)
    device = "cuda"
    dtype = torch.bfloat16
    seqlens = [97, 128]
    total_seqlen = sum(seqlens)
    nheads = 4
    cu_seqlens = torch.tensor(
        [0, seqlens[0], total_seqlen], device=device, dtype=torch.int32
    )

    q = torch.randn(
        total_seqlen, nheads, head_dim, device=device, dtype=dtype, requires_grad=True
    )
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    out, _ = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max(seqlens),
        max_seqlen_k=max(seqlens),
        causal=causal,
    )
    dout = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), dout)

    if is_fake_mode():
        return

    q_ref = q.detach().float().requires_grad_()
    k_ref = k.detach().float().requires_grad_()
    v_ref = v.detach().float().requires_grad_()
    out_ref_chunks = []
    offset = 0
    for seqlen in seqlens:
        seq_slice = slice(offset, offset + seqlen)
        out_ref = torch.nn.functional.scaled_dot_product_attention(
            q_ref[seq_slice].transpose(0, 1).unsqueeze(0),
            k_ref[seq_slice].transpose(0, 1).unsqueeze(0),
            v_ref[seq_slice].transpose(0, 1).unsqueeze(0),
            dropout_p=0.0,
            is_causal=causal,
        )
        out_ref_chunks.append(out_ref.squeeze(0).transpose(0, 1))
        offset += seqlen
    out_ref = torch.cat(out_ref_chunks, dim=0)
    grads_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), dout.float())

    torch.testing.assert_close(out.float(), out_ref, atol=0.04, rtol=0.04)
    for grad, grad_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(grad.float(), grad_ref, atol=0.05, rtol=0.05)


@pytest.mark.skipif(
    not (IS_SM100 or IS_SM110), reason="SM100/SM110 backward value-dimension regression"
)
@pytest.mark.parametrize(
    "d,dv", [(56, 80), (112, 72), (112, 80), (64, 96), (96, 64), (72, 80), (48, 16), (128, 64)],
    ids=["d56-dv80", "d112-dv72", "d112-dv80", "d64-dv96", "d96-dv64", "d72-dv80", "d48-dv16", "d128-dv64"],
)
@pytest.mark.parametrize("nheads_kv", [2, 6], ids=["gqa", "mha"])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_backward_value_dim(d, dv, nheads_kv, varlen, dtype):
    """Different Q/K and V widths must preserve every dK/dV column."""
    torch.manual_seed(0)
    q = torch.randn(2, 17, 6, d, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(2, 29, nheads_kv, d, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(2, 29, nheads_kv, dv, device="cuda", dtype=dtype, requires_grad=True)
    q_mask = k_mask = None
    if varlen:
        q_mask = torch.arange(17, device="cuda")[None, :] < torch.tensor(
            [11, 17], device="cuda"
        )[:, None]
        k_mask = torch.arange(29, device="cuda")[None, :] < torch.tensor(
            [19, 29], device="cuda"
        )[:, None]
        out, _ = flash_attn_varlen_func(
            torch.cat((q[0, :11], q[1])),
            torch.cat((k[0, :19], k[1])),
            torch.cat((v[0, :19], v[1])),
            cu_seqlens_q=torch.tensor([0, 11, 28], device="cuda", dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 19, 48], device="cuda", dtype=torch.int32),
            max_seqlen_q=17,
            max_seqlen_k=29,
            causal=True,
        )
    else:
        out, _ = flash_attn_func(q, k, v, causal=True)
    dout = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), dout)
    if is_fake_mode():
        return

    q_ref, k_ref, v_ref = [x.detach().float().requires_grad_() for x in (q, k, v)]
    out_ref, _ = attention_ref(q_ref, k_ref, v_ref, q_mask, k_mask, causal=True)
    out_pt, _ = attention_ref(
        q, k, v, q_mask, k_mask, causal=True, upcast=False, reorder_ops=True
    )
    if varlen:
        out_ref = torch.cat((out_ref[0, :11], out_ref[1]))
        out_pt = torch.cat((out_pt[0, :11], out_pt[1]))
    grads_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), dout.float())
    grads_pt = torch.autograd.grad(out_pt, (q, k, v), dout)
    for name, actual, reference, baseline in zip(
        ("out", "dQ", "dK", "dV"),
        (out, *grads),
        (out_ref, *grads_ref),
        (out_pt, *grads_pt),
    ):
        assert actual.isfinite().all(), name
        check_tensor_vs_ref(name, actual, reference, baseline)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11] or USE_FAKE_TENSOR,
    reason="SM100/SM110 runtime paged-KV tail-loading test",
)
def test_flash_attn_paged_non_tma_partial_loader_tile():
    torch.manual_seed(0)
    seqlen_q, seqlen_k, page_size, num_heads, head_dim = 65, 257, 16, 4, 64
    pages_per_sequence = math.ceil(seqlen_k / page_size)
    num_pages = pages_per_sequence + 3
    page_ids = torch.randperm(num_pages, device="cuda")[:pages_per_sequence]
    page_table = page_ids.to(torch.int32).unsqueeze(0)
    q = torch.randn(1, seqlen_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(num_pages, page_size, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)

    out = _flash_attn_fwd(
        q,
        k,
        v,
        seqused_k=torch.tensor([seqlen_k], device="cuda", dtype=torch.int32),
        page_table=page_table,
        tile_mn=(128, 192),
    )[0]
    k_ref = k[page_ids].reshape(-1, num_heads, head_dim)[:seqlen_k]
    v_ref = v[page_ids].reshape(-1, num_heads, head_dim)[:seqlen_k]
    reference = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k_ref.float().transpose(0, 1).unsqueeze(0),
        v_ref.float().transpose(0, 1).unsqueeze(0),
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), reference, atol=0.04, rtol=0.04)


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 runtime SplitKV")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_forced_split_config_reuses_specializations():
    """Exact split counts must not enter the compile key."""
    torch.manual_seed(0)
    q = torch.randn(1, 128, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2048, 8, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    config_2 = FwdConfig(
        device_capacity=torch.cuda.get_device_capability()[0],
        tile_m=128,
        tile_n=128,
        mma_pv_is_rs=False,
        intra_wg_overlap=False,
        q_stage=1,
        pack_gqa=False,
        use_clc_scheduler=False,
        is_static_persistent=False,
        use_tma_o=True,
        use_s_ping_pong=False,
        num_splits=2,
        use_2cta_instrs=False,
        registers=Sm100Registers(softmax=200, correction=64, other=48),
        ex2_emu_freq=0,
        ex2_emu_start_frg=0,
        overlap_sO_sQ=False,
        kv_stage=11,
        sm_stats_cross_stage=False,
    )
    out_2 = _flash_attn_fwd(q, k, v, config=config_2)[0]
    main_keys = set(_flash_attn_fwd.compile_cache.cache)
    combine_keys = set(_flash_attn_fwd_combine.compile_cache.cache)
    out_4 = _flash_attn_fwd(q, k, v, config=replace(config_2, num_splits=4))[0]
    assert set(_flash_attn_fwd.compile_cache.cache) == main_keys
    assert set(_flash_attn_fwd_combine.compile_cache.cache) == combine_keys
    if is_fake_mode():
        return
    reference = attention_ref(q, k, v)[0].float()
    torch.testing.assert_close(out_2.float(), reference, atol=0.04, rtol=0.04)
    torch.testing.assert_close(out_4.float(), reference, atol=0.04, rtol=0.04)


@pytest.mark.parametrize(
    "arch,varlen,batch,seqlen_q,seqlen_k,nheads,nheads_kv,causal,expected",
    [
        # GB300 tuning (#2738): packed high-head varlen and dense causal short-K use CLC.
        pytest.param(103, True, 3, 1366, 1366, 24, 6, True,
                     {"pack_gqa": True, "use_clc_scheduler": True}, id="sm103-varlen-high-head-clc"),
        pytest.param(103, False, 32, 17, 640, 24, 6, True,
                     {"pack_gqa": True, "use_clc_scheduler": True}, id="sm103-dense-short-k-clc"),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_tuned_default_config_matches_reference(
    arch, varlen, batch, seqlen_q, seqlen_k, nheads, nheads_kv, causal, expected
):
    if _get_device_arch() != arch:
        pytest.skip(f"tuned rule targets sm_{arch}")
    torch.manual_seed(0)
    q = torch.randn(batch, seqlen_q, nheads, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seqlen_k, nheads_kv, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q_in, k_in, v_in, kwargs = q, k, v, {}
    if varlen:
        assert seqlen_q == seqlen_k
        cu_seqlens = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * seqlen_q
        q_in, k_in, v_in = (t.flatten(0, 1) for t in (q, k, v))
        kwargs = dict(
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens, max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_k
        )
    with capture_selected_fwd_config() as selected:
        out = _flash_attn_fwd(q_in, k_in, v_in, causal=causal, **kwargs)[0]
    assert {name: getattr(selected["config"], name) for name in expected} == expected
    if is_fake_mode():
        return
    reference = attention_ref(q, k, v, causal=causal)[0].float()
    torch.testing.assert_close(out.view(reference.shape).float(), reference, atol=0.04, rtol=0.04)


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 explicit config metadata test")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_explicit_config_scheduler_metadata(monkeypatch):
    """Explicit configs reject caller scheduler_metadata unless it is disabled."""
    # The hd256 varlen 2CTA config is the case under test; CUDA 12 and FA_DISABLE_2CTA=1 turn 2CTA off.
    monkeypatch.setattr("flash_attn.cute.utils._get_disable_2cta_default", lambda is_fwd=False: False)
    lengths = [300, 300]
    q = torch.randn(sum(lengths), 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    cu_seqlens = torch.tensor([0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32)
    varlen = dict(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max(lengths),
        max_seqlen_k=max(lengths),
    )
    with capture_selected_fwd_config() as selected:
        out = _flash_attn_fwd(q, k, v, **varlen)[0]
    config = selected["config"]
    # Active caller metadata excludes hd256 varlen 2CTA; disabled metadata must not.
    assert config.use_2cta_instrs
    metadata = get_scheduler_metadata(nheads=8, nheads_kv=8, headdim=256, num_splits=1, **varlen)
    with pytest.raises(ValueError, match="cannot reuse caller-built scheduler_metadata"):
        _flash_attn_fwd(q, k, v, scheduler_metadata=metadata, config=config, **varlen)
    out_disabled = _flash_attn_fwd(
        q, k, v, scheduler_metadata=metadata, disable_scheduler_metadata=True, config=config, **varlen
    )[0]
    if is_fake_mode():
        return
    assert torch.equal(out_disabled, out)


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 varlen scheduler metadata test")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_scheduler_metadata_semaphore_follows_selected_scheduler():
    """Varlen MHA selects the dynamic persistent scheduler, so its metadata has the semaphore."""
    cu_seqlens = torch.tensor([0, 300, 500], device="cuda", dtype=torch.int32)
    metadata = get_scheduler_metadata(
        nheads=4,
        nheads_kv=4,
        headdim=128,
        num_splits=1,
        causal=True,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=300,
        max_seqlen_k=300,
    )
    assert metadata.tile_count_semaphore is not None


# @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mha"])
@pytest.mark.parametrize("has_learnable_sink", [False, True])
# @pytest.mark.parametrize("has_learnable_sink", [False])
# @pytest.mark.parametrize("has_qv", [False, True])
@pytest.mark.parametrize("has_qv", [False])
@pytest.mark.parametrize("deterministic", [False, True])
# @pytest.mark.parametrize("deterministic", [False])
@pytest.mark.parametrize("softcap", [0.0, 15.0])
# @pytest.mark.parametrize("softcap", [0.0])
@pytest.mark.parametrize("local_enum", [0, 1, 2, 3])
# @pytest.mark.parametrize("local_enum", [0])
@pytest.mark.parametrize("causal", [False, True])
# @pytest.mark.parametrize("causal", [False])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128, 160, 192, 256])
# @pytest.mark.parametrize('d', [32, 64, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [56, 80])
# @pytest.mark.parametrize("d", [64, 128, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128])
# @pytest.mark.parametrize("d", [64, 96, 128, 192])
# @pytest.mark.parametrize("d", [128, 192])
@pytest.mark.parametrize("d", [64, 96, 128, 192, 256])
# @pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 1),
        (3, 3),
        (64, 32),
        (64, 128),
        (64, 1),  # SM100 hd256 2CTA test case
        (128, 128),
        (128, 192),
        (256, 256),
        (255, 256),  # SM100 hd256 2CTA test case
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
        (2048, 2048),
        (4096, 4096),
        (4224, 4224),
    ],
)
# @pytest.mark.parametrize('seqlen_q,seqlen_k', [(128, 128)])
@retry_on_oom
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_output(
    seqlen_q,
    seqlen_k,
    d,
    causal,
    local_enum,
    softcap,
    deterministic,
    has_qv,
    has_learnable_sink,
    mha_type,
    dtype,
):
    local = local_enum > 0
    if local and causal:
        pytest.skip()
    if has_qv and d != 64:
        pytest.skip()
    if has_qv and local:
        pytest.xfail("has_qv: local not supported yet")
    device = "cuda"
    # set seed
    seed = 0
    random.seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    batch_size = 9 if seqlen_k <= 2048 else 2
    # batch_size = 2
    nheads = 6 if not has_qv else 128
    # nheads = 1
    if not has_qv:
        nheads_kv = nheads if mha_type == "mha" else (3 if mha_type == "gqa" else 1)
    else:
        nheads_kv = nheads if mha_type == "mha" else (8 if mha_type == "gqa" else 1)
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    # dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    dv_vals = [128] if d == 192 else ([d] if d != 128 else [64, d])
    if dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    if has_qv:
        assert d == 64
        dv_vals = [512]
    # attention_chunk_vals = [torch.randint(1, seqlen_k * 2, (1,)).item(), 0]
    attention_chunk_vals = [0]
    for dv, attention_chunk in itertools.product(dv_vals, attention_chunk_vals):
        q_ref = torch.randn(
            batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref
        )
        if softcap > 0.0:
            # Ensure the values of qk are at least within softcap range.
            q_ref = q_ref * softcap / 4
        q_ref = q_ref.to(dtype).to(dtype_ref).requires_grad_()
        k_ref = (
            torch.randn(
                batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
            .requires_grad_()
        )
        v_ref = (
            torch.randn(
                batch_size, seqlen_k, nheads_kv, dv, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
            .requires_grad_()
        )
        if has_qv:
            qv_ref = (
                torch.randn(
                    batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
        else:
            qv_ref = None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (
            (None, None) if not local else tuple(random.randrange(0, seqlen_k) for _ in range(2))
        )
        if local_enum == 2:
            window_size = (None, -window_size[1])
        elif local_enum == 3:
            window_size = (-window_size[0], None)
        # The API gets the raw tuple (a -1 side means unbounded to the interface); the reference
        # takes sides literally, so it gets -1 as None.
        window_size_ref = tuple(None if w == -1 else w for w in window_size)
        if local:
            print("window size = ", window_size)
        # window_size = (-1, -1) if not local else (16, 0)
        if has_learnable_sink:
            learnable_sink_base = torch.randn(nheads, dtype=dtype, device=device)
            learnable_sink_ref = learnable_sink_base.detach().clone().requires_grad_()
            learnable_sink = learnable_sink_base.detach().clone().requires_grad_()
        else:
            learnable_sink_ref = None
            learnable_sink = None
        # flash_attn_func runs without scales here (the kernel then uses descale=1),
        # so attention_ref must not apply descales either. Descale plumbing is
        # exercised by test_flash_attn_fp8_partial_descales.
        q_descale, k_descale, v_descale = None, None, None
        # FP8 is forward-only: the interface rejects fp8 inputs with requires_grad,
        # and the grad checks below are dtype-gated anyway.
        q, k, v = [
            x.detach().to(dtype).requires_grad_(dtype != torch.float8_e4m3fn)
            for x in (q_ref, k_ref, v_ref)
        ]
        qv = qv_ref.detach().to(dtype).requires_grad_() if has_qv else None
        out_ref, attn_ref = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            None,
            None,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size_ref,
            attention_chunk=attention_chunk,
            learnable_sink=learnable_sink_ref,
            softcap=softcap,
        )
        out_pt, attn_pt = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            None,
            None,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size_ref,
            attention_chunk=attention_chunk,
            learnable_sink=learnable_sink_ref,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )

        # k_extended = repeat(k_ref, "b s h d -> b s (h k) d", k=nheads // nheads_kv)
        # qk = torch.einsum('bshd,bthd->bhst', q_ref, k_extended).float()
        # # if qv is not None:
        # #     qk += torch.einsum('bshd,bthd->bhst', qv_ref, v_ref).float()
        # m = qk.amax(-1, keepdim=True)
        # s_tmp = torch.exp((qk - m) / math.sqrt(d))
        # exp_sum = s_tmp.sum(-1)
        # # qk = torch.einsum('bthd,bshd->bhts', q_ref.float() / math.sqrt(d), k_ref.float())
        # # lse_ref = torch.logsumexp(qk, dim=-1)

        # Numerical error if we just do any arithmetic on out_ref
        if not is_fake_mode():
            fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
            rtol = 2 if softcap == 0.0 else 3

            print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
            print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
        # num_splits_vals = [1, 3]
        pack_gqa_vals = [True] if has_qv else [False, True, None] if not TEST_BWD_ONLY else [False]
        # SplitKV is not supported for hdim >= 192, except hd256 on SM100
        # pack_gqa_vals = [False]
        split_hdim_ok = d < 192 or (IS_SM100 and d == 256 and dv == 256)
        num_splits_vals = [1, 3] if split_hdim_ok and not DISABLE_SPLIT and not TEST_BWD_ONLY and not has_qv else [1]
        for pack_gqa, num_splits in itertools.product(pack_gqa_vals, num_splits_vals):
            # SplitKV not supported on SM90/SM120 - skip this iteration
            if (IS_SM90 or IS_SM120) and num_splits > 1:
                continue
            if IS_SM100 and (d >= 192 and dv >= 192) and not (d == 256 and dv == 256):
                continue
            out, lse = flash_attn_func(
                q,
                k,
                v,
                qv=qv,
                causal=causal,
                # scales=TensorwiseScales(q_descale, k_descale, v_descale),
                window_size=window_size,
                # attention_chunk=attention_chunk,
                softcap=softcap,
                learnable_sink=learnable_sink,
                pack_gqa=pack_gqa,
                num_splits=num_splits,
                deterministic=deterministic,
            )
            if is_fake_mode():
                # no more flash_attn cutedsl calls for the rest of the loop
                # skip data-dependent postprocessing
                continue
            print(f"Output max diff: {(out - out_ref).abs().max().item()}")
            print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
            # if not causal:
            #     print(f"LSE max diff: {(lse - lse_ref).abs().max().item()}")
            # breakpoint()

            # Check that FlashAttention's numerical error is at most twice the numerical error
            # of a Pytorch implementation.
            assert (out - out_ref).abs().max().item() <= rtol * (
                out_pt - out_ref
            ).abs().max().item() + fwd_atol

        if (
            dtype != torch.float8_e4m3fn
            and not has_qv
            and not dv > 256
            and not attention_chunk != 0
            and (
                (dv == d and d <= 128)
                or (d == 192 and dv == 128)
                or (IS_SM100 and d == 256 and dv == 256)
            )
            # and False
            and not ((causal or local) and seqlen_k < seqlen_q)
        ):
            if d > 192 and IS_SM90:
                pytest.xfail("hdim > 192 backward: SM90 not supported yet")
            if d != dv and mha_type != "mha" and IS_SM90:
                pytest.xfail("SM90 GQA bwd currently requires headdim == headdim_v")
            g = torch.randn_like(out)
            # do_o = ((g.float() * out.float()).sum(-1)).transpose(1, 2)
            grad_tensors = (q, k, v, learnable_sink) if has_learnable_sink else (q, k, v)
            grads = torch.autograd.grad(out, grad_tensors, g)
            dq, dk, dv = grads[:3]
            dsink = grads[3] if has_learnable_sink else None
            if is_fake_mode():
                # no more flash_attn cutedsl calls for the rest of the loop
                # skip data-dependent postprocessing
                continue
            # print(f"dO_O max diff: {(softmax_d - do_o).abs().max().item()}")
            # assert (softmax_d - do_o).abs().max().item() <= 1e-5
            # assert dq_accum.abs().max().item() == 0.0

            # dS = torch.einsum('bthd,bshd->bhts', g.float(), v.float())
            # P = torch.softmax(qk, -1)
            # dP = P * (dS - do_o.transpose(1, 2).unsqueeze(1))
            # dQ = torch.einsum('bhts,bshd->bthd', dP, k.float())
            # dV = torch.einsum('bhts,bthd->bshd', P, g.float())
            # dK = torch.einsum('bhts,bthd->bshd', dP, q.float())
            # breakpoint()

            # dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
            grad_tensors_ref = (
                (q_ref, k_ref, v_ref, learnable_sink_ref)
                if has_learnable_sink
                else (q_ref, k_ref, v_ref)
            )
            grads_ref = torch.autograd.grad(out_ref, grad_tensors_ref, g)
            dq_ref, dk_ref, dv_ref = grads_ref[:3]
            dsink_ref = grads_ref[3] if has_learnable_sink else None
            grads_pt = torch.autograd.grad(out_pt, grad_tensors_ref, g)
            dq_pt, dk_pt, dv_pt = grads_pt[:3]
            dsink_pt = grads_pt[3] if has_learnable_sink else None
            print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
            print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
            print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
            print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
            print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
            print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
            print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
            print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
            print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
            print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
            print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
            print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")

            if VERBOSE:
                diff_dq = (dq - dq_ref).abs()
                max_idx = diff_dq.argmax()
                coords = torch.unravel_index(max_idx, diff_dq.shape)
                print(f"dQ max diff: {diff_dq.max().item()}")
                print(f"  at coordinates {tuple(c.item() for c in coords)}: dQ={dq[coords].item()}, dQ_ref={dq_ref[coords].item()}")

                diff_dk = (dk - dk_ref).abs()
                max_idx = diff_dk.argmax()
                coords = torch.unravel_index(max_idx, diff_dk.shape)
                print(f"dK max diff: {diff_dk.max().item()}")
                print(f"  at coordinates {tuple(c.item() for c in coords)}: dK={dk[coords].item()}, dK_ref={dk_ref[coords].item()}")

                diff_dv = (dv - dv_ref).abs()
                max_idx = diff_dv.argmax()
                coords = torch.unravel_index(max_idx, diff_dv.shape)
                print(f"dV max diff: {diff_dv.max().item()}")
                print(f"  at coordinates {tuple(c.item() for c in coords)}: dV={dv[coords].item()}, dV_ref={dv_ref[coords].item()}")

            # breakpoint()
            dq_atol = 2 * (dq_ref + 0.3 - 0.3 - dq_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dq - dq_ref).abs().max().item() <= rtol * (
                dq_pt - dq_ref
            ).abs().max().item() + dq_atol
            dk_atol = 2 * (dk_ref + 0.3 - 0.3 - dk_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dk - dk_ref).abs().max().item() <= rtol * (
                dk_pt - dk_ref
            ).abs().max().item() + dk_atol
            dv_atol = 2 * (dv_ref + 0.3 - 0.3 - dv_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dv - dv_ref).abs().max().item() <= rtol * (
                dv_pt - dv_ref
            ).abs().max().item() + dv_atol
            if has_learnable_sink:
                assert dsink.dtype == learnable_sink.dtype
                check_dsink_vs_ref(
                    dsink,
                    dsink_ref,
                    dsink_pt,
                    rtol=rtol,
                    atol=0 if softcap == 0 else 3e-4,
                )


@pytest.mark.skipif(
    not (IS_SM90 or IS_SM100 or IS_SM110),
    reason="Learnable sink backward requires SM90, SM100, or SM110",
)
@pytest.mark.parametrize(
    "sink_dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
@retry_on_oom
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_learnable_sink_backward_dtype(sink_dtype):
    torch.random.manual_seed(0)
    batch_size, seqlen, nheads, d = 9, 128, 6, 64
    device, dtype = "cuda", torch.bfloat16
    q, k, v = [
        torch.randn(
            batch_size,
            seqlen,
            nheads,
            d,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        for _ in range(3)
    ]
    sink_base = torch.randn(nheads, device=device, dtype=sink_dtype)
    sink_ref = sink_base.detach().clone().requires_grad_()
    sink = sink_base.detach().clone().requires_grad_()

    out_ref, _ = attention_ref(q, k, v, None, None, learnable_sink=sink_ref)
    out_pt, _ = attention_ref(
        q,
        k,
        v,
        None,
        None,
        learnable_sink=sink_ref,
        upcast=False,
        reorder_ops=True,
    )
    out, _ = flash_attn_func(q, k, v, learnable_sink=sink)
    dout = torch.randn_like(out)
    dsink = torch.autograd.grad(out, (q, k, v, sink), dout)[-1]
    if is_fake_mode():
        return

    dsink_ref = torch.autograd.grad(out_ref, sink_ref, dout)[0]
    dsink_pt = torch.autograd.grad(out_pt, sink_ref, dout)[0]
    assert dsink.dtype == sink_dtype
    check_dsink_vs_ref(dsink, dsink_ref, dsink_pt)


@pytest.mark.skipif(
    not (IS_SM90 or IS_SM100 or IS_SM110),
    reason="Learnable sink backward requires SM90, SM100, or SM110",
)
@pytest.mark.parametrize(
    "sink_dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
@retry_on_oom
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_varlen_learnable_sink_backward_with_lse(sink_dtype):
    torch.random.manual_seed(0)
    batch_size, seqlen_q, seqlen_k, nheads, d = 3, 5, 2, 2, 64
    device, dtype = "cuda", torch.bfloat16
    q_ref = torch.randn(
        batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True
    )
    k_ref, v_ref = [
        torch.randn(
            batch_size,
            seqlen_k,
            nheads,
            d,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        for _ in range(2)
    ]
    sink_ref = torch.randn(nheads, device=device, dtype=sink_dtype, requires_grad=True)
    q_lengths = torch.tensor([5, 3, 0], device=device)
    k_lengths = torch.tensor([2, 0, 1], device=device)
    q_mask = torch.arange(seqlen_q, device=device) < q_lengths[:, None]
    k_mask = torch.arange(seqlen_k, device=device) < k_lengths[:, None]
    q, indices_q, cu_seqlens_q, max_seqlen_q, _ = unpad_input(q_ref, q_mask)
    k, indices_k, cu_seqlens_k, max_seqlen_k, _ = unpad_input(k_ref, k_mask)
    v, *_ = unpad_input(v_ref, k_mask)
    q, k, v = [tensor.detach().requires_grad_() for tensor in (q, k, v)]
    sink = sink_ref.detach().requires_grad_()

    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=True,
        learnable_sink=sink,
        return_lse=True,
    )
    dout, dlse = torch.randn_like(out), torch.randn_like(lse)
    grads = torch.autograd.grad((out, lse), (q, k, v, sink), (dout, dlse))
    if is_fake_mode():
        return

    ref_args = (q_ref, k_ref, v_ref, q_mask, k_mask)
    out_ref, _, lse_ref = attention_ref(
        *ref_args, causal=True, learnable_sink=sink_ref, return_lse=True
    )
    out_pt, _, lse_pt = attention_ref(
        *ref_args,
        causal=True,
        learnable_sink=sink_ref,
        upcast=False,
        reorder_ops=True,
        return_lse=True,
    )
    dout_ref = pad_input(dout, indices_q, batch_size, seqlen_q)
    dlse_ref = pad_input(dlse.transpose(0, 1), indices_q, batch_size, seqlen_q).transpose(1, 2)
    grad_inputs_ref = (q_ref, k_ref, v_ref, sink_ref)
    grads_ref = torch.autograd.grad((out_ref, lse_ref), grad_inputs_ref, (dout_ref, dlse_ref))
    grads_pt = torch.autograd.grad((out_pt, lse_pt), grad_inputs_ref, (dout_ref, dlse_ref))
    grads = (
        pad_input(grads[0], indices_q, batch_size, seqlen_q),
        pad_input(grads[1], indices_k, batch_size, seqlen_k),
        pad_input(grads[2], indices_k, batch_size, seqlen_k),
        grads[3],
    )
    for name, grad, grad_ref, grad_pt in zip(
        ("dQ", "dK", "dV"), grads[:3], grads_ref[:3], grads_pt[:3]
    ):
        check_tensor_vs_ref(name, grad, grad_ref, grad_pt, rtol=3)
    dsink, dsink_ref, dsink_pt = grads[3], grads_ref[3], grads_pt[3]
    assert dsink.dtype == sink_dtype
    check_dsink_vs_ref(dsink, dsink_ref, dsink_pt, rtol=3)


# Regression test for #2591: SMEM overflow at small head_dims on SM100. The main
# test_flash_attn_output skips d < 64, but _validate_head_dims accepts head_dim >= 8
# for sm_100/110, so this path needs coverage. Trigger requires
# seqlen_q_packgqa > tile_m to push q_stage 1->2.
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [8, 16, 32])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 128), (2048, 2048)])
@retry_on_oom
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_small_head_dim(seqlen_q, seqlen_k, d, causal, dtype):
    device = "cuda"
    seed = 0
    random.seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    batch_size = 2
    nheads = 2
    nheads_kv = nheads
    dtype_ref = dtype
    q_ref = torch.randn(
        batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref
    ).requires_grad_()
    k_ref = torch.randn(
        batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype_ref
    ).requires_grad_()
    v_ref = torch.randn(
        batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype_ref
    ).requires_grad_()
    q, k, v = [x.detach().to(dtype).requires_grad_() for x in (q_ref, k_ref, v_ref)]
    out_ref, _ = attention_ref(q_ref, k_ref, v_ref, None, None, causal=causal)
    out_pt, _ = attention_ref(
        q_ref, k_ref, v_ref, None, None, causal=causal, upcast=False, reorder_ops=True
    )
    out, _ = flash_attn_func(q, k, v, causal=causal)
    if is_fake_mode():
        return
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    assert (out - out_ref).abs().max().item() <= 2 * (
        out_pt - out_ref
    ).abs().max().item() + fwd_atol


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "head_dim,head_dim_v",
    [(72, 64), (64, 72), (88, 88), (104, 104), (120, 120), (136, 136)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_pack_gqa_padded_head_dim(head_dim, head_dim_v, causal, dtype):
    if (IS_SM100 or IS_SM110) and head_dim == 136:
        pytest.skip("SM100/SM110 do not support head_dim=136")
    torch.manual_seed(0)
    batch_size, seqlen_q, seqlen_k = 1, 64, 64
    num_heads, num_heads_kv = 5, 1
    q = torch.randn(
        batch_size, seqlen_q, num_heads, head_dim, device="cuda", dtype=dtype
    )
    k = torch.randn(
        batch_size, seqlen_k, num_heads_kv, head_dim, device="cuda", dtype=dtype
    )
    v = torch.randn(
        batch_size, seqlen_k, num_heads_kv, head_dim_v, device="cuda", dtype=dtype
    )

    # GQA selects PackGQA by default, so cover the public default dispatch.
    out, _ = flash_attn_func(q, k, v, causal=causal)
    if is_fake_mode():
        return

    out_ref, _ = attention_ref(q, k, v, causal=causal)
    out_pt, _ = attention_ref(q, k, v, causal=causal, upcast=False, reorder_ops=True)
    check_tensor_vs_ref("out", out, out_ref, out_pt)


def test_flash_attn_varlen_pack_gqa_padded_head_dim():
    torch.manual_seed(0)
    q_lengths, k_lengths = (33, 64), (65, 64)
    num_heads, num_heads_kv = 5, 1
    head_dim, head_dim_v = 72, 72
    dtype = torch.bfloat16
    q = torch.randn(sum(q_lengths), num_heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(sum(k_lengths), num_heads_kv, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(sum(k_lengths), num_heads_kv, head_dim_v, device="cuda", dtype=dtype)
    cu_seqlens_q = torch.tensor(
        [0, q_lengths[0], sum(q_lengths)], device="cuda", dtype=torch.int32
    )
    cu_seqlens_k = torch.tensor(
        [0, k_lengths[0], sum(k_lengths)], device="cuda", dtype=torch.int32
    )

    out, _ = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(k_lengths),
    )

    references = []
    q_start = k_start = 0
    for q_length, k_length in zip(q_lengths, k_lengths):
        q_batch = q[q_start : q_start + q_length].unsqueeze(0)
        k_batch = k[k_start : k_start + k_length].unsqueeze(0)
        v_batch = v[k_start : k_start + k_length].unsqueeze(0)
        references.append(attention_ref(q_batch, k_batch, v_batch)[0].squeeze(0))
        q_start += q_length
        k_start += k_length
    reference = torch.cat(references)

    torch.testing.assert_close(out, reference, atol=0.025, rtol=0.025)


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_hd256_sm100_noncontiguous_transpose():
    if not IS_SM100:
        pytest.skip("SM100-specific hd256 layout regression test")

    torch.random.manual_seed(0)
    batch_size, seqlen, nheads, d = 2, 128, 4, 256
    dtype = torch.bfloat16
    q = torch.randn(batch_size, nheads, seqlen, d, device="cuda", dtype=dtype).transpose(1, 2)
    k = torch.randn(batch_size, nheads, seqlen, d, device="cuda", dtype=dtype).transpose(1, 2)
    v = torch.randn(batch_size, nheads, seqlen, d, device="cuda", dtype=dtype).transpose(1, 2)

    out, _ = flash_attn_func(q, k, v)
    out_contig, _ = flash_attn_func(q.contiguous(), k.contiguous(), v.contiguous())

    if is_fake_mode():
        return

    assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
    assert torch.equal(out, out_contig), (
        f"non-contiguous hd256 output differs from contiguous reference: "
        f"max diff = {(out - out_contig).abs().max().item()}"
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nheads,nheads_kv", [(4, 4), (8, 2)])
def test_flash_attn_hd256_sm100_deterministic_backward(causal, nheads, nheads_kv):
    """deterministic=True on the hd256 backward: gradients are bitwise equal across runs."""
    if not IS_SM100:
        pytest.skip("SM100-specific hd256 backward test")
    torch.random.manual_seed(0)
    seqlens = [1000, 77, 2048]
    cu_seqlens = torch.tensor([0, *itertools.accumulate(seqlens)], device="cuda", dtype=torch.int32)
    q = torch.randn(sum(seqlens), nheads, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(sum(seqlens), nheads_kv, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    dout = torch.randn_like(q)

    grads = []
    for _ in range(3):
        out, _ = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max(seqlens), max_seqlen_k=max(seqlens), causal=causal, deterministic=True,
        )
        grads.append(torch.autograd.grad(out, (q, k, v), dout))
    for run in grads[1:]:
        for grad, grad_first in zip(run, grads[0]):
            assert torch.equal(grad, grad_first)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("layout", ["padded", "transposed"])
@pytest.mark.parametrize("max_mode", ["int", "none", "cuda"])
@pytest.mark.parametrize("use_seqused_q", [False, True])
# num_splits=0 lets the heuristic choose.
@pytest.mark.parametrize("num_splits", [1, 3, 0])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_hd256_varlen_output_alignment(
    dtype, paged, layout, max_mode, use_seqused_q, num_splits
):
    """Preserve aligned strided outputs and guards across a nonzero packed-Q offset."""
    if not (IS_SM100 or IS_SM110):
        pytest.skip("SM100/SM110-specific hd256 output alignment test")
    torch.manual_seed(0)
    q_lengths, k_lengths = [129, 257], [257, 513]
    q_offsets, k_offsets = [0, 129, 386], [0, 257, 770]
    nheads, nheads_kv, d = 4, 2, 256
    q = torch.randn(q_offsets[-1], nheads, d, device="cuda", dtype=dtype)
    k = torch.randn(k_offsets[-1], nheads_kv, d, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    cu_q = torch.tensor(q_offsets, device="cuda", dtype=torch.int32)
    cu_k = torch.tensor(k_offsets, device="cuda", dtype=torch.int32)
    q_used = [65, 0] if use_seqused_q else q_lengths
    seqused_q = torch.tensor(q_used, device="cuda", dtype=torch.int32) if use_seqused_q else None
    page_table = seqused_k = None
    kernel_k, kernel_v = k, v
    if paged:
        page_size, pages_per_seq = 128, 5
        page_table = torch.randperm(10, device="cuda", dtype=torch.int32).reshape(2, 5)
        seqused_k = torch.tensor(k_lengths, device="cuda", dtype=torch.int32)
        kernel_k = torch.zeros(10, page_size, nheads_kv, d, device="cuda", dtype=dtype)
        kernel_v = torch.zeros_like(kernel_k)
        for b, length in enumerate(k_lengths):
            padding = (0, 0, 0, 0, 0, pages_per_seq * page_size - length)
            for source, cache in ((k, kernel_k), (v, kernel_v)):
                cache[page_table[b].long()] = torch.nn.functional.pad(
                    source[k_offsets[b]:k_offsets[b + 1]], padding
                ).reshape(pages_per_seq, page_size, nheads_kv, d)
        cu_k = None

    # Eight padding elements keep all strides 16-byte aligned without requiring
    # 128-byte alignment. The leading guard also tests a nonzero storage offset.
    shape = (q_offsets[-1], nheads, d + 8)
    if layout == "transposed":
        shape = (nheads, q_offsets[-1], d + 8)
    storage = torch.full((math.prod(shape) + 8,), 123.0, device="cuda", dtype=dtype)
    padded = storage[8:].view(shape)
    if layout == "transposed":
        padded = padded.transpose(0, 1)
    out = padded[..., :d]
    max_q = max_k = None
    if max_mode == "int":
        max_q, max_k = max(q_lengths), max(k_lengths)
    elif max_mode == "cuda":
        max_q = (cu_q[1:] - cu_q[:-1]).max()
        max_k = torch.tensor(k_lengths, device="cuda", dtype=torch.int32).max()
    result = _flash_attn_fwd(
        q, kernel_k, kernel_v, out=out,
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=max_q, max_seqlen_k=max_k,
        seqused_q=seqused_q, seqused_k=seqused_k, page_table=page_table, causal=True,
        num_splits=num_splits,
    )[0]
    if is_fake_mode():
        return

    assert result.data_ptr() == out.data_ptr()
    assert not out.is_contiguous()
    assert torch.equal(storage[:8], torch.full_like(storage[:8], 123.0))
    assert torch.equal(padded[..., d:], torch.full_like(padded[..., d:], 123.0))
    assert torch.isfinite(out).all()
    active_out = []
    for b, length in enumerate(q_used):
        unused = out[q_offsets[b] + length:q_offsets[b + 1]]
        assert torch.equal(unused, torch.full_like(unused, 123.0))
        active_out.append(out[q_offsets[b]:q_offsets[b] + length])
    actual = torch.cat(active_out)
    refs = {}
    for ref_dtype in (torch.float64, dtype):
        pieces = []
        for b, (sq, sk) in enumerate(zip(q_used, k_lengths)):
            mask = torch.arange(sk, device="cuda")[None, :] <= (
                torch.arange(sq, device="cuda")[:, None] + sk - sq
            )
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                pieces.append(torch.nn.functional.scaled_dot_product_attention(
                    q[q_offsets[b]:q_offsets[b] + sq].to(ref_dtype).transpose(0, 1),
                    k[k_offsets[b]:k_offsets[b + 1]].to(ref_dtype).transpose(0, 1),
                    v[k_offsets[b]:k_offsets[b + 1]].to(ref_dtype).transpose(0, 1),
                    attn_mask=mask, enable_gqa=True,
                ).transpose(0, 1))
        refs[ref_dtype] = torch.cat(pieces)
    check_tensor_vs_ref("out", actual, refs[torch.float64], refs[dtype], rtol=2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 129, 4, 256), (2, 1, 4, 256), (2, 129, 1, 256)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_hd256_output_singleton_strides(dtype, shape):
    """Accept arbitrary unused strides without assuming they are aligned."""
    if not (IS_SM100 or IS_SM110):
        pytest.skip("SM100/SM110-specific hd256 output alignment test")
    torch.manual_seed(0)
    q, k, v = [torch.randn(shape, device="cuda", dtype=dtype) for _ in range(3)]
    strides = tuple(1 if size == 1 else stride for size, stride in zip(shape, q.stride()))
    out = torch.empty_strided(shape, strides, device="cuda", dtype=dtype)
    assert out.is_contiguous()
    result = _flash_attn_fwd(q, k, v, out=out, causal=True)[0]
    if is_fake_mode():
        return
    assert result.data_ptr() == out.data_ptr()
    assert out.stride() == strides
    assert torch.isfinite(out).all()
    refs = {}
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for ref_dtype in (torch.float64, dtype):
            refs[ref_dtype] = torch.nn.functional.scaled_dot_product_attention(
                q.to(ref_dtype).transpose(1, 2),
                k.to(ref_dtype).transpose(1, 2),
                v.to(ref_dtype).transpose(1, 2),
                is_causal=True,
            ).transpose(1, 2)
    check_tensor_vs_ref("out", out, refs[torch.float64], refs[dtype], rtol=2)


# @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mha"])
# @pytest.mark.parametrize("has_learnable_sink", [False, True])
@pytest.mark.parametrize("has_learnable_sink", [False])
# @pytest.mark.parametrize("has_qv", [False, True])
@pytest.mark.parametrize("has_qv", [False])
@pytest.mark.parametrize("deterministic", [False, True])
# @pytest.mark.parametrize("deterministic", [False])
@pytest.mark.parametrize("softcap", [0.0, 15.0])
# @pytest.mark.parametrize("softcap", [0.0])
@pytest.mark.parametrize("local_enum", [0, 1, 2, 3])
# @pytest.mark.parametrize("local_enum", [0])
@pytest.mark.parametrize("causal", [False, True])
# @pytest.mark.parametrize("causal", [False])
# @pytest.mark.parametrize("add_unused_qkv", [False, True])
@pytest.mark.parametrize("add_unused_qkv", [False])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128, 160, 192, 256])
# @pytest.mark.parametrize('d', [32, 64, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [56, 80])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128])
# @pytest.mark.parametrize("d", [64, 96, 128])
# @pytest.mark.parametrize("d", [128, 192])
@pytest.mark.parametrize("d", [64, 128, 192, 256])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        # (1, 1),
        # (1, 3),
        # (2, 1),
        (511, 1),
        (3, 513),
        (64, 128),
        (128, 128),
        (256, 256),
        (113, 203),
        (128, 217),
        (113, 211),
        (108, 256),
        (256, 512),
        (307, 256),
        (640, 128),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
        # SM100 hd256 2CTA test cases
        (64, 1),
        (255, 256),
        (4096, 4096),
        (4224, 4224),
    ],
)
@pytest.mark.parametrize("varlen_mode", ["random", "third", "full"])
# @pytest.mark.parametrize("varlen_mode", ["full"])
@pytest.mark.parametrize(
    "zero_lengths_q, zero_lengths_k",
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
)
@pytest.mark.parametrize(
    "unpad_q, unpad_kv",
    [
        (True, True),
        (False, False),
        (True, False),
        (False, True),
    ],
)
@retry_on_oom
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_varlen_output(
    seqlen_q,
    seqlen_k,
    d,
    add_unused_qkv,
    causal,
    local_enum,
    softcap,
    deterministic,
    has_qv,
    has_learnable_sink,
    mha_type,
    dtype,
    varlen_mode,
    zero_lengths_q,
    zero_lengths_k,
    unpad_q,
    unpad_kv,
):
    local = local_enum > 0
    if local and causal:
        pytest.skip()
    if (
        causal or local
    ):  # Right now reference only supports causal attention with seqlen_k == seqlen_q
        seqlen_k = seqlen_q
    device = "cuda"
    # set seed
    seed = seqlen_q + seqlen_k + d + int(causal) * 2 + int(local)
    random.seed(seed)
    torch.random.manual_seed(seed)
    batch_size = 49 if seqlen_q <= 512 else 7
    nheads = 6
    # nheads = 1
    nheads_kv = nheads if mha_type == "mha" else (3 if mha_type == "gqa" else 1)
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    # dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    dv_vals = [128] if d == 192 else ([d] if d != 128 else [64, d])
    if d == 256:
        dv_vals = [256]  # (256, 256) is the only hd256 shape on SM100
    if dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    # attention_chunk_vals = [torch.randint(1, seqlen_k * 2, (1,)).item(), 0] if seqlen_q <= seqlen_k else [0]
    attention_chunk_vals = [0]
    for dv, attention_chunk in itertools.product(dv_vals, attention_chunk_vals):
        q_ref = torch.randn(
            batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref
        )
        if softcap > 0.0:
            # Ensure the values of qk are at least within softcap range.
            q_ref = (q_ref * softcap / 4).detach().requires_grad_()
        q_ref = q_ref.to(dtype).to(dtype_ref).requires_grad_()
        k_ref = (
            torch.randn(
                batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
            .requires_grad_()
        )
        v_ref = (
            torch.randn(
                batch_size, seqlen_k, nheads_kv, dv, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
            .requires_grad_()
        )
        if has_qv:
            qv_ref = (
                torch.randn(
                    batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
        else:
            qv_ref = None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (
            (None, None) if not local else tuple(random.randrange(0, seqlen_k) for _ in range(2))
        )
        if local_enum == 2:
            window_size = (None, window_size[1])
        elif local_enum == 3:
            window_size = (window_size[0], None)
        if local:
            print("window size = ", window_size)
        if has_learnable_sink:
            learnable_sink = torch.randn(nheads, dtype=torch.bfloat16, device=device)
        else:
            learnable_sink = None
        if dtype == torch.float8_e4m3fn:
            q_descale, k_descale, v_descale = [
                torch.rand(batch_size, nheads_kv, device=device, dtype=torch.float32)
                * 2
                for _ in range(3)
            ]
        else:
            q_descale, k_descale, v_descale = None, None, None
        q, k, v = [x.detach().requires_grad_() for x in (q_ref, k_ref, v_ref)]
        qv = qv_ref.detach() if has_qv else None
        query_padding_mask = generate_random_padding_mask(
            seqlen_q,
            batch_size,
            device,
            mode=varlen_mode,
            zero_lengths=zero_lengths_q,
        )
        key_padding_mask = generate_random_padding_mask(
            seqlen_k,
            batch_size,
            device,
            mode=varlen_mode,
            zero_lengths=zero_lengths_k,
        )
        def _gen_unused_masks(padding_mask, add_unused, max_seq_len, bs, device):
            if add_unused:
                another_mask = generate_random_padding_mask(max_seq_len, bs, device)
                attn_mask = torch.logical_and(padding_mask, another_mask)
                unused_mask = torch.logical_xor(
                    torch.logical_or(padding_mask, another_mask), attn_mask
                )
            else:
                attn_mask = padding_mask
                unused_mask = None
            return attn_mask, unused_mask

        query_padding_mask, query_unused_mask = _gen_unused_masks(
            query_padding_mask, add_unused_qkv, seqlen_q, batch_size, q.device
        )
        # query_padding_mask[:] = True
        # query_unused_mask = None
        key_padding_mask, key_unused_mask = _gen_unused_masks(
            key_padding_mask, add_unused_qkv, seqlen_k, batch_size, k.device
        )

        if causal or local:
            key_padding_mask = query_padding_mask

        (
            q_unpad,
            k_unpad,
            v_unpad,
            qv_unpad,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            q,
            k,
            v,
            qv,
            output_pad_fn,
            dq_pad_fn,
            dk_pad_fn,
        ) = generate_qkv(
            q,
            k,
            v,
            query_padding_mask,
            key_padding_mask,
            qv=qv,
            kvpacked=False,
            query_unused_mask=query_unused_mask,
            key_unused_mask=key_unused_mask,
        )
        if unpad_q:
            print("cu_seqlens_q = ", cu_seqlens_q)
        else:
            print("seqused_q = ", seqused_q)
        if unpad_kv:
            print("cu_seqlens_k = ", cu_seqlens_k)
        else:
            print("seqused_k = ", seqused_k)
        q_unpad, k_unpad, v_unpad = [
            x.detach().to(dtype).requires_grad_() for x in (q_unpad, k_unpad, v_unpad)
        ]

        out_ref, attn_ref = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            learnable_sink=learnable_sink,
            softcap=softcap,
        )
        out_pt, attn_pt = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            learnable_sink=learnable_sink,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )

        if not is_fake_mode():
            print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
            print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")

            if query_unused_mask is not None:
                q_zero_masking = rearrange(query_unused_mask, "b s -> b s 1 1")

            # Numerical error if we just do any arithmetic on out_ref
            fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
            rtol = 2 if softcap == 0.0 else 3

        pack_gqa_vals = [False, True, None] if not TEST_BWD_ONLY else [False]
        # pack_gqa_vals = [False]
        # num_splits_vals = [1, 3]
        # SplitKV is not supported for hdim >= 192, except hd256 on SM100
        split_hdim_ok = d < 192 or (IS_SM100 and d == 256 and dv == 256)
        num_splits_vals = [1, 3] if split_hdim_ok and not DISABLE_SPLIT and not TEST_BWD_ONLY else [1]
        precompute_metadata_vals = [False, True]
        for pack_gqa, num_splits, precompute_metadata in itertools.product(
            pack_gqa_vals, num_splits_vals, precompute_metadata_vals
        ):
            # SplitKV not supported on SM90/SM120 - skip this iteration
            if (IS_SM90 or IS_SM120) and num_splits > 1:
                continue
            if precompute_metadata and is_fake_mode():
                continue
            if precompute_metadata:
                scheduler_metadata = get_scheduler_metadata(
                    max_seqlen_q=seqlen_q,
                    max_seqlen_k=seqlen_k,
                    nheads=nheads,
                    nheads_kv=nheads_kv,
                    headdim=d,
                    headdim_v=dv,
                    num_splits=num_splits,
                    causal=causal,
                    cu_seqlens_q=cu_seqlens_q if unpad_q else None,
                    cu_seqlens_k=cu_seqlens_k if unpad_kv else None,
                    seqused_q=seqused_q if not unpad_q else None,
                    seqused_k=seqused_k if not unpad_kv else None,
                )
            else:
                scheduler_metadata = None
            # Repeat to exercise metadata reuse across calls.
            for _ in range(1 if not precompute_metadata else 2):
                out_unpad, lse = flash_attn_varlen_func(
                    q_unpad if unpad_q else q,
                    k_unpad if unpad_kv else k,
                    v_unpad if unpad_kv else v,
                    cu_seqlens_q=cu_seqlens_q if unpad_q else None,
                    cu_seqlens_k=cu_seqlens_k if unpad_kv else None,
                    max_seqlen_q=seqlen_q,
                    max_seqlen_k=seqlen_k,
                    seqused_q=seqused_q if not unpad_q else None,
                    seqused_k=seqused_k if not unpad_kv else None,
                    causal=causal,
                    # qv=qv_unpad,
                    # scales=TensorwiseScales(q_descale, k_descale, v_descale),
                    window_size=window_size,
                    # attention_chunk=attention_chunk,
                    learnable_sink=learnable_sink,
                    softcap=softcap,
                    scheduler_metadata=scheduler_metadata,
                    num_splits=num_splits,
                    pack_gqa=pack_gqa,
                    deterministic=deterministic,
                )
                out = output_pad_fn(out_unpad) if unpad_q else out_unpad
                if is_fake_mode():
                    # no more flash_attn cutedsl calls for the rest of the loop
                    # skip data-dependent postprocessing
                    continue
                if query_unused_mask is not None:
                    out.masked_fill_(q_zero_masking, 0.0)
                # When unpad_q=False with seqused_q, the kernel doesn't write positions
                # beyond seqused_q, so those contain uninitialized values. Mask them out
                # before comparing.
                out_cmp, out_ref_cmp, out_pt_cmp = out, out_ref, out_pt
                if not unpad_q and seqused_q is not None:
                    seqused_mask = torch.arange(seqlen_q, device=device)[None, :] < seqused_q[:, None]
                    seqused_mask = rearrange(seqused_mask, "b s -> b s 1 1")
                    out_cmp = out.clone().masked_fill_(~seqused_mask, 0.0)
                    out_ref_cmp = out_ref.clone().masked_fill_(~seqused_mask, 0.0)
                    out_pt_cmp = out_pt.clone().masked_fill_(~seqused_mask, 0.0)
                print(f"Output max diff: {(out_cmp - out_ref_cmp).abs().max().item()}")
                print(f"Output mean diff: {(out_cmp - out_ref_cmp).abs().mean().item()}")
                # if not causal:
                #     print(f"LSE max diff: {(lse - lse_ref).abs().max().item()}")
                # breakpoint()

                # Check that FlashAttention's numerical error is at most 3x the numerical error
                # of a Pytorch implementation.
                assert (out_cmp - out_ref_cmp).abs().max().item() <= rtol * (
                    out_pt_cmp - out_ref_cmp
                ).abs().max().item() + fwd_atol

        if (
            dtype != torch.float8_e4m3fn
            and not has_qv
            and not dv > 256
            and not attention_chunk != 0
            and (
                (dv == d and d <= 128)
                or (d == 192 and dv == 128)
                or (IS_SM100 and d == 256 and dv == 256)
            )
            and not has_learnable_sink
            # and False
        ):
            if d > 192 and IS_SM90:
                pytest.xfail("hdim > 192 backward: SM90 not supported yet")
            if d != dv and mha_type != "mha" and IS_SM90:
                pytest.xfail("SM90 GQA bwd currently requires headdim == headdim_v")
            g_unpad = torch.randn_like(out_unpad)
            # do_o = ((g_unpad.float() * out_unpad.float()).sum(-1)).transpose(-1, -2)
            # import flash_attn_3_cuda
            # dq_unpad, dk_unpad, dv_unpad, softmax_d, dq_accum, lse_log2 = flash_attn_3_cuda.bwd_varlen(
            #     g_unpad,
            #     q_unpad,
            #     k_unpad,
            #     v_unpad,
            #     out_unpad,
            #     lse,
            #     None,
            #     None,
            #     None,
            #     cu_seqlens_q,
            #     cu_seqlens_k,
            #     None, None,
            #     max_seqlen_q,
            #     max_seqlen_k,
            #     d ** (-0.5),
            #     causal,
            #     window_size[0], window_size[1],
            #     softcap,
            #     deterministic,
            #     0,  # sm_margin
            # )
            dq_unpad, dk_unpad, dv_unpad = torch.autograd.grad(
                out_unpad,
                (
                    q_unpad if unpad_q else q,
                    k_unpad if unpad_kv else k,
                    v_unpad if unpad_kv else v,
                ),
                g_unpad
            )
            if is_fake_mode():
                # no more flash_attn cutedsl calls for the rest of the loop
                # skip data-dependent postprocessing
                continue
            dq = dq_pad_fn(dq_unpad) if unpad_q else dq_unpad
            dk = dk_pad_fn(dk_unpad) if unpad_kv else dk_unpad
            dv = dk_pad_fn(dv_unpad) if unpad_kv else dv_unpad
            if key_unused_mask is not None:
                k_zero_masking = rearrange(key_unused_mask, "b s -> b s 1 1")
                dk.masked_fill_(k_zero_masking, 0.0)
                dv.masked_fill_(k_zero_masking, 0.0)
            if query_unused_mask is not None:
                dq.masked_fill_(q_zero_masking, 0.0)
            if not unpad_kv:
                dk.masked_fill_(rearrange(~key_padding_mask, "b s -> b s 1 1"), 0.0)
                dv.masked_fill_(rearrange(~key_padding_mask, "b s -> b s 1 1"), 0.0)
            if not unpad_q:
                dq.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
            # print(f"dO_O max diff: {(softmax_d - do_o).abs().max().item()}")
            # assert (softmax_d - do_o).abs().max().item() <= 1e-5
            # assert dq_accum.abs().max().item() == 0.0
            g = output_pad_fn(g_unpad) if unpad_q else g_unpad

            # qk = torch.einsum('bthd,bshd->bhts', q / (d ** 0.5), k).float()
            # qk = torch.masked_fill(qk, rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
            # dS = torch.einsum('bthd,bshd->bhts', g.float(), v.float())
            # P = torch.softmax(qk, -1)
            # dP = P * (dS - (g.float() * out.float()).sum(-1).transpose(1, 2).unsqueeze(-1))
            # dQ = torch.einsum('bhts,bshd->bthd', dP, k.float())
            # dV = torch.einsum('bhts,bthd->bshd', P, g.float())
            # dK = torch.einsum('bhts,bthd->bshd', dP, q.float())

            # dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
            dq_ref, dk_ref, dv_ref = torch.autograd.grad(
                out_ref, (q_ref, k_ref, v_ref), g
            )
            dq_pt, dk_pt, dv_pt = torch.autograd.grad(out_pt, (q_ref, k_ref, v_ref), g)
            print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
            print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
            print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
            print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
            print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
            print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
            print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
            print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
            print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
            print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
            print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
            print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")
            if VERBOSE:
                diff_dq = (dq - dq_ref).abs()
                max_idx = diff_dq.argmax()
                coords = torch.unravel_index(max_idx, diff_dq.shape)
                print(f"dQ max diff: {diff_dq.max().item()}")
                print(f"  at coordinates {tuple(c.item() for c in coords)}: dQ={dq[coords].item()}, dQ_ref={dq_ref[coords].item()}")

                diff_dk = (dk - dk_ref).abs()
                max_idx = diff_dk.argmax()
                coords = torch.unravel_index(max_idx, diff_dk.shape)
                print(f"dK max diff: {diff_dk.max().item()}")
                print(f"  at coordinates {tuple(c.item() for c in coords)}: dK={dk[coords].item()}, dK_ref={dk_ref[coords].item()}")

                diff_dv = (dv - dv_ref).abs()
                max_idx = diff_dv.argmax()
                coords = torch.unravel_index(max_idx, diff_dv.shape)
                print(f"dV max diff: {diff_dv.max().item()}")
                print(f"  at coordinates {tuple(c.item() for c in coords)}: dV={dv[coords].item()}, dV_ref={dv_ref[coords].item()}")
            # breakpoint()
            dq_atol = 2 * (dq_ref + 0.3 - 0.3 - dq_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dq - dq_ref).abs().max().item() <= rtol * (
                dq_pt - dq_ref
            ).abs().max().item() + dq_atol
            dk_atol = 2 * (dk_ref + 0.3 - 0.3 - dk_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dk - dk_ref).abs().max().item() <= rtol * (
                dk_pt - dk_ref
            ).abs().max().item() + dk_atol
            dv_atol = 2 * (dv_ref + 0.3 - 0.3 - dv_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dv - dv_ref).abs().max().item() <= rtol * (
                dv_pt - dv_ref
            ).abs().max().item() + dv_atol


@pytest.mark.parametrize(
    "cumsum_mode", ["jit_cumsum", "metadata_cumsum_only", "metadata_full"]
)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("qhead_per_kvhead", [1, 4])
@retry_on_oom
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_varlen_cumsum_metadata_paths(causal, cumsum_mode, qhead_per_kvhead):
    """Exercise the cu_total_m_blocks fast paths end-to-end.

    All modes use batch_size > BIN_BATCH_SEARCH_THRESH, since that is the only
    regime in which the binary-search hint is produced or consumed.

    - "jit_cumsum": no scheduler_metadata. Triggers the just-in-time host cumsum
      in _flash_attn_fwd and the hoisted Q/K cumsum in _flash_attn_bwd.
    - "metadata_cumsum_only": scheduler_metadata from get_scheduler_metadata
      with num_splits=1 — skips the FlashPrepareScheduler kernel and returns
      only cu_total_m_blocks. Fwd reads it from scheduler_metadata.
    - "metadata_full": scheduler_metadata with num_splits>1 (SM100 only).
      Runs the full prepare kernel.
    """
    if cumsum_mode == "metadata_full" and (IS_SM90 or DISABLE_SPLIT):
        pytest.skip("split-kv not yet implemented on SM90")
    device = "cuda"
    torch.manual_seed(0)
    random.seed(0)

    batch_size = 600
    seqlen_q = seqlen_k = 64
    nheads_kv = 4
    nheads = nheads_kv * qhead_per_kvhead
    d = dv = 128
    dtype = torch.bfloat16
    num_splits = 4 if cumsum_mode == "metadata_full" else 1

    q_ref = torch.randn(
        batch_size, seqlen_q, nheads, d, device=device, dtype=dtype
    ).requires_grad_()
    k_ref = torch.randn(
        batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype
    ).requires_grad_()
    v_ref = torch.randn(
        batch_size, seqlen_k, nheads_kv, dv, device=device, dtype=dtype
    ).requires_grad_()
    q, k, v = [x.detach().requires_grad_() for x in (q_ref, k_ref, v_ref)]

    query_padding_mask = generate_random_padding_mask(
        seqlen_q, batch_size, device, mode="third"
    )
    key_padding_mask = generate_random_padding_mask(
        seqlen_k, batch_size, device, mode="third"
    )
    (
        q_unpad,
        k_unpad,
        v_unpad,
        _qv_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        _seqused_q,
        _seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        _q,
        _k,
        _v,
        _qv,
        output_pad_fn,
        dq_pad_fn,
        dk_pad_fn,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)
    q_unpad = q_unpad.detach().requires_grad_()
    k_unpad = k_unpad.detach().requires_grad_()
    v_unpad = v_unpad.detach().requires_grad_()

    scheduler_metadata = None
    if cumsum_mode != "jit_cumsum":
        scheduler_metadata = get_scheduler_metadata(
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            nheads=nheads,
            nheads_kv=nheads_kv,
            headdim=d,
            headdim_v=dv,
            num_splits=num_splits,
            causal=causal,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
        )
        if is_fake_mode():
            return
        # The hint is only computed for the single-tile varlen scheduler, i.e. when
        # no tile_count_semaphore was allocated (num_splits == 1 and not causal).
        if scheduler_metadata.tile_count_semaphore is None:
            assert scheduler_metadata.cu_total_m_blocks is not None
        else:
            assert scheduler_metadata.cu_total_m_blocks is None
        if cumsum_mode == "metadata_cumsum_only" and not causal:
            # FlashPrepareScheduler is skipped only when num_splits == 1 and not causal and not sort.
            assert scheduler_metadata.num_m_blocks_ptr is None
            assert scheduler_metadata.tile_count_semaphore is None
        if cumsum_mode == "metadata_full":
            assert scheduler_metadata.num_m_blocks_ptr is not None

    out_ref, _ = attention_ref(
        q_ref, k_ref, v_ref, query_padding_mask, key_padding_mask, causal=causal
    )
    out_pt, _ = attention_ref(
        q_ref,
        k_ref,
        v_ref,
        query_padding_mask,
        key_padding_mask,
        causal=causal,
        upcast=False,
        reorder_ops=True,
    )

    out_unpad, _ = flash_attn_varlen_func(
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=causal,
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
    )
    if is_fake_mode():
        return
    out = output_pad_fn(out_unpad)

    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    assert (out - out_ref).abs().max().item() <= 2 * (
        out_pt - out_ref
    ).abs().max().item() + fwd_atol

    if cumsum_mode == "metadata_full":
        return  # split-kv bwd not supported

    g_unpad = torch.randn_like(out_unpad)
    dq_unpad, dk_unpad, dv_unpad = torch.autograd.grad(
        out_unpad, (q_unpad, k_unpad, v_unpad), g_unpad
    )
    dq = dq_pad_fn(dq_unpad)
    dk = dk_pad_fn(dk_unpad)
    dv = dk_pad_fn(dv_unpad)
    dq.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    dk.masked_fill_(rearrange(~key_padding_mask, "b s -> b s 1 1"), 0.0)
    dv.masked_fill_(rearrange(~key_padding_mask, "b s -> b s 1 1"), 0.0)

    g = output_pad_fn(g_unpad)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), g)
    dq_pt, dk_pt, dv_pt = torch.autograd.grad(out_pt, (q_ref, k_ref, v_ref), g)

    for name, x, x_ref, x_pt in [
        ("dq", dq, dq_ref, dq_pt),
        ("dk", dk, dk_ref, dk_pt),
        ("dv", dv, dv_ref, dv_pt),
    ]:
        atol = 2 * (x_ref + 0.3 - 0.3 - x_ref).abs().max().item()
        assert (x - x_ref).abs().max().item() <= 2 * (
            x_pt - x_ref
        ).abs().max().item() + atol, name


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="hd256 2CTA is SM100/SM110 only")
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("qhead_per_kvhead", [1, 6])
@retry_on_oom
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_varlen_hd256_caller_metadata(causal, qhead_per_kvhead):
    """hd256 varlen with caller-built scheduler metadata must match the metadata-free call.

    get_scheduler_metadata() builds 1CTA tiles with the default pack_gqa, so the forward
    must not switch to 2CTA (or drop PackGQA) when it reuses that metadata. Batch > 256 so
    noncausal reuses the cu_total_m_blocks hint; causal reuses the tile semaphore.
    """
    device = "cuda"
    torch.manual_seed(0)
    batch_size, seqlen, nheads_kv, d = 300, 129, 2, 256
    nheads = nheads_kv * qhead_per_kvhead
    total = batch_size * seqlen
    q = torch.randn(total, nheads, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(total, nheads_kv, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(total, nheads_kv, d, device=device, dtype=torch.bfloat16)
    cu_seqlens = torch.arange(0, total + 1, seqlen, device=device, dtype=torch.int32)
    if is_fake_mode():
        return
    scheduler_metadata = get_scheduler_metadata(
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        nheads=nheads,
        nheads_kv=nheads_kv,
        headdim=d,
        num_splits=1,
        causal=causal,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
    )
    outs = [
        flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=seqlen,
            max_seqlen_k=seqlen,
            causal=causal,
            num_splits=1,
            scheduler_metadata=md,
        )[0]
        for md in (None, scheduler_metadata)
    ]
    out_ref, _ = attention_ref(
        q.view(batch_size, seqlen, nheads, d),
        k.view(batch_size, seqlen, nheads_kv, d),
        v.view(batch_size, seqlen, nheads_kv, d),
        causal=causal,
    )
    out_pt, _ = attention_ref(
        q.view(batch_size, seqlen, nheads, d),
        k.view(batch_size, seqlen, nheads_kv, d),
        v.view(batch_size, seqlen, nheads_kv, d),
        causal=causal,
        upcast=False,
        reorder_ops=True,
    )
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    for out in outs:
        assert (out.view_as(out_ref) - out_ref).abs().max().item() <= 2 * (
            out_pt - out_ref
        ).abs().max().item() + fwd_atol


# @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
# @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mha"])
@pytest.mark.parametrize("has_learnable_sink", [False, True])
# @pytest.mark.parametrize("has_learnable_sink", [False])
# @pytest.mark.parametrize("new_kv", [False, True])
@pytest.mark.parametrize("new_kv", [False])
@pytest.mark.parametrize("local", [False, True])
# @pytest.mark.parametrize("local", [False])
@pytest.mark.parametrize("causal", [False, True])
# @pytest.mark.parametrize("causal", [True])
# @pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [True, False])
@pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [False])
# @pytest.mark.parametrize("has_rotary_seqlens", [False, True])
@pytest.mark.parametrize("has_rotary_seqlens", [False])
# @pytest.mark.parametrize("rotary_interleaved", [False, True])
@pytest.mark.parametrize("rotary_interleaved", [True])
# @pytest.mark.parametrize("rotary_fraction", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("rotary_fraction", [0.0])
@pytest.mark.parametrize("page_size", [None] + ([1, 4, 128]))
# @pytest.mark.parametrize("page_size", [None, 128])
# @pytest.mark.parametrize("page_size", [128])
# @pytest.mark.parametrize("has_leftpad", [False, True])
@pytest.mark.parametrize("has_leftpad", [False])
# @pytest.mark.parametrize("has_batch_idx", [False, True])
@pytest.mark.parametrize("has_batch_idx", [False])
@pytest.mark.parametrize("varlen_q", [False, True])
# @pytest.mark.parametrize("varlen_q", [False])
# @pytest.mark.parametrize("d", [32, 59, 64, 80, 128, 256])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [56, 80])
# @pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize("d", [64, 128])
# @pytest.mark.parametrize("d", [192])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 128),
        (1, 339),
        (3, 1024),
        (64, 800),
        (64, 256),
        (3, 799),
        (64, 2048),
        (16, 20000),
        # # (1, 128 * 1024),
        # # (16, 128 * 1024),
        # (128, 128),
        # (256, 512),  # To test appending KV with more than 1 block
        # (2048, 3577),  # Enough tile to test persistent scheduler
    ],
)
# @pytest.mark.parametrize('seqlen_q,seqlen_k', [(256, 128)])
@retry_on_oom
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_kvcache(
    seqlen_q,
    seqlen_k,
    d,
    varlen_q,
    has_batch_idx,
    has_leftpad,
    page_size,
    rotary_fraction,
    rotary_interleaved,
    has_rotary_seqlens,
    seqlen_new_eq_seqlen_q,
    causal,
    local,
    new_kv,
    has_learnable_sink,
    mha_type,
    dtype,
):
    if page_size is not None and seqlen_k % page_size != 0:
        pytest.skip()
    if seqlen_q > seqlen_k and new_kv:
        pytest.skip()
    if not new_kv and rotary_fraction > 0.0:
        pytest.skip()
    if rotary_fraction == 0.0 and has_rotary_seqlens:
        pytest.skip()
    device = "cuda"
    # set seed
    seed = 0
    random.seed(seed)
    torch.random.manual_seed(seed)
    batch_size = 5
    # batch_size = 1
    batch_size_cache = batch_size if not has_batch_idx else batch_size * 2
    nheads = 6
    # nheads = 1
    # rotary_dim must be a multiple of 16, and must be <= d
    rotary_dim = math.floor(int(rotary_fraction * d) / 16) * 16
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 3)
    assert nheads % nheads_k == 0
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    # dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    dv_vals = [d]
    if dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    # attention_chunk_vals = [torch.randint(1, seqlen_k * 2, (1,)).item(), 0] if (causal or local) else [0]
    attention_chunk_vals = [0]
    for dv, attention_chunk in itertools.product(dv_vals, attention_chunk_vals):
        # has_qv = d == 64 and dv >= 256
        has_qv = False
        q = (
            torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref)
            .to(dtype)
            .to(dtype_ref)
        )
        if has_qv:
            qv = (
                torch.randn(
                    batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
        else:
            qv = None
        if varlen_q:
            query_padding_mask = generate_random_padding_mask(
                seqlen_q, batch_size, device, mode="random"
            )
            q_unpad, indices_q, cu_seqlens_q, max_seqlen_q, *rest = unpad_input(
                q, query_padding_mask
            )
            output_pad_fn = lambda output_unpad: pad_input(
                output_unpad, indices_q, batch_size, seqlen_q
            )
            qv_unpad = (
                rearrange(qv, "b s ... -> (b s) ...")[indices_q] if has_qv else None
            )
        else:
            query_padding_mask = None
            q_unpad = q
            qv_unpad = qv
            cu_seqlens_q, max_seqlen_q = None, None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (
            (None, None) if not local else tuple(random.randrange(0, seqlen_k) for _ in range(2))
        )
        if has_learnable_sink:
            learnable_sink = torch.randn(nheads, dtype=torch.bfloat16, device=device)
        else:
            learnable_sink = None

        seqlen_new = (
            seqlen_q
            if seqlen_new_eq_seqlen_q
            else random.randrange(1, seqlen_q + 1)
        )
        cu_seqlens_k_new = None
        key_new_padding_mask = None
        if new_kv:
            k = (
                torch.randn(
                    batch_size, seqlen_new, nheads_k, d, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
            v = (
                torch.randn(
                    batch_size, seqlen_new, nheads_k, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
            if varlen_q:  # k & v are also varlen
                key_new_padding_mask = generate_random_padding_mask(
                    seqlen_new, batch_size, device, mode="random"
                )
                k_unpad, indices_k, cu_seqlens_k_new, *rest = unpad_input(
                    k, key_new_padding_mask
                )
                v_unpad, *rest = unpad_input(v, key_new_padding_mask)
            else:
                k_unpad, v_unpad = k, v
        else:
            k, v, k_unpad, v_unpad = None, None, None, None
        if page_size is None:
            k_cache = (
                torch.randn(
                    batch_size_cache,
                    seqlen_k,
                    nheads_k,
                    d,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            v_cache = (
                torch.randn(
                    batch_size_cache,
                    seqlen_k,
                    nheads_k,
                    dv,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            page_table = None
        else:
            (
                k_cache,
                v_cache,
                page_table,
                k_cache_paged,
                v_cache_paged,
                num_blocks,
            ) = _generate_block_kvcache(
                seqlen_k,
                page_size,
                batch_size_cache,
                nheads_k,
                d,
                dv,
                device,
                dtype,
                dtype_ref,
            )
        if not is_fake_mode():
            cache_seqlens = torch.randint(
                0 if new_kv else 1,
                # If we don't use seqlen_q in the case of causal and rotary, cos/sin won't be long enough
                (
                    (
                        seqlen_k
                        - (seqlen_q if (causal or local) and rotary_dim > 1 else seqlen_new)
                        + 1
                    )
                    if new_kv
                    else (seqlen_k + 1)
                ),
                (batch_size,),
                dtype=torch.int32,
                device=device,
            )
        else:
            cache_seqlens = torch.ones(
                batch_size,
                dtype=torch.int32,
                device=device,
            )
        if has_leftpad:
            if not is_fake_mode():
                cache_leftpad = torch.cat(
                    [
                        torch.randint(
                            0,
                            cache_seqlens[i].item(),
                            (1,),
                            dtype=torch.int32,
                            device=device,
                        )
                        if cache_seqlens[i].item() > 0
                        else torch.zeros(1, dtype=torch.int32, device=device)
                        for i in range(batch_size)
                    ]
                )
            else:
                cache_leftpad = torch.zeros(batch_size, dtype=torch.int32, device=device)
        else:
            cache_leftpad = None
        if has_batch_idx:
            if not is_fake_mode():
                cache_batch_idx = torch.randperm(
                    batch_size_cache, dtype=torch.int32, device=device
                )[:batch_size]
            else:
                cache_batch_idx = torch.arange(
                    batch_size, dtype=torch.int32, device=device
                )
        else:
            cache_batch_idx = None
        arange = rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
        cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
        if not new_kv:
            key_padding_mask = arange < cache_seqlens_expanded
        else:
            k_new_seqlens = (
                key_new_padding_mask.sum(-1, keepdims=True) if varlen_q else seqlen_new
            )
            key_padding_mask = arange < cache_seqlens_expanded + k_new_seqlens
        if has_leftpad:
            key_padding_mask = torch.logical_and(
                key_padding_mask,
                arange >= cache_leftpad.unsqueeze(-1).expand(-1, seqlen_k),
            )
        # cache_seqlens = torch.tensor([64], dtype=torch.int32, device=device)
        rotary_seqlens = cache_seqlens if not has_rotary_seqlens else cache_seqlens // 2
        if rotary_dim > 0:
            angle = (
                torch.rand(
                    seqlen_k if page_size is None else num_blocks * page_size,
                    rotary_dim // 2,
                    device=device,
                )
                * 2
                * math.pi
            )
            cos = torch.cos(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            sin = torch.sin(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            if causal or local:
                q_ro = apply_rotary_emb(
                    q,
                    cos,
                    sin,
                    seqlen_offsets=rotary_seqlens,
                    interleaved=rotary_interleaved,
                )
            else:
                q_ro = rearrange(
                    apply_rotary_emb(
                        rearrange(q, "b s h d -> b 1 (s h) d"),
                        cos,
                        sin,
                        seqlen_offsets=rotary_seqlens,
                        interleaved=rotary_interleaved,
                    ),
                    "b 1 (s h) d -> b s h d",
                    s=seqlen_q,
                )
            # q_ro = q
            k_ro = apply_rotary_emb(
                k,
                cos,
                sin,
                seqlen_offsets=rotary_seqlens,
                interleaved=rotary_interleaved,
            )
        else:
            cos, sin = None, None
            q_ro, k_ro = q, k
        # k_cache[:, 64:] = -1
        k_cache_ref = (
            k_cache if not has_batch_idx else k_cache[cache_batch_idx]
        ).clone()
        v_cache_ref = (
            v_cache if not has_batch_idx else v_cache[cache_batch_idx]
        ).clone()
        if new_kv:
            update_mask = torch.logical_and(
                cache_seqlens_expanded <= arange,
                arange < cache_seqlens_expanded + k_new_seqlens,
            )
            k_to_update = rearrange(k_ro, "b s ... -> (b s) ...")
            v_to_update = rearrange(v, "b s ... -> (b s) ...")
            if varlen_q:
                k_to_update = k_to_update[indices_k]
                v_to_update = v_to_update[indices_k]
            k_cache_ref[update_mask] = k_to_update
            v_cache_ref[update_mask] = v_to_update
        k_cache_rep = repeat(
            k_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k
        )
        v_cache_rep = repeat(
            v_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k
        )
        out_ref, _ = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            learnable_sink=learnable_sink,
            attention_chunk=attention_chunk,
            key_leftpad=cache_leftpad,
        )
        out_pt, _ = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            learnable_sink=learnable_sink,
            attention_chunk=attention_chunk,
            upcast=False,
            reorder_ops=True,
            key_leftpad=cache_leftpad,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )
        q = q.to(dtype)
        q_unpad = q_unpad.to(dtype) if varlen_q else None
        k_cache = k_cache.to(dtype)
        v_cache = v_cache.to(dtype)
        k_cache_paged = k_cache_paged.to(dtype) if page_size is not None else None
        v_cache_paged = v_cache_paged.to(dtype) if page_size is not None else None
        k = k.to(dtype) if k is not None else None
        v = v.to(dtype) if v is not None else None
        k_unpad = k_unpad.to(dtype) if k_unpad is not None else None
        v_unpad = v_unpad.to(dtype) if v_unpad is not None else None
        qv = qv.to(dtype) if qv is not None else None
        qv_unpad = qv_unpad.to(dtype) if (varlen_q and qv is not None) else None
        cos = cos.to(dtype) if cos is not None else None
        sin = sin.to(dtype) if sin is not None else None
        k_cache_saved = k_cache.clone() if page_size is None else k_cache_paged.clone()
        v_cache_saved = v_cache.clone() if page_size is None else v_cache_paged.clone()
        # num_splits_vals = [1, 0]
        # SplitKV is not supported for hdim >= 192
        num_splits_vals = [1, 3] if d < 192 and not DISABLE_SPLIT else [1]
        precompute_metadata_vals = [False, True]
        # precompute_metadata_vals = [False]
        for num_splits, precompute_metadata in itertools.product(
            num_splits_vals, precompute_metadata_vals
        ):
            # SplitKV not supported on SM90/SM120 - skip this iteration
            if (IS_SM90 or IS_SM120) and num_splits > 1:
                continue
            if precompute_metadata and is_fake_mode():
                continue
            if precompute_metadata:
                scheduler_metadata = get_scheduler_metadata(
                    max_seqlen_q=max_seqlen_q if varlen_q else seqlen_q,
                    max_seqlen_k=seqlen_k,
                    nheads=nheads,
                    nheads_kv=nheads_k,
                    headdim=d,
                    headdim_v=dv,
                    num_splits=num_splits,
                    causal=causal,
                    cu_seqlens_q=cu_seqlens_q,
                    seqused_k=cache_seqlens,
                )
            else:
                scheduler_metadata = None
            # Repeat to test metadata reuse
            for _ in range(1 if not precompute_metadata else 2):
                if page_size is None:
                    k_cache.copy_(k_cache_saved)
                    v_cache.copy_(v_cache_saved)
                else:
                    k_cache_paged.copy_(k_cache_saved)
                    v_cache_paged.copy_(v_cache_saved)
                # out, lse, *rest = flash_attn_with_kvcache(
                out, lse, *rest = flash_attn_varlen_func(
                    q if not varlen_q else q_unpad,
                    k_cache if page_size is None else k_cache_paged,
                    v_cache if page_size is None else v_cache_paged,
                    # k if not new_kv or not varlen_q else k_unpad,
                    # v if not new_kv or not varlen_q else v_unpad,
                    # qv=qv if not varlen_q else qv_unpad,
                    # rotary_cos=cos,
                    # rotary_sin=sin,
                    seqused_k=cache_seqlens,
                    # cache_batch_idx=cache_batch_idx,
                    # cache_leftpad=cache_leftpad,
                    page_table=page_table,
                    cu_seqlens_q=cu_seqlens_q,
                    # cu_seqlens_k_new=cu_seqlens_k_new,
                    # rotary_seqlens=rotary_seqlens,
                    causal=causal,
                    window_size=window_size,
                    learnable_sink=learnable_sink,
                    # attention_chunk=attention_chunk,
                    # rotary_interleaved=rotary_interleaved,
                    scheduler_metadata=scheduler_metadata,
                    num_splits=num_splits,
                    # return_softmax_lse=True
                )
                if varlen_q:
                    out = output_pad_fn(out)
                if is_fake_mode():
                    # no more flash_attn cutedsl calls for the rest of the loop
                    # skip data-dependent postprocessing
                    continue
                # out = flash_attn_with_kvcache(
                #     q, k_cache, v_cache, cache_seqlens=cache_seqlens, causal=causal, window_size=window_size
                # )
                # out = flash_attn_with_kvcache(q, k_cache, v_cache, causal=causal, window_size=window_size)
                # qk = torch.einsum("bqhd,bkhd->bhqk", q, k_cache_ref)
                # m = qk.amax(-1, keepdim=True)
                # s_tmp = torch.exp((qk - m) / math.sqrt(d))
                # o1 = torch.einsum('bhst,bthd->bshd', s_tmp, v_cache_ref)
                # lse_ref = torch.logsumexp(qk / math.sqrt(d), -1)
                # probs = torch.softmax(qk, dim=-1)
                print(f"Output max diff: {(out - out_ref).abs().max().item()}")
                print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
                print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
                print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
                # breakpoint()

                # Check that FlashAttention's numerical error is at most twice the numerical error
                # of a Pytorch implementation.
                if new_kv:
                    if page_size is None:
                        k_cache_select = (
                            k_cache.to(dtype_ref)
                            if not has_batch_idx
                            else k_cache.to(dtype_ref)[cache_batch_idx]
                        )
                        v_cache_select = (
                            v_cache.to(dtype_ref)
                            if not has_batch_idx
                            else v_cache.to(dtype_ref)[cache_batch_idx]
                        )
                    else:
                        k_cache_select = rearrange(
                            k_cache_paged.to(dtype_ref)[
                                (
                                    page_table
                                    if not has_batch_idx
                                    else page_table[cache_batch_idx]
                                ).flatten()
                            ],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                        v_cache_select = rearrange(
                            v_cache_paged.to(dtype_ref)[
                                (
                                    page_table
                                    if not has_batch_idx
                                    else page_table[cache_batch_idx]
                                ).flatten()
                            ],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                    k_cache_ref = k_cache_ref.to(dtype).to(dtype_ref)
                    v_cache_ref = v_cache_ref.to(dtype).to(dtype_ref)
                    if dtype is not torch.float8_e4m3fn:
                        assert torch.equal(v_cache_select, v_cache_ref)
                    else:
                        assert torch.allclose(
                            v_cache_select, v_cache_ref, rtol=1e-3, atol=1e-3
                        )
                    # breakpoint()
                    # if rotary_dim == 0 and dtype is not torch.float8_e4m3fn:
                    if rotary_dim == 0:
                        assert torch.equal(k_cache_select, k_cache_ref)
                    else:
                        # if not torch.allclose(k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3):
                        #     breakpoint()
                        if dtype is not torch.float8_e4m3fn:
                            assert torch.allclose(
                                k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3
                            )
                        else:
                            assert torch.allclose(
                                k_cache_select, k_cache_ref, rtol=1e-1, atol=1e-1
                            )
                mult = 4 if dtype == torch.float8_e4m3fn else 2
                assert (out - out_ref).abs().max().item() <= mult * (
                    out_pt - out_ref
                ).abs().max().item() + 1e-5
                mult_mean = 3 if dtype == torch.float8_e4m3fn else 1.5
                assert (out - out_ref).abs().mean().item() <= mult_mean * (
                    out_pt - out_ref
                ).abs().mean().item()


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 128), (256, 256)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_bwd_preallocated_outputs(seqlen_q, seqlen_k, d, causal, dtype):
    from flash_attn.cute.interface import _flash_attn_fwd, _flash_attn_bwd

    device = "cuda"
    torch.random.manual_seed(42)
    batch_size = 2
    nheads = 4

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)

    out, lse, *_ = _flash_attn_fwd(q, k, v, causal=causal, return_lse=True)
    dout = torch.randn_like(out)

    dq_ref, dk_ref, dv_ref = _flash_attn_bwd(q, k, v, out, dout, lse, causal=causal)

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dq_out, dk_out, dv_out = _flash_attn_bwd(
        q, k, v, out, dout, lse, causal=causal, dq=dq, dk=dk, dv=dv
    )

    if is_fake_mode():
        return
    assert dq_out is dq
    assert dk_out is dk
    assert dv_out is dv
    assert torch.allclose(dq, dq_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dk, dk_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dv, dv_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d,nheads_kv", [(64, 4), (128, 4), (256, 4), (256, 2)])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 128), (256, 256)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_lse_grad(seqlen_q, seqlen_k, d, nheads_kv, causal, dtype):
    """Test that gradient flows through the returned LSE tensor (hdim 256 MHA / GQA: the
    SM100 general backward)."""
    if d == 256 and not (IS_SM100 or IS_SM110):
        pytest.skip("hdim 256 backward is SM100/SM110 only")
    device = "cuda"
    torch.random.manual_seed(42)
    batch_size = 2
    nheads = 4
    qhead_per_kvhead = nheads // nheads_kv

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype, requires_grad=True)

    out, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)

    if is_fake_mode():
        return

    assert lse is not None
    assert lse.requires_grad

    # Compute loss = sum(out * g) + sum(lse * dlse_weight) to test gradient flows through both
    g = torch.randn_like(out)
    dlse_weight = torch.randn_like(lse)
    loss = (out * g).sum() + (lse * dlse_weight).sum()
    dq, dk, dv = torch.autograd.grad(loss, (q, k, v))

    # Compare against reference: manually compute what the gradients should be
    mask = (
        torch.triu(torch.ones(seqlen_q, seqlen_k, device=device, dtype=torch.bool), diagonal=seqlen_k - seqlen_q + 1)
        if causal
        else None
    )

    def reference_grads(compute_dtype):
        """Standard attention with the GQA K / V expanded, matmuls in compute_dtype."""
        q_ref, k_ref, v_ref = (t.detach().to(compute_dtype).requires_grad_() for t in (q, k, v))
        # GQA: each KV head serves qhead_per_kvhead consecutive query heads
        k_rep = k_ref.repeat_interleave(qhead_per_kvhead, dim=2)
        v_rep = v_ref.repeat_interleave(qhead_per_kvhead, dim=2)
        # (batch, seqlen_q, nheads, d) -> (batch, nheads, seqlen_q, d)
        qk = torch.einsum("bshd,bthd->bhst", q_ref, k_rep).float() / (d ** 0.5)
        if causal:
            qk = qk.masked_fill(mask, float("-inf"))
        lse_ref = torch.logsumexp(qk, dim=-1)  # (batch, nheads, seqlen_q)
        p = torch.softmax(qk, dim=-1).to(compute_dtype)
        # v_rep: (batch, seqlen_k, nheads, d)
        out_ref = torch.einsum("bhst,bthd->bshd", p, v_rep)
        loss_ref = (out_ref.float() * g.float()).sum() + (lse_ref * dlse_weight.float()).sum()
        return [t.float() for t in torch.autograd.grad(loss_ref, (q_ref, k_ref, v_ref))]

    # Reference in float32 (the target) and in bf16 (the same reference at the kernel's
    # precision: its error against float32 is the noise floor of these shapes).
    dq_ref, dk_ref, dv_ref = reference_grads(torch.float32)
    dq_pt, dk_pt, dv_pt = reference_grads(dtype)

    # flash_attn operates in bf16 while the float32 reference does not reorder ops: the
    # kernel stays within an absolute 0.02 (bf16 at these sizes) or within twice the bf16
    # reference's own error (a GQA dV row sums qhead_per_kvhead query heads and can exceed
    # the absolute bound).
    atol = 0.02
    for name, actual, ref, pt in (("dQ", dq, dq_ref, dq_pt), ("dK", dk, dk_ref, dk_pt), ("dV", dv, dv_ref, dv_pt)):
        err = (actual.float() - ref).abs().max().item()
        pt_err = (pt - ref).abs().max().item()
        print(f"{name} max diff: {err} (bf16 reference: {pt_err})")
        assert err <= max(atol, 2 * pt_err), f"{name} error too large"

    # Also test: gradient with only dLSE (no dO)
    out2, lse2 = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    loss_lse_only = (lse2 * dlse_weight).sum()
    dq2, dk2, dv2 = torch.autograd.grad(loss_lse_only, (q, k, v))

    q_ref2 = q.detach().float().requires_grad_()
    k_ref2 = k.detach().float().requires_grad_()
    k_rep2 = k_ref2.repeat_interleave(qhead_per_kvhead, dim=2)
    qk2 = torch.einsum("bshd,bthd->bhst", q_ref2, k_rep2) / (d ** 0.5)
    if causal:
        qk2 = qk2.masked_fill(mask, float("-inf"))
    lse_ref2 = torch.logsumexp(qk2, dim=-1)
    loss_ref2 = (lse_ref2 * dlse_weight.float()).sum()
    dq_ref2, dk_ref2 = torch.autograd.grad(loss_ref2, (q_ref2, k_ref2))

    print(f"LSE-only dQ max diff: {(dq2.float() - dq_ref2).abs().max().item()}")
    print(f"LSE-only dK max diff: {(dk2.float() - dk_ref2).abs().max().item()}")
    # dV should be zero when only LSE gradient flows (LSE doesn't depend on V)
    print(f"LSE-only dV max: {dv2.abs().max().item()}")
    assert dv2.abs().max().item() == 0.0, "dV should be zero when loss depends only on LSE"


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 128)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_lse_grad_unused(seqlen_q, seqlen_k, d, causal, dtype):
    """Test return_lse=True when LSE is returned but not used in the loss.

    With set_materialize_grads(False), dlse should be None (not a zero tensor),
    so no extra zeroing kernel is launched. Gradients should match the standard
    backward (without return_lse).
    """
    device = "cuda"
    torch.random.manual_seed(42)
    batch_size = 2
    nheads = 4

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)

    # Case 1: return_lse=False (standard path, lse marked non-differentiable)
    out1, lse1 = flash_attn_func(q, k, v, causal=causal, return_lse=False)
    if is_fake_mode():
        return
    dq1, dk1, dv1 = torch.autograd.grad(out1, (q, k, v), g)

    # Case 2: return_lse=True but lse NOT used in loss (dlse should be None)
    out2, lse2 = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    dq2, dk2, dv2 = torch.autograd.grad(out2, (q, k, v), g)

    # Case 3: return_lse=True and lse IS used in loss
    out3, lse3 = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    dlse_weight = torch.randn_like(lse3)
    loss3 = (out3 * g).sum() + (lse3 * dlse_weight).sum()
    dq3, dk3, dv3 = torch.autograd.grad(loss3, (q, k, v))

    # Cases 1 and 2 should produce identical gradients
    assert torch.equal(dq1, dq2), "dQ should be identical when LSE is unused"
    assert torch.equal(dk1, dk2), "dK should be identical when LSE is unused"
    assert torch.equal(dv1, dv2), "dV should be identical when LSE is unused"

    # Case 3 should differ from case 1 (LSE gradient adds extra contribution to dQ, dK)
    assert not torch.equal(dq1, dq3), "dQ should differ when LSE gradient is included"
    assert not torch.equal(dk1, dk3), "dK should differ when LSE gradient is included"
    # dV should be the same since LSE doesn't depend on V
    assert torch.equal(dv1, dv3), "dV should be identical since LSE doesn't depend on V"

    print("Case 1 vs 2 (unused LSE): dQ diff =", (dq1 - dq2).abs().max().item())
    print("Case 1 vs 3 (used LSE):   dQ diff =", (dq1 - dq3).abs().max().item())
    print("Case 1 vs 3 (used LSE):   dK diff =", (dk1 - dk3).abs().max().item())
    print("Case 1 vs 3 (used LSE):   dV diff =", (dv1 - dv3).abs().max().item())


def _generate_block_kvcache(
    seqlen_k, page_size, batch_size, nheads_k, d, dv, device, dtype, dtype_ref
):
    num_blocks = math.ceil(seqlen_k / page_size) * batch_size * 3
    k_cache_paged = (
        torch.randn(num_blocks, page_size, nheads_k, d, device=device, dtype=dtype_ref)
        .to(dtype)
        .to(dtype_ref)
    )
    v_cache_paged = (
        torch.randn(num_blocks, page_size, nheads_k, dv, device=device, dtype=dtype_ref)
        .to(dtype)
        .to(dtype_ref)
    )
    page_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks",
        b=batch_size,
    )
    k_cache = rearrange(
        k_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    v_cache = rearrange(
        v_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    return k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks


def _run_fp8_paged_decode(q, k, v, page_size=128):
    """Run a single-sequence FP8 paged decode with unit descales."""
    seqlen_k, nheads_kv, d = k.shape
    num_pages = math.ceil(seqlen_k / page_size)
    k_cache = torch.zeros(num_pages, page_size, nheads_kv, d, device=k.device, dtype=k.dtype)
    v_cache = torch.zeros_like(k_cache)
    k_cache.view(-1, nheads_kv, d)[:seqlen_k].copy_(k)
    v_cache.view(-1, nheads_kv, d)[:seqlen_k].copy_(v)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=k.device).unsqueeze(0)
    descale = torch.ones(1, nheads_kv, dtype=torch.float32, device=k.device)
    return _flash_attn_fwd(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=q.device),
        seqused_k=torch.tensor([seqlen_k], dtype=torch.int32, device=q.device),
        page_table=page_table,
        softmax_scale=d**-0.5,
        causal=True,
        scales=TensorwiseScales(descale, descale, descale),
    )[0]


def _fp8_decode_reference(q, k, v):
    """Compute FP32 attention over dequantized FP8 decode inputs."""
    nheads = q.shape[1]
    k = k.float().repeat_interleave(nheads // k.shape[1], dim=1)
    v = v.float().repeat_interleave(nheads // v.shape[1], dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k) * q.shape[-1] ** -0.5
    return torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)


def check_sm100_unused_v_cache(
    monkeypatch,
    d,
    varlen,
    causal,
    dtype,
    num_splits,
    *,
    seqlen_q=1,
    disable_2cta=False,
    nheads_kv=8,
    dv=None,
    v_layout="contiguous",
    backend="standard",
):
    """Unused nonpaged V cache rows must not contribute NaNs to attention.

    backend sets FLASH_ATTENTION_SM100_BACKEND: these checks target the standard kernel's
    ragged V loads unless a test also runs them on SwapAB decode, which must then be selected.
    """
    from flash_attn.cute import utils

    if DISABLE_SPLIT and num_splits > 1:
        pytest.skip("SplitKV disabled by the test environment")
    monkeypatch.setattr(utils, "_fa_disable_2cta_enabled", disable_2cta)
    if backend == "swapab":
        require_swapab(monkeypatch)
    else:
        monkeypatch.setenv("FLASH_ATTENTION_SM100_BACKEND", backend)
    torch.manual_seed(42)
    k_lengths = [32, 64, 96, 48, 128, 0, 193]
    if v_layout == "broadcast_batch":
        k_lengths = [73] * len(k_lengths)
    batch_size, nheads, capacity = len(k_lengths), 8, 256
    dv = d if dv is None else dv
    q = torch.randn(batch_size, seqlen_q, nheads, d, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, capacity, nheads_kv, d, device="cuda", dtype=dtype)
    v_clean = torch.randn(
        batch_size, capacity, nheads_kv, dv, device="cuda", dtype=dtype
    )
    if v_layout == "broadcast_batch":
        v_clean = v_clean[:1].expand_as(v_clean).clone()
    elif v_layout == "broadcast_head":
        v_clean = v_clean[:, :, :1].expand_as(v_clean).clone()
    elif v_layout == "broadcast_sequence":
        v_clean = v_clean[:, :1].expand_as(v_clean).clone()
    v_finite, v_nan, v_unused_tiles = [v_clean.clone() for _ in range(3)]
    if not is_fake_mode():
        for b, length in enumerate(k_lengths):
            v_clean[b, length:] = 0
            v_finite[b, length:] = 300
            v_nan[b, length:] = float("nan")
            v_unused_tiles[b, length:] = 0
            first_unused_tile = math.ceil(length / 128) * 128
            v_unused_tiles[b, first_unused_tile:] = float("nan")
    seqused_k = torch.tensor(k_lengths, device="cuda", dtype=torch.int32)
    cu_seqlens_q = torch.arange(
        0, (batch_size + 1) * seqlen_q, seqlen_q, device="cuda", dtype=torch.int32
    )
    cu_seqlens_k = torch.arange(
        0, (batch_size + 1) * capacity, capacity, device="cuda", dtype=torch.int32
    )

    def run(value):
        if v_layout == "strided":
            storage = torch.empty(
                batch_size, capacity, 2 * nheads_kv, dv, device="cuda", dtype=dtype
            )
            storage[:, :, ::2].copy_(value)
            value = storage[:, :, ::2]
        elif v_layout == "batch_transpose":
            value = value.transpose(0, 1).contiguous().transpose(0, 1)
        elif v_layout == "broadcast_batch":
            value = value[:1].expand_as(value)
        elif v_layout == "broadcast_head":
            value = value[:, :, :1].expand_as(value)
        elif v_layout == "broadcast_sequence":
            value = value[:, :1].expand_as(value)
        out, lse = flash_attn_varlen_func(
            q.flatten(0, 1) if varlen else q,
            k.flatten(0, 1) if varlen else k,
            value.flatten(0, 1) if varlen else value,
            cu_seqlens_q=cu_seqlens_q if varlen else None,
            cu_seqlens_k=cu_seqlens_k if varlen else None,
            seqused_k=seqused_k,
            max_seqlen_q=seqlen_q,
            max_seqlen_k=capacity,
            causal=causal,
            num_splits=num_splits,
            return_lse=True,
        )
        if varlen:
            out = out.reshape(batch_size, seqlen_q, nheads, dv)
            lse = lse.reshape(nheads, batch_size, seqlen_q).permute(1, 0, 2)
        return out, lse

    # Issue every selected kernel variant before the FakeTensor early return.
    results = [run(value) for value in (v_clean, v_finite, v_nan, v_unused_tiles)]
    if is_fake_mode():
        return

    key_mask = (
        torch.arange(capacity, device="cuda")[None, :]
        < torch.tensor(k_lengths, device="cuda")[:, None]
    )
    reference, _ = attention_ref(
        q.double(),
        k.double(),
        v_clean.double(),
        key_padding_mask=key_mask,
        causal=causal,
        upcast=False,
    )
    eager, _ = attention_ref(
        q,
        k,
        v_clean,
        key_padding_mask=key_mask,
        causal=causal,
        upcast=False,
        reorder_ops=True,
    )
    scores = torch.einsum(
        "bqhd,bkhd->bhqk",
        q.double() * d**-0.5,
        k.double().repeat_interleave(nheads // nheads_kv, dim=2),
    )
    scores.masked_fill_(~key_mask[:, None, None, :], float("-inf"))
    if causal:
        q_positions = torch.arange(seqlen_q, device="cuda")[None, None, :, None]
        k_positions = torch.arange(capacity, device="cuda")[None, None, None, :]
        lengths = torch.tensor(k_lengths, device="cuda")[:, None, None, None]
        scores.masked_fill_(
            k_positions > q_positions + lengths - seqlen_q, float("-inf")
        )
    lse_ref = torch.logsumexp(scores, dim=-1)
    finite_lse = torch.isfinite(lse_ref)
    empty_rows = ~finite_lse.permute(0, 2, 1)
    rounding = 2 * torch.finfo(dtype).eps * reference.abs()
    for out, lse in results:
        assert out.isfinite().all()
        check_tensor_vs_ref(
            "out", out.double(), reference, eager.double(), atol=rounding.max().item()
        )
        assert (out.double() - reference).abs().mean() <= (
            2 * (eager.double() - reference).abs().mean() + rounding.mean()
        )
        assert torch.count_nonzero(out[empty_rows]) == 0
        assert torch.equal(torch.isneginf(lse), torch.isneginf(lse_ref))
        assert lse[finite_lse].isfinite().all()
        assert torch.allclose(
            lse[finite_lse].double(), lse_ref[finite_lse], atol=1e-5, rtol=1e-5
        )
    for out, lse in results[1:]:
        assert torch.equal(out, results[0][0])
        assert torch.equal(lse, results[0][1])


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 nonpaged V cache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("nheads_kv", [8, 2, 1])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm100_unused_v_cache(
    monkeypatch, d, varlen, causal, dtype, num_splits, nheads_kv
):
    check_sm100_unused_v_cache(
        monkeypatch, d, varlen, causal, dtype, num_splits, nheads_kv=nheads_kv
    )


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 nonpaged V cache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "varlen,causal,num_splits,disable_2cta",
    [
        (False, False, 1, False),  # Sq=257 enables the dense D128 2CTA route.
        (False, False, 1, True),
        (False, True, 1, False),
        (False, True, 3, False),
        (True, False, 1, False),
        (True, True, 3, False),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm100_unused_v_cache_edges(
    monkeypatch, dtype, varlen, causal, num_splits, disable_2cta
):
    check_sm100_unused_v_cache(
        monkeypatch,
        128,
        varlen,
        causal,
        dtype,
        num_splits,
        seqlen_q=257,
        disable_2cta=disable_2cta,
    )


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 nonpaged V cache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "d,dv", [(128, 8), (128, 24), (128, 80), (192, 128), (256, 256)]
)
@pytest.mark.parametrize("varlen", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm100_unused_v_cache_dimensions(monkeypatch, dtype, d, dv, varlen):
    check_sm100_unused_v_cache(monkeypatch, d, varlen, False, dtype, 1, dv=dv)


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 nonpaged V cache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
# Dense-Q layouts also run on SwapAB decode, which has its own bounded V descriptor; it does
# not take cu_seqlens_k.
@pytest.mark.parametrize(
    "varlen,v_layout,backend",
    [
        (varlen, v_layout, backend)
        for varlen, v_layout in [
            (False, "strided"),
            (True, "strided"),
            (False, "batch_transpose"),
            (False, "broadcast_batch"),
            (False, "broadcast_head"),
            (False, "broadcast_sequence"),
        ]
        for backend in (["standard"] if varlen else ["standard", "swapab"])
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm100_unused_v_cache_layouts(monkeypatch, dtype, varlen, v_layout, backend):
    if backend == "swapab" and not IS_SM100:
        pytest.skip("SwapAB decode is SM100/SM103-only")
    check_sm100_unused_v_cache(
        monkeypatch, 128, varlen, False, dtype, 1, v_layout=v_layout, backend=backend
    )


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 nonpaged V cache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm100_unused_v_cache_packed_boundary(dtype):
    # No seqused_k: NaNs in sequence 1 are valid there but must not leak into
    # sequence 0's partially filled last tile through a packed TMA load.
    q = torch.randn(2, 8, 64, device="cuda", dtype=dtype)
    k = torch.randn(96, 8, 64, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    poisoned = v.clone()
    poisoned[32:] = float("nan")
    cu_q = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 32, 96], device="cuda", dtype=torch.int32)
    outputs = [
        flash_attn_varlen_func(
            q,
            k,
            value,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=1,
            max_seqlen_k=64,
            num_splits=1,
            return_lse=True,
        )
        for value in (v, poisoned)
    ]
    if is_fake_mode():
        return
    clean, dirty = outputs
    assert clean[0].isfinite().all()
    assert torch.equal(clean[0][0], dirty[0][0])
    assert torch.isnan(dirty[0][1]).all()
    assert torch.equal(clean[1], dirty[1])
    reference, _ = attention_ref(
        q[:1].unsqueeze(0).double(),
        k[:32].unsqueeze(0).double(),
        v[:32].unsqueeze(0).double(),
        upcast=False,
    )
    low_reference, _ = attention_ref(
        q[:1].unsqueeze(0),
        k[:32].unsqueeze(0),
        v[:32].unsqueeze(0),
        upcast=False,
        reorder_ops=True,
    )
    check_tensor_vs_ref(
        "out",
        dirty[0][:1].unsqueeze(0).double(),
        reference,
        low_reference.double(),
        atol=2 * torch.finfo(dtype).eps * reference.abs().max().item(),
    )
    for b, (start, end) in enumerate(((0, 32), (32, 96))):
        scores = torch.einsum("hd,khd->hk", q[b].double() / 8, k[start:end].double())
        assert torch.allclose(
            dirty[1][:, b].double(), scores.logsumexp(-1), atol=1e-5, rtol=1e-5
        )


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 nonpaged V cache")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("varlen", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm100_unused_v_cache_fp8(dtype, varlen):
    q = torch.randn(2, 1, 8, 64, device="cuda").to(dtype)
    k = torch.randn(2, 128, 8, 64, device="cuda").to(dtype)
    v = torch.randn(2, 128, 8, 64, device="cuda")
    v[:, 73:] = 0
    poisoned = v.clone()
    poisoned[:, 73:] = float("nan")
    used = torch.full((2,), 73, device="cuda", dtype=torch.int32)
    cu_q = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 128, 256], device="cuda", dtype=torch.int32)
    outputs = [
        flash_attn_varlen_func(
            q.flatten(0, 1) if varlen else q,
            k.flatten(0, 1) if varlen else k,
            value.to(dtype).flatten(0, 1) if varlen else value.to(dtype),
            cu_seqlens_q=cu_q if varlen else None,
            cu_seqlens_k=cu_k if varlen else None,
            seqused_k=used,
            max_seqlen_q=1,
            max_seqlen_k=128,
            num_splits=1,
            return_lse=True,
        )
        for value in (v, poisoned)
    ]
    if is_fake_mode():
        return
    assert outputs[0][0].isfinite().all()
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert torch.equal(outputs[0][1], outputs[1][1])
    reference, _ = attention_ref(
        q.double(), k[:, :73].double(), v.to(dtype)[:, :73].double(), upcast=False
    )
    low_reference, _ = attention_ref(
        q.float(),
        k[:, :73].float(),
        v.to(dtype)[:, :73].float(),
        upcast=False,
        intermediate_dtype=dtype,
    )
    check_tensor_vs_ref(
        "out",
        outputs[0][0].reshape_as(reference).double(),
        reference,
        low_reference.double(),
        atol=2 * torch.finfo(torch.bfloat16).eps * reference.abs().max().item(),
    )
    scores = torch.einsum("bqhd,bkhd->bhqk", q.double() / 8, k[:, :73].double())
    lse = outputs[0][1].reshape(8, 2, 1).permute(1, 0, 2) if varlen else outputs[0][1]
    assert torch.allclose(lse.double(), scores.logsumexp(-1), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not (IS_SM90 or IS_SM100), reason="Paged KV forward on SM90 and SM100")
# 128: TMA pages (page_size == tile_n); 64: cp.async pages
@pytest.mark.parametrize("page_size", [128, 64])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("has_sink", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_empty_page_table(page_size, causal, has_sink):
    # A page table with no column holds no key, even though the shared KV pool has pages, so the
    # result is the empty-KV one: out = 0 and lse = -inf, or the sink with a learnable sink (#3165).
    torch.random.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16
    q = torch.randn(1, 128, 2, 128, device=device, dtype=dtype)
    k_cache = torch.randn(4, page_size, 2, 128, device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    page_table = torch.empty(1, 0, dtype=torch.int32, device=device)
    sink = torch.randn(2, device=device, dtype=torch.float32) if has_sink else None
    out, lse = flash_attn_varlen_func(
        q, k_cache, v_cache, page_table=page_table, causal=causal, learnable_sink=sink,
        return_lse=True,
    )
    if is_fake_mode():
        return
    assert (out == 0).all()
    if sink is None:
        expected_lse = torch.full_like(lse, float("-inf"))
    else:
        expected_lse = sink[:, None].expand_as(lse)
    assert torch.equal(lse, expected_lse)


@pytest.mark.skipif(not (IS_SM90 or IS_SM100), reason="Paged KV forward on SM90 and SM100")
# 128: TMA pages (page_size == tile_n); 64: cp.async pages
@pytest.mark.parametrize("page_size", [128, 64])
@pytest.mark.parametrize("seqused_k_zeros", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_empty_kv_pool(page_size, seqused_k_zeros):
    # An empty KV pool (num_pages == 0) holds no key even if the page table has columns, e.g. a
    # warmup call with an empty cache and seqused_k all zeros: out = 0 and lse = -inf.
    device, dtype = "cuda", torch.bfloat16
    q = torch.randn(2, 128, 2, 128, device=device, dtype=dtype)
    k_cache = torch.empty(0, page_size, 2, 128, device=device, dtype=dtype)
    v_cache = torch.empty_like(k_cache)
    page_table = torch.zeros(2, 4, dtype=torch.int32, device=device)
    seqused_k = torch.zeros(2, dtype=torch.int32, device=device) if seqused_k_zeros else None
    out, lse = flash_attn_varlen_func(
        q, k_cache, v_cache, page_table=page_table, seqused_k=seqused_k, return_lse=True
    )
    if is_fake_mode():
        return
    assert (out == 0).all()
    assert torch.isneginf(lse).all()


@pytest.mark.skipif(not (IS_SM90 or IS_SM100), reason="SM90/SM100 paged KV")
# Pages of 128 tokens also run on SwapAB decode; it does not support 64-token pages.
@pytest.mark.parametrize(
    "d, page_size, backend",
    [(128, 128, "standard"), (128, 128, "swapab"), (64, 128, "standard"), (64, 128, "swapab"),
     (128, 64, "standard")],
)
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("padding", ["unused_page_nan", "tail_finite_garbage"])
@pytest.mark.parametrize("k_lens", [[70, 0, 130, 0], [0, 70, 0, 130]], ids=["b0_used", "b0_empty"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_padding_contract(
    d, page_size, backend, num_splits, padding, k_lens, monkeypatch
):
    """The paged-KV padding contract (see test_flash_attn_mla_paged_padding_contract): rows past
    seqused_k in a partially used page may hold finite garbage; pages an entry does not use may
    hold NaN, including pages assigned to an empty entry. The output
    equals the run with zero padding, bitwise, and is 0 with LSE = -inf for empty entries."""
    if IS_SM90 and (backend == "swapab" or num_splits > 1):
        pytest.skip("SM90 supports only the standard backend with one split")
    if backend == "swapab":
        require_swapab(monkeypatch)
    else:
        monkeypatch.setenv("FLASH_ATTENTION_SM100_BACKEND", backend)
    device, dtype = "cuda", torch.bfloat16
    b, h, h_kv, cap = len(k_lens), 8, 2, 256
    pages_per = cap // page_size
    num_pages = b * pages_per + 1
    junk = num_pages - 1
    torch.random.manual_seed(0)
    k = torch.randn(num_pages, page_size, h_kv, d, device=device, dtype=dtype)
    v = torch.randn_like(k)
    page_table = torch.arange(b * pages_per, device=device, dtype=torch.int32).view(b, pages_per)
    for i, s_k in enumerate(k_lens):
        if s_k == 0:
            page_table[i, 0] = junk
    q = torch.randn(b, 1, h, d, device=device, dtype=dtype)
    seqused_k = torch.tensor(k_lens, device=device, dtype=torch.int32)
    k_clean, v_clean = k.clone(), v.clone()
    k_bad, v_bad = k.clone(), v.clone()
    if not is_fake_mode():
        k_clean[junk] = 0
        v_clean[junk] = 0
        for i, s_k in enumerate(k_lens):
            if s_k > 0 and s_k % page_size:
                p, off = page_table[i, s_k // page_size].item(), s_k % page_size
                for t in (k_clean, v_clean):
                    t[p, off:] = 0
                for t in (k_bad, v_bad):
                    t[p, off:] = 0 if padding == "unused_page_nan" else 3e4
        if padding == "unused_page_nan":
            k_bad[junk] = float("nan")
            v_bad[junk] = float("nan")
        else:
            k_bad[junk] = 0
            v_bad[junk] = 0

    def run(k_cache, v_cache):
        return _flash_attn_fwd(q, k_cache, v_cache, page_table=page_table, seqused_k=seqused_k,
                               num_splits=num_splits, return_lse=True)[:2]

    out_clean, lse_clean = run(k_clean, v_clean)
    out_bad, lse_bad = run(k_bad, v_bad)
    if is_fake_mode():
        return
    assert torch.equal(out_bad, out_clean), (out_bad - out_clean).abs().nan_to_num(1e9).max()
    assert torch.equal(lse_bad, lse_clean)
    for i, s_k in enumerate(k_lens):
        if s_k == 0:
            assert torch.count_nonzero(out_bad[i]) == 0
            assert torch.isneginf(lse_bad[i]).all()


@pytest.mark.skipif(not (IS_SM90 or IS_SM100), reason="Paged KV forward on SM90 and SM100")
# 128: TMA pages (page_size == tile_n); 64: cp.async pages
@pytest.mark.parametrize("page_size", [128, 64])
@pytest.mark.parametrize("window_right", [None, 256])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_key_count_below_2_31(page_size, window_right):
    # The kernels count a sequence's keys, page_size * page_table.shape[1], in 32 bits, and local
    # attention adds window_size_right: at 2**31 it wraps, and the forward crashes (TMA) or silently
    # returns a wrong result (cp.async), so the host must reject such a page table (#3166). Pages
    # may repeat, so the cache stays small.
    device, dtype = "cuda", torch.bfloat16
    q = torch.randn(1, 128, 1, 128, device=device, dtype=dtype)
    k_cache = torch.randn(2, page_size, 1, 128, device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    if window_right is None:
        columns, kwargs = 2**31 // page_size, {}
    else:  # the keys alone stay below 2**31; the window's right edge does not
        columns, kwargs = (2**31 - 1) // page_size, {"window_size": (256, window_right)}
    page_table = torch.zeros(1, columns, dtype=torch.int32, device=device)
    match = r"page_table.shape\[1\] \* page_size .*must be below 2\*\*31"
    with pytest.raises(AssertionError, match=match):
        flash_attn_varlen_func(q, k_cache, v_cache, page_table=page_table, **kwargs)


@pytest.mark.skipif(not (IS_SM90 or IS_SM100), reason="Paged KV forward on SM90 and SM100")
# 128: TMA pages (page_size == tile_n); 64: cp.async pages
@pytest.mark.parametrize("page_size", [128, 64])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_key_count_boundary(page_size):
    # At the widest page table the host allows with a local window, page_size * columns +
    # window_size_right just below 2**31, the result must match a narrow page table exactly: page 1
    # repeats, and the window only sees its keys, at the same positions modulo the page and tile
    # sizes since both widths agree modulo 4096 columns (#3166).
    torch.random.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16
    window = (256, 256)
    q = torch.randn(1, 128, 1, 128, device=device, dtype=dtype)
    k_cache = torch.randn(2, page_size, 1, 128, device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    widest = (2**31 - 1 - window[1]) // page_size
    results = []
    for columns in (4096 + widest % 4096, widest):
        page_table = torch.ones(1, columns, dtype=torch.int32, device=device)
        page_table[0, 0] = 0
        results.append(
            flash_attn_varlen_func(
                q, k_cache, v_cache, page_table=page_table, window_size=window, return_lse=True
            )
        )
    if is_fake_mode():
        return
    (out_narrow, lse_narrow), (out_wide, lse_wide) = results
    assert torch.equal(out_wide, out_narrow)
    assert torch.equal(lse_wide, lse_narrow)


HUGE_WINDOWS = [(256, 2**31 - 1), (2**31 - 1, 0), (2**31 - 1, 2**31 - 1)]


def _bounded_window(window, seqlen_q, seqlen_k):
    """The bounded window that masks the same keys: a side of 2**31 - 1 becomes the sequence."""
    if window == (2**31 - 1, 2**31 - 1):
        return (None, None)
    left, right = window
    return (seqlen_k if left == 2**31 - 1 else left, seqlen_q if right == 2**31 - 1 else right)


@pytest.mark.skipif(not (IS_SM90 or IS_SM100), reason="Local backward on SM90 and SM100")
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("nheads_kv", [4, 1])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 1024), (512, 128)])
@pytest.mark.parametrize("window", HUGE_WINDOWS)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_local_huge_window(window, seqlen_q, seqlen_k, nheads_kv, varlen):
    # A window side at least as long as the sequence masks nothing, so a huge one, such as the
    # common "unbounded" sentinel 2**31 - 1, must match a side as long as the sequence. The
    # kernels add the sides to positions in 32 bits, so the host clamps them first.
    torch.random.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16
    nheads, d = 4, 128
    q = torch.randn(2, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(2, seqlen_k, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn_like(k)
    dout = torch.randn_like(q)

    def run(window_size):
        q_, k_, v_ = (t.detach().clone().requires_grad_() for t in (q, k, v))
        if varlen:
            cu_q = torch.arange(0, 3 * seqlen_q, seqlen_q, device=device, dtype=torch.int32)
            cu_k = torch.arange(0, 3 * seqlen_k, seqlen_k, device=device, dtype=torch.int32)
            out, lse = flash_attn_varlen_func(
                q_.flatten(0, 1), k_.flatten(0, 1), v_.flatten(0, 1),
                cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_k,
                window_size=window_size, return_lse=True,
            )
            out = out.unflatten(0, (2, seqlen_q))
        else:
            out, lse = flash_attn_func(q_, k_, v_, window_size=window_size, return_lse=True)
        grads = torch.autograd.grad(out, (q_, k_, v_), dout)
        return out, lse, *grads

    results, refs = run(window), run(_bounded_window(window, seqlen_q, seqlen_k))
    if is_fake_mode():
        return
    for name, x, ref in zip(("out", "lse", "dq", "dk", "dv"), results, refs):
        torch.testing.assert_close(x, ref, atol=1e-2, rtol=1e-2, msg=lambda m: f"{name}: {m}")


@pytest.mark.skipif(not (IS_SM90 or IS_SM100), reason="Paged local attention on SM90 and SM100")
@pytest.mark.parametrize("window", HUGE_WINDOWS)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_local_huge_window(window):
    # Paged KV checks page_table.shape[1] * page_size + window_size_right < 2**31; a huge right
    # side is clamped first, so it is accepted and matches the bounded window.
    torch.random.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16
    seqlen_q, page_size, pages_per_seq, nheads, d = 128, 64, 16, 4, 128
    num_pages = 2 * pages_per_seq + 8
    q = torch.randn(2, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(num_pages, page_size, nheads, d, device=device, dtype=dtype)
    v = torch.randn_like(k)
    page_table = torch.randperm(num_pages, device=device)[: 2 * pages_per_seq]
    page_table = page_table.to(torch.int32).view(2, pages_per_seq)
    seqused_k = torch.tensor([700, pages_per_seq * page_size], device=device, dtype=torch.int32)

    def run(window_size):
        return _flash_attn_fwd(
            q, k, v, page_table=page_table, seqused_k=seqused_k,
            window_size_left=window_size[0], window_size_right=window_size[1], return_lse=True,
        )[:2]

    results = run(window)
    refs = run(_bounded_window(window, seqlen_q, pages_per_seq * page_size))
    if is_fake_mode():
        return
    for name, x, ref in zip(("out", "lse"), results, refs):
        torch.testing.assert_close(x, ref, atol=1e-2, rtol=1e-2, msg=lambda m: f"{name}: {m}")


@pytest.mark.skipif(not (IS_SM90 or IS_SM100), reason="Local attention on SM90 and SM100")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_local_huge_window_config_sees_given_window():
    # get_scheduler_metadata selects its config from the window as given. The forward must too:
    # on SM100 the split count depends on the window, and caller-built metadata must match it.
    torch.random.manual_seed(0)
    seqlen_q, seqlen_k = 128, 1024
    q = torch.randn(2 * seqlen_q, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2 * seqlen_k, 4, 128, device="cuda", dtype=torch.bfloat16)
    cu_q = torch.arange(0, 3 * seqlen_q, seqlen_q, device="cuda", dtype=torch.int32)
    cu_k = torch.arange(0, 3 * seqlen_k, seqlen_k, device="cuda", dtype=torch.int32)
    with capture_selected_fwd_config() as selected:
        flash_attn_varlen_func(
            q, k, k, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=seqlen_q,
            max_seqlen_k=seqlen_k, window_size=(256, 2**31 - 1),
        )
    inputs = selected["inputs"]
    assert (inputs.window_size_left, inputs.window_size_right) == (256, 2**31 - 1)


@pytest.mark.skipif(not IS_SM100, reason="FP8 paged decode is SM100-only")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_fp8_paged_decode_tile_boundary():
    """A second KV tile must not saturate e4m3 softmax probabilities."""
    torch.manual_seed(0)
    q = torch.randn(1, 6, 128, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k = torch.randn(129, 1, 128, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    v = torch.randn(129, 1, 128, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    out = _run_fp8_paged_decode(q, k, v)
    if is_fake_mode():
        return

    ref = _fp8_decode_reference(q, k, v)
    cosine = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0)
    assert cosine > 0.99, f"FP8 paged decode lost accuracy at the tile boundary: {cosine=}"


@pytest.mark.skipif(not IS_SM100, reason="FP8 paged decode is SM100-only")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_fp8_paged_decode_preserves_tail_mass():
    """Collectively significant e4m3 softmax tails must not flush to zero."""
    q = torch.zeros(1, 6, 128, device="cuda", dtype=torch.float8_e4m3fn)
    q[..., 0] = 16.0
    k = torch.zeros(1024, 1, 128, device="cuda", dtype=torch.float8_e4m3fn)
    # Decode visits KV blocks right-to-left, so k[-1] establishes the max before the tails.
    k[:-1, ..., 0] = -7.0
    v = torch.ones_like(k)
    v[-1] = 0.0

    out = _run_fp8_paged_decode(q, k, v)
    if is_fake_mode():
        return

    ref = _fp8_decode_reference(q, k, v)
    torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.1)


@pytest.mark.skipif(not IS_SM100, reason="FP8 descales are SM100-only")
@pytest.mark.parametrize("present", ["q", "k", "v", "qk", "qv", "kv"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_fp8_partial_descales(present):
    """Any subset of q / k / v descales: a missing one is 1. flash_attn_func must forward
    scales, and the partial DescaleTensors must keep each member in its own slot across the
    kernel boundary (bitwise equal to passing ones for the missing members)."""
    torch.manual_seed(0)
    batch_size, seqlen, nheads, nheads_kv, d = 2, 192, 4, 2, 128
    q, k, v = [
        torch.randn(batch_size, seqlen, h, d, device="cuda").to(torch.float8_e4m3fn)
        for h in (nheads, nheads_kv, nheads_kv)
    ]
    descales = {name: torch.rand(batch_size, nheads_kv, device="cuda") + 0.5 for name in "qkv"}
    ones = torch.ones(batch_size, nheads_kv, device="cuda")
    out, _ = flash_attn_func(
        q, k, v, causal=True, scales=TensorwiseScales(**{n: descales[n] for n in present})
    )
    out_ref = _flash_attn_fwd(
        q, k, v, causal=True,
        scales=TensorwiseScales(*(descales[n] if n in present else ones for n in "qkv")),
    )[0]
    if is_fake_mode():
        return
    assert torch.equal(out, out_ref)


@pytest.mark.parametrize("page_size", [16, 64, 256])
@pytest.mark.parametrize("seqlen_q", [64, 128, 256])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_deepseek(seqlen_q, page_size):
    """Regression test: paged non-TMA with DeepSeek MLA shape (d=192, dv=128).
    seqlen_q<=128 triggers q_stage=1, seqlen_q>128 triggers q_stage=2.
    """
    if IS_SM90:
        pytest.skip("paged KV not supported on SM90")
    device = "cuda"
    dtype = torch.bfloat16
    d, dv = 192, 128
    nheads = 16
    nheads_kv = 16

    torch.random.manual_seed(0)
    q = torch.randn(seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(seqlen_q, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(seqlen_q, nheads_kv, dv, device=device, dtype=dtype)
    cu_seqlens = torch.tensor([0, seqlen_q], dtype=torch.int32, device=device)

    # Non-paged reference
    out_ref, _ = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_q, causal=True,
    )

    # Paged
    num_pages = (seqlen_q + page_size - 1) // page_size
    k_cache_paged = torch.zeros(num_pages, page_size, nheads_kv, d, device=device, dtype=dtype)
    v_cache_paged = torch.zeros(num_pages, page_size, nheads_kv, dv, device=device, dtype=dtype)
    for i in range(seqlen_q):
        k_cache_paged[i // page_size, i % page_size] = k[i]
        v_cache_paged[i // page_size, i % page_size] = v[i]
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([seqlen_q], dtype=torch.int32, device=device)

    out, _ = flash_attn_varlen_func(
        q, k_cache_paged, v_cache_paged,
        cu_seqlens_q=cu_seqlens, cu_seqlens_k=None,
        max_seqlen_q=seqlen_q, max_seqlen_k=None,
        seqused_k=cache_seqlens, page_table=page_table, causal=True,
    )

    if is_fake_mode():
        return

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    assert torch.equal(out, out_ref)


@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("seqlen_q", [128, 512, 2048])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_hd256_sm100_tma(seqlen_q, num_splits):
    """TMA paged KV in the SM100 hd256 forward.

    Verifies paged KV (page_table + TMA) matches the non-paged varlen reference
    and is deterministic across runs. page_size must equal tile_n=128.
    """
    if not IS_SM100:
        pytest.skip("SM100-specific paged hd256 test")
    device = "cuda"
    dtype = torch.bfloat16
    d = 256
    batch_size = 2
    nheads = 16
    nheads_kv = 16
    page_size = 128
    assert seqlen_q % page_size == 0

    torch.random.manual_seed(0)
    q = torch.randn(batch_size * seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size * seqlen_q, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size * seqlen_q, nheads_kv, d, device=device, dtype=dtype)
    cu_seqlens_q = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device) * seqlen_q
    cu_seqlens_k = cu_seqlens_q.clone()

    # Non-paged, unsplit reference (varlen).
    out_ref, _ = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_q,
    )

    # Repack into paged layout: (total_pages, page_size, nheads_kv, d).
    num_pages_per_seq = seqlen_q // page_size
    total_pages = batch_size * num_pages_per_seq
    k_paged = torch.zeros(total_pages, page_size, nheads_kv, d, device=device, dtype=dtype)
    v_paged = torch.zeros(total_pages, page_size, nheads_kv, d, device=device, dtype=dtype)
    for b in range(batch_size):
        for s in range(seqlen_q):
            pi = b * num_pages_per_seq + s // page_size
            po = s % page_size
            k_paged[pi, po] = k[b * seqlen_q + s]
            v_paged[pi, po] = v[b * seqlen_q + s]
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).reshape(
        batch_size, num_pages_per_seq
    )

    # Paged via the TMA paged path — run twice for determinism.
    out_paged_0, _ = flash_attn_varlen_func(
        q, k_paged, v_paged,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=None,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_q,
        page_table=page_table, num_splits=num_splits,
    )
    out_paged_1, _ = flash_attn_varlen_func(
        q, k_paged, v_paged,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=None,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_q,
        page_table=page_table, num_splits=num_splits,
    )

    if is_fake_mode():
        return

    print(f"Paged vs non-paged max diff: {(out_paged_0 - out_ref).abs().max().item()}")
    print(f"Paged determinism diff: {(out_paged_1 - out_paged_0).abs().max().item()}")
    # SplitKV rounds the fp32 combine to bf16 once more than the unsplit path.
    atol = 1e-3 if num_splits == 1 else 4e-3
    assert torch.allclose(out_paged_0, out_ref, atol=atol, rtol=1e-3), "Paged output does not match non-paged reference"
    assert torch.equal(out_paged_1, out_paged_0), "Paged output is not deterministic"


@pytest.mark.parametrize("nheads_kv", [2, 4, 8])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_hd256_sm100_tma_gqa(nheads_kv):
    """Paged GQA must select the same KV head as the dense reference."""
    if not IS_SM100:
        pytest.skip("SM100-specific paged hd256 test")
    device = "cuda"
    dtype = torch.bfloat16
    d = 256
    batch_size = 2
    nheads = 16
    page_size = 128
    seqlen_q = 512
    assert nheads % nheads_kv == 0 and seqlen_q % page_size == 0

    torch.random.manual_seed(0)
    q = torch.randn(batch_size * seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size * seqlen_q, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size * seqlen_q, nheads_kv, d, device=device, dtype=dtype)
    cu_seqlens_q = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device) * seqlen_q
    cu_seqlens_k = cu_seqlens_q.clone()

    out_ref, _ = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_q,
    )

    num_pages_per_seq = seqlen_q // page_size
    total_pages = batch_size * num_pages_per_seq
    k_paged = torch.zeros(total_pages, page_size, nheads_kv, d, device=device, dtype=dtype)
    v_paged = torch.zeros(total_pages, page_size, nheads_kv, d, device=device, dtype=dtype)
    for b in range(batch_size):
        for s in range(seqlen_q):
            pi = b * num_pages_per_seq + s // page_size
            po = s % page_size
            k_paged[pi, po] = k[b * seqlen_q + s]
            v_paged[pi, po] = v[b * seqlen_q + s]
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).reshape(
        batch_size, num_pages_per_seq
    )

    out_paged, _ = flash_attn_varlen_func(
        q, k_paged, v_paged,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=None,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_q,
        page_table=page_table,
    )

    if is_fake_mode():
        return

    print(f"GQA nheads_kv={nheads_kv} paged vs non-paged max diff: {(out_paged - out_ref).abs().max().item()}")
    assert torch.allclose(out_paged, out_ref, atol=1e-3, rtol=1e-3), (
        f"Paged GQA output does not match non-paged reference (nheads_kv={nheads_kv})"
    )


@pytest.mark.parametrize("head_dim", [128, 256])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_sm100_tma_capacity(head_dim):
    """Paged KV remaps shuffled pages and attends full capacity without seqused_k."""
    if not IS_SM100:
        pytest.skip("SM100-specific paged KV test")
    device = "cuda"
    dtype = torch.bfloat16
    d = head_dim
    batch_size = 2
    nheads = 16
    nheads_kv = 16
    page_size = 128
    seqlen_q = 512
    num_pages_per_seq = seqlen_q // page_size
    total_pages = batch_size * num_pages_per_seq

    torch.random.manual_seed(42)
    q = torch.randn(batch_size * seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size * seqlen_q, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size * seqlen_q, nheads_kv, d, device=device, dtype=dtype)
    cu_seqlens_q = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device) * seqlen_q
    cu_seqlens_k = cu_seqlens_q.clone()

    out_ref, _ = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_q,
    )

    # Shuffle physical pages: reverse order within each batch item.
    # Build as Python list of ints to avoid .item() calls on FakeTensors during compilation.
    perm = [
        list(range((b + 1) * num_pages_per_seq - 1, b * num_pages_per_seq - 1, -1))
        for b in range(batch_size)
    ]
    page_table = torch.tensor(perm, dtype=torch.int32, device=device)

    k_paged = torch.zeros(total_pages, page_size, nheads_kv, d, device=device, dtype=dtype)
    v_paged = torch.zeros(total_pages, page_size, nheads_kv, d, device=device, dtype=dtype)
    for b in range(batch_size):
        for s in range(seqlen_q):
            phys = perm[b][s // page_size]  # Python int, safe in FakeTensorMode
            po = s % page_size
            k_paged[phys, po] = k[b * seqlen_q + s]
            v_paged[phys, po] = v[b * seqlen_q + s]

    out_paged, _ = flash_attn_varlen_func(
        q, k_paged, v_paged,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=None,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_q // 2,
        page_table=page_table,
    )

    if is_fake_mode():
        return

    print(f"Shuffled paged vs non-paged max diff: {(out_paged - out_ref).abs().max().item()}")
    assert torch.allclose(out_paged, out_ref, atol=1e-3, rtol=1e-3), (
        "Shuffled paged output does not match non-paged reference"
    )


@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("seqlen_q", [1, 120])
@pytest.mark.parametrize("max_seqlen_k_mode", ["batch_max", "page_aligned"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_paged_hd256_sm100_tma_seqused_k(max_seqlen_k_mode, seqlen_q, num_splits):
    """Check paged seqused_k and dense varlen against the fp32 reference for batch-max and
    capacity extents."""
    if not IS_SM100:
        pytest.skip("SM100-specific paged hd256 test")
    device = "cuda"
    dtype = torch.bfloat16
    d = 256
    nheads = 8
    nheads_kv = 8
    page_size = 128
    # Allocated KV capacity per sequence (the page_table spans all of it).
    seqlen_k_alloc = 512
    num_pages_per_seq = seqlen_k_alloc // page_size
    # Per-batch actual lengths: page-aligned, one past a page boundary, and
    # mid-page. The batch maximum (257) is deliberately not page-aligned and
    # needs only 3 of the table's 4 pages.
    seqused_k_list = [128, 129, 257]
    batch_size = len(seqused_k_list)
    total_pages = batch_size * num_pages_per_seq
    assert all(seqlen_q <= s <= seqlen_k_alloc for s in seqused_k_list)
    max_seqlen_k = max(seqused_k_list) if max_seqlen_k_mode == "batch_max" else seqlen_k_alloc
    # The shape under test: the table is wider than the requested extent needs.
    if max_seqlen_k_mode == "batch_max":
        assert max_seqlen_k % page_size != 0
        assert -(-max_seqlen_k // page_size) < num_pages_per_seq

    torch.random.manual_seed(0)
    q = torch.randn(batch_size * seqlen_q, nheads, d, device=device, dtype=dtype)
    cu_seqlens_q = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device) * seqlen_q
    # Packed dense K/V holding only the used tokens of each sequence.
    k_offsets = [0] + list(itertools.accumulate(seqused_k_list))
    k = torch.randn(k_offsets[-1], nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(k_offsets[-1], nheads_kv, d, device=device, dtype=dtype)
    cu_seqlens_k = torch.tensor(k_offsets, dtype=torch.int32, device=device)
    seqused_k = torch.tensor(seqused_k_list, dtype=torch.int32, device=device)

    # Dense varlen reference over the exact per-batch lengths.
    out_ref, _ = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen_q, max_seqlen_k=max(seqused_k_list),
        causal=True,
    )

    # Paged layout at full capacity, everything past seqused_k poisoned.
    # Use finite poison: masked PV terms still evaluate 0 * V, so NaNs would
    # contaminate valid output.
    k_paged = torch.full(
        (total_pages, page_size, nheads_kv, d), 300.0, device=device, dtype=dtype
    )
    v_paged = torch.full_like(k_paged, 300.0)
    for b in range(batch_size):
        for s in range(seqused_k_list[b]):
            pi = b * num_pages_per_seq + s // page_size
            po = s % page_size
            k_paged[pi, po] = k[k_offsets[b] + s]
            v_paged[pi, po] = v[k_offsets[b] + s]
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).reshape(
        batch_size, num_pages_per_seq
    )

    out_paged, _ = flash_attn_varlen_func(
        q, k_paged, v_paged,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=None,
        max_seqlen_q=seqlen_q, max_seqlen_k=max_seqlen_k,
        page_table=page_table,
        seqused_k=seqused_k,
        causal=True,
        num_splits=num_splits,
    )

    # With seqused_k at the allocated capacity every position is legitimately
    # attended (poison included), so passing seqused_k must be indistinguishable
    # from not passing it at all.
    seqused_full = torch.full(
        (batch_size,), seqlen_k_alloc, dtype=torch.int32, device=device
    )
    out_full_seqused, _ = flash_attn_varlen_func(
        q, k_paged, v_paged,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=None,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_k_alloc,
        page_table=page_table,
        seqused_k=seqused_full,
        causal=True,
        num_splits=num_splits,
    )
    out_no_seqused, _ = flash_attn_varlen_func(
        q, k_paged, v_paged,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=None,
        max_seqlen_q=seqlen_q, max_seqlen_k=seqlen_k_alloc,
        page_table=page_table,
        causal=True,
        num_splits=num_splits,
    )

    if is_fake_mode():
        return

    print(f"Paged seqused_k vs dense varlen max diff: {(out_paged - out_ref).abs().max().item()}")
    assert out_paged.isfinite().all(), "Paged seqused_k output is not finite"
    # The poison is ~300 against unit-normal data: any leak past seqused_k moves
    # the output far outside the reference's range.
    assert out_paged.abs().max().item() < 10.0, (
        "Paged seqused_k output has poison-scale magnitudes: KV past seqused_k leaked"
    )
    # Paged and dense varlen may run different kernels (SM100 SwapAB decode for seqlen_q=1), so
    # each is checked against the fp32 reference over the used tokens.
    max_used = max(seqused_k_list)
    k_pad = torch.zeros(batch_size, max_used, nheads_kv, d, device=device, dtype=dtype)
    v_pad = torch.zeros_like(k_pad)
    for b, used in enumerate(seqused_k_list):
        k_pad[b, :used] = k[k_offsets[b] : k_offsets[b + 1]]
        v_pad[b, :used] = v[k_offsets[b] : k_offsets[b + 1]]
    key_padding_mask = (
        torch.arange(max_used, device=device)[None, :] < seqused_k[:, None]
    )
    q_pad = q.reshape(batch_size, seqlen_q, nheads, d)
    fp32_ref, _ = attention_ref(
        q_pad, k_pad, v_pad, key_padding_mask=key_padding_mask, causal=True
    )
    pt_ref, _ = attention_ref(
        q_pad, k_pad, v_pad, key_padding_mask=key_padding_mask, causal=True,
        upcast=False, reorder_ops=True,
    )
    for name, out in (("paged seqused_k", out_paged), ("dense varlen", out_ref)):
        check_tensor_vs_ref(name, out.reshape_as(fp32_ref).float(), fp32_ref, pt_ref.float())
    assert torch.equal(out_full_seqused, out_no_seqused), (
        "seqused_k equal to the allocated length must match the non-seqused path"
    )


@pytest.mark.parametrize("head_dim", [4, 148, 288])
def test_flash_attn_invalid_head_dim(head_dim):
    device = "cuda"
    dtype = torch.bfloat16
    batch_size, seqlen, nheads = 1, 64, 4

    q = torch.randn(batch_size, seqlen, nheads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen, nheads, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen, nheads, head_dim, device=device, dtype=dtype)

    with pytest.raises(AssertionError, match=re.escape(f"(head_dim, head_dim_v)=({head_dim}, {head_dim}) is not supported on SM")):
        flash_attn_func(q, k, v)


# ---------------------------------------------------------------------------
# Regression test: seqlen_k=0 must not crash (CUDA graph padding scenario)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [128, 192])
@pytest.mark.parametrize("seqlen_q", [1, 64, 128, 256])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_seqlen_k_zero(seqlen_q, d, causal):
    """K/V with physical seqlen dim == 0 must not crash.

    seqlen_k == 0 violates two downstream invariants, producing two
    different crashes depending on the mask:

      causal=False -> TMA descriptor over a 0-length K tensor goes OOB
                      on first tile load -> PTX IllegalInstruction.

      causal=True  -> SingleTileLPTScheduler's L2-swizzle heuristic in
                      tile_scheduler.py evaluates
                          size_l2 // (seqlen_k * (d + d_v) * elem_size)
                      -> host SIGFPE before the kernel launches.

    Varlen paths (cu_seqlens_k / seqused_k with K physical seqlen > 0)
    are not exercised here: per-batch empty slots are already handled
    by the kernel's fake-iteration path and do not hit either invariant.
    """
    if IS_SM90:
        pytest.skip("SM90 uses a different kernel path")

    device = "cuda"
    dtype = torch.bfloat16
    dv = 128 if d == 192 else d
    batch_size = 4
    nheads = 16
    nheads_kv = 16

    torch.manual_seed(0)

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    # K/V have physical seqlen dim == 0 — this is what crashes on unpatched FA4.
    # causal=False hits GPU IllegalInstruction (TMA OOB on 0-length K tensor).
    # causal=True  hits host SIGFPE in tile_scheduler.py LPT L2-swizzle heuristic
    #              (size_l2 // size_one_head with size_one_head = seqlen_k*... = 0).
    k = torch.empty(batch_size, 0, nheads_kv, d, device=device, dtype=dtype)
    v = torch.empty(batch_size, 0, nheads_kv, dv, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal)

    if is_fake_mode():
        return

    # No crash above already validates the fix. Below validates the contract
    # the early-return promises: zero output, -inf LSE.
    assert out.shape == (batch_size, seqlen_q, nheads, dv), \
        f"Unexpected output shape: {out.shape}"
    assert torch.all(out == 0).item(), \
        f"Expected all-zero output when seqlen_k=0, got max={out.abs().max().item():.6f}"
    if lse is not None:
        assert torch.all(torch.isinf(lse) & (lse < 0)).item(), \
            f"Expected all -inf LSE when seqlen_k=0, got: {lse}"


# ---------------------------------------------------------------------------
# Regression test (#2503): empty Q workload must not crash with ZeroDivisionError
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "shape",
    [
        # (batch_size, seqlen_q) — the product drives num_splits_heuristic's divisor.
        (2, 0),  # seqlen_q == 0 (common in CUDA graph padding)
        (0, 64), # batch_size == 0 (empty microbatch)
    ],
)
@pytest.mark.parametrize("causal", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_empty_q_dense(shape, causal):
    """Dense (non-varlen) path must not raise ZeroDivisionError when Q is empty.

    num_splits_heuristic divides num_SMs by total_mblocks = batch_size * num_head_kv
    * num_m_blocks. When seqlen_q == 0 or batch_size == 0, total_mblocks collapses
    to 0 and the division crashes. The existing seqlen_k == 0 early-exit does not
    cover this case. Regression for
    https://github.com/Dao-AILab/flash-attention/issues/2503.
    """
    batch_size, seqlen_q = shape
    device = "cuda"
    dtype = torch.bfloat16
    d = 128
    nheads = 16
    nheads_kv = 16
    # Pick seqlen_k large enough that num_n_blocks > 4 so the heuristic's own
    # `num_n_blocks <= 4` early-return does not mask the bug.
    seqlen_k = 4096

    torch.manual_seed(0)

    q = torch.empty(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal)

    if is_fake_mode():
        return

    assert out.shape == (batch_size, seqlen_q, nheads, d), \
        f"Unexpected output shape: {out.shape}"
    # With zero elements these are vacuously true, but we still want to assert
    # the function returned cleanly rather than erroring out.
    assert out.numel() == 0
    if lse is not None:
        assert lse.numel() == 0


@pytest.mark.parametrize("causal", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_empty_q_varlen(causal):
    """Varlen path must not raise ZeroDivisionError when total_q == 0.

    Parallels test_flash_attn_empty_q_dense for the cu_seqlens_q path, where
    total_q = q.shape[0] feeds into total_mblocks. Regression for
    https://github.com/Dao-AILab/flash-attention/issues/2503.
    """
    device = "cuda"
    dtype = torch.bfloat16
    d = 128
    nheads = 16
    nheads_kv = 16
    batch_size = 2
    seqlen_k_per_batch = 2048

    torch.manual_seed(0)

    # All zero-length Q sequences — total_q == 0 while cu_seqlens_q is well-formed.
    cu_seqlens_q = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor(
        [0, seqlen_k_per_batch, 2 * seqlen_k_per_batch],
        dtype=torch.int32, device=device,
    )
    total_k = 2 * seqlen_k_per_batch

    q = torch.empty(0, nheads, d, device=device, dtype=dtype)
    k = torch.randn(total_k, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(total_k, nheads_kv, d, device=device, dtype=dtype)

    out, lse = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=0, max_seqlen_k=seqlen_k_per_batch,
        causal=causal,
    )

    if is_fake_mode():
        return

    assert out.shape == (0, nheads, d), f"Unexpected output shape: {out.shape}"
    assert out.numel() == 0
    if lse is not None:
        assert lse.numel() == 0


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "batch_size,seqlen_q,seqlen_k",
    [
        (2, 0, 32),
        (2, 32, 0),
        (0, 32, 32),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_empty_backward_dense(batch_size, seqlen_q, seqlen_k, causal):
    """Dense backward returns zero gradients when the attention workload is empty."""
    device = "cuda"
    dtype = torch.bfloat16
    nheads = 4
    d = 64

    q = torch.randn(
        batch_size, seqlen_q, nheads, d,
        device=device, dtype=dtype, requires_grad=True,
    )
    k = torch.randn(
        batch_size, seqlen_k, nheads, d,
        device=device, dtype=dtype, requires_grad=True,
    )
    v = torch.randn(
        batch_size, seqlen_k, nheads, d,
        device=device, dtype=dtype, requires_grad=True,
    )

    out, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    grads = torch.autograd.grad(
        (out, lse),
        (q, k, v),
        (torch.randn_like(out), torch.randn_like(lse)),
    )

    if is_fake_mode():
        return
    for grad, tensor in zip(grads, (q, k, v)):
        assert grad.shape == tensor.shape
        assert torch.count_nonzero(grad).item() == 0


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("total_q,total_k", [(0, 64), (64, 0), (0, 0)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_empty_backward_varlen(total_q, total_k, causal):
    """Varlen backward returns zero gradients when all Q or K sequences are empty."""
    device = "cuda"
    dtype = torch.bfloat16
    nheads = 4
    d = 64
    batch_size = 2

    q = torch.randn(total_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(total_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(total_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    cu_seqlens_q = torch.tensor(
        [0, total_q // 2, total_q], device=device, dtype=torch.int32,
    )
    cu_seqlens_k = torch.tensor(
        [0, total_k // 2, total_k], device=device, dtype=torch.int32,
    )

    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=total_q // batch_size,
        max_seqlen_k=total_k // batch_size,
        causal=causal,
        return_lse=True,
    )
    grads = torch.autograd.grad(
        (out, lse),
        (q, k, v),
        (torch.randn_like(out), torch.randn_like(lse)),
    )

    if is_fake_mode():
        return
    for grad, tensor in zip(grads, (q, k, v)):
        assert grad.shape == tensor.shape
        assert torch.count_nonzero(grad).item() == 0


@pytest.mark.parametrize("seqlen_q,seqlen_k", [(32, 0), (0, 32)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_empty_backward_preallocated_outputs(
    seqlen_q, seqlen_k, monkeypatch
):
    """The shortcut reuses gradient buffers without compiling backward kernels."""
    device = "cuda"
    dtype = torch.bfloat16
    batch_size = 2
    nheads = 4
    d = 64

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)
    v = torch.randn_like(k)
    out, lse, *_ = _flash_attn_fwd(q, k, v, return_lse=True)
    dq = torch.ones_like(q)
    dk = torch.ones_like(k)
    dv = torch.ones_like(v)

    backward_stages = (_bwd_preprocess, _flash_attn_bwd, _bwd_postprocess_convert)
    test_caches = tuple(JITCache() for _ in backward_stages)
    for stage, cache in zip(backward_stages, test_caches):
        monkeypatch.setattr(stage, "compile_cache", cache)

    grads = _flash_attn_bwd(
        q, k, v, out, torch.randn_like(out), lse, dq=dq, dk=dk, dv=dv,
    )

    assert all(not cache.cache for cache in test_caches)
    assert grads[0] is dq
    assert grads[1] is dk
    assert grads[2] is dv
    if is_fake_mode():
        return
    for grad in grads:
        assert torch.count_nonzero(grad).item() == 0


@pytest.mark.parametrize("seqlen_k", [512, 1024])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_ex2_emu_decode_prefill_consistency(seqlen_k):
    """Decode↔prefill must be bitwise consistent for MLA (192,128).

    Regression test: paged decode (seqlen_q=1) vs non-paged prefill
    (seqlen_q=full) for MLA shapes must produce identical outputs for the
    last query position.
    """
    if IS_SM90:
        pytest.skip("ex2_emu is SM100+ only")

    device = "cuda"
    dtype = torch.bfloat16
    d, dv = 192, 128
    nheads = nheads_kv = 16

    torch.random.manual_seed(0)
    q = torch.randn(seqlen_k, nheads, d, device=device, dtype=dtype)
    k = torch.randn(seqlen_k, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(seqlen_k, nheads_kv, dv, device=device, dtype=dtype)

    # Prefill: full sequence, non-paged, causal
    cu = torch.tensor([0, seqlen_k], dtype=torch.int32, device=device)
    out_prefill, _ = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=seqlen_k, max_seqlen_k=seqlen_k,
        causal=True,
    )

    # Decode: seqlen_q=1 at last position, paged KV, causal
    page_size = 128
    num_pages = (seqlen_k + page_size - 1) // page_size
    k_cache = torch.zeros(num_pages, page_size, nheads_kv, d, device=device, dtype=dtype)
    v_cache = torch.zeros(num_pages, page_size, nheads_kv, dv, device=device, dtype=dtype)
    for i in range(seqlen_k):
        k_cache[i // page_size, i % page_size] = k[i]
        v_cache[i // page_size, i % page_size] = v[i]
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([seqlen_k], dtype=torch.int32, device=device)

    out_decode, _ = flash_attn_varlen_func(
        q[-1:], k_cache, v_cache,
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        cu_seqlens_k=None,
        max_seqlen_q=1, max_seqlen_k=None,
        seqused_k=cache_seqlens, page_table=page_table,
        causal=True,
    )

    if is_fake_mode():
        return

    max_diff = (out_prefill[-1] - out_decode[0]).abs().max().item()
    print(f"decode↔prefill max diff: {max_diff}")
    assert torch.equal(out_prefill[-1], out_decode[0]), (
        f"decode↔prefill diverged: max_diff={max_diff}."
    )
@pytest.mark.skipif(not IS_SM100, reason="SplitKV is only supported on SM100")
@pytest.mark.skipif(DISABLE_SPLIT, reason="SplitKV disabled")
@pytest.mark.parametrize("causal", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_varlen_seqlen_k_per_split(causal):
    """seqlen_k_per_split pins each split to a fixed KV extent.

    seqlens[0] is deliberately not a multiple of either split size, and both
    sizes yield the same num_splits_dynamic (5). So they agree on how many
    splits to launch and differ only in where the split boundaries fall:
    {8,8,8,8,1} blocks vs {7,7,7,7,5}. If the kernel ignored the requested
    extent and fell back to ceil(n_blocks / num_splits_dynamic), both would
    use 7 and the two outputs would be bitwise identical.

    Also checks the batch invariance this buys: a sequence's split boundaries,
    and hence its output bitwise, do not depend on its companions.
    """
    device = "cuda"
    dtype = torch.bfloat16
    d = 128
    nheads = nheads_kv = 4
    num_splits = 8
    # Longest first so max_seqlen_k (and hence the tile config) matches across calls.
    seqlens = [4224, 1024, 2048]

    torch.random.manual_seed(0)
    qs = [torch.randn(s, nheads, d, device=device, dtype=dtype) for s in seqlens]
    ks = [torch.randn(s, nheads_kv, d, device=device, dtype=dtype) for s in seqlens]
    vs = [torch.randn(s, nheads_kv, d, device=device, dtype=dtype) for s in seqlens]

    def run(n, seqlen_k_per_split):
        cu = torch.tensor([0] + list(itertools.accumulate(seqlens[:n])),
                          dtype=torch.int32, device=device)
        out, _ = flash_attn_varlen_func(
            torch.cat(qs[:n]), torch.cat(ks[:n]), torch.cat(vs[:n]),
            cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=seqlens[0], max_seqlen_k=seqlens[0],
            causal=causal,
            num_splits=num_splits,
            seqlen_k_per_split=seqlen_k_per_split,
        )
        return out

    out_1024 = run(1, 1024)
    out_896 = run(1, 896)
    out_1024_batched = run(len(seqlens), 1024)

    if is_fake_mode():
        return

    out_ref, _ = attention_ref(
        qs[0].unsqueeze(0), ks[0].unsqueeze(0), vs[0].unsqueeze(0), causal=causal
    )
    out_pt, _ = attention_ref(
        qs[0].unsqueeze(0), ks[0].unsqueeze(0), vs[0].unsqueeze(0), causal=causal,
        upcast=False, reorder_ops=True,
    )
    # Catches a split extent that silently drops or double-counts KV blocks.
    pt_err = (out_pt - out_ref).abs().max().item()
    for name, out in [("1024", out_1024), ("896", out_896)]:
        err = (out.unsqueeze(0) - out_ref).abs().max().item()
        assert err <= 2 * pt_err + 1e-4, (
            f"seqlen_k_per_split={name} inaccurate: {err} vs pytorch {pt_err}."
        )

    assert not torch.equal(out_1024, out_896), (
        "seqlen_k_per_split did not reach the kernel: split sizes 1024 and 896 "
        "produced bitwise identical output."
    )

    first = out_1024_batched[: seqlens[0]]
    max_diff = (out_1024 - first).abs().max().item()
    assert torch.equal(out_1024, first), (
        f"seqlen_k_per_split not batch-invariant: max_diff={max_diff}."
    )


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100/SM110 backward K/V tail zero-fill")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nheads_kv", [8, 2])
@pytest.mark.parametrize("disable_2cta", [False, True])
@pytest.mark.parametrize("varlen", [True, False])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm100_bwd_unused_kv_tail(
    monkeypatch, dtype, d, causal, nheads_kv, disable_2cta, varlen
):
    """K/V rows past seqused_k must not reach dQ/dK/dV, in the packed (cu_seqlens_k) and the
    dense (batch, seqlen, heads, d) layout.

    The backward is KV-stationary: dP = dO @ V^T and dQ = dS @ K read whole K/V tiles, and the
    masked dS is exactly zero past the sequence end, but 0 * NaN = NaN unless the K/V TMA loads
    are bounded by the logical sequence length. The backward kernel is driven directly from a
    clean forward so the check does not depend on the forward's own handling of the V tail.
    disable_2cta covers both the 1-CTA K/V loads and the 2-CTA transposed-K (Kt) load.
    """
    from flash_attn.cute import utils

    monkeypatch.setattr(utils, "_fa_disable_2cta_enabled", disable_2cta)
    torch.manual_seed(0)
    nheads = 8
    lengths = [100, 256, 37, 200, 129]
    batch, capacity = len(lengths), 256
    seqused_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    if varlen:
        q = torch.randn(sum(lengths), nheads, d, device="cuda", dtype=dtype)
        k = torch.randn(batch * capacity, nheads_kv, d, device="cuda", dtype=dtype)
        v = torch.randn(batch * capacity, nheads_kv, d, device="cuda", dtype=dtype)
        cu_seqlens_q = torch.tensor(
            [0] + list(itertools.accumulate(lengths)), device="cuda", dtype=torch.int32
        )
        cu_seqlens_k = torch.arange(
            0, (batch + 1) * capacity, capacity, device="cuda", dtype=torch.int32
        )
        kwargs = dict(
            causal=causal,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k,
            max_seqlen_q=max(lengths),
            max_seqlen_k=capacity,
        )
    else:
        seqlen_q = 128
        q = torch.randn(batch, seqlen_q, nheads, d, device="cuda", dtype=dtype)
        k = torch.randn(batch, capacity, nheads_kv, d, device="cuda", dtype=dtype)
        v = torch.randn(batch, capacity, nheads_kv, d, device="cuda", dtype=dtype)
        kwargs = dict(
            causal=causal, seqused_k=seqused_k, max_seqlen_q=seqlen_q, max_seqlen_k=capacity
        )
    out, lse = flash_attn_varlen_func(q, k, v, return_lse=True, **kwargs)
    dout = torch.randn_like(out)

    def backward(k_in, v_in):
        dq, dk, dv = _flash_attn_bwd(q, k_in, v_in, out, dout, lse, **kwargs)[:3]
        return dq, dk, dv

    # The poisoned runs below reuse exactly these kernels, so this is the whole compile set.
    ref = backward(k, v)
    if is_fake_mode():
        return

    valid = torch.zeros(batch, capacity, dtype=torch.bool, device="cuda")
    for b, length in enumerate(lengths):
        valid[b, :length] = True
    if varlen:
        valid = valid.flatten()
    # dQ and the GQA dK/dV go through fp32 reduce-adds whose order is not fixed, so the clean
    # and poisoned runs can differ by an ulp; a NaN tail that leaks shows up as NaN, not as ulps.
    eps = torch.finfo(dtype).eps
    for poison in ("k", "v", "kv"):
        k_nan, v_nan = k.clone(), v.clone()
        if "k" in poison:
            k_nan[~valid] = float("nan")
        if "v" in poison:
            v_nan[~valid] = float("nan")
        dq, dk, dv = backward(k_nan, v_nan)
        for name, got, want in zip(("dq", "dk", "dv"), (dq, dk, dv), ref):
            if name != "dq":
                # dK/dV rows past seqused_k are never written; compare the valid rows only.
                got, want = got[valid], want[valid]
            assert got.isfinite().all(), f"{poison}: {name} has NaN/Inf"
            torch.testing.assert_close(
                got, want, atol=4 * eps * want.abs().max().item(), rtol=4 * eps
            )


@pytest.mark.skipif(not IS_SM90, reason="SM90 backward K/V tail zero-fill")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nheads_kv", [8, 2])
@pytest.mark.parametrize("varlen", [True, False])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm90_bwd_unused_kv_tail(dtype, d, causal, nheads_kv, varlen):
    """K/V rows past seqused_k must not reach dQ/dK/dV, in the packed (cu_seqlens_k) and the
    dense (batch, seqlen, heads, d) layout.

    The backward is KV-stationary: dP = dO @ V^T and dQ = dS @ K read whole K/V tiles, and the
    masked dS is exactly zero past the sequence end, but 0 * NaN = NaN unless the K/V TMA loads
    are bounded by the logical sequence length. The backward kernel is driven directly from a
    clean forward so the check does not depend on the forward's own handling of the V tail.
    """
    torch.manual_seed(0)
    nheads = 8
    lengths = [100, 256, 37, 200, 129]
    batch, capacity = len(lengths), 256
    seqused_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    if varlen:
        q = torch.randn(sum(lengths), nheads, d, device="cuda", dtype=dtype)
        k = torch.randn(batch * capacity, nheads_kv, d, device="cuda", dtype=dtype)
        v = torch.randn(batch * capacity, nheads_kv, d, device="cuda", dtype=dtype)
        cu_seqlens_q = torch.tensor(
            [0] + list(itertools.accumulate(lengths)), device="cuda", dtype=torch.int32
        )
        cu_seqlens_k = torch.arange(
            0, (batch + 1) * capacity, capacity, device="cuda", dtype=torch.int32
        )
        kwargs = {
            "causal": causal,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_k,
            "seqused_k": seqused_k,
            "max_seqlen_q": max(lengths),
            "max_seqlen_k": capacity,
        }
    else:
        seqlen_q = 128
        q = torch.randn(batch, seqlen_q, nheads, d, device="cuda", dtype=dtype)
        k = torch.randn(batch, capacity, nheads_kv, d, device="cuda", dtype=dtype)
        v = torch.randn(batch, capacity, nheads_kv, d, device="cuda", dtype=dtype)
        kwargs = {
            "causal": causal,
            "seqused_k": seqused_k,
            "max_seqlen_q": seqlen_q,
            "max_seqlen_k": capacity,
        }
    out, lse = flash_attn_varlen_func(q, k, v, return_lse=True, **kwargs)
    dout = torch.randn_like(out)

    def backward(k_in, v_in):
        dq, dk, dv = _flash_attn_bwd(q, k_in, v_in, out, dout, lse, **kwargs)[:3]
        return dq, dk, dv

    # The poisoned runs below reuse exactly these kernels, so this is the whole compile set.
    ref = backward(k, v)
    if is_fake_mode():
        return

    valid = torch.zeros(batch, capacity, dtype=torch.bool, device="cuda")
    for b, length in enumerate(lengths):
        valid[b, :length] = True
    if varlen:
        valid = valid.flatten()
    # dQ and the GQA dK/dV go through fp32 reduce-adds whose order is not fixed, so the clean
    # and poisoned runs can differ by an ulp; a NaN tail that leaks shows up as NaN, not as ulps.
    eps = torch.finfo(dtype).eps
    for poison in ("k", "v", "kv"):
        k_nan, v_nan = k.clone(), v.clone()
        if "k" in poison:
            k_nan[~valid] = float("nan")
        if "v" in poison:
            v_nan[~valid] = float("nan")
        dq, dk, dv = backward(k_nan, v_nan)
        for name, got, want in zip(("dq", "dk", "dv"), (dq, dk, dv), ref):
            if name != "dq":
                # dK/dV rows past seqused_k are never written; compare the valid rows only.
                got, want = got[valid], want[valid]
            assert got.isfinite().all(), f"{poison}: {name} has NaN/Inf"
            torch.testing.assert_close(
                got, want, atol=4 * eps * want.abs().max().item(), rtol=4 * eps
            )


@pytest.mark.skipif(not IS_SM90, reason="SM90 forward V tail zero-fill")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nheads_kv", [8, 2])
@pytest.mark.parametrize("varlen", [True, False])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm90_fwd_unused_v_tail(dtype, d, causal, nheads_kv, varlen):
    """V rows past seqused_k must not reach the output, in the packed (cu_seqlens_k) and the
    dense (batch, seqlen, heads, d) layout.

    Masking makes P exactly zero past the sequence end, but 0 * NaN = NaN in O = P @ V unless
    the V TMA load is bounded by the logical sequence length. With the bound, the tail is
    zero-filled by TMA, so a NaN tail and a zero tail give bitwise identical outputs.
    """
    torch.manual_seed(0)
    nheads = 8
    lengths = [100, 256, 37, 200, 129]
    batch, capacity = len(lengths), 256
    seqused_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    if varlen:
        q = torch.randn(sum(lengths), nheads, d, device="cuda", dtype=dtype)
        k = torch.randn(batch * capacity, nheads_kv, d, device="cuda", dtype=dtype)
        v = torch.randn(batch * capacity, nheads_kv, d, device="cuda", dtype=dtype)
        cu_seqlens_q = torch.tensor(
            [0] + list(itertools.accumulate(lengths)), device="cuda", dtype=torch.int32
        )
        cu_seqlens_k = torch.arange(
            0, (batch + 1) * capacity, capacity, device="cuda", dtype=torch.int32
        )
        kwargs = {
            "causal": causal,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_k,
            "seqused_k": seqused_k,
            "max_seqlen_q": max(lengths),
            "max_seqlen_k": capacity,
        }
    else:
        seqlen_q = 128
        q = torch.randn(batch, seqlen_q, nheads, d, device="cuda", dtype=dtype)
        k = torch.randn(batch, capacity, nheads_kv, d, device="cuda", dtype=dtype)
        v = torch.randn(batch, capacity, nheads_kv, d, device="cuda", dtype=dtype)
        kwargs = {
            "causal": causal,
            "seqused_k": seqused_k,
            "max_seqlen_q": seqlen_q,
            "max_seqlen_k": capacity,
        }
    valid = torch.zeros(batch, capacity, dtype=torch.bool, device="cuda")
    for b, length in enumerate(lengths):
        valid[b, :length] = True
    if varlen:
        valid = valid.flatten()
    v_zero = v.clone()
    v_zero[~valid] = 0
    # The poisoned run below reuses exactly this kernel, so this is the whole compile set.
    ref = flash_attn_varlen_func(q, k, v_zero, **kwargs)[0]
    if is_fake_mode():
        return

    v_nan = v.clone()
    v_nan[~valid] = float("nan")
    out = flash_attn_varlen_func(q, k, v_nan, **kwargs)[0]
    assert out.isfinite().all(), "out has NaN/Inf"
    assert torch.equal(out, ref)


@pytest.mark.skipif(not IS_SM90, reason="SM90 local forward V tail")
@pytest.mark.parametrize("packed", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_flash_attn_sm90_fwd_local_unused_v_tail(packed):
    """Local-window V loads must ignore rows beyond each sequence's used length."""
    torch.manual_seed(0)
    batch, seqlen_q, capacity, nheads, nheads_kv, d = 4, 512, 640, 8, 2, 128
    lengths = (513, 319, 257, 0)
    seqused_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    if packed:
        q = torch.randn(batch * seqlen_q, nheads, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(batch * capacity, nheads_kv, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        cu_seqlens_q = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * seqlen_q
        cu_seqlens_k = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * capacity
        valid = (
            torch.arange(capacity, device="cuda")[None, :] < seqused_k[:, None]
        ).flatten()
    else:
        q = torch.randn(batch, seqlen_q, nheads, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(batch, capacity, nheads_kv, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        valid = torch.arange(capacity, device="cuda")[None, :] < seqused_k[:, None]
    v_zero = v.masked_fill(~valid[..., None, None], 0)
    kwargs = dict(
        seqused_k=seqused_k,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=capacity,
        window_size=(64, 16),
        return_lse=True,
    )
    if packed:
        kwargs.update(cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k)

    ref = flash_attn_varlen_func(q, k, v_zero, **kwargs)
    if is_fake_mode():
        return

    # The last sequence has no KV work, so even its first V row can be poisoned.
    v_nan = v.masked_fill(~valid[..., None, None], float("nan"))
    out = flash_attn_varlen_func(q, k, v_nan, **kwargs)
    assert torch.isfinite(out[0]).all()
    assert torch.equal(out[0], ref[0])
    assert torch.equal(out[1], ref[1])
    empty_out = out[0][-seqlen_q:] if packed else out[0][-1]
    empty_lse = out[1][:, -seqlen_q:] if packed else out[1][-1]
    assert (empty_out == 0).all()
    assert torch.isneginf(empty_lse).all()


# Regression tests for #3068: ragged K/V TMA loads must stay inside the tensor (the
# per-CTA descriptor rewrite), the rewritten descriptor must be acquired on every
# producer path, and the descriptor workspace must cover the schedulers' padded grid.


_RAGGED_V_BOUNDARY_SCRIPT = """
import sys, torch
from cuda.bindings import driver as cu
from flash_attn.cute.interface import flash_attn_varlen_func

pack_gqa = sys.argv[1] == "1"
torch.manual_seed(0)
batch, seqlen_q, seqlen_k, nheads, d, dv = 1, 511, 1, 6, 128, 64
q = torch.randn(batch * seqlen_q, nheads, d, device="cuda", dtype=torch.bfloat16)
k = torch.randn(batch * seqlen_k, 1, d, device="cuda", dtype=q.dtype)

# V is the tail of a VMM mapping that is followed by a reserved but unmapped guard range,
# so any TMA access past the last V row faults no matter what the allocator placed elsewhere.
def check(res):
    assert res[0] == cu.CUresult.CUDA_SUCCESS, res[0]
    return res[1] if len(res) == 2 else res[1:]

dev = torch.cuda.current_device()
prop = cu.CUmemAllocationProp()
prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
prop.location.id = dev
gran = check(cu.cuMemGetAllocationGranularity(
    prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
size, guard = gran, 4 * gran
va = check(cu.cuMemAddressReserve(size + guard, 0, 0, 0))
handle = check(cu.cuMemCreate(size, prop, 0))
check(cu.cuMemMap(va, size, 0, handle, 0))
access = cu.CUmemAccessDesc()
access.location.type, access.location.id = prop.location.type, dev
access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
check(cu.cuMemSetAccess(va, size, [access], 1))
storage = torch._C._construct_storage_from_data_pointer(int(va), torch.device("cuda", dev), size)
mapped = torch.empty(0, dtype=q.dtype, device="cuda").set_(storage).view(size // 2)
n = batch * seqlen_k * dv
v = mapped[-n:].view(batch * seqlen_k, 1, dv).normal_()
assert v.data_ptr() + n * 2 == int(va) + size

cu_q = torch.arange(0, (batch + 1) * seqlen_q, seqlen_q, device="cuda", dtype=torch.int32)
cu_k = torch.arange(0, (batch + 1) * seqlen_k, seqlen_k, device="cuda", dtype=torch.int32)
out = flash_attn_varlen_func(
    q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=seqlen_q,
    max_seqlen_k=seqlen_k, num_splits=1, pack_gqa=pack_gqa,
)[0]
torch.cuda.synchronize()
assert out.isfinite().all()
# One key per sequence: the output is that key's V row exactly.
ref = v.view(batch, 1, dv).expand(batch, seqlen_q, dv).reshape(batch * seqlen_q, 1, dv)
assert torch.equal(out, ref.expand(-1, nheads, -1))
print("ok")
"""


@pytest.mark.skipif(not (IS_SM90 or IS_SM100 or IS_SM110), reason="ragged K/V TMA loads")
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_flash_attn_ragged_v_tma_allocation_boundary(pack_gqa):
    """V ends right before a reserved, unmapped guard range, so any TMA access past the
    last valid row faults (#3068: ~128 KB of prefetch with the wrap-around descriptor;
    main faults on every run). Runs in a subprocess so a fault cannot poison this one."""
    import subprocess
    import sys

    pytest.importorskip("cuda.bindings")
    if not hasattr(torch._C, "_construct_storage_from_data_pointer"):
        pytest.skip("needs torch._C._construct_storage_from_data_pointer")
    env = dict(os.environ)
    env.pop("FLASH_ATTENTION_FAKE_TENSOR", None)
    proc = subprocess.run(
        [sys.executable, "-c", _RAGGED_V_BOUNDARY_SCRIPT, "1" if pack_gqa else "0"],
        env=env, capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stderr[-4000:]


@pytest.mark.skipif(not (IS_SM100 or IS_SM110), reason="SM100 block-sparse forward")
def test_flash_attn_sm100_ragged_v_descriptor_reuse_block_sparse():
    """Persistent CTAs rewrite the V descriptor per work tile; the block-sparse producer
    must acquire it before its loads (a missing fence lets a CTA load V with the previous
    sequence's extent, pulling NaN rows in)."""
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch

    torch.manual_seed(0)
    batch, seqlen_q, cache, nheads, d = 256, 128, 256, 4, 64
    q = torch.randn(batch, seqlen_q, nheads, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, cache, nheads, d, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = [1, 129] * (batch // 2)
    seqused_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    for i, length in enumerate(lengths):
        v[i, length:] = float("nan")
    # Every KV block up to the sequence end is attended: same result as the dense call.
    cnt = torch.tensor([(n + 127) // 128 for n in lengths], device="cuda", dtype=torch.int32)
    cnt = cnt.view(batch, 1, 1).expand(batch, nheads, 1).contiguous()
    idx = torch.arange(2, device="cuda", dtype=torch.int32)
    idx = idx.view(1, 1, 1, 2).expand(batch, nheads, 1, 2).contiguous()
    sparse = BlockSparseTensorsTorch(
        cnt, idx, torch.zeros_like(cnt), torch.zeros_like(idx), block_size=(128, 128)
    )
    kwargs = dict(seqused_k=seqused_k, num_splits=1, pack_gqa=False)
    ref = _flash_attn_fwd(q, k, v, **kwargs)[0]
    assert ref.isfinite().all()
    for _ in range(3):
        out = _flash_attn_fwd(q, k, v, block_sparse_tensors=sparse, **kwargs)[0]
        assert out.isfinite().all()
        torch.testing.assert_close(out, ref, atol=0.02, rtol=0.02)


@pytest.mark.skipif(not (IS_SM90 or IS_SM100 or IS_SM110), reason="ragged K/V TMA loads")
@pytest.mark.parametrize("packed_kv", [False, True])
@pytest.mark.parametrize("seqlen_q", [128, 300])
@pytest.mark.parametrize("num_splits", [1, 3])
def test_flash_attn_ragged_tensormap_workspace_padding(packed_kv, seqlen_q, num_splits):
    """Dense Q + seqused_q with many short sequences: the varlen schedulers pad every
    batch by a cluster-sized tile, so the grid exceeds sum(ceil(seqlen_q / tile)) and the
    descriptor workspace must cover it (the kernel traps otherwise)."""
    if (IS_SM90 or IS_SM120) and num_splits > 1:
        pytest.skip("SplitKV not supported on SM90/SM120")
    torch.manual_seed(0)
    batch, seqlen_k, nheads, d = 49, 217, 6, 128
    q = torch.randn(batch, seqlen_q, nheads, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seqlen_k, nheads, d, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    seqused_q = torch.tensor(([0, 1, 127, seqlen_q] * 13)[:batch], device="cuda", dtype=torch.int32)
    seqused_k = torch.tensor(([0, 1, 129, seqlen_k] * 13)[:batch], device="cuda", dtype=torch.int32)
    cu_k = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * seqlen_k
    kk, vv = (k.reshape(-1, nheads, d), v.reshape(-1, nheads, d)) if packed_kv else (k, v)
    for _ in range(2):
        out = _flash_attn_fwd(
            q, kk, vv, seqused_q=seqused_q, seqused_k=seqused_k,
            cu_seqlens_k=cu_k if packed_kv else None, max_seqlen_q=seqlen_q,
            max_seqlen_k=seqlen_k, num_splits=num_splits, pack_gqa=False,
        )[0]
        torch.cuda.synchronize()
        for i, (ql, kl) in enumerate(zip(seqused_q.tolist(), seqused_k.tolist())):
            if ql == 0:
                continue
            if kl == 0:
                ref = torch.zeros_like(out[i, :ql])
            else:
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q[i, :ql].float().transpose(0, 1),
                    k[i, :kl].float().transpose(0, 1),
                    v[i, :kl].float().transpose(0, 1),
                ).transpose(0, 1).to(out.dtype)
            torch.testing.assert_close(out[i, :ql], ref, atol=0.02, rtol=0.02)
        # Change the sequence ends between calls: descriptors must be rebuilt per call.
        seqused_k = torch.roll(seqused_k, 1)
