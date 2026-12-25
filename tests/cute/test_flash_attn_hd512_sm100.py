# Copyright (c) 2026, FlashAttention contributors.
import itertools
import math
import os

import pytest
import torch

from flash_attn.cute import interface as fa_interface
from flash_attn.cute.cache_utils import JITPersistentCache
from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.environ.get("FLASH_ATTENTION_FAKE_TENSOR") == "1"

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (
    10,
    11,
):
    pytest.skip(
        "SM100/SM103/SM107/SM110 required for hd512 forward tests",
        allow_module_level=True,
    )


def _ref_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool):
    _B, Sq, Hq, D = q.shape
    Sk, Hkv = k.shape[1], k.shape[2]
    scale = 1.0 / math.sqrt(D)
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if causal:
        r = torch.arange(Sq, device=q.device)[:, None]
        c = torch.arange(Sk, device=q.device)[None, :]
        scores = scores.masked_fill(c > (r + Sk - Sq), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isnan(probs), torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vf).transpose(1, 2).to(q.dtype)
    return out, lse


@pytest.mark.parametrize(
    "B,Sq,Sk,Hq,Hkv,causal,dtype,num_splits",
    [
        (2, 256, 256, 32, 4, True, torch.bfloat16, None),
        (2, 256, 256, 32, 4, False, torch.bfloat16, None),
        (2, 193, 257, 16, 2, True, torch.float16, None),
        (2, 129, 300, 8, 2, True, torch.bfloat16, None),
        (2, 65, 192, 8, 1, True, torch.bfloat16, None),
        (2, 128, 192, 6, 2, True, torch.bfloat16, None),
        (2, 128, 128, 4, 4, True, torch.bfloat16, None),
        (2, 1, 4096, 32, 4, True, torch.bfloat16, 16),
        (1, 1, 8192, 16, 2, True, torch.bfloat16, None),
        (1, 96, 32, 8, 2, True, torch.bfloat16, None),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_dense_and_splitkv(B, Sq, Sk, Hq, Hkv, causal, dtype, num_splits):
    torch.manual_seed(42)
    g = Hq // Hkv
    q = torch.randn(B, Sq, Hq, 512, device="cuda")
    k = torch.randn(B, Sk, Hkv, 512, device="cuda")
    v = torch.randn(B, Sk, Hkv, 512, device="cuda")
    if not is_fake_mode():
        for i in range(B):
            target = torch.randint(0, Sk, (Sq, Hq), device="cuda")
            if (not causal or Sq == 1) and Sk >= 64:
                target[:, 0] = torch.randint(Sk - 64, Sk, (Sq,), device="cuda")
            for h in range(Hq):
                q[i, :, h] = 0.6 * k[i, target[:, h], h // g] + 0.5 * q[i, :, h]
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    kwargs = {"causal": causal, "return_lse": True}
    if num_splits is not None:
        kwargs["num_splits"] = num_splits
    out, lse = flash_attn_func(q, k, v, **kwargs)
    if is_fake_mode():
        return
    ref_o, ref_lse = _ref_attn(q, k, v, causal)
    rel_err = (out.float() - ref_o.float()).abs().max() / ref_o.float().abs().max().clamp_min(1e-6)
    assert rel_err.item() < 0.02
    both_inf = torch.isneginf(lse) & torch.isneginf(ref_lse)
    if (~both_inf).any():
        assert torch.equal(torch.isneginf(lse), torch.isneginf(ref_lse))
        assert (lse[~both_inf] - ref_lse[~both_inf]).abs().max().item() < 0.02


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_varlen():
    torch.manual_seed(1)
    q_lens = [37, 128, 1, 75]
    k_lens = [100, 128, 512, 75]
    Hq, Hkv = 16, 2
    cu_q = _cu(q_lens)
    cu_k = _cu(k_lens)
    q = torch.randn(sum(q_lens), Hq, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(sum(k_lens), Hkv, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(sum(k_lens), Hkv, 512, device="cuda", dtype=torch.bfloat16)
    out, _ = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(k_lens),
        causal=True,
    )
    if is_fake_mode():
        return
    for i in range(len(q_lens)):
        ro, _ = _ref_attn(
            q[cu_q[i] : cu_q[i + 1]].unsqueeze(0),
            k[cu_k[i] : cu_k[i + 1]].unsqueeze(0),
            v[cu_k[i] : cu_k[i + 1]].unsqueeze(0),
            causal=True,
        )
        assert (out[cu_q[i] : cu_q[i + 1]] - ro.squeeze(0)).abs().max().item() < 0.02


@pytest.mark.parametrize("page_size", [16, 32, 48, 64, 128])
@pytest.mark.parametrize("num_splits", [1, 0])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_paged_kv_and_empty_seq(page_size, num_splits):
    torch.manual_seed(2)
    B, Hq, Hkv = 4, 32, 4
    seq_ks = [0, 64, 197, 512]
    max_pages_per_seq = max(1, math.ceil(max(seq_ks) / page_size)) + 2
    num_pages = B * max_pages_per_seq + 2
    k_cache = torch.full(
        (num_pages, page_size, Hkv, 512),
        float("nan"),
        device="cuda",
        dtype=torch.bfloat16,
    )
    v_cache = torch.full(
        (num_pages, page_size, Hkv, 512),
        float("nan"),
        device="cuda",
        dtype=torch.bfloat16,
    )
    page_table = torch.zeros((B, max_pages_per_seq), device="cuda", dtype=torch.int32)
    k_refs, v_refs = [], []
    if not is_fake_mode():
        perm = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
        ptr = 0
        for b, sk in enumerate(seq_ks):
            n_pages = max(1, math.ceil(sk / page_size))
            pages = perm[ptr : ptr + n_pages]
            ptr += n_pages
            page_table[b, :n_pages] = pages
            kb = torch.randn(sk, Hkv, 512, device="cuda", dtype=torch.bfloat16)
            vb = torch.randn(sk, Hkv, 512, device="cuda", dtype=torch.bfloat16)
            k_refs.append(kb)
            v_refs.append(vb)
            for p_idx in range(n_pages):
                pg = pages[p_idx].item()
                k_cache[pg].zero_()
                v_cache[pg].zero_()
                start = p_idx * page_size
                end = min(sk, start + page_size)
                if end > start:
                    k_cache[pg, : end - start] = kb[start:end]
                    v_cache[pg, : end - start] = vb[start:end]
    q = torch.randn(B, Hq, 512, device="cuda", dtype=torch.bfloat16)
    cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32)
    seqused_k = torch.tensor(seq_ks, device="cuda", dtype=torch.int32)
    out, _ = flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        max_seqlen_k=max(seq_ks),
        page_table=page_table,
        seqused_k=seqused_k,
        causal=True,
        num_splits=num_splits,
    )
    if is_fake_mode():
        return
    for b, sk in enumerate(seq_ks):
        if sk == 0:
            assert (out[b] == 0).all()
        else:
            ro, _ = _ref_attn(
                q[b : b + 1].unsqueeze(0),
                k_refs[b].unsqueeze(0),
                v_refs[b].unsqueeze(0),
                causal=True,
            )
            assert (out[b : b + 1] - ro.squeeze(0)).abs().max().item() < 0.02


@pytest.mark.parametrize("page_size", [16, 128])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_auto_split_paged_prefill(page_size, monkeypatch):
    if torch.cuda.get_device_capability() != (10, 0) or fa_interface.utils._get_disable_2cta_default(
        is_fwd=True
    ):
        pytest.skip("Requires SM100 with 2CTA enabled")
    monkeypatch.setenv("FLASH_ATTENTION_NUM_SMS", "152")
    monkeypatch.delenv("FLASH_ATTENTION_MAX_SPLITKV_PARTIAL_BYTES", raising=False)
    configs, select = [], fa_interface._get_fwd_config

    def spy(*args, **kwargs):
        config, inputs = select(*args, **kwargs)
        configs.append((config.use_2cta_instrs, config.num_splits))
        return config, inputs

    monkeypatch.setattr(fa_interface, "_get_fwd_config", spy)
    torch.manual_seed(0)
    lens_q, lens_k = [64, 1], [8192, 8321]
    pages = math.ceil(max(lens_k) / page_size)
    q = torch.randn(sum(lens_q), 8, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2 * pages, page_size, 1, 512, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    table = torch.randperm(2 * pages, device="cuda", dtype=torch.int32).view(2, pages)
    kwargs = dict(
        cu_seqlens_q=_cu(lens_q), seqused_k=_i32(lens_k), page_table=table,
        max_seqlen_q=max(lens_q), max_seqlen_k=max(lens_k),
        causal=True, return_lse=True, num_splits=0,
    )
    flash_attn_varlen_func(q, k, v, **kwargs)
    assert configs[-1] == (True, 1)
    out, lse = flash_attn_varlen_func(q, k, v, min_seqlen_k=min(lens_k), **kwargs)
    # At most nine packed tiles, so 16 splits fit on 152 SMs.
    assert configs[-1] == (False, 16)
    if is_fake_mode():
        return
    for i, (qi, oi, li) in enumerate(zip(q.split(lens_q), out.split(lens_q), lse.split(lens_q, 1))):
        ki, vi = [x[table[i]].flatten(0, 1)[:lens_k[i]] for x in (k, v)]
        ref, ref_lse = _ref(qi, ki, vi, causal=True)
        torch.testing.assert_close(oi.float(), ref, atol=0.002, rtol=0.02)
        torch.testing.assert_close(li, ref_lse, atol=1e-4, rtol=1e-5)


def _ref_mla_attn(q_rope, k_rope, v, qv, softmax_scale, causal=False):
    _B, Sq, Hq, _Dr = q_rope.shape
    _, Sk, Hkv, _Dv = v.shape
    g = Hq // Hkv
    q_full = torch.cat([qv.float(), q_rope.float()], dim=-1).transpose(1, 2)
    k_full = (
        torch.cat([v.float(), k_rope.float()], dim=-1)
        .repeat_interleave(g, dim=2)
        .transpose(1, 2)
    )
    v_full = v.float().repeat_interleave(g, dim=2).transpose(1, 2)
    scores = torch.matmul(q_full, k_full.transpose(-2, -1)) * softmax_scale
    if causal:
        mask = torch.triu(
            torch.ones(Sq, Sk, device=q_rope.device, dtype=torch.bool),
            diagonal=Sk - Sq + 1,
        )
        scores.masked_fill_(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_full).transpose(1, 2)


@pytest.mark.parametrize("heads", [(32, 4), (16, 2)])
@pytest.mark.parametrize("page_size", [None, 64, 16])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_mla_rope128_bf16_decode(heads, page_size, monkeypatch):
    """Track B: hdim=128 + hdimv=512 BF16 1CTA-Kb64 decode (dense, TMA paged, cp.async paged)."""
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    torch.manual_seed(0)
    Hq, Hkv = heads
    B, Sq, Sk, Dr, Dv = 4, 1, 2048, 128, 512
    scale = 1.0 / math.sqrt(Dv)
    q_r = torch.randn(B, Sq, Hq, Dr, device="cuda")
    k_r = torch.randn(B, Sk, Hkv, Dr, device="cuda")
    v = torch.randn(B, Sk, Hkv, Dv, device="cuda")
    qv = torch.randn(B, Sq, Hq, Dv, device="cuda")
    if not is_fake_mode():
        g = Hq // Hkv
        target = torch.randint(0, Sk, (B, Hq), device="cuda")
        target[:, 0] = torch.randint(Sk - 64, Sk, (B,), device="cuda")
        for b in range(B):
            for h in range(Hq):
                q_r[b, 0, h] = 0.6 * k_r[b, target[b, h], h // g] + 0.5 * q_r[b, 0, h]
                qv[b, 0, h] = 0.6 * v[b, target[b, h], h // g] + 0.5 * qv[b, 0, h]
    q_r, k_r, v, qv = [t.to(torch.bfloat16) for t in (q_r, k_r, v, qv)]

    if page_size is None:
        out, _ = flash_attn_func(q_r, k_r, v, qv=qv, softmax_scale=scale, num_splits=0)
    else:
        n_pages = Sk // page_size
        total_pages = B * n_pages
        page_table = torch.randperm(total_pages, device="cuda", dtype=torch.int32).view(
            B, n_pages
        )
        k_p = torch.empty(
            total_pages, page_size, Hkv, Dr, device="cuda", dtype=torch.bfloat16
        )
        v_p = torch.empty(
            total_pages, page_size, Hkv, Dv, device="cuda", dtype=torch.bfloat16
        )
        if not is_fake_mode():
            for b in range(B):
                k_p[page_table[b]] = k_r[b].view(n_pages, page_size, Hkv, Dr)
                v_p[page_table[b]] = v[b].view(n_pages, page_size, Hkv, Dv)
        cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32)
        seqused_k = torch.full((B,), Sk, device="cuda", dtype=torch.int32)
        out_v, _ = flash_attn_varlen_func(
            q_r.view(B, Hq, Dr),
            k_p,
            v_p,
            qv=qv.view(B, Hq, Dv),
            cu_seqlens_q=cu_q,
            max_seqlen_q=1,
            max_seqlen_k=Sk,
            seqused_k=seqused_k,
            page_table=page_table,
            softmax_scale=scale,
            num_splits=0,
        )
        out = out_v.view(B, 1, Hq, Dv)
    if is_fake_mode():
        return
    ref = _ref_mla_attn(q_r, k_r, v, qv, softmax_scale=scale)
    rel_err = (out.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)
    assert rel_err.item() < 0.02


@pytest.mark.parametrize("heads", [(32, 4), (16, 2)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_mla_rope128_fp8_paged_decode(heads, monkeypatch):
    """Track B: hdim=128 + hdimv=512 FP8 1CTA paged decode with Split-KV."""
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    torch.manual_seed(0)
    Hq, Hkv = heads
    B, Sq, Sk, Dr, Dv, page_size = 4, 1, 2048, 128, 512, 64
    scale = 1.0 / math.sqrt(Dv)
    q_r = torch.randn(B, Sq, Hq, Dr, device="cuda")
    k_r = torch.randn(B, Sk, Hkv, Dr, device="cuda")
    v = torch.randn(B, Sk, Hkv, Dv, device="cuda")
    qv = torch.randn(B, Sq, Hq, Dv, device="cuda")
    if not is_fake_mode():
        g = Hq // Hkv
        target = torch.randint(0, Sk, (B, Hq), device="cuda")
        target[:, 0] = torch.randint(Sk - 64, Sk, (B,), device="cuda")
        for b in range(B):
            for h in range(Hq):
                q_r[b, 0, h] = 0.6 * k_r[b, target[b, h], h // g] + 0.5 * q_r[b, 0, h]
                qv[b, 0, h] = 0.6 * v[b, target[b, h], h // g] + 0.5 * qv[b, 0, h]
    q_r, k_r, v, qv = [t.to(torch.float8_e4m3fn) for t in (q_r, k_r, v, qv)]

    n_pages = Sk // page_size
    total_pages = B * n_pages
    page_table = torch.randperm(total_pages, device="cuda", dtype=torch.int32).view(
        B, n_pages
    )
    k_p = torch.empty(
        total_pages, page_size, Hkv, Dr, device="cuda", dtype=torch.float8_e4m3fn
    )
    v_p = torch.empty(
        total_pages, page_size, Hkv, Dv, device="cuda", dtype=torch.float8_e4m3fn
    )
    if not is_fake_mode():
        for b in range(B):
            k_p[page_table[b]] = k_r[b].view(n_pages, page_size, Hkv, Dr)
            v_p[page_table[b]] = v[b].view(n_pages, page_size, Hkv, Dv)
    cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32)
    seqused_k = torch.full((B,), Sk, device="cuda", dtype=torch.int32)
    out_v, _ = flash_attn_varlen_func(
        q_r.view(B, Hq, Dr),
        k_p,
        v_p,
        qv=qv.view(B, Hq, Dv),
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        max_seqlen_k=Sk,
        seqused_k=seqused_k,
        page_table=page_table,
        softmax_scale=scale,
        num_splits=0,
    )
    if is_fake_mode():
        return
    ref = _ref_mla_attn(q_r, k_r, v, qv, softmax_scale=scale)
    out_f = out_v.view(B, 1, Hq, Dv).float()
    rel_err = (out_f - ref).abs().max() / ref.abs().max().clamp_min(1e-6)
    assert rel_err.item() < 0.04


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_gemma4_k_eq_v_exact_equivalence(monkeypatch):
    """Verify exact equivalence of Gemma 4 k_eq_v + partial_rotary_factor=0.25 MLA vs full K!=V."""
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    torch.manual_seed(0)
    B, Sq, Sk, Hq, Hkv, D, Dr = 4, 1, 2048, 32, 4, 512, 128
    k_norm_w = 1.0 + 0.2 * torch.randn(D, device="cuda", dtype=torch.bfloat16)
    v_raw = torch.randn(B, Sk, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v_gemma = v_raw * torch.rsqrt(
        v_raw.float().pow(2).mean(-1, keepdim=True) + 1e-6
    ).to(torch.bfloat16)
    k_scaled = (v_gemma * k_norm_w).to(torch.bfloat16)

    pos = torch.arange(Sk, device="cuda", dtype=torch.float32)[:, None]
    freqs = 1.0 / (
        1_000_000.0 ** (torch.arange(0, Dr, 2, device="cuda", dtype=torch.float32) / D)
    )
    angles = pos * freqs[None, :]
    cos = torch.cos(angles)[None, :, None, :]
    sin = torch.sin(angles)[None, :, None, :]

    def apply_rope_128(x):
        x1, x2 = x[..., : Dr // 2].float(), x[..., Dr // 2 : Dr].float()
        r1 = x1 * cos[:, : x.shape[1]] - x2 * sin[:, : x.shape[1]]
        r2 = x2 * cos[:, : x.shape[1]] + x1 * sin[:, : x.shape[1]]
        return torch.cat([r1, r2], dim=-1).to(torch.bfloat16)

    k_rope = apply_rope_128(k_scaled[..., :Dr])
    k_full = torch.cat([k_rope, k_scaled[..., Dr:]], dim=-1)
    q_raw = torch.randn(B, Sq, Hq, D, device="cuda", dtype=torch.bfloat16) * 0.5
    q_rope = apply_rope_128(q_raw[..., :Dr])
    q_full = torch.cat([q_rope, q_raw[..., Dr:]], dim=-1)

    qv_folded = torch.zeros_like(q_full)
    qv_folded[..., Dr:] = (q_full[..., Dr:] * k_norm_w[Dr:]).to(torch.bfloat16)

    scale = 1.0 / math.sqrt(D)
    out_std, _ = flash_attn_func(
        q_full, k_full, v_gemma, softmax_scale=scale, num_splits=0
    )
    out_mla, _ = flash_attn_func(
        q_rope, k_rope, v_gemma, qv=qv_folded, softmax_scale=scale, num_splits=0
    )
    if is_fake_mode():
        return
    assert (out_mla.float() - out_std.float()).abs().max().item() < 0.005


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_paged_kv_without_seqused_k():
    """Paged KV with seqused_k=None uses full page_table capacity (page_size * num_pages)."""
    torch.manual_seed(0)
    B, Hq, Hkv, Sk, ps = 2, 32, 4, 256, 32
    n_pages = Sk // ps
    total_pages = B * n_pages
    page_table = torch.randperm(total_pages, device="cuda", dtype=torch.int32).view(
        B, n_pages
    )
    k_cache = (
        torch.randn(total_pages, ps, Hkv, 512, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    v_cache = (
        torch.randn(total_pages, ps, Hkv, 512, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    q = torch.randn(B, Hq, 512, device="cuda", dtype=torch.bfloat16) * 0.5
    cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32)
    out, _ = flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        max_seqlen_k=Sk,
        page_table=page_table,
        causal=True,
        num_splits=1,
    )
    if is_fake_mode():
        return
    for b in range(B):
        kb = k_cache[page_table[b]].reshape(Sk, Hkv, 512)
        vb = v_cache[page_table[b]].reshape(Sk, Hkv, 512)
        ro, _ = _ref_attn(
            q[b : b + 1].unsqueeze(0), kb.unsqueeze(0), vb.unsqueeze(0), causal=True
        )
        assert (
            out[b : b + 1].float() - ro.squeeze(0).float()
        ).abs().max().item() < 0.01


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_2cta_paged_kv_tma_and_cpasync():
    """Track A 2CTA paged KV with page_size=128 (TMA) then page_size=64 (cp.async) tests compile_key."""
    torch.manual_seed(0)
    B, Sq, Sk, Hq, Hkv = 2, 128, 256, 32, 4
    q = torch.randn(B * Sq, Hq, 512, device="cuda", dtype=torch.bfloat16) * 0.5
    cu_q = torch.arange(0, (B + 1) * Sq, Sq, device="cuda", dtype=torch.int32)
    seqused_k = torch.full((B,), Sk, device="cuda", dtype=torch.int32)
    runs = []
    for ps in (128, 64):
        n_pages = Sk // ps
        total_pages = B * n_pages
        page_table = torch.randperm(total_pages, device="cuda", dtype=torch.int32).view(
            B, n_pages
        )
        k_cache = (
            torch.randn(total_pages, ps, Hkv, 512, device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        v_cache = (
            torch.randn(total_pages, ps, Hkv, 512, device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        out, _ = flash_attn_varlen_func(
            q,
            k_cache,
            v_cache,
            cu_seqlens_q=cu_q,
            max_seqlen_q=Sq,
            max_seqlen_k=Sk,
            page_table=page_table,
            seqused_k=seqused_k,
            causal=True,
        )
        runs.append((page_table, k_cache, v_cache, out))
    if is_fake_mode():
        return
    for page_table, k_cache, v_cache, out in runs:
        for b in range(B):
            kb = k_cache[page_table[b]].reshape(Sk, Hkv, 512)
            vb = v_cache[page_table[b]].reshape(Sk, Hkv, 512)
            ro, _ = _ref_attn(
                q[b * Sq : (b + 1) * Sq].unsqueeze(0),
                kb.unsqueeze(0),
                vb.unsqueeze(0),
                causal=True,
            )
            assert (
                out[b * Sq : (b + 1) * Sq].float() - ro.squeeze(0).float()
            ).abs().max().item() < 0.02


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_1cta_fp16_and_learnable_sink():
    """Track A 1CTA decode in fp16 and with learnable_sink."""
    torch.manual_seed(0)
    B, Sq, Sk, Hq, Hkv = 2, 1, 512, 16, 2
    q = torch.randn(B, Sq, Hq, 512, device="cuda", dtype=torch.float16) * 0.5
    k = torch.randn(B, Sk, Hkv, 512, device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn(B, Sk, Hkv, 512, device="cuda", dtype=torch.float16) * 0.5
    out, _ = flash_attn_func(q, k, v, causal=True, num_splits=0)
    sink = torch.randn(Hq, device="cuda", dtype=torch.float32) * 0.5
    out_s, _ = flash_attn_func(q, k, v, causal=True, learnable_sink=sink, num_splits=1)
    if is_fake_mode():
        return
    ro, _ = _ref_attn(q, k, v, causal=True)
    assert (out.float() - ro.float()).abs().max().item() < 0.01
    assert torch.isfinite(out_s).all()


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_mla_rope128_fp16_and_causal(monkeypatch):
    """Track B: hdim=128+512 in fp16 with causal=True decode."""
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    torch.manual_seed(0)
    B, Sq, Sk, Hq, Hkv, Dr, Dv = 2, 1, 512, 32, 4, 128, 512
    scale = 1.0 / math.sqrt(Dv)
    q_r = torch.randn(B, Sq, Hq, Dr, device="cuda", dtype=torch.float16) * 0.5
    k_r = torch.randn(B, Sk, Hkv, Dr, device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn(B, Sk, Hkv, Dv, device="cuda", dtype=torch.float16) * 0.5
    qv = torch.randn(B, Sq, Hq, Dv, device="cuda", dtype=torch.float16) * 0.5
    out, _ = flash_attn_func(
        q_r, k_r, v, qv=qv, softmax_scale=scale, causal=True, num_splits=0
    )
    if is_fake_mode():
        return
    ref = _ref_mla_attn(q_r, k_r, v, qv, softmax_scale=scale, causal=True)
    assert (out.float() - ref).abs().max().item() < 0.01


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_unsupported_guards(monkeypatch):
    """Verify clean ValueError for unsupported hd512 / hdim=128+512 combinations."""
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    q512 = torch.randn(1, 64, 8, 512, device="cuda", dtype=torch.bfloat16)
    k512 = torch.randn(1, 64, 2, 512, device="cuda", dtype=torch.bfloat16)
    v512 = torch.randn(1, 64, 2, 512, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="softcap"):
        flash_attn_func(q512, k512, v512, softcap=50.0)

    with pytest.raises(ValueError, match="local"):
        flash_attn_func(q512, k512, v512, window_size=(32, 0))

    q128 = torch.randn(1, 1, 8, 128, device="cuda", dtype=torch.bfloat16)
    k128 = torch.randn(1, 64, 2, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires qv"):
        flash_attn_func(q128, k128, v512)

    qv512 = torch.randn(1, 1, 8, 512, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setenv("FLASH_ATTENTION_MLA_1CTA", "0")
    with pytest.raises(ValueError, match="1CTA MLA"):
        flash_attn_func(q128, k128, v512, qv=qv512)

    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    q128_128h = torch.randn(1, 1, 128, 128, device="cuda", dtype=torch.bfloat16)
    k128_1h = torch.randn(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16)
    v512_1h = torch.randn(1, 64, 1, 512, device="cuda", dtype=torch.bfloat16)
    qv512_128h = torch.randn(1, 1, 128, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="kb64"):
        flash_attn_func(q128_128h, k128_1h, v512_1h, qv=qv512_128h)


def test_hd512_wave_aware_num_splits_heuristic():
    """Verify wave-aware Split-KV heuristic on SM100 (148 SMs), SM103 (152 SMs), SM107 (212 SMs)."""
    from flash_attn.cute.config import _hd512_num_splits_heuristic

    # Small batch: cap splits so each split has >= 4 KV blocks and combine stays bounded (<= 32)
    assert _hd512_num_splits_heuristic(4, 212, 128, 32) == 32
    assert _hd512_num_splits_heuristic(4, 152, 256, 32) == 32
    assert (
        _hd512_num_splits_heuristic(4, 148, 8, 32) == 2
    )  # 8 // 4 = 2 blocks/split floor
    assert _hd512_num_splits_heuristic(0, 152, 128, 32) == 1
    # Single wave: no splitting when total_mblocks > num_sms // 2 and <= num_sms
    assert _hd512_num_splits_heuristic(128, 212, 64, 32) == 1
    assert _hd512_num_splits_heuristic(192, 212, 128, 32) == 1
    # Tail-wave quantized: splits when s=1 leaves a small trailing wave (< 80% SM efficiency)
    assert _hd512_num_splits_heuristic(256, 212, 128, 32) == 3  # VR200 B=64 Hkv=4
    assert _hd512_num_splits_heuristic(256, 212, 64, 32) == 2  # VR200 B=64 Hkv=4 FP8
    assert _hd512_num_splits_heuristic(192, 152, 128, 32) == 3  # GB300 B=48 Hkv=4
    # Well-filled multi-wave (>= 80% SM efficiency): keep s=1
    assert _hd512_num_splits_heuristic(256, 152, 128, 32) == 1  # GB300 B=64 Hkv=4
    assert _hd512_num_splits_heuristic(256, 148, 128, 32) == 1  # B200 B=64 Hkv=4


def _make_gemma4_mm_prefix_mask_mod():
    """CuTe-DSL mask_mod matching vLLM #42175 Gemma 4 mm_prefix: causal OR bidirectional image range."""
    import cutlass
    from cutlass import cute

    from flash_attn.cute import utils

    @cute.jit
    def mm_prefix_mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
        mm_ranges = aux_tensors[0]  # (total_q, 2) int32: [start, end) or (-1, -1)
        cu_seqlens_q = aux_tensors[1]  # (batch + 1,) int32
        offset = seqlen_info.seqlen_k - seqlen_info.seqlen_q
        kv_pos = kv_idx - offset
        is_causal = kv_pos <= q_idx
        b_scalar = utils.ssa_to_scalar(batch)
        q_scalar = utils.ssa_to_scalar(q_idx)
        packed_q = cu_seqlens_q[b_scalar] + q_scalar
        r_start = utils.scalar_to_ssa(mm_ranges[packed_q, 0], cutlass.Int32)
        r_end = utils.scalar_to_ssa(mm_ranges[packed_q, 1], cutlass.Int32)
        in_mm_range = (kv_pos >= r_start) & (kv_pos < r_end)
        return is_causal | in_mm_range

    mm_prefix_mask_mod.__vec_size__ = 1
    return mm_prefix_mask_mod


@pytest.mark.parametrize(
    "seqlens,nheads,nheads_kv,varlen,num_splits,expected_2cta",
    [
        # 2CTA prefill (packed_q > 64): non-multiple-of-128 seqlen with two bidirectional image spans
        ([257, 193], 32, 4, True, 1, True),
        ([256, 256], 16, 2, False, 1, True),
        # 1CTA short prefill & Split-KV (packed_q <= 64 or num_splits > 1)
        ([8, 8], 8, 2, False, 1, False),
        ([8, 8], 8, 2, False, 2, False),
        ([12, 16], 8, 2, True, 1, False),
        ([12, 19], 8, 2, True, 2, False),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_mm_prefix_mask_mod(
    seqlens, nheads, nheads_kv, varlen, num_splits, expected_2cta, monkeypatch
):
    """Verify Gemma 4 multimodal bidirectional prefix + causal mask_mod on both 2CTA and 1CTA hd512."""
    torch.manual_seed(77)
    dtype = torch.bfloat16
    B = len(seqlens)
    mask_mod = _make_gemma4_mm_prefix_mask_mod()

    configs, orig_get_fwd_config = [], fa_interface._get_fwd_config

    def spy(*args, **kwargs):
        result = orig_get_fwd_config(*args, **kwargs)
        configs.append(result[0])
        return result

    monkeypatch.setattr(fa_interface, "_get_fwd_config", spy)

    if varlen:
        total = sum(seqlens)
        cu = _cu(seqlens)
        q = torch.randn(total, nheads, 512, device="cuda", dtype=dtype)
        k = torch.randn(total, nheads_kv, 512, device="cuda", dtype=dtype)
        v = torch.randn(total, nheads_kv, 512, device="cuda", dtype=dtype)
        mm_ranges = torch.full((total, 2), -1, device="cuda", dtype=torch.int32)
        spans_per_seq = []
        base = 0
        for s in seqlens:
            spans = [(2, min(s, 7))] if s < 64 else [(10, 74), (120, min(s, 180))]
            spans_per_seq.append(spans)
            if not is_fake_mode():
                for st, en in spans:
                    mm_ranges[base + st : base + en, 0] = st
                    mm_ranges[base + st : base + en, 1] = en
            base += s
        out, _ = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=max(seqlens), max_seqlen_k=max(seqlens),
            causal=False, mask_mod=mask_mod, aux_tensors=[mm_ranges, cu],
            num_splits=num_splits,
        )
        assert configs and configs[-1].use_2cta_instrs == expected_2cta
        if is_fake_mode():
            return
        # Reference per sequence
        for b, s in enumerate(seqlens):
            base = int(cu[b].item())
            qb = q[base : base + s].float()
            kb = k[base : base + s].float().repeat_interleave(nheads // nheads_kv, dim=1)
            vb = v[base : base + s].float().repeat_interleave(nheads // nheads_kv, dim=1)
            scores = torch.einsum("qhd,khd->hqk", qb, kb) * (1.0 / math.sqrt(512))
            idx = torch.arange(s, device="cuda")
            allowed = idx[None, :] <= idx[:, None]
            for st, en in spans_per_seq[b]:
                allowed[st:en, st:en] = True
            scores.masked_fill_(~allowed[None, :, :], float("-inf"))
            ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), vb)
            diff = (out[base : base + s].float() - ref).abs().max().item()
            assert diff < 0.025, f"varlen mm_prefix seq {b} max_diff={diff}"
    else:
        S = seqlens[0]
        cu = torch.arange(B + 1, device="cuda", dtype=torch.int32) * S
        q = torch.randn(B, S, nheads, 512, device="cuda", dtype=dtype)
        k = torch.randn(B, S, nheads_kv, 512, device="cuda", dtype=dtype)
        v = torch.randn(B, S, nheads_kv, 512, device="cuda", dtype=dtype)
        mm_ranges = torch.full((B * S, 2), -1, device="cuda", dtype=torch.int32)
        spans = [(2, min(S, 6))] if S < 64 else [(16, 80), (140, 200)]
        if not is_fake_mode():
            for b in range(B):
                for st, en in spans:
                    mm_ranges[b * S + st : b * S + en, 0] = st
                    mm_ranges[b * S + st : b * S + en, 1] = en
        out, _ = flash_attn_func(
            q, k, v, causal=False, mask_mod=mask_mod, aux_tensors=[mm_ranges, cu],
            num_splits=num_splits,
        )
        assert configs and configs[-1].use_2cta_instrs == expected_2cta
        if is_fake_mode():
            return
        idx = torch.arange(S, device="cuda")
        allowed = idx[None, :] <= idx[:, None]
        for st, en in spans:
            allowed[st:en, st:en] = True
        for b in range(B):
            qb = q[b].float()
            kb = k[b].float().repeat_interleave(nheads // nheads_kv, dim=1)
            vb = v[b].float().repeat_interleave(nheads // nheads_kv, dim=1)
            scores = torch.einsum("qhd,khd->hqk", qb, kb) * (1.0 / math.sqrt(512))
            scores.masked_fill_(~allowed[None, :, :], float("-inf"))
            ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), vb)
            diff = (out[b].float() - ref).abs().max().item()
            assert diff < 0.025, f"dense mm_prefix batch {b} max_diff={diff}"


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_unsupported_score_mod_and_local_guards():
    """Verify explicit ValueError for unsupported score_mod and local sliding window on hd512."""
    q = torch.randn(1, 128, 8, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 128, 2, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 128, 2, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="local attention"):
        flash_attn_func(q, k, v, window_size=(64, 0))
    with pytest.raises(ValueError, match="score_mod"):
        flash_attn_func(q, k, v, score_mod=lambda s, b, h, q_i, k_i, seq, aux: s)


# ---- Checks against an fp32 reference on peaked logits ----
#
# Every query strongly prefers one random key, so a single missing, extra or misplaced key changes
# O well above the tolerance (with flat random logits, dropping a whole KV block can pass). Errors
# are relative to the largest reference output. Each case also asserts which kernel ran.


def _cu(lens):
    return _i32(list(itertools.accumulate(lens, initial=0)))


def _i32(xs):
    return torch.tensor(xs, dtype=torch.int32, device="cuda")


def _peaked_inputs(lens_q, lens_k, heads, heads_kv, dtype=torch.bfloat16):
    """Padded (b, s, h, 512) Q, K, V whose rows past each length hold finite values."""
    torch.manual_seed(5)
    b, s_q, s_k, g = len(lens_q), max(lens_q), max(lens_k), heads // heads_kv
    q = torch.randn(b, s_q, heads, 512, device="cuda")
    k = torch.randn(b, s_k, heads_kv, 512, device="cuda")
    v = torch.randn(b, s_k, heads_kv, 512, device="cuda")
    if not is_fake_mode():
        for i in range(b):
            target = torch.randint(0, max(lens_k[i], 1), (s_q, heads), device="cuda")
            for h in range(heads):
                q[i, :, h] = 0.35 * k[i, target[:, h], h // g] + 0.5 * q[i, :, h]
    return q.to(dtype), k.to(dtype), v.to(dtype)


def _ref(q, k, v, causal=False, sink=None):
    """(O, LSE) of one sequence, (s_q, h, d) and (h, s_q); rows without a visible key give 0 / -inf."""
    s_q, heads, d = q.shape
    s_k, g = k.shape[0], heads // k.shape[1]
    s = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(g, 1)) * d**-0.5
    if causal:
        limit = torch.arange(s_q, device=q.device)[:, None] + s_k - s_q
        s = s.masked_fill(torch.arange(s_k, device=q.device)[None] > limit, -math.inf)
    if sink is not None:
        s = torch.cat([s, sink[:, None, None].expand(heads, s_q, 1)], -1)
    if s.shape[-1] == 0:
        return torch.zeros_like(q, dtype=torch.float32), torch.full((heads, s_q), -math.inf, device=q.device)
    p = torch.softmax(s, -1).nan_to_num(0.0)[..., :s_k]
    return torch.einsum("hqk,khd->qhd", p, v.float().repeat_interleave(g, 1)), torch.logsumexp(s, -1)


def _call(q, k, v, lens_q, lens_k, layout, **kw):
    """Run one layout. Returns per-sequence [(O, LSE)] (None in the compile pass) and the config."""
    configs, select = [], fa_interface._get_fwd_config

    def spy(*args, **kwargs):
        result = select(*args, **kwargs)
        configs.append(result[0])
        return result

    cat = lambda x, lens: torch.cat([x[i, :n] for i, n in enumerate(lens)])
    fa_interface._get_fwd_config = spy
    try:
        if layout == "dense":
            out, lse = flash_attn_func(q, k, v, return_lse=True, **kw)
        else:
            hints = {"max_seqlen_q": max(lens_q), "max_seqlen_k": k.shape[1]}
            if layout == "seqused":
                args, hints = (q, k, v), {"seqused_q": _i32(lens_q), "seqused_k": _i32(lens_k)}
            elif layout == "cu":
                args = (cat(q, lens_q), cat(k, lens_k), cat(v, lens_k))
                hints.update(cu_seqlens_q=_cu(lens_q), cu_seqlens_k=_cu(lens_k))
            else:  # packed Q; K/V sequences own k.shape[1] rows each and use lens_k of them
                args = (cat(q, lens_q), k.flatten(0, 1), v.flatten(0, 1))
                hints.update(
                    cu_seqlens_q=_cu(lens_q),
                    cu_seqlens_k=_cu([k.shape[1]] * len(lens_k)),
                    seqused_k=_i32(lens_k),
                )
            out, lse = flash_attn_varlen_func(*args, return_lse=True, **hints, **kw)
    finally:
        fa_interface._get_fwd_config = select
    if is_fake_mode():
        return None, configs[-1]
    if out.ndim == 4:
        return [(out[i, :n], lse[i, :, :n]) for i, n in enumerate(lens_q)], configs[-1]
    starts = [0]
    for n in lens_q:
        starts.append(starts[-1] + n)
    return [(out[a:b], lse[:, a:b]) for a, b in itertools.pairwise(starts)], configs[-1]


def _check(results, q, k, v, lens_q, lens_k, causal=False, sink=None):
    for i, (out, lse) in enumerate(results):
        o_ref, l_ref = _ref(q[i, : lens_q[i]], k[i, : lens_k[i]], v[i, : lens_k[i]], causal, sink)
        assert not out.isnan().any(), f"sequence {i}: NaN in O"
        err = (out.float() - o_ref).abs().max() / o_ref.abs().max().clamp_min(1e-6)
        assert err.item() < 0.02, f"sequence {i}: O relative error {err.item():.2e}"
        empty = torch.isneginf(l_ref)
        assert torch.equal(torch.isneginf(lse), empty), f"sequence {i}: rows without keys"
        assert (lse - l_ref)[~empty].abs().max().item() < 1e-3 if (~empty).any() else True


def _num_m_blocks(config, lens_q, ratio):
    rows = max(lens_q) * (ratio if config.pack_gqa else 1)
    return -(-rows // config.tile_m)


@pytest.mark.parametrize("heads,heads_kv", [(8, 8), (6, 2), (8, 1), (16, 2)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_1cta_several_m_blocks(heads, heads_kv, causal, dtype):
    """1CTA kernel with several M blocks, packed and unpacked heads (split-KV prefill)."""
    lens_q, lens_k = [200, 200], [333, 333]
    q, k, v = _peaked_inputs(lens_q, lens_k, heads, heads_kv, dtype)
    results, config = _call(q, k, v, lens_q, lens_k, "dense", causal=causal, num_splits=3)
    assert not config.use_2cta_instrs
    assert _num_m_blocks(config, lens_q, heads // heads_kv) > 1
    assert config.pack_gqa == (heads // heads_kv == 8)
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal)


@pytest.mark.parametrize("heads,heads_kv", [(8, 8), (6, 2), (16, 2)])
@pytest.mark.parametrize("layout", ["cu", "seqused"])
@pytest.mark.parametrize("num_splits", [1, 3])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_varlen_out_and_lse(heads, heads_kv, layout, num_splits):
    """Varlen O and LSE on both kernels. Sequence 0 ends early in its tile: without packed heads, a
    full-tile O store would overwrite the next sequence (a race, hence the repeats)."""
    lens_q, lens_k = [37, 129, 1, 200], [100, 300, 64, 200]
    q, k, v = _peaked_inputs(lens_q, lens_k, heads, heads_kv)
    runs = [
        _call(q, k, v, lens_q, lens_k, layout, causal=True, num_splits=num_splits)
        for _ in range(3)
    ]
    assert all(config.use_2cta_instrs == (num_splits == 1) for _, config in runs)
    if is_fake_mode():
        return
    for results, _ in runs:
        _check(results, q, k, v, lens_q, lens_k, causal=True)


@pytest.mark.parametrize("heads,heads_kv", [(16, 2), (6, 2)])
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("shape", ["prefill", "decode", "rows_without_keys"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_learnable_sink_vs_reference(heads, heads_kv, num_splits, shape, monkeypatch):
    """Sink on both kernels. Rows without keys: split 0 has no KV work but owns the sink, so it must
    store O = 0 next to LSE = sink. The partials are poisoned, so a skipped store shows up."""
    s_q, s_k = {"prefill": (130, 300), "decode": (1, 300), "rows_without_keys": (400, 256)}[shape]
    lens_q, lens_k = [s_q] * 2, [s_k] * 2
    q, k, v = _peaked_inputs(lens_q, lens_k, heads, heads_kv)
    sink = torch.randn(heads, device="cuda")
    empty = torch.empty

    def poisoned_empty(*size, **kwargs):
        t = empty(*size, **kwargs)
        return t.fill_(math.nan) if kwargs.get("dtype") == torch.float32 and t.ndim >= 4 else t

    with monkeypatch.context() as m:
        m.setattr(torch, "empty", poisoned_empty)
        results, _ = _call(
            q, k, v, lens_q, lens_k, "dense", causal=True, num_splits=num_splits, learnable_sink=sink
        )
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=True, sink=sink)


@pytest.mark.parametrize("seqlen_q", [1, 128], ids=["1cta", "2cta"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_nan_inputs_stay_visible(seqlen_q):
    """A NaN in Q must reach that row of O, and only that row."""
    lens_q, lens_k = [seqlen_q] * 2, [256] * 2
    q, k, v = _peaked_inputs(lens_q, lens_k, 16, 2)
    if not is_fake_mode():
        q[0, 0, 0, 0] = math.nan
    results, config = _call(q, k, v, lens_q, lens_k, "dense")
    assert config.use_2cta_instrs == (seqlen_q == 128)
    if is_fake_mode():
        return
    assert results[0][0][0, 0].isnan().all()
    assert results[0][0][0, 1:].isfinite().all() and results[1][0].isfinite().all()


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_rows_without_keys_ignore_nan_v():
    """Causal rows before key 0 give O = 0 even if the V rows that were loaded hold NaN."""
    q = torch.randn(2, 8, 8, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 4, 2, 512, device="cuda", dtype=torch.bfloat16)
    out, _ = flash_attn_func(q, k, torch.full_like(k, math.nan), causal=True)
    if is_fake_mode():
        return
    assert (out[:, :4] == 0).all()


@pytest.mark.parametrize("num_splits", [1, 4])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_caller_scheduler_metadata(num_splits):
    """Caller metadata carries per-batch split counts. The hd512 kernels run num_splits splits for
    every sequence, and the combine must merge all of them."""
    lens_q, lens_k = [37, 129, 1, 200], [100, 300, 64, 900]
    q, k, v = _peaked_inputs(lens_q, lens_k, 16, 2)
    metadata = fa_interface.get_scheduler_metadata(
        max_seqlen_q=max(lens_q), max_seqlen_k=max(lens_k), nheads=16, nheads_kv=2, headdim=512,
        num_splits=num_splits, causal=True, cu_seqlens_q=_cu(lens_q), cu_seqlens_k=_cu(lens_k),
    )
    results, _ = _call(
        q, k, v, lens_q, lens_k, "cu", causal=True, num_splits=num_splits, scheduler_metadata=metadata
    )
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=True)


@pytest.mark.parametrize("poison", [math.nan, math.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("layout", ["seqused", "packed_q_used_k", "cu"])
@pytest.mark.parametrize("seqlen_q,num_splits", [(1, 1), (1, 4), (130, 1)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_varlen_ignores_unused_v_rows(poison, layout, seqlen_q, num_splits):
    """Varlen KV: V rows past seqused_k or seqlen_k must not reach O, as at the other head dims."""
    lens_q, lens_k = [seqlen_q] * 2, [197, 330]
    q, k, v = _peaked_inputs(lens_q, lens_k, 16, 2)
    v_bad = v.clone()
    if not is_fake_mode():
        if layout == "cu":
            # In packed cu_seqlens_k, sequence 0's last TMA tile reaches into sequence 1's rows.
            v_bad[1] = poison
        else:
            for i, n in enumerate(lens_k):
                v_bad[i, n:] = poison
    results, _ = _call(q, k, v_bad, lens_q, lens_k, layout, num_splits=num_splits)
    if is_fake_mode():
        return
    if layout == "cu":
        _check(results[:1], q[:1], k[:1], v[:1], lens_q[:1], lens_k[:1])
    else:
        _check(results, q, k, v, lens_q, lens_k)


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_requires_grad_rejected():
    """SM100 hd512 is forward-only and must reject requires_grad inputs cleanly."""
    q = torch.randn(1, 64, 8, 512, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    k = torch.randn(1, 64, 2, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 64, 2, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="backward"):
        flash_attn_func(q, k, v)

    cu = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    q_v = q.squeeze(0).detach().requires_grad_(True)
    with pytest.raises(ValueError, match="backward"):
        flash_attn_varlen_func(
            q_v, k.squeeze(0), v.squeeze(0), cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=64, max_seqlen_k=64,
        )


@pytest.mark.skipif(
    os.environ.get("FLASH_ATTENTION_TEST_EXPECT_CACHED") == "1",
    reason="Compiles into a fresh tmp_path JITPersistentCache",
)
@pytest.mark.parametrize("seqlen_q", [1, 128], ids=["1cta", "2cta"])
@pytest.mark.parametrize("layout", ["dense", "seqused"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_hd512_runs_from_disk_cache(seqlen_q, layout, monkeypatch, tmp_path):
    """A kernel loaded from the persistent cache must accept the same call as a fresh one."""
    lens_q, lens_k = [seqlen_q] * 2, [197, 330]
    q, k, v = _peaked_inputs(lens_q, lens_k, 16, 2)
    outputs = []
    for _ in range(2):  # compile and export, then load with an empty in-memory cache
        monkeypatch.setattr(
            fa_interface._flash_attn_fwd, "compile_cache", JITPersistentCache(tmp_path)
        )
        results, config = _call(q, k, v, lens_q, lens_k, layout, num_splits=1)
        assert config.use_2cta_instrs == (seqlen_q == 128)
        outputs.append(results)
    assert len(list(tmp_path.glob("*.o"))) == 1
    if is_fake_mode():
        return
    for (o0, lse0), (o1, lse1) in zip(outputs[0], outputs[1]):
        torch.testing.assert_close(o0, o1, rtol=0, atol=0)
        torch.testing.assert_close(lse0, lse1, rtol=0, atol=0)


@pytest.mark.parametrize(
    "batch_size,nheads,nheads_kv,seqlen_k,num_splits",
    [
        (4, 32, 4, 2048, 0),    # ratio 8, 16 tiles (<= 30), auto split
        (20, 96, 2, 2048, 0),   # ratio 48 (does not divide 128), 40 tiles (31-76), auto split
        (32, 16, 4, 1024, 1),   # ratio 4, 128 tiles (> 1 wave on all SKUs), unsplit
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_mla_hdim64_gqa_decode_kb64(
    batch_size, nheads, nheads_kv, seqlen_k, num_splits, dtype, monkeypatch
):
    """Dense head_dim=64 GQA decode with num_heads_kv > 1 and nheads_per_kv < 64 routes to
    1cta_kb64 (including non-divisor ratios like 96/2) and matches FP32 reference O and LSE."""
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    torch.manual_seed(17)
    d_rope, d_v = 64, 512
    g = nheads // nheads_kv
    q_rope = torch.randn(batch_size, 1, nheads, d_rope, device="cuda")
    qv = torch.randn(batch_size, 1, nheads, d_v, device="cuda")
    k_rope = torch.randn(batch_size, seqlen_k, nheads_kv, d_rope, device="cuda")
    v = torch.randn(batch_size, seqlen_k, nheads_kv, d_v, device="cuda")
    if not is_fake_mode():
        for i in range(batch_size):
            target = torch.randint(0, seqlen_k, (nheads,), device="cuda")
            for h in range(nheads):
                kv_h = h // g
                q_rope[i, 0, h] = 0.35 * k_rope[i, target[h], kv_h] + 0.5 * q_rope[i, 0, h]
                qv[i, 0, h] = 0.35 * v[i, target[h], kv_h] + 0.5 * qv[i, 0, h]
    q_rope, qv, k_rope, v = (t.to(dtype) for t in (q_rope, qv, k_rope, v))
    scale = (d_rope + d_v) ** -0.5

    configs, orig_get_fwd_config = [], fa_interface._get_fwd_config

    def spy(*args, **kwargs):
        result = orig_get_fwd_config(*args, **kwargs)
        configs.append(result[0])
        return result

    monkeypatch.setattr(fa_interface, "_get_fwd_config", spy)
    out, lse = flash_attn_func(
        q_rope, k_rope, v, qv=qv, softmax_scale=scale, num_splits=num_splits, return_lse=True
    )
    assert configs and configs[-1].kernel == "1cta_kb64"
    if is_fake_mode():
        return
    q_full = torch.cat([q_rope.float(), qv.float()], dim=-1)
    k_full = torch.cat([k_rope.float(), v.float()], dim=-1).repeat_interleave(g, dim=2)
    v_full = v.float().repeat_interleave(g, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q_full, k_full) * scale
    probs = torch.softmax(scores, dim=-1)
    o_ref = torch.einsum("bhqk,bkhd->bqhd", probs, v_full)
    # MLA LSE layout is (batch, seqlen_q, nheads)
    lse_ref = torch.logsumexp(scores, dim=-1).transpose(1, 2)
    err = (out.float() - o_ref).abs().max() / o_ref.abs().max().clamp_min(1e-6)
    assert err.item() < 0.02, f"O relative error {err.item():.2e}"
    assert (lse - lse_ref).abs().max().item() < 1e-3
