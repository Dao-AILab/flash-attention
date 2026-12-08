# Copyright (c) 2026, FlashAttention contributors.
import math

import pytest
import torch

from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func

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
def test_hd512_dense_and_splitkv(B, Sq, Sk, Hq, Hkv, causal, dtype, num_splits):
    torch.manual_seed(42)
    q = torch.randn(B, Sq, Hq, 512, device="cuda", dtype=dtype)
    k = torch.randn(B, Sk, Hkv, 512, device="cuda", dtype=dtype)
    v = torch.randn(B, Sk, Hkv, 512, device="cuda", dtype=dtype)
    kwargs = {"causal": causal, "return_lse": True}
    if num_splits is not None:
        kwargs["num_splits"] = num_splits
    out, lse = flash_attn_func(q, k, v, **kwargs)
    ref_o, ref_lse = _ref_attn(q, k, v, causal)
    assert (out - ref_o).abs().max().item() < 0.02
    both_inf = torch.isneginf(lse) & torch.isneginf(ref_lse)
    if (~both_inf).any():
        assert (lse[~both_inf] - ref_lse[~both_inf]).abs().max().item() < 0.02


def test_hd512_varlen():
    torch.manual_seed(1)
    q_lens = [37, 128, 1, 75]
    k_lens = [100, 128, 512, 75]
    Hq, Hkv = 16, 2
    cu_q = torch.tensor(
        [0] + torch.tensor(q_lens).cumsum(0).tolist(), device="cuda", dtype=torch.int32
    )
    cu_k = torch.tensor(
        [0] + torch.tensor(k_lens).cumsum(0).tolist(), device="cuda", dtype=torch.int32
    )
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
    perm = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    k_refs, v_refs = [], []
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
def test_hd512_mla_rope128_bf16_decode(heads, page_size, monkeypatch):
    """Track B: hdim=128 + hdimv=512 BF16 1CTA-Kb64 decode (dense, TMA paged, cp.async paged)."""
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    torch.manual_seed(0)
    Hq, Hkv = heads
    B, Sq, Sk, Dr, Dv = 4, 1, 2048, 128, 512
    scale = 1.0 / math.sqrt(Dv)
    q_r = torch.randn(B, Sq, Hq, Dr, device="cuda", dtype=torch.bfloat16) * 0.5
    k_r = torch.randn(B, Sk, Hkv, Dr, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, Sk, Hkv, Dv, device="cuda", dtype=torch.bfloat16) * 0.5
    qv = torch.randn(B, Sq, Hq, Dv, device="cuda", dtype=torch.bfloat16) * 0.5
    ref = _ref_mla_attn(q_r, k_r, v, qv, softmax_scale=scale)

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
    assert (out.float() - ref).abs().max().item() < 0.01


@pytest.mark.parametrize("heads", [(32, 4), (16, 2)])
def test_hd512_mla_rope128_fp8_paged_decode(heads, monkeypatch):
    """Track B: hdim=128 + hdimv=512 FP8 1CTA paged decode with Split-KV."""
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    torch.manual_seed(0)
    Hq, Hkv = heads
    B, Sq, Sk, Dr, Dv, page_size = 4, 1, 2048, 128, 512, 64
    scale = 1.0 / math.sqrt(Dv)
    q_r = (torch.randn(B, Sq, Hq, Dr, device="cuda", dtype=torch.bfloat16) * 0.5).to(
        torch.float8_e4m3fn
    )
    k_r = (torch.randn(B, Sk, Hkv, Dr, device="cuda", dtype=torch.bfloat16) * 0.5).to(
        torch.float8_e4m3fn
    )
    v = (torch.randn(B, Sk, Hkv, Dv, device="cuda", dtype=torch.bfloat16) * 0.5).to(
        torch.float8_e4m3fn
    )
    qv = (torch.randn(B, Sq, Hq, Dv, device="cuda", dtype=torch.bfloat16) * 0.5).to(
        torch.float8_e4m3fn
    )
    ref = _ref_mla_attn(q_r, k_r, v, qv, softmax_scale=scale)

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
    assert (out_v.view(B, 1, Hq, Dv).float() - ref).abs().max().item() < 0.02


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
    assert (out_mla.float() - out_std.float()).abs().max().item() < 0.005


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
    for b in range(B):
        kb = k_cache[page_table[b]].reshape(Sk, Hkv, 512)
        vb = v_cache[page_table[b]].reshape(Sk, Hkv, 512)
        ro, _ = _ref_attn(
            q[b : b + 1].unsqueeze(0), kb.unsqueeze(0), vb.unsqueeze(0), causal=True
        )
        assert (
            out[b : b + 1].float() - ro.squeeze(0).float()
        ).abs().max().item() < 0.01


def test_hd512_2cta_paged_kv_tma_and_cpasync():
    """Track A 2CTA paged KV with page_size=128 (TMA) then page_size=64 (cp.async) tests compile_key."""
    torch.manual_seed(0)
    B, Sq, Sk, Hq, Hkv = 2, 128, 256, 32, 4
    q = torch.randn(B * Sq, Hq, 512, device="cuda", dtype=torch.bfloat16) * 0.5
    cu_q = torch.arange(0, (B + 1) * Sq, Sq, device="cuda", dtype=torch.int32)
    seqused_k = torch.full((B,), Sk, device="cuda", dtype=torch.int32)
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


def test_hd512_1cta_fp16_and_learnable_sink():
    """Track A 1CTA decode in fp16 and with learnable_sink."""
    torch.manual_seed(0)
    B, Sq, Sk, Hq, Hkv = 2, 1, 512, 16, 2
    q = torch.randn(B, Sq, Hq, 512, device="cuda", dtype=torch.float16) * 0.5
    k = torch.randn(B, Sk, Hkv, 512, device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn(B, Sk, Hkv, 512, device="cuda", dtype=torch.float16) * 0.5
    out, _ = flash_attn_func(q, k, v, causal=True, num_splits=0)
    ro, _ = _ref_attn(q, k, v, causal=True)
    assert (out.float() - ro.float()).abs().max().item() < 0.01

    sink = torch.randn(Hq, device="cuda", dtype=torch.float32) * 0.5
    out_s, _ = flash_attn_func(q, k, v, causal=True, learnable_sink=sink, num_splits=1)
    assert torch.isfinite(out_s).all()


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
    ref = _ref_mla_attn(q_r, k_r, v, qv, softmax_scale=scale, causal=True)
    assert (out.float() - ref).abs().max().item() < 0.01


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
    "seqlens,nheads,nheads_kv,varlen,num_splits",
    [
        # 2CTA prefill (packed_q > 64): non-multiple-of-128 seqlen with two bidirectional image spans
        ([257, 193], 32, 4, True, 1),
        ([256, 256], 16, 2, False, 1),
        # 1CTA short prefill & Split-KV (packed_q <= 64 or num_splits > 1)
        ([8, 8], 8, 2, False, 1),
        ([8, 8], 8, 2, False, 2),
        ([12, 19], 8, 2, True, 1),
    ],
)
def test_hd512_mm_prefix_mask_mod(seqlens, nheads, nheads_kv, varlen, num_splits):
    """Verify Gemma 4 multimodal bidirectional prefix + causal mask_mod on both 2CTA and 1CTA hd512."""
    torch.manual_seed(77)
    dtype = torch.bfloat16
    B = len(seqlens)
    mask_mod = _make_gemma4_mm_prefix_mask_mod()

    if varlen:
        total = sum(seqlens)
        cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(B)], device="cuda", dtype=torch.int32)
        q = torch.randn(total, nheads, 512, device="cuda", dtype=dtype)
        k = torch.randn(total, nheads_kv, 512, device="cuda", dtype=dtype)
        v = torch.randn(total, nheads_kv, 512, device="cuda", dtype=dtype)
        mm_ranges = torch.full((total, 2), -1, device="cuda", dtype=torch.int32)
        # Assign bidirectional image spans per sequence
        spans_per_seq = []
        for b, s in enumerate(seqlens):
            base = int(cu[b].item())
            spans = [(2, min(s, 7))] if s < 64 else [(10, 74), (120, min(s, 180))]
            spans_per_seq.append(spans)
            for st, en in spans:
                mm_ranges[base + st : base + en, 0] = st
                mm_ranges[base + st : base + en, 1] = en
        out, _ = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=max(seqlens), max_seqlen_k=max(seqlens),
            causal=False, mask_mod=mask_mod, aux_tensors=[mm_ranges, cu],
            num_splits=num_splits,
        )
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
        for b in range(B):
            for st, en in spans:
                mm_ranges[b * S + st : b * S + en, 0] = st
                mm_ranges[b * S + st : b * S + en, 1] = en
        out, _ = flash_attn_func(
            q, k, v, causal=False, mask_mod=mask_mod, aux_tensors=[mm_ranges, cu],
            num_splits=num_splits,
        )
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


def test_hd512_unsupported_score_mod_and_local_guards():
    """Verify explicit ValueError for unsupported score_mod and local sliding window on hd512."""
    q = torch.randn(1, 128, 8, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 128, 2, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 128, 2, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="local attention"):
        flash_attn_func(q, k, v, window_size=(64, 0))
    with pytest.raises(ValueError, match="score_mod"):
        flash_attn_func(q, k, v, score_mod=lambda s, b, h, q_i, k_i, seq, aux: s)
