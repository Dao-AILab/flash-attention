import math

import pytest
import torch
import torch.nn.functional as F

from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
    pytest.skip("SM120/SM121 (consumer Blackwell) GPU required", allow_module_level=True)


def _sdpa_ref(q, k, v, causal=False):
    Sq, Sk = q.shape[1], k.shape[1]
    attn_mask = None
    if causal and Sq != Sk:
        q_idx = torch.arange(Sq, device=q.device)[:, None]
        k_idx = torch.arange(Sk, device=q.device)[None, :]
        attn_mask = k_idx <= q_idx + (Sk - Sq)
    return F.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
        attn_mask=attn_mask,
        is_causal=(causal and Sq == Sk),
        enable_gqa=(q.shape[2] != k.shape[2]),
    ).transpose(1, 2)


@pytest.mark.parametrize(
    "B,Sq,Sk,H,Hkv,causal,dtype,num_splits",
    [
        # Prefill (tile_m=64, tile_n=32)
        (2, 256, 256, 32, 4, True, torch.bfloat16, 1),
        (2, 256, 256, 32, 4, False, torch.float16, 1),
        (2, 193, 257, 16, 2, True, torch.bfloat16, 1),
        (1, 129, 300, 8, 2, True, torch.bfloat16, 1),
        # Decode & Split-KV (tile_m=16, tile_n=32)
        (2, 1, 2048, 32, 4, False, torch.bfloat16, 1),
        (2, 1, 4096, 32, 4, False, torch.bfloat16, 0),
        (1, 1, 8192, 16, 2, False, torch.bfloat16, 16),
        (2, 1, 1024, 8, 2, True, torch.float16, 4),
    ],
)
def test_sm120_hd512_dense_and_splitkv(B, Sq, Sk, H, Hkv, causal, dtype, num_splits):
    torch.manual_seed(42)
    q = torch.randn(B, Sq, H, 512, device="cuda", dtype=dtype)
    k = torch.randn(B, Sk, Hkv, 512, device="cuda", dtype=dtype)
    v = torch.randn(B, Sk, Hkv, 512, device="cuda", dtype=dtype)
    out, _ = flash_attn_func(q, k, v, causal=causal, num_splits=num_splits)
    ref = _sdpa_ref(q, k, v, causal=causal)
    tol = 0.02 if dtype == torch.bfloat16 else 0.01
    assert (out.float() - ref).abs().max().item() < tol


@pytest.mark.parametrize("page_size", [16, 32, 64])
@pytest.mark.parametrize("num_splits", [1, 0])
def test_sm120_hd512_paged_kv_and_empty_seq(page_size, num_splits):
    torch.manual_seed(11)
    B, H, Hkv = 4, 32, 4
    seqlens_k = [257, 0, 128, 65]
    max_sk = max(seqlens_k)
    max_pages = math.ceil(max_sk / page_size)
    q = torch.randn(B, H, 512, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.randn(B * max_pages, page_size, Hkv, 512, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn(B * max_pages, page_size, Hkv, 512, device="cuda", dtype=torch.bfloat16)
    pt = torch.arange(B * max_pages, device="cuda", dtype=torch.int32).view(B, max_pages)
    cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32)
    sq_k = torch.tensor(seqlens_k, device="cuda", dtype=torch.int32)

    out, _ = flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        max_seqlen_k=max_sk,
        seqused_k=sq_k,
        page_table=pt,
        causal=False,
        num_splits=num_splits,
    )
    for b, sk in enumerate(seqlens_k):
        if sk == 0:
            assert torch.all(out[b] == 0), f"empty seq {b} should be zero"
        else:
            kb = k_cache[b * max_pages : (b + 1) * max_pages].reshape(-1, Hkv, 512)[:sk]
            vb = v_cache[b * max_pages : (b + 1) * max_pages].reshape(-1, Hkv, 512)[:sk]
            ref = _sdpa_ref(q[b : b + 1].unsqueeze(1), kb.unsqueeze(0), vb.unsqueeze(0), causal=False)[0, 0]
            assert (out[b].float() - ref).abs().max().item() < 0.02


def test_sm120_hd512_varlen_prefill_and_sink():
    torch.manual_seed(17)
    seqlens = [130, 97, 256]
    H, Hkv = 16, 2
    total = sum(seqlens)
    cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))], device="cuda", dtype=torch.int32)
    q = torch.randn(total, H, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(total, Hkv, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(total, Hkv, 512, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(H, device="cuda", dtype=torch.bfloat16)

    out, _ = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=max(seqlens),
        max_seqlen_k=max(seqlens),
        causal=True,
        learnable_sink=sink,
    )
    for b, s in enumerate(seqlens):
        base = int(cu[b].item())
        qb = q[base : base + s].float()
        kb = k[base : base + s].float().repeat_interleave(H // Hkv, dim=1)
        vb = v[base : base + s].float().repeat_interleave(H // Hkv, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * (1.0 / math.sqrt(512))
        idx = torch.arange(s, device="cuda")
        scores.masked_fill_(idx[None, :] > idx[:, None], float("-inf"))
        m = scores.max(dim=-1, keepdim=True).values
        ex = torch.exp(scores - m)
        denom = ex.sum(dim=-1, keepdim=True) + torch.exp(sink.float()[:, None, None] - m)
        ref = torch.einsum("hqk,khd->qhd", ex / denom, vb)
        assert (out[base : base + s].float() - ref).abs().max().item() < 0.02


@pytest.mark.parametrize("num_splits", [1, 0, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sm120_gemma4_k_eq_v_mla_decode(num_splits, dtype):
    """Exact Gemma 4 k_eq_v=True + partial_rotary_factor=0.25 equivalence: (128, 512) == full (512, 512)."""
    torch.manual_seed(99)
    B, Sk, H, Hkv, ps = 2, 1024, 32, 4, 64
    np = Sk // ps
    q_full = torch.randn(B, 1, H, 512, device="cuda", dtype=dtype)
    v_full = torch.randn(B * np, ps, Hkv, 512, device="cuda", dtype=dtype)
    k_rope = torch.randn(B * np, ps, Hkv, 128, device="cuda", dtype=dtype)
    # Construct full K where K[..., :128] = k_rope and K[..., 128:] = V[..., 128:]
    k_full = v_full.clone()
    k_full[..., :128] = k_rope
    # Track B inputs: q_rope = q_full[..., :128], qv = [0..0, q_full[..., 128:]]
    q_rope = q_full[..., :128].contiguous()
    qv = q_full.clone()
    qv[..., :128] = 0
    pt = torch.arange(B * np, device="cuda", dtype=torch.int32).view(B, np)
    cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32)
    sq_k = torch.full((B,), Sk, device="cuda", dtype=torch.int32)
    scale = 1.0 / math.sqrt(512)

    out_a, _ = flash_attn_varlen_func(
        q_full.squeeze(1), k_full, v_full,
        cu_seqlens_q=cu_q, max_seqlen_q=1, max_seqlen_k=Sk, seqused_k=sq_k,
        page_table=pt, causal=False, softmax_scale=scale, num_splits=num_splits,
    )
    out_b, _ = flash_attn_varlen_func(
        q_rope.squeeze(1), k_rope, v_full, qv=qv.squeeze(1),
        cu_seqlens_q=cu_q, max_seqlen_q=1, max_seqlen_k=Sk, seqused_k=sq_k,
        page_table=pt, causal=False, softmax_scale=scale, num_splits=num_splits,
    )
    assert (out_a.float() - out_b.float()).abs().max().item() < 0.01


def _make_gemma4_mm_prefix_mask_mod():
    import cutlass
    from cutlass import cute

    from flash_attn.cute import utils

    @cute.jit
    def mm_prefix_mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
        mm_ranges = aux_tensors[0]
        cu_seqlens_q = aux_tensors[1]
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
    "seqlens,H,Hkv,varlen",
    [
        ([193, 130], 16, 2, True),
        ([128, 128], 8, 2, False),
        ([8, 8], 8, 2, False),
    ],
)
def test_sm120_hd512_mm_prefix_mask_mod(seqlens, H, Hkv, varlen):
    torch.manual_seed(77)
    B = len(seqlens)
    mask_mod = _make_gemma4_mm_prefix_mask_mod()
    if varlen:
        total = sum(seqlens)
        cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(B)], device="cuda", dtype=torch.int32)
        q = torch.randn(total, H, 512, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(total, Hkv, 512, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(total, Hkv, 512, device="cuda", dtype=torch.bfloat16)
        mm_ranges = torch.full((total, 2), -1, device="cuda", dtype=torch.int32)
        spans_per = []
        for b, s in enumerate(seqlens):
            base = int(cu[b].item())
            spans = [(10, 50), (80, min(s, 110))]
            spans_per.append(spans)
            for st, en in spans:
                mm_ranges[base + st : base + en, 0] = st
                mm_ranges[base + st : base + en, 1] = en
        out, _ = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=max(seqlens), max_seqlen_k=max(seqlens),
            causal=False, mask_mod=mask_mod, aux_tensors=[mm_ranges, cu],
        )
        for b, s in enumerate(seqlens):
            base = int(cu[b].item())
            qb = q[base : base + s].float()
            kb = k[base : base + s].float().repeat_interleave(H // Hkv, dim=1)
            vb = v[base : base + s].float().repeat_interleave(H // Hkv, dim=1)
            scores = torch.einsum("qhd,khd->hqk", qb, kb) * (1.0 / math.sqrt(512))
            idx = torch.arange(s, device="cuda")
            allowed = idx[None, :] <= idx[:, None]
            for st, en in spans_per[b]:
                allowed[st:en, st:en] = True
            scores.masked_fill_(~allowed[None, :, :], float("-inf"))
            ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), vb)
            assert (out[base : base + s].float() - ref).abs().max().item() < 0.025
    else:
        S = seqlens[0]
        cu = torch.arange(B + 1, device="cuda", dtype=torch.int32) * S
        q = torch.randn(B, S, H, 512, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, S, Hkv, 512, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, S, Hkv, 512, device="cuda", dtype=torch.bfloat16)
        mm_ranges = torch.full((B * S, 2), -1, device="cuda", dtype=torch.int32)
        spans = [(2, 6)] if S < 64 else [(16, 64)]
        for b in range(B):
            for st, en in spans:
                mm_ranges[b * S + st : b * S + en, 0] = st
                mm_ranges[b * S + st : b * S + en, 1] = en
        out, _ = flash_attn_func(q, k, v, causal=False, mask_mod=mask_mod, aux_tensors=[mm_ranges, cu])
        idx = torch.arange(S, device="cuda")
        allowed = idx[None, :] <= idx[:, None]
        for st, en in spans:
            allowed[st:en, st:en] = True
        for b in range(B):
            qb = q[b].float()
            kb = k[b].float().repeat_interleave(H // Hkv, dim=1)
            vb = v[b].float().repeat_interleave(H // Hkv, dim=1)
            scores = torch.einsum("qhd,khd->hqk", qb, kb) * (1.0 / math.sqrt(512))
            scores.masked_fill_(~allowed[None, :, :], float("-inf"))
            ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), vb)
            assert (out[b].float() - ref).abs().max().item() < 0.025


def test_sm120_hd512_unsupported_guards():
    q = torch.randn(1, 128, 8, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 128, 2, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 128, 2, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="local attention"):
        flash_attn_func(q, k, v, window_size=(64, 0))
    with pytest.raises(ValueError, match="score_mod"):
        flash_attn_func(q, k, v, score_mod=lambda s, b, h, q_i, k_i, seq, aux: s)
