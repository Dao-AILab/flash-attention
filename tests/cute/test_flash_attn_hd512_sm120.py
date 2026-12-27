import itertools
import math
import os

import pytest
import torch
import torch.nn.functional as F
from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
from flash_attn.cute import interface as fa_interface
from flash_attn.cute.cache_utils import JITPersistentCache
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.environ.get("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
    pytest.skip("SM120/SM121 (consumer Blackwell) GPU required", allow_module_level=True)


def _i32(xs):
    return torch.tensor(xs, dtype=torch.int32, device="cuda")


def _cu(lens):
    return _i32(list(itertools.accumulate(lens, initial=0)))


def _peaked_inputs(lens_q, lens_k, heads, heads_kv, dtype=torch.bfloat16):
    """Padded (b, s, h, 512) Q, K, V with peaked logits so missing/misplaced keys fail loudly."""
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


def _ref(q, k, v, causal=False, sink=None, allowed=None, qv=None):
    """(O, LSE) of one sequence, (s_q, h, d) and (h, s_q); rows without a visible key give 0 / -inf."""
    s_q, heads, d = q.shape
    s_k, g = k.shape[0], heads // k.shape[1]
    s = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(g, 1))
    if qv is not None:
        s, d = s + torch.einsum("qhd,khd->hqk", qv.float(), v.float().repeat_interleave(g, 1)), d + 512
    s = s * d**-0.5
    if causal:
        limit = torch.arange(s_q, device=q.device)[:, None] + s_k - s_q
        s = s.masked_fill(torch.arange(s_k, device=q.device)[None] > limit, -math.inf)
    if allowed is not None:
        s = s.masked_fill(~allowed, -math.inf)
    if sink is not None:
        s = torch.cat([s, sink.float()[:, None, None].expand(heads, s_q, 1)], -1)
    if s.shape[-1] == 0:
        return torch.zeros(s_q, heads, 512, device=q.device), torch.full(
            (heads, s_q), -math.inf, device=q.device
        )
    p = torch.softmax(s, -1).nan_to_num(0.0)[..., :s_k]
    return torch.einsum("hqk,khd->qhd", p, v.float().repeat_interleave(g, 1)), torch.logsumexp(s, -1)


def _call(q, k, v, lens_q, lens_k, layout, qv=None, page_size=None, **kw):
    """Run one layout. Returns per-sequence [(O, LSE)] (None in fake mode) and the chosen config."""
    configs, select = [], fa_interface._get_fwd_config

    def spy(*args, **kwargs):
        result = select(*args, **kwargs)
        configs.append(result[0])
        return result

    cat = lambda x, lens: torch.cat([x[i, :n] for i, n in enumerate(lens)])
    if qv is not None:
        kw["qv"] = qv if layout in ("dense", "seqused") else cat(qv, lens_q)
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
            elif layout == "paged":  # packed Q; the pages of K/V are shuffled
                num_pages = k.shape[0] * k.shape[1] // page_size
                order = torch.arange(num_pages, device="cuda", dtype=torch.int32).flip(0)
                pages = lambda x: x.reshape(num_pages, page_size, *x.shape[2:]).flip(0)
                args = (cat(q, lens_q), pages(k), pages(v))
                hints.update(
                    cu_seqlens_q=_cu(lens_q),
                    seqused_k=_i32(lens_k),
                    page_table=order.view(k.shape[0], -1),
                )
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
    if qv is not None:  # MLA returns LSE as (..., s_q, h)
        lse = lse.transpose(-1, -2)
    if out.ndim == 4:
        return [(out[i, :n], lse[i, :, :n]) for i, n in enumerate(lens_q)], configs[-1]
    starts = [0]
    for n in lens_q:
        starts.append(starts[-1] + n)
    return [(out[a:b], lse[:, a:b]) for a, b in itertools.pairwise(starts)], configs[-1]


def _check(results, q, k, v, lens_q, lens_k, causal=False, sink=None, allowed=None, qv=None):
    for i, (out, lse) in enumerate(results):
        if lens_q[i] == 0:
            continue
        o_ref, l_ref = _ref(
            q[i, : lens_q[i]], k[i, : lens_k[i]], v[i, : lens_k[i]], causal, sink,
            None if allowed is None else allowed[i], None if qv is None else qv[i, : lens_q[i]],
        )
        assert not out.isnan().any(), f"sequence {i}: NaN in O"
        err = (out.float() - o_ref).abs().max() / o_ref.abs().max().clamp_min(1e-6)
        assert err.item() < 0.02, f"sequence {i}: O relative error {err.item():.2e}"
        empty = torch.isneginf(l_ref)
        assert torch.equal(torch.isneginf(lse), empty), f"sequence {i}: rows without keys"
        assert (lse - l_ref)[~empty].abs().max().item() < 1e-3 if (~empty).any() else True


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
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_dense_and_splitkv(B, Sq, Sk, H, Hkv, causal, dtype, num_splits):
    lens_q, lens_k = [Sq] * B, [Sk] * B
    q, k, v = _peaked_inputs(lens_q, lens_k, H, Hkv, dtype)
    results, _ = _call(q, k, v, lens_q, lens_k, "dense", causal=causal, num_splits=num_splits)
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=causal)


@pytest.mark.parametrize("page_size", [16, 32, 64])
@pytest.mark.parametrize("num_splits", [1, 0])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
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
    sq_k = _i32(seqlens_k)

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
    if is_fake_mode():
        return
    for b, sk in enumerate(seqlens_k):
        if sk == 0:
            assert torch.all(out[b] == 0), f"empty seq {b} should be zero"
        else:
            kb = k_cache[b * max_pages : (b + 1) * max_pages].reshape(-1, Hkv, 512)[:sk]
            vb = v_cache[b * max_pages : (b + 1) * max_pages].reshape(-1, Hkv, 512)[:sk]
            ref = _sdpa_ref(q[b : b + 1].unsqueeze(1), kb.unsqueeze(0), vb.unsqueeze(0), causal=False)[0, 0]
            assert (out[b].float() - ref).abs().max().item() < 0.02


@pytest.mark.parametrize("num_splits", [1, 0, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_gemma4_k_eq_v_mla_decode(num_splits, dtype):
    """Exact Gemma 4 k_eq_v=True + partial_rotary_factor=0.25 equivalence: (128, 512) == full (512, 512)."""
    torch.manual_seed(99)
    B, Sk, H, Hkv, ps = 4, 1024, 32, 4, 64
    np = Sk // ps
    g = H // Hkv
    q_full = torch.randn(B, 1, H, 512, device="cuda")
    v_full = torch.randn(B * np, ps, Hkv, 512, device="cuda")
    k_rope = torch.randn(B * np, ps, Hkv, 128, device="cuda")
    k_full = v_full.clone()
    k_full[..., :128] = k_rope
    if not is_fake_mode():
        k_flat = k_full.view(B, Sk, Hkv, 512)
        for i in range(B):
            target = torch.randint(0, Sk, (H,), device="cuda")
            for h in range(H):
                q_full[i, 0, h] = 0.35 * k_flat[i, target[h], h // g] + 0.5 * q_full[i, 0, h]
    q_full, k_full, v_full, k_rope = (t.to(dtype) for t in (q_full, k_full, v_full, k_rope))
    q_rope = q_full[..., :128].contiguous()
    qv = q_full.clone()
    if not is_fake_mode():
        qv[..., :128] = 0
    pt = torch.arange(B * np, device="cuda", dtype=torch.int32).view(B, np)
    cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32)
    sq_k = torch.full((B,), Sk, device="cuda", dtype=torch.int32)
    scale = 1.0 / math.sqrt(512)

    out_a, lse_a = flash_attn_varlen_func(
        q_full.squeeze(1), k_full, v_full,
        cu_seqlens_q=cu_q, max_seqlen_q=1, max_seqlen_k=Sk, seqused_k=sq_k,
        page_table=pt, causal=False, softmax_scale=scale, num_splits=num_splits, return_lse=True,
    )
    out_b, lse_b = flash_attn_varlen_func(
        q_rope.squeeze(1), k_rope, v_full, qv=qv.squeeze(1),
        cu_seqlens_q=cu_q, max_seqlen_q=1, max_seqlen_k=Sk, seqused_k=sq_k,
        page_table=pt, causal=False, softmax_scale=scale, num_splits=num_splits, return_lse=True,
    )
    if is_fake_mode():
        return
    err = (out_a.float() - out_b.float()).abs().max() / out_a.float().abs().max().clamp_min(1e-6)
    assert err.item() < 0.01, f"Track A vs Track B relative error {err.item():.2e}"
    # lse_a is (H, B), lse_b (MLA) is (B, H)
    assert (lse_a.transpose(0, 1) - lse_b).abs().max().item() < 1e-3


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
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_mm_prefix_mask_mod(seqlens, H, Hkv, varlen):
    torch.manual_seed(77)
    B = len(seqlens)
    mask_mod = _make_gemma4_mm_prefix_mask_mod()
    if varlen:
        total = sum(seqlens)
        cu = _cu(seqlens)
        q = torch.randn(total, H, 512, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(total, Hkv, 512, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(total, Hkv, 512, device="cuda", dtype=torch.bfloat16)
        mm_ranges = torch.full((total, 2), -1, device="cuda", dtype=torch.int32)
        spans_per = []
        base = 0
        for s in seqlens:
            spans = [(10, 50), (80, min(s, 110))]
            spans_per.append(spans)
            if not is_fake_mode():
                for st, en in spans:
                    mm_ranges[base + st : base + en, 0] = st
                    mm_ranges[base + st : base + en, 1] = en
            base += s
        out, _ = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=max(seqlens), max_seqlen_k=max(seqlens),
            causal=False, mask_mod=mask_mod, aux_tensors=[mm_ranges, cu],
        )
        if is_fake_mode():
            return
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
        if not is_fake_mode():
            for b in range(B):
                for st, en in spans:
                    mm_ranges[b * S + st : b * S + en, 0] = st
                    mm_ranges[b * S + st : b * S + en, 1] = en
        out, _ = flash_attn_func(q, k, v, causal=False, mask_mod=mask_mod, aux_tensors=[mm_ranges, cu])
        if is_fake_mode():
            return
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


@pytest.mark.parametrize("heads,heads_kv", [(8, 8), (6, 2), (16, 2)])
@pytest.mark.parametrize("layout", ["cu", "seqused"])
@pytest.mark.parametrize("num_splits", [1, 3])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_varlen_out_and_lse(heads, heads_kv, layout, num_splits):
    """Varlen O and LSE on both prefill and decode/split-KV kernels, packed and unpacked."""
    lens_q, lens_k = [37, 129, 1, 200], [100, 300, 64, 200]
    q, k, v = _peaked_inputs(lens_q, lens_k, heads, heads_kv)
    results, config = _call(q, k, v, lens_q, lens_k, layout, causal=True, num_splits=num_splits)
    assert config.tile_m == (64 if num_splits == 1 else 16)
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=True)


@pytest.mark.parametrize("heads,heads_kv", [(16, 2), (6, 2)])
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("shape", ["prefill", "decode", "rows_without_keys"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_learnable_sink_vs_reference(heads, heads_kv, num_splits, shape, monkeypatch):
    """Sink on both kernels, including rows without keys and poisoned FP32 split partials."""
    s_q, s_k = {"prefill": (130, 300), "decode": (1, 300), "rows_without_keys": (200, 128)}[shape]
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


@pytest.mark.parametrize("seqlen_q", [1, 128], ids=["decode", "prefill"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_nan_inputs_stay_visible(seqlen_q):
    """A NaN in Q must reach that row of O, and only that row."""
    lens_q, lens_k = [seqlen_q] * 2, [256] * 2
    q, k, v = _peaked_inputs(lens_q, lens_k, 16, 2)
    if not is_fake_mode():
        q[0, 0, 0, 0] = math.nan
    results, config = _call(q, k, v, lens_q, lens_k, "dense")
    assert config.tile_m == (64 if seqlen_q == 128 else 16)
    if is_fake_mode():
        return
    assert results[0][0][0, 0].isnan().all()
    assert results[0][0][0, 1:].isfinite().all() and results[1][0].isfinite().all()


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_rows_without_keys_ignore_nan_v():
    """Causal rows before key 0 give O = 0 even if V holds NaN."""
    q = torch.randn(2, 8, 8, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 4, 2, 512, device="cuda", dtype=torch.bfloat16)
    out, _ = flash_attn_func(q, k, torch.full_like(k, math.nan), causal=True)
    if is_fake_mode():
        return
    assert (out[:, :4] == 0).all()


@pytest.mark.parametrize("num_splits", [1, 4])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_caller_scheduler_metadata(num_splits):
    """Caller metadata carries per-batch split counts; SM120 hd512 ignores it and merges all splits."""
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
def test_sm120_hd512_varlen_ignores_unused_v_rows(poison, layout, seqlen_q, num_splits):
    """Varlen KV: V rows past seqused_k or seqlen_k must not reach O."""
    lens_q, lens_k = [seqlen_q] * 2, [197, 330]
    q, k, v = _peaked_inputs(lens_q, lens_k, 16, 2)
    v_bad = v.clone()
    if not is_fake_mode():
        if layout == "cu":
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
def test_sm120_hd512_unsupported_and_requires_grad_guards():
    q = torch.randn(1, 128, 8, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 128, 2, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 128, 2, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="local attention"):
        flash_attn_func(q, k, v, window_size=(64, 0))
    with pytest.raises(ValueError, match="score_mod"):
        flash_attn_func(q, k, v, score_mod=lambda s, b, h, q_i, k_i, seq, aux: s)
    with pytest.raises(ValueError, match="backward"):
        flash_attn_func(q.clone().requires_grad_(True), k, v)
    q_rope = torch.randn(1, 1, 8, 128, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    qv = torch.randn(1, 1, 8, 512, device="cuda", dtype=torch.bfloat16)
    k_rope = torch.randn(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="backward"):
        flash_attn_func(q_rope, k_rope, v, qv=qv)


@pytest.mark.parametrize("seqlen_q", [1, 128], ids=["decode", "prefill"])
def test_sm120_hd512_vectorized_mask_mod_rejected(seqlen_q):
    """The kernels evaluate mask_mod per score, so a bit-packed mask must raise, not misread."""
    q, k, v = _peaked_inputs([seqlen_q], [128], 8, 2)
    mask_mod = lambda b, h, q_idx, kv_idx, seqlen_info, aux: kv_idx
    mask_mod.__vec_size__ = 32
    with pytest.raises(ValueError, match="vec_size 32"):
        flash_attn_func(q, k, v, mask_mod=mask_mod)


def _make_table_mask_mod():
    """aux[0]: int32 (b, h, s_q, s_k) keep table. aux[1]: flag set on an index outside the sequence."""
    import cutlass
    from cutlass import cute
    from flash_attn.cute import utils

    @cute.jit
    def mask_mod(b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
        table, flag = aux_tensors
        b, h, q_idx, kv_idx = [utils.ssa_to_scalar(x) for x in (b, h, q_idx, kv_idx)]
        if (
            q_idx < 0
            or q_idx >= seqlen_info.seqlen_q
            or kv_idx < 0
            or kv_idx >= seqlen_info.seqlen_k
        ):
            flag[0] = cutlass.Int32(1)
        keep = table[b, h, cutlass.max(q_idx, 0), cutlass.max(kv_idx, 0)]
        return utils.scalar_to_ssa(keep != 0, cutlass.Boolean)

    return mask_mod


@pytest.mark.parametrize("layout", ["dense", "cu", "seqused"])
@pytest.mark.parametrize(
    "seqlen_q,num_splits,pack_gqa",
    [(130, 1, False), (130, 1, True), (130, 3, None), (1, 1, None), (1, 3, None)],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_mask_mod_table(seqlen_q, num_splits, pack_gqa, layout):
    """Batch, query head, q and kv seen by mask_mod, incl. rows without keys and an empty sequence."""
    lens_q, lens_k = [seqlen_q] * 3, [300] * 3
    if layout != "dense":
        lens_q[1], lens_k = 0, [300, 100, 33]
    q, k, v = _peaked_inputs(lens_q, lens_k, 8, 2)
    table = torch.zeros(3, 8, seqlen_q, 300, dtype=torch.int32, device="cuda")
    if not is_fake_mode():
        table = (torch.rand(table.shape, device="cuda") < 0.15).int()
        table[:, ::3, ::5] = 0
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    results, config = _call(
        q, k, v, lens_q, lens_k, layout, num_splits=num_splits, pack_gqa=pack_gqa,
        mask_mod=_make_table_mask_mod(), aux_tensors=[table, flag],
    )
    assert config.tile_m == (64 if seqlen_q == 130 and num_splits == 1 else 16)
    if is_fake_mode():
        return
    assert flag.item() == 0, "mask_mod called with an index outside the sequence"
    allowed = [table[i, :, :n, :m] != 0 for i, (n, m) in enumerate(zip(lens_q, lens_k))]
    _check(results, q, k, v, lens_q, lens_k, allowed=allowed)


@pytest.mark.parametrize("seqlen_q,num_splits", [(130, 1), (1, 1), (1, 3)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_sink_far_above_logits(seqlen_q, num_splits):
    """exp(sink - row max) overflows fp32 here; LSE must still equal the sink."""
    lens_q, lens_k = [seqlen_q] * 2, [300] * 2
    q, k, v = _peaked_inputs(lens_q, lens_k, 16, 2)
    sink = torch.full((16,), 200.0, device="cuda")
    sink[::2] = 5.0  # close to the row max: both sides of the rebase
    results, _ = _call(
        q, k, v, lens_q, lens_k, "dense", num_splits=num_splits, learnable_sink=sink
    )
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, sink=sink)


def _mla_inputs(lens_q, lens_k, s_k, heads, heads_kv):
    """Padded q, k (.., 128) and v, qv (.., 512); half of the query rows aim at the last key."""
    torch.manual_seed(7)
    b, s_q = len(lens_q), max(lens_q)
    q, qv = [torch.randn(b, s_q, heads, d, device="cuda") for d in (128, 512)]
    k, v = [torch.randn(b, s_k, heads_kv, d, device="cuda") for d in (128, 512)]
    if not is_fake_mode():
        kv_head = torch.arange(heads, device="cuda") // (heads // heads_kv)
        for i, n in enumerate(lens_k):
            target = torch.randint(0, max(n, 1), (s_q, heads), device="cuda")
            target[::2] = max(n, 1) - 1
            q[i] = 0.4 * k[i, target, kv_head] + 0.5 * q[i]
            qv[i] = 0.4 * v[i, target, kv_head] + 0.5 * qv[i]
    return [x.to(torch.bfloat16) for x in (q, k, v, qv)]


@pytest.mark.parametrize(
    "layout,lens_q,lens_k,heads,heads_kv,causal,use_sink,num_splits,page_size",
    [
        ("dense", [1, 1], [300, 300], 16, 2, False, False, 1, None),
        ("dense", [4, 4], [200, 200], 16, 1, True, True, 3, None),
        ("cu", [1, 5, 3, 2], [70, 0, 129, 1], 6, 2, True, False, 1, None),
        ("seqused", [3, 1, 2], [150, 33, 0], 4, 4, False, True, 4, None),
        ("packed_q_used_k", [2, 20], [257, 31], 32, 2, False, False, 1, None),
        ("paged", [1, 1], [640, 17], 32, 1, False, False, 0, 64),
        ("paged", [3, 1, 2], [45, 16, 100], 8, 1, True, True, 2, 16),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_mla_vs_reference(
    layout, lens_q, lens_k, heads, heads_kv, causal, use_sink, num_splits, page_size
):
    """(128, 512) MLA over every KV layout, with NaN in the K/V rows no sequence uses."""
    s_k = max(lens_k) if page_size is None else -(-max(lens_k) // page_size) * page_size
    q, k, v, qv = _mla_inputs(lens_q, lens_k, s_k, heads, heads_kv)
    k_bad, v_bad = k.clone(), v.clone()
    if not is_fake_mode():
        for i, n in enumerate(lens_k):
            k_bad[i, n:] = v_bad[i, n:] = math.nan
    sink = torch.randn(heads, device="cuda") if use_sink else None
    results, config = _call(
        q, k_bad, v_bad, lens_q, lens_k, layout, qv=qv, page_size=page_size, causal=causal,
        num_splits=num_splits, learnable_sink=sink,
    )
    assert (config.tile_m, config.pack_gqa) == (16, heads // heads_kv in (2, 4, 8, 16))
    assert config.num_splits == num_splits or (num_splits == 0 and config.num_splits > 1)
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=causal, sink=sink, qv=qv)


@pytest.mark.parametrize(
    "layout,lens_q,lens_k,heads,heads_kv,use_sink,page_size",
    [
        ("dense", [130, 130], [257, 257], 16, 2, False, None),
        ("cu", [65, 3, 100], [100, 0, 300], 8, 2, True, None),
        ("seqused", [70, 20], [129, 64], 16, 1, False, None),
        ("packed_q_used_k", [40, 7], [99, 300], 32, 1, False, None),
        ("paged", [64, 17], [200, 64], 4, 2, True, 64),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_packed_prefill(layout, lens_q, lens_k, heads, heads_kv, use_sink, page_size):
    """pack_gqa=True on the prefill kernel; the selector does not pack there by default."""
    q, k, v = _peaked_inputs(lens_q, lens_k if page_size is None else [256] * 2, heads, heads_kv)
    sink = torch.randn(heads, device="cuda") if use_sink else None
    results, config = _call(
        q, k, v, lens_q, lens_k, layout, page_size=page_size, causal=True, num_splits=1,
        pack_gqa=True, learnable_sink=sink,
    )
    assert (config.tile_m, config.pack_gqa) == (64, True)
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=True, sink=sink)


@pytest.mark.skipif(
    os.environ.get("FLASH_ATTENTION_TEST_EXPECT_CACHED") == "1",
    reason="Compiles into a fresh tmp_path JITPersistentCache",
)
@pytest.mark.parametrize("seqlen_q", [1, 128, "mla"], ids=["decode", "prefill", "mla"])
@pytest.mark.parametrize("layout", ["dense", "seqused"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_runs_from_disk_cache(seqlen_q, layout, monkeypatch, tmp_path):
    """A kernel loaded from the persistent cache must accept the same call as a fresh one."""
    mla = seqlen_q == "mla"
    lens_q, lens_k = [2 if mla else seqlen_q] * 2, [197, 330]
    q, k, v, *qv = (
        _mla_inputs(lens_q, lens_k, 330, 16, 2) if mla else _peaked_inputs(lens_q, lens_k, 16, 2)
    )
    qv = qv[0] if mla else None
    outputs = []
    for _ in range(2):
        monkeypatch.setattr(
            fa_interface._flash_attn_fwd, "compile_cache", JITPersistentCache(tmp_path)
        )
        results, config = _call(q, k, v, lens_q, lens_k, layout, qv=qv, num_splits=1)
        assert config.tile_m == (64 if seqlen_q == 128 else 16)
        outputs.append(results)
    assert len(list(tmp_path.glob("*.o"))) == 1
    if is_fake_mode():
        return
    for (o0, lse0), (o1, lse1) in zip(outputs[0], outputs[1]):
        torch.testing.assert_close(o0, o1, rtol=0, atol=0)
        torch.testing.assert_close(lse0, lse1, rtol=0, atol=0)


@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_shared_kv_tensor(varlen):
    """Passing the same tensor as K and V must match v = k.clone() without MLA rewrite."""
    torch.manual_seed(0)
    if not varlen:
        q = torch.randn(2, 33, 8, 512, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 130, 2, 512, device="cuda", dtype=torch.bfloat16)
        o_shared, lse_shared = flash_attn_func(q, k, k, causal=True, return_lse=True)
        o_cloned, lse_cloned = flash_attn_func(q, k, k.clone(), causal=True, return_lse=True)
    else:
        q = torch.randn(20, 8, 512, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(150, 2, 512, device="cuda", dtype=torch.bfloat16)
        cu_q = torch.tensor([0, 7, 20], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, 60, 150], device="cuda", dtype=torch.int32)
        o_shared, lse_shared = flash_attn_varlen_func(
            q, k, k, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, causal=True, return_lse=True
        )
        o_cloned, lse_cloned = flash_attn_varlen_func(
            q, k, k.clone(), cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, causal=True, return_lse=True
        )
    if is_fake_mode():
        return
    torch.testing.assert_close(o_shared, o_cloned, rtol=0, atol=0)
    torch.testing.assert_close(lse_shared, lse_cloned, rtol=0, atol=0)


@pytest.mark.parametrize("heads", [32, 64])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_wide_gqa_decode_packed_64(heads):
    """32/64 Q-heads per KV-head decode auto-routes to packed tile_m=64 + split-KV."""
    lens_q, lens_k = [1] * 4, [512, 1024, 1537, 2048]
    q, k, v = _peaked_inputs(lens_q, lens_k, heads, 1)
    results, config = _call(q, k, v, lens_q, lens_k, "seqused", causal=True, num_splits=0)
    assert (config.tile_m, config.pack_gqa) == (64, True)
    assert config.num_splits > 1
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=True)


@pytest.mark.parametrize("heads,seqlen_q", [(32, 3), (64, 2), (32, 16)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_wide_gqa_few_tokens_packed_64(heads, seqlen_q):
    """A few query tokens at 32/64 Q-heads per KV-head also use packed tile_m=64 + split-KV."""
    lens_q, lens_k = [seqlen_q] * 3, [512, 1024, 1537]
    q, k, v = _peaked_inputs(lens_q, lens_k, heads, 1)
    results, config = _call(q, k, v, lens_q, lens_k, "seqused", causal=True, num_splits=0)
    assert (config.tile_m, config.pack_gqa) == (64, True)
    assert config.num_splits > 1
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=True)


@pytest.mark.parametrize("num_splits", [0, 1])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_paged_verify(num_splits):
    lens_q, lens_k = [8, 3, 1], [2048, 1027, 0]
    q, k, v = _peaked_inputs(lens_q, [2048] * 3, 32, 4)
    results, config = _call(
        q, k, v, lens_q, lens_k, "paged", page_size=64, causal=True, num_splits=num_splits,
    )
    if torch.cuda.get_device_capability() == (12, 0):
        assert (config.tile_m, config.pack_gqa, config.num_splits) == (16, True, 1)
    if is_fake_mode():
        return
    _check(results, q, k, v, lens_q, lens_k, causal=True)


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm120_hd512_varlen_decode_without_max_seqlen_q():
    """Varlen decode without max_seqlen_q hint still selects tile_m=16 decode + splits."""
    lens_q, lens_k = [1] * 8, [2048] * 8
    q, k, v = _peaked_inputs(lens_q, lens_k, 16, 2)
    q_pack = torch.cat([q[i, :1] for i in range(8)], dim=0)
    k_pack = torch.cat([k[i, :2048] for i in range(8)], dim=0)
    v_pack = torch.cat([v[i, :2048] for i in range(8)], dim=0)
    cu_q = torch.arange(0, 9, device="cuda", dtype=torch.int32)
    cu_k = torch.arange(0, 9 * 2048, 2048, device="cuda", dtype=torch.int32)
    captured = []
    orig = fa_interface._get_fwd_config

    def spy(*args, **kwargs):
        cfg, inp = orig(*args, **kwargs)
        captured.append(cfg)
        return cfg, inp

    old = fa_interface._get_fwd_config
    fa_interface._get_fwd_config = spy
    try:
        out, lse = flash_attn_varlen_func(
            q_pack, k_pack, v_pack, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            causal=True, num_splits=0, return_lse=True,
        )
    finally:
        fa_interface._get_fwd_config = old
    assert captured and (captured[-1].tile_m, captured[-1].pack_gqa) == (16, True)
    assert captured[-1].num_splits > 1
    if is_fake_mode():
        return
    results = [(out[i : i + 1], lse[:, i : i + 1]) for i in range(8)]
    _check(results, q, k, v, lens_q, lens_k, causal=True)
