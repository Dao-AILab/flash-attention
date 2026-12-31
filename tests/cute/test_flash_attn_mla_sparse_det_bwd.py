import pytest
import torch

from flash_attn.cute.flash_bwd_mla_det_reduce import choose_det_num_workers
from flash_attn.cute.interface import (
    _flash_attn_bwd_sparse_mla,
    _flash_attn_fwd,
    _sparse_mla_det_reduce,
    flash_attn_func,
    flash_attn_varlen_func,
)


def _skip_no_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    major, _ = torch.cuda.get_device_capability()
    if major != 10:
        pytest.skip(f"SM100 required, got SM{major}x")


def _make_indices(batch, seqlen_q, seqlen_k, topk, mode, device, generator):
    if mode == "all_zero":
        return torch.zeros((batch, seqlen_q, topk), dtype=torch.int32, device=device)
    if mode == "rotating_dup":
        # Adjacent queries share identical keys with 4-way duplicates inside each 64-key tile.
        base = torch.arange(topk, device=device, dtype=torch.int32)
        tile_pattern = ((base // 4) % max(1, min(16, seqlen_k))).view(1, 1, topk)
        q_shift = (torch.arange(seqlen_q, device=device, dtype=torch.int32) % max(1, seqlen_k)).view(1, seqlen_q, 1)
        return ((tile_pattern + q_shift) % seqlen_k).expand(batch, seqlen_q, topk).contiguous()
    if mode == "hot_zipf":
        # 50% hot keys [0..7], 50% random across seqlen_k, with occasional -1 sentinels.
        hot = torch.randint(0, min(8, seqlen_k), (batch, seqlen_q, topk), dtype=torch.int32, device=device, generator=generator)
        rand = torch.randint(0, seqlen_k, (batch, seqlen_q, topk), dtype=torch.int32, device=device, generator=generator)
        mask = torch.rand((batch, seqlen_q, topk), device=device, generator=generator) < 0.5
        idx = torch.where(mask, hot, rand)
        sentinel = torch.rand((batch, seqlen_q, topk), device=device, generator=generator) < 0.05
        return torch.where(sentinel, torch.full_like(idx, -1), idx)
    raise ValueError(f"Unknown index mode: {mode}")


def test_det_reduce_fixed_order_exact():
    """DeterministicAccumReduceKernel matches fixed 0..C-1 sequential FP32 accumulation bit-for-bit."""
    _skip_no_sm100()
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(123)
    for num_workers, total_k, d_dim in [(1, 17, 64), (7, 133, 512), (32, 65, 64)]:
        # Wide dynamic range across slices exposes any reordering of FP32 additions.
        exponents = torch.randint(-6, 8, (num_workers, 1, 1), device=device, generator=g).float()
        src = torch.randn((num_workers, total_k, d_dim), device=device, dtype=torch.float32, generator=g) * (2.0**exponents)

        ref = torch.zeros((total_k, d_dim), device=device, dtype=torch.float32)
        for w in range(num_workers):
            ref = ref + src[w]

        dst = torch.full((total_k, d_dim), float("nan"), device=device, dtype=torch.float32)
        _sparse_mla_det_reduce(src, dst, accumulate=False)
        assert torch.equal(dst, ref)

        base = torch.randn((total_k, d_dim), device=device, dtype=torch.float32, generator=g)
        ref_acc = base.clone()
        for w in range(num_workers):
            ref_acc = ref_acc + src[w]
        dst_acc = base.clone()
        _sparse_mla_det_reduce(src, dst_acc, accumulate=True)
        assert torch.equal(dst_acc, ref_acc)


def test_choose_det_num_workers_bounds():
    """Worker count is positive, bounded by active tiles, hardware capacity, and static memory cap."""
    gib = 1024**3
    assert choose_det_num_workers(1, 1, 1024 * 512 * 4, 76, 256 * gib) == 1
    assert choose_det_num_workers(500, 1, 1024 * 512 * 4, 76, 256 * gib) == 76
    assert choose_det_num_workers(1000, 1, 4096 * 512 * 4, 152, 256 * gib) == 152
    # Memory cap bounds workers statically when slice is huge.
    assert choose_det_num_workers(1000, 1, 1 * gib, 152, 32 * gib, max_workspace_bytes=4 * gib) == 4
    # Multi-batch shares hardware workers across batches.
    assert choose_det_num_workers(1000, 4, 1024 * 512 * 4, 152, 256 * gib) == 38


@pytest.mark.parametrize(
    "nheads,rope_dim,recompute_p,mode,causal,with_sink,token_chunk",
    [
        (128, 64, True, "rotating_dup", False, False, 0),
        (128, 64, False, "hot_zipf", True, True, 0),
        (128, 0, True, "all_zero", False, True, 0),
        (64, 64, True, "rotating_dup", False, False, 0),
        (64, 64, False, "all_zero", True, True, 0),
        (24, 64, True, "hot_zipf", False, True, 64),
        (128, 64, True, "hot_zipf", True, False, 64),
    ],
)
def test_sparse_mla_bwd_deterministic_bitwise_and_parity(
    nheads, rope_dim, recompute_p, mode, causal, with_sink, token_chunk
):
    """Deterministic sparse MLA backward is bitwise reproducible across 10 runs and matches non-det."""
    _skip_no_sm100()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch, seqlen_q, seqlen_k, topk, head_dim_v = 1, 192, 256, 128, 512
    g = torch.Generator(device=device).manual_seed(42 + nheads + rope_dim)

    qv = torch.randn((batch, seqlen_q, nheads, head_dim_v), dtype=dtype, device=device, generator=g)
    v = torch.randn((batch, seqlen_k, 1, head_dim_v), dtype=dtype, device=device, generator=g)
    q = torch.randn((batch, seqlen_q, nheads, rope_dim), dtype=dtype, device=device, generator=g) if rope_dim else None
    k = torch.randn((batch, seqlen_k, 1, rope_dim), dtype=dtype, device=device, generator=g) if rope_dim else None
    dout = torch.randn((batch, seqlen_q, nheads, head_dim_v), dtype=dtype, device=device, generator=g)
    sink = torch.randn((nheads,), dtype=torch.float32, device=device, generator=g) if with_sink else None
    indices = _make_indices(batch, seqlen_q, seqlen_k, topk, mode, device, g)
    scale = (head_dim_v + rope_dim) ** -0.5

    # Ensure fwd saves p/row_max when recompute_p=False by marking qv requires_grad during fwd.
    qv_fwd = qv.detach().requires_grad_(True)
    out, lse, p, row_max, o_lo = _flash_attn_fwd(
        q,
        k,
        v,
        qv=qv_fwd,
        softmax_scale=scale,
        causal=causal,
        gather_kv_indices=indices,
        learnable_sink=sink,
        pack_gqa=True,
        return_lse=True,
        gather_bwd_recompute_p=recompute_p,
    )
    out = out.detach()
    lse = lse.detach()

    nd_res = _flash_attn_bwd_sparse_mla(
        q=q,
        k=k,
        v=v,
        qv=qv,
        out=out,
        dout=dout,
        lse=lse,
        p=p,
        row_max=row_max,
        o_lo=o_lo,
        gather_kv_indices=indices,
        learnable_sink=sink,
        softmax_scale=scale,
        causal=causal,
        deterministic=False,
        recompute_p=recompute_p,
        token_chunk=token_chunk,
    )

    ref_det = None
    for _ in range(10):
        det_res = _flash_attn_bwd_sparse_mla(
            q=q,
            k=k,
            v=v,
            qv=qv,
            out=out,
            dout=dout,
            lse=lse,
            p=p,
            row_max=row_max,
            o_lo=o_lo,
            gather_kv_indices=indices,
            learnable_sink=sink,
            softmax_scale=scale,
            causal=causal,
            deterministic=True,
            recompute_p=recompute_p,
            token_chunk=token_chunk,
        )
        if ref_det is None:
            ref_det = det_res
        else:
            for a, b in zip(det_res, ref_det, strict=True):
                if a is None:
                    assert b is None
                else:
                    assert torch.equal(a, b)

    # Numerical parity vs non-deterministic FA4
    for det_t, nd_t in zip(ref_det, nd_res, strict=True):
        if det_t is None:
            assert nd_t is None
            continue
        diff = (det_t.float() - nd_t.float()).abs().max().item()
        denom = max(nd_t.float().abs().max().item(), 1e-6)
        assert diff / denom < 1e-3, f"rel diff {diff / denom:.3e} exceeds 1e-3"


def test_sparse_mla_autograd_func_and_varlen_deterministic():
    """Public flash_attn_func and flash_attn_varlen_func honor deterministic=True end-to-end."""
    _skip_no_sm100()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    g = torch.Generator(device=device).manual_seed(999)

    # Batched flash_attn_func
    q = torch.randn((1, 128, 128, 64), dtype=dtype, device=device, generator=g)
    qv = torch.randn((1, 128, 128, 512), dtype=dtype, device=device, generator=g)
    k = torch.randn((1, 192, 1, 64), dtype=dtype, device=device, generator=g)
    v = torch.randn((1, 192, 1, 512), dtype=dtype, device=device, generator=g)
    idx = _make_indices(1, 128, 192, 128, "hot_zipf", device, g)
    dout = torch.randn((1, 128, 128, 512), dtype=dtype, device=device, generator=g)

    def run_batched():
        ql = q.detach().clone().requires_grad_(True)
        qvl = qv.detach().clone().requires_grad_(True)
        kl = k.detach().clone().requires_grad_(True)
        vl = v.detach().clone().requires_grad_(True)
        out = flash_attn_func(ql, kl, vl, qv=qvl, gather_kv_indices=idx, deterministic=True)
        if isinstance(out, tuple):
            out = out[0]
        return torch.autograd.grad(out, (ql, qvl, kl, vl), dout)

    base_grads = run_batched()
    for _ in range(5):
        for a, b in zip(run_batched(), base_grads, strict=True):
            assert torch.equal(a, b)

    # Varlen flash_attn_varlen_func
    cu_q = torch.tensor([0, 64, 160], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 96, 224], dtype=torch.int32, device=device)
    vq = torch.randn((160, 128, 64), dtype=dtype, device=device, generator=g)
    vqv = torch.randn((160, 128, 512), dtype=dtype, device=device, generator=g)
    vk = torch.randn((224, 1, 64), dtype=dtype, device=device, generator=g)
    vv = torch.randn((224, 1, 512), dtype=dtype, device=device, generator=g)
    vidx = torch.cat(
        [
            _make_indices(1, 64, 96, 128, "hot_zipf", device, g).squeeze(0),
            _make_indices(1, 96, 128, 128, "rotating_dup", device, g).squeeze(0),
        ],
        dim=0,
    )
    vdout = torch.randn((160, 128, 512), dtype=dtype, device=device, generator=g)

    def run_varlen():
        ql = vq.detach().clone().requires_grad_(True)
        qvl = vqv.detach().clone().requires_grad_(True)
        kl = vk.detach().clone().requires_grad_(True)
        vl = vv.detach().clone().requires_grad_(True)
        out = flash_attn_varlen_func(
            ql,
            kl,
            vl,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            qv=qvl,
            gather_kv_indices=vidx,
            deterministic=True,
        )
        if isinstance(out, tuple):
            out = out[0]
        return torch.autograd.grad(out, (ql, qvl, kl, vl), vdout)

    base_vgrads = run_varlen()
    for _ in range(5):
        for a, b in zip(run_varlen(), base_vgrads, strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize("nheads,recompute_p", [(128, True), (64, False)])
def test_sparse_mla_bwd_deterministic_multibatch(nheads, recompute_p):
    """Multi-batch (B > 1) deterministic backward is bitwise reproducible and matches non-det."""
    _skip_no_sm100()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch, seqlen_q, seqlen_k, topk, head_dim_v, rope_dim = 3, 96, 192, 128, 512, 64
    g = torch.Generator(device=device).manual_seed(777 + nheads)

    qv = torch.randn((batch, seqlen_q, nheads, head_dim_v), dtype=dtype, device=device, generator=g)
    v = torch.randn((batch, seqlen_k, 1, head_dim_v), dtype=dtype, device=device, generator=g)
    q = torch.randn((batch, seqlen_q, nheads, rope_dim), dtype=dtype, device=device, generator=g)
    k = torch.randn((batch, seqlen_k, 1, rope_dim), dtype=dtype, device=device, generator=g)
    dout = torch.randn((batch, seqlen_q, nheads, head_dim_v), dtype=dtype, device=device, generator=g)
    indices = _make_indices(batch, seqlen_q, seqlen_k, topk, "hot_zipf", device, g)
    scale = (head_dim_v + rope_dim) ** -0.5

    qv_fwd = qv.detach().requires_grad_(True)
    out, lse, p, row_max, o_lo = _flash_attn_fwd(
        q,
        k,
        v,
        qv=qv_fwd,
        softmax_scale=scale,
        causal=False,
        gather_kv_indices=indices,
        pack_gqa=True,
        return_lse=True,
        gather_bwd_recompute_p=recompute_p,
    )
    out, lse = out.detach(), lse.detach()
    nd = _flash_attn_bwd_sparse_mla(
        q=q, k=k, v=v, qv=qv, out=out, dout=dout, lse=lse, p=p, row_max=row_max, o_lo=o_lo,
        gather_kv_indices=indices, softmax_scale=scale, causal=False,
        deterministic=False, recompute_p=recompute_p,
    )
    ref = None
    for _ in range(5):
        det = _flash_attn_bwd_sparse_mla(
            q=q, k=k, v=v, qv=qv, out=out, dout=dout, lse=lse, p=p, row_max=row_max, o_lo=o_lo,
            gather_kv_indices=indices, softmax_scale=scale, causal=False,
            deterministic=True, recompute_p=recompute_p,
        )
        if ref is None:
            ref = det
        else:
            for a, b in zip(det, ref, strict=True):
                assert (a is None and b is None) or torch.equal(a, b)
    for det_t, nd_t in zip(ref, nd, strict=True):
        if det_t is None:
            continue
        diff = (det_t.float() - nd_t.float()).abs().max().item()
        denom = max(nd_t.float().abs().max().item(), 1e-6)
        assert diff / denom < 1e-3, f"rel diff {diff / denom:.3e} exceeds 1e-3"


@pytest.mark.parametrize("nheads,pattern", [(128, "all_zero"), (128, "rotating_dup"), (64, "rotating_dup")])
def test_sparse_mla_bwd_deterministic_multitile_and_oob(nheads, pattern):
    """Exercise multi-tile topk=512, seqlen_q > 2*num_workers, and positive OOB indices."""
    _skip_no_sm100()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch, seqlen_q, seqlen_k, topk, head_dim_v, rope_dim = 1, 400, 640, 512, 512, 64
    g = torch.Generator(device=device).manual_seed(909 + nheads)

    qv = torch.randn((batch, seqlen_q, nheads, head_dim_v), dtype=dtype, device=device, generator=g)
    v = torch.randn((batch, seqlen_k, 1, head_dim_v), dtype=dtype, device=device, generator=g)
    q = torch.randn((batch, seqlen_q, nheads, rope_dim), dtype=dtype, device=device, generator=g)
    k = torch.randn((batch, seqlen_k, 1, rope_dim), dtype=dtype, device=device, generator=g)
    dout = torch.randn((batch, seqlen_q, nheads, head_dim_v), dtype=dtype, device=device, generator=g)
    indices = _make_indices(batch, seqlen_q, seqlen_k, topk, pattern, device, g)
    # Inject positive out-of-bounds indices (>= seqlen_k) alongside negative sentinels.
    indices[:, ::7, 17] = seqlen_k
    indices[:, ::11, 193] = seqlen_k + 5
    scale = (head_dim_v + rope_dim) ** -0.5

    qv_fwd = qv.detach().requires_grad_(True)
    out, lse, p, row_max, o_lo = _flash_attn_fwd(
        q, k, v, qv=qv_fwd, softmax_scale=scale, causal=False,
        gather_kv_indices=indices, pack_gqa=True, return_lse=True, gather_bwd_recompute_p=True,
    )
    out, lse = out.detach(), lse.detach()
    nd = _flash_attn_bwd_sparse_mla(
        q=q, k=k, v=v, qv=qv, out=out, dout=dout, lse=lse, p=p, row_max=row_max, o_lo=o_lo,
        gather_kv_indices=indices, softmax_scale=scale, causal=False,
        deterministic=False, recompute_p=True,
    )
    ref = None
    for _ in range(5):
        det = _flash_attn_bwd_sparse_mla(
            q=q, k=k, v=v, qv=qv, out=out, dout=dout, lse=lse, p=p, row_max=row_max, o_lo=o_lo,
            gather_kv_indices=indices, softmax_scale=scale, causal=False,
            deterministic=True, recompute_p=True,
        )
        if ref is None:
            ref = det
        else:
            for a, b in zip(det, ref, strict=True):
                assert (a is None and b is None) or torch.equal(a, b)
    for det_t, nd_t in zip(ref, nd, strict=True):
        if det_t is None:
            continue
        diff = (det_t.float() - nd_t.float()).abs().max().item()
        denom = max(nd_t.float().abs().max().item(), 1e-6)
        assert diff / denom < 1e-3, f"rel diff {diff / denom:.3e} exceeds 1e-3"


def test_sparse_mla_bwd_deterministic_single_token_prealloc_and_noncontig():
    """Cover num_workers==1 aliasing, preallocated accumulate=True, and non-contiguous rejection."""
    _skip_no_sm100()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch, seqlen_q, seqlen_k, topk, head_dim_v, rope_dim = 1, 1, 192, 128, 512, 64
    g = torch.Generator(device=device).manual_seed(4242)

    qv = torch.randn((batch, seqlen_q, 128, head_dim_v), dtype=dtype, device=device, generator=g)
    v = torch.randn((batch, seqlen_k, 1, head_dim_v), dtype=dtype, device=device, generator=g)
    q = torch.randn((batch, seqlen_q, 128, rope_dim), dtype=dtype, device=device, generator=g)
    k = torch.randn((batch, seqlen_k, 1, rope_dim), dtype=dtype, device=device, generator=g)
    dout = torch.randn((batch, seqlen_q, 128, head_dim_v), dtype=dtype, device=device, generator=g)
    indices = _make_indices(batch, seqlen_q, seqlen_k, topk, "rotating_dup", device, g)
    scale = (head_dim_v + rope_dim) ** -0.5

    out, lse, p, row_max, o_lo = _flash_attn_fwd(
        q, k, v, qv=qv.detach().requires_grad_(True), softmax_scale=scale, causal=False,
        gather_kv_indices=indices, pack_gqa=True, return_lse=True, gather_bwd_recompute_p=True,
    )
    out, lse = out.detach(), lse.detach()

    # num_workers == 1 path + fresh allocation baseline
    dq0, dk0, dv0, dqv0, _ = _flash_attn_bwd_sparse_mla(
        q=q, k=k, v=v, qv=qv, out=out, dout=dout, lse=lse, p=p, row_max=row_max, o_lo=o_lo,
        gather_kv_indices=indices, softmax_scale=scale, causal=False,
        deterministic=True, recompute_p=True,
    )
    # Preallocated non-zero dv/dk must accumulate into caller buffers
    dv_init = torch.full((batch, seqlen_k, 1, head_dim_v), 1.5, dtype=torch.float32, device=device)
    dk_init = torch.full((batch, seqlen_k, 1, rope_dim), -2.25, dtype=torch.float32, device=device)
    dv_pre = dv_init.clone()
    dk_pre = dk_init.clone()
    _flash_attn_bwd_sparse_mla(
        q=q, k=k, v=v, qv=qv, out=out, dout=dout, lse=lse, p=p, row_max=row_max, o_lo=o_lo,
        dk=dk_pre, dv=dv_pre, gather_kv_indices=indices, softmax_scale=scale, causal=False,
        deterministic=True, recompute_p=True,
    )
    torch.testing.assert_close(dv_pre, dv_init + dv0, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dk_pre, dk_init + dk0, atol=1e-4, rtol=1e-4)

    # Non-contiguous preallocated dv must fail loudly instead of silently writing a copy
    dv_big = torch.zeros((batch, seqlen_k + 8, 2, head_dim_v), dtype=torch.float32, device=device)
    dv_noncontig = dv_big[:, :seqlen_k, :1, :]
    assert not dv_noncontig.is_contiguous()
    with pytest.raises(AssertionError, match="contiguous"):
        _flash_attn_bwd_sparse_mla(
            q=q, k=k, v=v, qv=qv, out=out, dout=dout, lse=lse, p=p, row_max=row_max, o_lo=o_lo,
            dv=dv_noncontig, gather_kv_indices=indices, softmax_scale=scale, causal=False,
            deterministic=True, recompute_p=True,
        )
