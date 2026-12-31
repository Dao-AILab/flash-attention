"""SM90 forward coverage for optional full block lists."""

from itertools import accumulate

import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.interface import _flash_attn_fwd

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Requires SM90",
)

TILE = 128
Q_HEADS = 4
KV_HEADS = 2


@cute.jit
def even_key_mask(batch, head, q_idx, kv_idx, seqlen_info, aux_data):
    return kv_idx % 2 == 0


def make_case(dtype, dim, layout, overlap, pack_gqa, use_sink):
    varlen = layout == "varlen"
    heads = 1 if layout == "broadcast" else KV_HEADS if pack_gqa else Q_HEADS
    lengths_q = [139, 257] if varlen else [257, 257]
    lengths_k = [141, 269] if varlen else [269, 269]
    q_offsets = list(accumulate(lengths_q, initial=0))
    k_offsets = list(accumulate(lengths_k, initial=0))

    generator = torch.Generator(device="cuda").manual_seed(413)
    q_shape = (sum(lengths_q),) if varlen else (2, lengths_q[0])
    k_shape = (sum(lengths_k),) if varlen else (2, lengths_k[0])
    q = torch.randn(*q_shape, Q_HEADS, dim, device="cuda", dtype=dtype, generator=generator)
    k = torch.randn(*k_shape, KV_HEADS, dim, device="cuda", dtype=dtype, generator=generator)
    v = torch.randn(*k.shape, device="cuda", dtype=dtype, generator=generator)

    counts, indices = [], []
    m_sizes, mn_sizes = [], []
    for batch, (sq, sk) in enumerate(zip(lengths_q, lengths_k)):
        rows = (sq + TILE - 1) // TILE
        cols = (sk + TILE - 1) // TILE
        counts.append(torch.zeros((heads, rows), dtype=torch.int32))
        indices.append(torch.zeros((heads, rows, cols), dtype=torch.int32))
        m_sizes.append(rows)
        mn_sizes.append(rows * cols)
        for head in range(heads):
            # Include an empty middle row, the partial last K tile, and a two-tile row.
            counts[-1][head, 0] = 2
            indices[-1][head, 0, :2] = torch.tensor([(batch + head) % (cols - 1), cols - 1])
            if rows == 3:
                counts[-1][head, 2] = 1
                indices[-1][head, 2, 0] = (batch + head) % cols

    def cuda_int(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    kwargs = dict(
        tile_mn=(TILE, TILE), intra_wg_overlap=overlap, pack_gqa=pack_gqa, return_lse=True
    )
    if use_sink:
        kwargs["learnable_sink"] = torch.tensor([-1.0, 0.0, 0.5, 1.5], device="cuda")
    if varlen:
        kwargs.update(
            cu_seqlens_q=cuda_int(q_offsets),
            cu_seqlens_k=cuda_int(k_offsets),
            max_seqlen_q=max(lengths_q),
            max_seqlen_k=max(lengths_k),
        )
        sparse = BlockSparseTensorsTorch(
            torch.cat(counts, dim=1).cuda(),
            torch.cat([idx.flatten(1) for idx in indices], dim=1).cuda(),
            cu_total_m_blocks=cuda_int(list(accumulate(m_sizes, initial=0))),
            cu_block_idx_offsets=cuda_int(list(accumulate(mn_sizes, initial=0))),
            block_size=(TILE, TILE),
        )
    else:
        sparse = BlockSparseTensorsTorch(
            torch.stack(counts).cuda(), torch.stack(indices).cuda(), block_size=(TILE, TILE)
        )
    return (q, k, v), kwargs, sparse, counts, indices, q_offsets, k_offsets


def assert_reference(qkv, kwargs, counts, indices, q_offsets, k_offsets, output, lse, full):
    q, k, v = qkv
    varlen = q.ndim == 3
    pack_gqa = kwargs["pack_gqa"]
    sink = kwargs.get("learnable_sink")
    for batch, (q_start, q_end, k_start, k_end) in enumerate(
        zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:])
    ):
        qb = q[q_start:q_end] if varlen else q[batch]
        kb = k[k_start:k_end] if varlen else k[batch]
        vb = v[k_start:k_end] if varlen else v[batch]
        ob = output[q_start:q_end] if varlen else output[batch]
        lb = lse[:, q_start:q_end] if varlen else lse[batch]
        key = torch.arange(len(kb), device=q.device)
        scores = torch.empty((Q_HEADS, len(qb), len(kb)), device=q.device)
        selected = torch.zeros_like(scores, dtype=torch.bool)
        for head in range(Q_HEADS):
            kv_head = head // (Q_HEADS // KV_HEADS)
            sparse_head = 0 if counts[batch].shape[0] == 1 else kv_head if pack_gqa else head
            scores[head] = qb[:, head].float() @ kb[:, kv_head].float().T / q.shape[-1] ** 0.5
            for row, count in enumerate(counts[batch][sparse_head].tolist()):
                blocks = indices[batch][sparse_head, row, :count].to(device=q.device)
                allowed = torch.isin(key // TILE, blocks)
                if not full:
                    allowed &= key % 2 == 0
                selected[head, row * TILE : (row + 1) * TILE] = allowed
        scores.masked_fill_(~selected, -torch.inf)
        if sink is not None:
            scores = torch.cat((scores, sink[:, None, None].expand(-1, len(qb), 1)), dim=-1)
        expected_lse = scores.logsumexp(dim=-1)
        weights = scores.softmax(dim=-1).nan_to_num()[..., : len(kb)]
        values = vb.float().transpose(0, 1).repeat_interleave(Q_HEADS // KV_HEADS, dim=0)
        expected_out = (weights @ values).transpose(0, 1)
        empty = ~selected.any(dim=-1)
        torch.testing.assert_close(ob.float(), expected_out, atol=6e-3, rtol=6e-3)
        torch.testing.assert_close(lb, expected_lse, atol=1e-5, rtol=1e-5)
        assert torch.count_nonzero(ob.transpose(0, 1)[empty]) == 0
        empty_lse = torch.full_like(lb, -torch.inf) if sink is None else sink[:, None].expand_as(lb)
        torch.testing.assert_close(lb[empty], empty_lse[empty], atol=0, rtol=0)


@pytest.fixture(autouse=True)
def ieee_matmul():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize(
    "layout,pack_gqa",
    [("broadcast", False), ("broadcast", True), ("per-head", False), ("varlen", False)],
)
@pytest.mark.parametrize("use_sink", [False, True])
def test_masked_only(dtype, dim, overlap, layout, pack_gqa, use_sink):
    qkv, kwargs, sparse, counts, indices, q_offsets, k_offsets = make_case(
        dtype, dim, layout, overlap, pack_gqa, use_sink
    )
    materialized = sparse._replace(
        full_block_cnt=torch.zeros_like(sparse.mask_block_cnt),
        full_block_idx=torch.zeros_like(sparse.mask_block_idx),
    )
    out, lse, *_ = _flash_attn_fwd(
        *qkv, **kwargs, mask_mod=even_key_mask, block_sparse_tensors=sparse
    )
    out_zero, lse_zero, *_ = _flash_attn_fwd(
        *qkv, **kwargs, mask_mod=even_key_mask, block_sparse_tensors=materialized
    )
    torch.testing.assert_close(out, out_zero, atol=0, rtol=0)
    torch.testing.assert_close(lse, lse_zero, atol=0, rtol=0)
    assert_reference(qkv, kwargs, counts, indices, q_offsets, k_offsets, out, lse, full=False)


@pytest.mark.parametrize("overlap", [False, True])
def test_full_only_ignores_mask_mod(overlap):
    qkv, kwargs, sparse, counts, indices, q_offsets, k_offsets = make_case(
        torch.bfloat16, 128, "per-head", overlap, False, False
    )
    full_only = sparse._replace(
        mask_block_cnt=torch.zeros_like(sparse.mask_block_cnt),
        mask_block_idx=torch.zeros_like(sparse.mask_block_idx),
        full_block_cnt=sparse.mask_block_cnt,
        full_block_idx=sparse.mask_block_idx,
    )
    out, lse, *_ = _flash_attn_fwd(
        *qkv, **kwargs, mask_mod=even_key_mask, block_sparse_tensors=full_only
    )
    assert_reference(qkv, kwargs, counts, indices, q_offsets, k_offsets, out, lse, full=True)
