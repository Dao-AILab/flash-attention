# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
# SM120/SM121 (consumer Blackwell: RTX 50xx, RTX PRO 6000 Blackwell, DGX Spark / GB10)
# dedicated head_dim=512 forward kernel (BF16/FP16).
#
# Hardware constraints on SM120/SM121:
#   - 99 KB opt-in SMEM per CTA (vs 227 KB on SM100/103/107)
#   - No TMEM / tcgen05 (uses SM80-era mma.sync.aligned.m16n8k16 + register accumulators)
#   - 255 max registers per thread
#
# Key design choices for zero register spills and high Tensor Core utilization:
#   - tile_m=64, tile_n=32, d_chunk=128 (4 chunks across head_dim=512), 256 threads (8 warps = 4x2)
#   - SMEM = sQ (64x512 = 64 KB) + 2-stage sKV (2x32x128 = 16 KB) + sP (64x32 = 4 KB)
#            + sRed (64x4 fp32 = 1 KB) = 85 KB <= 99 KB
#   - QK uses (4 in M) x (2 in N) warps -> 8 regs/thread for acc_S, 1x FLOPs
#   - PV uses (4 in M) x (2 in D) warps on each 32x128 V chunk -> 32 regs/chunk x 4 = 128 regs/thread
#     for acc_O (zero local-memory spills)
#   - Supports dense, varlen, paged KV (arbitrary page_size), pack_gqa, causal, learnable_sink,
#     mask_mod + aux_tensors (e.g. Gemma 4 mm_prefix), and Split-KV (num_splits >= 1).

import math
from functools import partial
from typing import Callable, Optional, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, const_expr
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.utils import SmemAllocator

from quack import layout_utils
from flash_attn.cute import utils
from flash_attn.cute.block_info import BlockInfo
from flash_attn.cute.mask import AuxData, call_mask_mod
from flash_attn.cute.pack_gqa import PackGQA, pack_gqa_layout
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from flash_attn.cute.softmax import apply_learnable_sink
from flash_attn.cute.tile_scheduler import (
    SingleTileScheduler,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
)
from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned


def _check_mask_mod(mask_mod: Optional[Callable]) -> None:
    """These kernels call mask_mod once per score and would misread a bit-packed result."""
    vec_size = getattr(mask_mod, "__vec_size__", 1)
    if vec_size > 1:
        raise ValueError(f"mask_mod vec_size {vec_size} not supported by the SM120 hd512 kernels")


class FlashAttentionForwardHd512Sm120:
    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        head_dim: int = 512,
        head_dim_v: int = 512,
        qhead_per_kvhead: int = 1,
        is_causal: bool = False,
        pack_gqa: bool = False,
        is_split_kv: bool = False,
        tile_m: int = 64,
        tile_n: int = 32,
        d_chunk: int = 128,
        num_threads: int = 256,
        mask_mod: Optional[Callable] = None,
    ):
        assert dtype in (cutlass.BFloat16, cutlass.Float16), f"Unsupported dtype {dtype}"
        assert head_dim == 512 and head_dim_v == 512, (
            f"FlashAttentionForwardHd512Sm120 requires (512, 512), got ({head_dim}, {head_dim_v})"
        )
        assert tile_m == 64 and tile_n == 32 and d_chunk == 128 and num_threads == 256
        _check_mask_mod(mask_mod)
        self.dtype = dtype
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v
        self.d_chunk = d_chunk
        self.num_chunks = head_dim // d_chunk  # 4
        self.qhead_per_kvhead = qhead_per_kvhead
        self.is_causal = is_causal
        self.pack_gqa = pack_gqa
        self.is_split_kv = is_split_kv
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.num_threads = num_threads
        self.num_stages = 2
        self.mask_mod = mask_mod
        self.ptxas_options = ""

    def _get_tiled_mma(self):
        mma_op = warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16))
        tiled_mma_qk = cute.make_tiled_mma(
            mma_op,
            cute.make_layout((4, 2, 1)),
            permutation_mnk=(4 * 16, 2 * 16, 16),
        )
        tiled_mma_pv = cute.make_tiled_mma(
            mma_op,
            cute.make_layout((4, 2, 1)),
            permutation_mnk=(4 * 16, 2 * 16, 16),
        )
        return tiled_mma_qk, tiled_mma_pv

    def _get_smem_layouts(self):
        # Swizzle<3, 3, 3> over 8x64 BF16/FP16 tiles (128B row stride, bank-conflict-free ldmatrix)
        swz64 = cute.make_swizzle(3, 3, 3)
        atom64 = cute.make_composed_layout(
            swz64, 0, cute.make_ordered_layout((8, 64), order=(1, 0))
        )
        sQ_layout = cute.tile_to_shape(atom64, (self.tile_m, self.head_dim), (0, 1))
        sKV_layout = cute.tile_to_shape(
            atom64, (self.tile_n, self.d_chunk, self.num_stages), (0, 1, 2)
        )
        # sP: 64x32 BF16/FP16 (4 KB)
        swz32 = cute.make_swizzle(2, 3, 3)
        atom32 = cute.make_composed_layout(
            swz32, 0, cute.make_ordered_layout((8, 32), order=(1, 0))
        )
        sP_layout = cute.tile_to_shape(atom32, (self.tile_m, self.tile_n), (0, 1))
        sRed_layout = cute.make_ordered_layout((self.tile_m, 4), order=(1, 0))
        return sQ_layout, sKV_layout, sP_layout, sRed_layout

    def _get_gmem_copies(self):
        async_op = cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
        atom_async = cute.make_copy_atom(async_op, self.dtype, num_bits_per_copy=128)
        atom_store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=128
        )
        # 128 elems / 8 elems per 128b copy = 16 threads per row, 256 / 16 = 16 rows per wave
        t_kv = cute.make_ordered_layout((16, 16), order=(1, 0))
        v_copy = cute.make_layout((1, 8))
        gmem_copy_kv = cute.make_tiled_copy_tv(atom_async, t_kv, v_copy)
        # For Q (64x512) and O (64x512): 8 threads per 64-elem tile -> 32x8 thread layout
        t_qo = cute.make_ordered_layout((32, 8), order=(1, 0))
        gmem_copy_q = cute.make_tiled_copy_tv(atom_async, t_qo, v_copy)
        gmem_copy_o = cute.make_tiled_copy_tv(atom_store, t_qo, v_copy)
        return gmem_copy_q, gmem_copy_kv, gmem_copy_o

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        softmax_scale: Float32,
        mCuSeqlensQ: Optional[cute.Tensor] = None,
        mCuSeqlensK: Optional[cute.Tensor] = None,
        mSeqUsedQ: Optional[cute.Tensor] = None,
        mSeqUsedK: Optional[cute.Tensor] = None,
        mPageTable: Optional[cute.Tensor] = None,
        learnable_sink: Optional[cute.Tensor] = None,
        aux_data: AuxData = AuxData(),
        stream: cuda.CUstream = None,
    ):
        tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()
        sQ_layout, sKV_layout, sP_layout, sRed_layout = self._get_smem_layouts()
        gmem_copy_q, gmem_copy_kv, gmem_copy_o = self._get_gmem_copies()

        @cute.struct
        class SharedStorage:
            sQ: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sQ_layout)], 1024]
            sKV: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sKV_layout)], 1024]
            sP: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sP_layout)], 128]
            sRed: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sRed_layout)], 128]

        mQ, mK, mV = [assume_tensor_aligned(t) for t in (mQ, mK, mV)]
        o_align = 32 if const_expr(self.is_split_kv) else 128
        mO = assume_tensor_aligned(mO, align_bits=o_align)

        # Transpose to kernel layouts:
        #   Q: (s_q, d, h, b) or varlen (total_q, d, h)
        #   K/V: (s_k, d, h_kv, b) or paged (page_size, d, h_kv, num_pages) or varlen (total_k, d, h_kv)
        q_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
        kv_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]
        mQ = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=q_perm))
        mK = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=kv_perm))
        mV = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=kv_perm))

        if const_expr(not self.is_split_kv):
            num_splits = Int32(1)
            mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=q_perm))
            if const_expr(mLSE is not None):
                lse_perm = [2, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 0]
                mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=lse_perm))
        else:
            # Split-KV: mO is (num_splits, b, s_q, h, d) or (num_splits, total_q, h, d)
            num_splits = Int32(mO.shape[0])
            o_perm = [2, 4, 3, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 3, 2, 0]
            mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=o_perm))
            if const_expr(mLSE is not None):
                lse_perm = [3, 2, 1, 0] if const_expr(mCuSeqlensQ is None) else [2, 1, 0]
                mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=lse_perm))

        if const_expr(self.pack_gqa):
            nheads_kv = mK.shape[2]
            mQ = pack_gqa_layout(mQ, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            mO = pack_gqa_layout(mO, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            if const_expr(mLSE is not None):
                mLSE = pack_gqa_layout(mLSE, self.qhead_per_kvhead, nheads_kv, head_idx=1)

        if const_expr(mCuSeqlensQ is not None):
            TileScheduler = SingleTileVarlenScheduler
        else:
            TileScheduler = SingleTileScheduler

        num_batch = (
            mCuSeqlensQ.shape[0] - 1
            if const_expr(mCuSeqlensQ is not None)
            else cute.size(mQ.shape[3])
        )
        tile_sched_args = TileSchedulerArguments(
            num_block=cute.ceil_div(cute.size(mQ.shape[0]), self.tile_m),
            num_head=cute.size(mQ.shape[2]),
            num_batch=num_batch,
            num_splits=num_splits,
            seqlen_k=cute.size(mK.shape[0])
            if const_expr(mPageTable is None)
            else cute.size(mK.shape[0]) * cute.size(mPageTable.shape[1]),
            headdim=self.head_dim,
            headdim_v=self.head_dim_v,
            total_q=cute.size(mQ.shape[0]),
            tile_shape_mn=(self.tile_m, self.tile_n),
            mCuSeqlensQ=mCuSeqlensQ,
            mSeqUsedQ=mSeqUsedQ,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            element_size=self.dtype.width // 8,
            is_persistent=False,
            lpt=False,
            is_split_kv=self.is_split_kv,
        )
        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)
        softmax_scale_log2 = Float32(softmax_scale * math.log2(math.e))

        self.kernel(
            mQ,
            mK,
            mV,
            mO,
            mLSE,
            mCuSeqlensQ,
            mCuSeqlensK,
            mSeqUsedQ,
            mSeqUsedK,
            mPageTable,
            learnable_sink,
            softmax_scale_log2,
            num_splits,
            sQ_layout,
            sKV_layout,
            sP_layout,
            sRed_layout,
            gmem_copy_q,
            gmem_copy_kv,
            gmem_copy_o,
            tiled_mma_qk,
            tiled_mma_pv,
            SharedStorage,
            tile_sched_params,
            TileScheduler,
            aux_data,
        ).launch(
            grid=grid_dim,
            block=[self.num_threads, 1, 1],
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mSeqUsedK: Optional[cute.Tensor],
        mPageTable: Optional[cute.Tensor],
        learnable_sink: Optional[cute.Tensor],
        softmax_scale_log2: Float32,
        num_splits: Int32,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout,
        sRed_layout: cute.Layout,
        gmem_copy_q: cute.TiledCopy,
        gmem_copy_kv: cute.TiledCopy,
        gmem_copy_o: cute.TiledCopy,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        tile_sched_params,
        TileScheduler: cutlass.Constexpr[Callable],
        aux_data: AuxData,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = tidx // 32
        lane_idx = tidx % 32
        warp_m = warp_idx % 4
        warp_nd = warp_idx // 4  # 0 or 1

        tile_scheduler = TileScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        if work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
            head_idx_kv = (
                head_idx if const_expr(self.pack_gqa) else head_idx // self.qhead_per_kvhead
            )

            seqlen_k_static = (
                mK.shape[0] if const_expr(mPageTable is None) else mK.shape[0] * mPageTable.shape[1]
            )
            seqlen = SeqlenInfoQK.create(
                batch_idx=batch_idx,
                seqlen_q_static=mQ.shape[0] if const_expr(not self.pack_gqa) else mQ.shape[0][1],
                seqlen_k_static=seqlen_k_static,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=mCuSeqlensK,
                mSeqUsedQ=mSeqUsedQ,
                mSeqUsedK=mSeqUsedK,
                tile_m=self.tile_m,
                tile_n=self.tile_n,
            )
            block_info = BlockInfo(
                self.tile_m,
                self.tile_n,
                is_causal=self.is_causal,
                is_local=False,
                is_split_kv=self.is_split_kv,
                window_size_left=None,
                window_size_right=None,
                qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                num_splits=num_splits,
            )
            n_block_min, n_block_max = block_info.get_n_block_min_max(seqlen, m_block, split_idx)

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sQ = storage.sQ.get_tensor(sQ_layout)
            sKV = storage.sKV.get_tensor(sKV_layout)
            sP = storage.sP.get_tensor(sP_layout)
            sRed = storage.sRed.get_tensor(sRed_layout)
            # Transpose view of sKV for PV (B operand of mma_pv is (d_chunk, tile_n, num_stages))
            sKVt = cute.make_tensor(
                sKV.iterator,
                cute.make_composed_layout(
                    sKV.layout.inner, 0, cute.select(sKV.layout.outer, mode=[1, 0, 2])
                ),
            )

            # Allocate 4 chunk accumulators for O: each is (16x64) per warp = 32 FP32 regs/thread
            thr_mma_qk = tiled_mma_qk.get_slice(tidx)
            thr_mma_pv = tiled_mma_pv.get_slice(tidx)
            acc_shape_O_chunk = thr_mma_pv.partition_shape_C((self.tile_m, self.d_chunk))
            acc_O_0 = cute.make_rmem_tensor(acc_shape_O_chunk, Float32)
            acc_O_1 = cute.make_rmem_tensor(acc_shape_O_chunk, Float32)
            acc_O_2 = cute.make_rmem_tensor(acc_shape_O_chunk, Float32)
            acc_O_3 = cute.make_rmem_tensor(acc_shape_O_chunk, Float32)
            acc_O_0.fill(0.0)
            acc_O_1.fill(0.0)
            acc_O_2.fill(0.0)
            acc_O_3.fill(0.0)
            acc_O_list = [acc_O_0, acc_O_1, acc_O_2, acc_O_3]

            # Per-thread softmax state: m16n8k16 with 4 warps in M -> 2 rows per thread
            row_max_0 = Float32(-Float32.inf)
            row_max_1 = Float32(-Float32.inf)
            row_sum_0 = Float32(0.0)
            row_sum_1 = Float32(0.0)
            row0 = warp_m * 16 + lane_idx // 4
            row1 = row0 + 8

            # With seqused_q, the padded scheduler also launches tiles past the end of a sequence.
            # They own no rows, and an empty sequence has no valid q index to give to mask_mod.
            num_rows = (
                seqlen.seqlen_q * self.qhead_per_kvhead
                if const_expr(self.pack_gqa)
                else seqlen.seqlen_q
            )
            if m_block * self.tile_m < num_rows and n_block_min < n_block_max:
                # 1. Load Q into sQ (64x512) once per CTA
                mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
                if const_expr(not self.pack_gqa):
                    gQ = cute.local_tile(mQ_cur, (self.tile_m, self.head_dim), (m_block, 0))
                    gmem_thr_q = gmem_copy_q.get_slice(tidx)
                    tQgQ = gmem_thr_q.partition_S(gQ)
                    tQsQ = gmem_thr_q.partition_D(sQ)
                    cQ = cute.make_identity_tensor((self.tile_m, self.head_dim))
                    tQcQ = gmem_thr_q.partition_S(cQ)
                    for m in cutlass.range_constexpr(cute.size(tQgQ.shape[1])):
                        if tQcQ[0, m, 0][0] < seqlen.seqlen_q - m_block * self.tile_m:
                            for k in cutlass.range_constexpr(cute.size(tQgQ.shape[2])):
                                cute.copy(gmem_copy_q, tQgQ[None, m, k], tQsQ[None, m, k])
                        else:
                            for k in cutlass.range_constexpr(cute.size(tQsQ.shape[2])):
                                tQsQ[None, m, k].fill(self.dtype(0.0))
                else:
                    pack_gqa = PackGQA(self.tile_m, self.head_dim, False, self.qhead_per_kvhead)
                    pack_gqa.load_Q(mQ_cur, sQ, gmem_copy_q, tidx, m_block, seqlen.seqlen_q)
                cute.arch.cp_async_commit_group()

                # 2. Setup KV GMEM->SMEM loader for 32x128 chunks
                gmem_thr_kv = gmem_copy_kv.get_slice(tidx)
                cKV = cute.make_identity_tensor((self.tile_n, self.d_chunk))
                tKVcKV = gmem_thr_kv.partition_S(cKV)
                tKVsKV = gmem_thr_kv.partition_D(sKV)

                if const_expr(mPageTable is None):
                    mK_cur = seqlen.offset_batch_K(mK, batch_idx, dim=3)[None, None, head_idx_kv]
                    mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, head_idx_kv]
                    gK_all = cute.local_tile(mK_cur, (self.tile_n, self.d_chunk), (None, None))
                    gV_all = cute.local_tile(mV_cur, (self.tile_n, self.d_chunk), (None, None))
                    tKgK_all = gmem_thr_kv.partition_S(gK_all)
                    tVgV_all = gmem_thr_kv.partition_S(gV_all)
                else:
                    mK_paged = mK[None, None, head_idx_kv, None]
                    mV_paged = mV[None, None, head_idx_kv, None]
                    mPageTable_cur = mPageTable[batch_idx, None]
                    page_size = mK.shape[0]

                if const_expr(mPageTable is None):
                    load_kv_chunk = partial(
                        self._load_kv_chunk_dense,
                        gmem_copy_kv,
                        tKgK_all,
                        tVgV_all,
                        tKVsKV,
                        tKVcKV,
                        seqlen.seqlen_k,
                    )
                else:
                    load_kv_chunk = partial(
                        self._load_kv_chunk_paged,
                        gmem_copy_kv,
                        mK_paged,
                        mV_paged,
                        mPageTable_cur,
                        page_size,
                        tKVsKV,
                        tKVcKV,
                        seqlen.seqlen_k,
                    )

                # 3. SMEM -> RMEM copy atoms (ldmatrix)
                ld_qk = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
                )
                ld_v = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
                )
                st_p = utils.get_smem_store_atom(80, self.dtype)

                smem_copy_Q = utils.make_tiled_copy_A(ld_qk, tiled_mma_qk).get_slice(tidx)
                smem_copy_K = utils.make_tiled_copy_B(ld_qk, tiled_mma_qk).get_slice(tidx)
                smem_copy_P_st = cute.make_tiled_copy_C(st_p, tiled_mma_qk).get_slice(tidx)
                smem_copy_P_ld = utils.make_tiled_copy_A(ld_qk, tiled_mma_pv).get_slice(tidx)
                smem_copy_V = utils.make_tiled_copy_B(ld_v, tiled_mma_pv).get_slice(tidx)

                # Partition sQ into 4 chunks of (64, 128)
                sQ_chunks = [
                    cute.local_tile(sQ, (self.tile_m, self.d_chunk), (0, c))
                    for c in range(self.num_chunks)
                ]
                tSsQ_chunks = [smem_copy_Q.partition_S(sc) for sc in sQ_chunks]
                tSsK = smem_copy_K.partition_S(sKV)
                tOsP = smem_copy_P_ld.partition_S(sP)
                tOsVt = smem_copy_V.partition_S(sKVt)
                taccPsP = smem_copy_P_st.partition_D(sP)

                tSrQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ_chunks[0]))
                tSrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sKV[None, None, 0]))
                tOrP = thr_mma_pv.make_fragment_A(thr_mma_pv.partition_A(sP))
                tOrVt = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sKVt[None, None, 0]))
                tSrQ_cv = smem_copy_Q.retile(tSrQ)
                tSrK_cv = smem_copy_K.retile(tSrK)
                tOrP_cv = smem_copy_P_ld.retile(tOrP)
                tOrVt_cv = smem_copy_V.retile(tOrVt)

                acc_shape_S = thr_mma_qk.partition_shape_C((self.tile_m, self.tile_n))
                acc_S = cute.make_rmem_tensor(acc_shape_S, Float32)

                cS = cute.make_identity_tensor((self.tile_m, self.tile_n))
                tScS_mn = layout_utils.reshape_acc_to_mn(thr_mma_qk.partition_C(cS))
                causal_offset = seqlen.seqlen_k - seqlen.seqlen_q

                # Prologue: prefetch K[n_block_max - 1, chunk 0] into stage 0
                n_block = n_block_max - 1
                load_kv_chunk(False, n_block, 0, 0)
                # Wait for sQ (group 0) and K_chunk0 (group 1)
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()

                # Mainloop over descending n_block
                for it in cutlass.range(n_block_max - n_block_min, unroll=1):
                    cur_n = n_block - it
                    acc_S.fill(0.0)

                    # --- QK across 4 chunks of 128 ---
                    for c in cutlass.range_constexpr(self.num_chunks):
                        st_cur = c % 2
                        st_nxt = (c + 1) % 2
                        if const_expr(c < self.num_chunks - 1):
                            load_kv_chunk(False, cur_n, c + 1, st_nxt)
                        else:
                            load_kv_chunk(True, cur_n, 0, st_nxt)

                        for kb in cutlass.range_constexpr(cute.size(tSrQ.shape[2])):
                            cute.copy(
                                smem_copy_Q, tSsQ_chunks[c][None, None, kb], tSrQ_cv[None, None, kb]
                            )
                            cute.copy(
                                smem_copy_K, tSsK[None, None, kb, st_cur], tSrK_cv[None, None, kb]
                            )
                            cute.gemm(
                                tiled_mma_qk,
                                acc_S,
                                tSrQ[None, None, kb],
                                tSrK[None, None, kb],
                                acc_S,
                            )

                        cute.arch.cp_async_wait_group(0)
                        cute.arch.barrier()

                    # --- Mask + Cross-Warp Online Softmax ---
                    acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
                    if const_expr(self.mask_mod is not None):
                        batch_ssa = utils.scalar_to_ssa(batch_idx, Int32)
                        for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                            g_row = m_block * self.tile_m + tScS_mn[r, 0][0]
                            q_idx = (
                                g_row // self.qhead_per_kvhead
                                if const_expr(self.pack_gqa)
                                else g_row
                            )
                            h_idx = (
                                head_idx * self.qhead_per_kvhead + (g_row % self.qhead_per_kvhead)
                                if const_expr(self.pack_gqa)
                                else head_idx
                            )
                            q_safe = (
                                cutlass.min(q_idx, seqlen.seqlen_q - 1)
                                if const_expr(aux_data.tensors is not None)
                                else q_idx
                            )
                            h_ssa = utils.scalar_to_ssa(h_idx, Int32)
                            q_ssa = utils.scalar_to_ssa(q_safe, Int32)
                            for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                                kv_idx = cur_n * self.tile_n + tScS_mn[r, j][1]
                                kv_safe = (
                                    cutlass.min(kv_idx, seqlen.seqlen_k - 1)
                                    if const_expr(aux_data.tensors is not None)
                                    else kv_idx
                                )
                                kv_ssa = utils.scalar_to_ssa(kv_safe, Int32)
                                keep = cutlass.Boolean(
                                    utils.ssa_to_scalar(
                                        call_mask_mod(
                                            self.mask_mod,
                                            batch_ssa,
                                            h_ssa,
                                            q_ssa,
                                            kv_ssa,
                                            seqlen,
                                            aux_data,
                                        )
                                    )
                                )
                                if (
                                    not keep
                                    or kv_idx >= seqlen.seqlen_k
                                    or q_idx >= seqlen.seqlen_q
                                ):
                                    acc_S_mn[r, j] = -Float32.inf
                    elif const_expr(self.is_causal):
                        # Only mask diagonal/boundary tiles where cur_n*tile_n + tile_n > min_q_in_tile + causal_offset
                        tile_q_min = (
                            (m_block * self.tile_m) // self.qhead_per_kvhead
                            if const_expr(self.pack_gqa)
                            else m_block * self.tile_m
                        )
                        if it == 0 or (cur_n + 1) * self.tile_n > tile_q_min + causal_offset:
                            for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                                g_row = m_block * self.tile_m + tScS_mn[r, 0][0]
                                q_idx = (
                                    g_row // self.qhead_per_kvhead
                                    if const_expr(self.pack_gqa)
                                    else g_row
                                )
                                col_lim = cutlass.min(seqlen.seqlen_k, q_idx + 1 + causal_offset)
                                for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                                    kv_idx = cur_n * self.tile_n + tScS_mn[r, j][1]
                                    if kv_idx >= col_lim:
                                        acc_S_mn[r, j] = -Float32.inf
                    elif it == 0:
                        for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                            for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                                kv_idx = cur_n * self.tile_n + tScS_mn[r, j][1]
                                if kv_idx >= seqlen.seqlen_k:
                                    acc_S_mn[r, j] = -Float32.inf
                    # Local row max across cols owned by this thread (2 rows, 4 cols each)
                    lm0 = Float32(-Float32.inf)
                    lm1 = Float32(-Float32.inf)
                    for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                        lm0 = cutlass.max(lm0, acc_S_mn[0, j])
                        lm1 = cutlass.max(lm1, acc_S_mn[1, j])
                    # Intra-warp 4-thread reduction (threads sharing the same row are stride-1 in lane_idx%4)
                    lm0 = cutlass.max(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=1))
                    lm0 = cutlass.max(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=2))
                    lm1 = cutlass.max(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=1))
                    lm1 = cutlass.max(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=2))

                    # Cross-warp reduction across warp_nd in {0, 1}: sRed columns 0-1 hold row maxima, 2-3 row sums
                    if lane_idx % 4 == 0:
                        sRed[row0, warp_nd] = lm0
                        sRed[row1, warp_nd] = lm1
                    cute.arch.barrier()
                    gm0 = cutlass.max(sRed[row0, 0], sRed[row0, 1])
                    gm1 = cutlass.max(sRed[row1, 0], sRed[row1, 1])

                    new_max_0 = cutlass.max(row_max_0, gm0)
                    new_max_1 = cutlass.max(row_max_1, gm1)
                    scale_0 = (
                        cute.math.exp2((row_max_0 - new_max_0) * softmax_scale_log2, fastmath=True)
                        if row_max_0 > -Float32.inf
                        else Float32(0.0)
                    )
                    scale_1 = (
                        cute.math.exp2((row_max_1 - new_max_1) * softmax_scale_log2, fastmath=True)
                        if row_max_1 > -Float32.inf
                        else Float32(0.0)
                    )
                    if new_max_0 == -Float32.inf:
                        scale_0 = Float32(1.0)
                    if new_max_1 == -Float32.inf:
                        scale_1 = Float32(1.0)
                    row_max_0 = new_max_0
                    row_max_1 = new_max_1
                    row_sum_0 = row_sum_0 * scale_0
                    row_sum_1 = row_sum_1 * scale_1

                    # Rescale all 4 O chunks
                    for ci in cutlass.range_constexpr(self.num_chunks):
                        o_mn = layout_utils.reshape_acc_to_mn(acc_O_list[ci])
                        for j in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                            o_mn[0, j] = o_mn[0, j] * scale_0
                            o_mn[1, j] = o_mn[1, j] * scale_1

                    # Compute P = exp2((S - new_max) * scale_log2) and local row_sum.
                    # Clamp -inf max to 0.0 so all-masked rows give exp2(-inf) = 0.0 while
                    # NaN logits still propagate exp2(NaN) = NaN.
                    ls0 = Float32(0.0)
                    ls1 = Float32(0.0)
                    m0_scaled = (
                        Float32(0.0)
                        if row_max_0 == -Float32.inf
                        else row_max_0 * softmax_scale_log2
                    )
                    m1_scaled = (
                        Float32(0.0)
                        if row_max_1 == -Float32.inf
                        else row_max_1 * softmax_scale_log2
                    )
                    for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                        p0 = cute.math.exp2(
                            acc_S_mn[0, j] * softmax_scale_log2 - m0_scaled, fastmath=True
                        )
                        p1 = cute.math.exp2(
                            acc_S_mn[1, j] * softmax_scale_log2 - m1_scaled, fastmath=True
                        )
                        acc_S_mn[0, j] = p0
                        acc_S_mn[1, j] = p1
                        ls0 += p0
                        ls1 += p1

                    ls0 += cute.arch.shuffle_sync_bfly(ls0, offset=1)
                    ls0 += cute.arch.shuffle_sync_bfly(ls0, offset=2)
                    ls1 += cute.arch.shuffle_sync_bfly(ls1, offset=1)
                    ls1 += cute.arch.shuffle_sync_bfly(ls1, offset=2)

                    # Store P (BF16/FP16) to sP and local row_sum to sRed simultaneously
                    rP = cute.make_fragment_like(acc_S, self.dtype)
                    rP.store(acc_S.load().to(self.dtype))
                    cute.copy(st_p, smem_copy_P_st.retile(rP), taccPsP)
                    if lane_idx % 4 == 0:
                        # Not the row-max columns: the other warp may not have read those yet.
                        sRed[row0, 2 + warp_nd] = ls0
                        sRed[row1, 2 + warp_nd] = ls1
                    cute.arch.barrier()
                    row_sum_0 += sRed[row0, 2] + sRed[row0, 3]
                    row_sum_1 += sRed[row1, 2] + sRed[row1, 3]

                    # --- PV across 4 chunks of 128 (V_chunk0 is already in stage 0!) ---
                    for c in cutlass.range_constexpr(self.num_chunks):
                        st_cur = c % 2
                        st_nxt = (c + 1) % 2
                        if const_expr(c < self.num_chunks - 1):
                            load_kv_chunk(True, cur_n, c + 1, st_nxt)
                        else:
                            if it + 1 < n_block_max - n_block_min:
                                load_kv_chunk(False, cur_n - 1, 0, st_nxt)

                        for kb in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                            cute.copy(smem_copy_P_ld, tOsP[None, None, kb], tOrP_cv[None, None, kb])
                            cute.copy(
                                smem_copy_V, tOsVt[None, None, kb, st_cur], tOrVt_cv[None, None, kb]
                            )
                            cute.gemm(
                                tiled_mma_pv,
                                acc_O_list[c],
                                tOrP[None, None, kb],
                                tOrVt[None, None, kb],
                                acc_O_list[c],
                            )

                        cute.arch.cp_async_wait_group(0)
                        cute.arch.barrier()

            # --- Finalize: learnable_sink + normalize O + compute LSE ---
            # Test zero before adding sink so NaN inputs (NaN == 0.0 is False) stay visible.
            zero_0 = row_sum_0 == Float32(0.0)
            zero_1 = row_sum_1 == Float32(0.0)
            lse_empty_0 = Float32(-Float32.inf)
            lse_empty_1 = Float32(-Float32.inf)
            row_max_0_log2 = row_max_0 * softmax_scale_log2
            row_max_1_log2 = row_max_1 * softmax_scale_log2
            # O is scaled by these when the sink exceeds the row max.
            sink_corr_0 = Float32(1.0)
            sink_corr_1 = Float32(1.0)
            if const_expr(learnable_sink is not None):
                if not self.is_split_kv or split_idx == 0:
                    if const_expr(self.pack_gqa):
                        h0 = (
                            head_idx * self.qhead_per_kvhead
                            + (m_block * self.tile_m + row0) % self.qhead_per_kvhead
                        )
                        h1 = (
                            head_idx * self.qhead_per_kvhead
                            + (m_block * self.tile_m + row1) % self.qhead_per_kvhead
                        )
                        sink0 = Float32(learnable_sink[h0])
                        sink1 = Float32(learnable_sink[h1])
                    else:
                        sink0 = Float32(learnable_sink[head_idx])
                        sink1 = sink0
                    lse_empty_0 = sink0
                    lse_empty_1 = sink1
                    if not zero_0:
                        row_max_0_log2, row_sum_0, sink_corr_0 = apply_learnable_sink(
                            row_max_0_log2, row_sum_0, sink0
                        )
                    if not zero_1:
                        row_max_1_log2, row_sum_1, sink_corr_1 = apply_learnable_sink(
                            row_max_1_log2, row_sum_1, sink1
                        )

            inv_sum_0 = Float32(0.0) if zero_0 else sink_corr_0 / row_sum_0
            inv_sum_1 = Float32(0.0) if zero_1 else sink_corr_1 / row_sum_1
            for ci in cutlass.range_constexpr(self.num_chunks):
                o_mn = layout_utils.reshape_acc_to_mn(acc_O_list[ci])
                for j in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                    o_mn[0, j] = Float32(0.0) if zero_0 else o_mn[0, j] * inv_sum_0
                    o_mn[1, j] = Float32(0.0) if zero_1 else o_mn[1, j] * inv_sum_1

            ln2 = Float32(math.log(2.0))
            lse0 = (
                lse_empty_0
                if zero_0
                else row_max_0_log2 * ln2 + cute.math.log(row_sum_0, fastmath=True)
            )
            lse1 = (
                lse_empty_1
                if zero_1
                else row_max_1_log2 * ln2 + cute.math.log(row_sum_1, fastmath=True)
            )

            # --- Epilogue: write LSE and O ---
            if const_expr(mLSE is not None):
                mLSE_b = seqlen.offset_batch_Q(mLSE, batch_idx, dim=2)
                mLSE_cur = (
                    mLSE_b[None, head_idx, split_idx]
                    if const_expr(self.is_split_kv)
                    else mLSE_b[None, head_idx]
                )
                if warp_nd == 0 and lane_idx % 4 == 0:
                    if const_expr(not self.pack_gqa):
                        r0_g = m_block * self.tile_m + row0
                        r1_g = m_block * self.tile_m + row1
                        if r0_g < seqlen.seqlen_q:
                            mLSE_cur[r0_g] = lse0
                        if r1_g < seqlen.seqlen_q:
                            mLSE_cur[r1_g] = lse1
                    else:
                        lim = seqlen.seqlen_q * self.qhead_per_kvhead
                        r0_g = m_block * self.tile_m + row0
                        r1_g = m_block * self.tile_m + row1
                        if r0_g < lim:
                            mLSE_cur[r0_g] = lse0
                        if r1_g < lim:
                            mLSE_cur[r1_g] = lse1

            mO_b = seqlen.offset_batch_Q(mO, batch_idx, dim=3)
            mO_cur = (
                mO_b[None, None, head_idx, split_idx]
                if const_expr(self.is_split_kv)
                else mO_b[None, None, head_idx]
            )

            if const_expr(not self.is_split_kv):
                # Reuse sQ (64x512 BF16/FP16) as sO for coalesced 128-bit vector stores!
                cute.arch.barrier()
                st_o = utils.get_smem_store_atom(80, self.dtype)
                smem_copy_O = cute.make_tiled_copy_C(st_o, tiled_mma_pv).get_slice(tidx)
                for ci in cutlass.range_constexpr(self.num_chunks):
                    rO_c = cute.make_fragment_like(acc_O_list[ci], self.dtype)
                    rO_c.store(acc_O_list[ci].load().to(self.dtype))
                    sO_c = cute.local_tile(sQ, (self.tile_m, self.d_chunk), (0, ci))
                    cute.copy(st_o, smem_copy_O.retile(rO_c), smem_copy_O.partition_D(sO_c))
                cute.arch.barrier()
                if const_expr(not self.pack_gqa):
                    gO = cute.local_tile(mO_cur, (self.tile_m, self.head_dim_v), (m_block, 0))
                    gmem_thr_o = gmem_copy_o.get_slice(tidx)
                    tOsO = gmem_thr_o.partition_S(sQ)
                    tOgO = gmem_thr_o.partition_D(gO)
                    cO = cute.make_identity_tensor((self.tile_m, self.head_dim_v))
                    tOcO = gmem_thr_o.partition_S(cO)
                    for m in cutlass.range_constexpr(cute.size(tOgO.shape[1])):
                        if tOcO[0, m, 0][0] < seqlen.seqlen_q - m_block * self.tile_m:
                            for k in cutlass.range_constexpr(cute.size(tOgO.shape[2])):
                                cute.copy(gmem_copy_o, tOsO[None, m, k], tOgO[None, m, k])
                else:
                    gmem_thr_o = gmem_copy_o.get_slice(tidx)
                    tOsO = gmem_thr_o.partition_S(sQ)
                    tOrO = cute.make_fragment_like(tOsO, self.dtype)
                    cute.autovec_copy(tOsO, tOrO)
                    pack_gqa = PackGQA(self.tile_m, self.head_dim_v, False, self.qhead_per_kvhead)
                    pack_gqa.store_O(mO_cur, tOrO, gmem_copy_o, tidx, m_block, seqlen.seqlen_q)
            else:
                # Split-KV: store FP32 partial O directly from acc_O registers
                cO_c = cute.make_identity_tensor((self.tile_m, self.d_chunk))
                tOcO_c = layout_utils.reshape_acc_to_mn(thr_mma_pv.partition_C(cO_c))
                lim = (
                    seqlen.seqlen_q * self.qhead_per_kvhead
                    if const_expr(self.pack_gqa)
                    else seqlen.seqlen_q
                )
                for ci in cutlass.range_constexpr(self.num_chunks):
                    o_mn = layout_utils.reshape_acc_to_mn(acc_O_list[ci])
                    d_off = ci * self.d_chunk
                    for m_i in cutlass.range_constexpr(cute.size(o_mn.shape[0])):
                        r_g = m_block * self.tile_m + tOcO_c[m_i, 0][0]
                        if r_g < lim:
                            for j in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                                col = d_off + tOcO_c[m_i, j][1]
                                mO_cur[r_g, col] = o_mn[m_i, j]

    @cute.jit
    def _load_kv_chunk_dense(
        self,
        gmem_copy_kv,
        tKgK_all,
        tVgV_all,
        tKVsKV,
        tKVcKV,
        seqlen_k,
        is_v: cutlass.Constexpr[bool],
        n_blk: Int32,
        chunk_idx: cutlass.Constexpr[int],
        stage: cutlass.Constexpr[int],
    ):
        src = tVgV_all if const_expr(is_v) else tKgK_all
        for m in cutlass.range_constexpr(cute.size(tKVcKV.shape[1])):
            row_k = n_blk * self.tile_n + tKVcKV[0, m, 0][0]
            if row_k < seqlen_k:
                for k in cutlass.range_constexpr(cute.size(tKVcKV.shape[2])):
                    cute.copy(
                        gmem_copy_kv,
                        src[None, m, k, n_blk, chunk_idx],
                        tKVsKV[None, m, k, stage],
                    )
            else:
                for k in cutlass.range_constexpr(cute.size(tKVcKV.shape[2])):
                    tKVsKV[None, m, k, stage].fill(self.dtype(0.0))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _load_kv_chunk_paged(
        self,
        gmem_copy_kv,
        mK_paged,
        mV_paged,
        mPageTable_cur,
        page_size,
        tKVsKV,
        tKVcKV,
        seqlen_k,
        is_v: cutlass.Constexpr[bool],
        n_blk: Int32,
        chunk_idx: cutlass.Constexpr[int],
        stage: cutlass.Constexpr[int],
    ):
        src_p = mV_paged if const_expr(is_v) else mK_paged
        d_off = chunk_idx * self.d_chunk
        for m in cutlass.range_constexpr(cute.size(tKVcKV.shape[1])):
            row_k = n_blk * self.tile_n + tKVcKV[0, m, 0][0]
            if row_k < seqlen_k:
                p_idx = mPageTable_cur[row_k // page_size]
                p_off = row_k % page_size
                for k in cutlass.range_constexpr(cute.size(tKVcKV.shape[2])):
                    col = d_off + tKVcKV[0, m, k][1]
                    src_row = cute.local_tile(src_p[p_off, None, p_idx], (8,), (col // 8,))
                    cute.copy(gmem_copy_kv, src_row, tKVsKV[None, m, k, stage])
            else:
                for k in cutlass.range_constexpr(cute.size(tKVcKV.shape[2])):
                    tKVsKV[None, m, k, stage].fill(self.dtype(0.0))
        cute.arch.cp_async_commit_group()


class FlashAttentionDecodeHd512Sm120:
    """SM120/SM121 decode & Split-KV kernel for head_dim_v=512 (BF16/FP16).

    Supports both:
      - Track A (has_qv=False): general K != V with head_dim=512, head_dim_v=512
        SMEM = sQ(16KB) + sK(32KB) + sV(32KB) + sP(1KB) + sRed(0.5KB) = 81.5 KB <= 99 KB
      - Track B (has_qv=True): Gemma 4 k_eq_v MLA decode with head_dim=128, head_dim_v=512
        SMEM = sQ(4KB) + sQv(16KB) + sK(8KB) + sV(32KB) + sP(1KB) + sRed(0.5KB) = 61.5 KB <= 99 KB
        (V is loaded ONCE per tile_n=32 block and reused for both Qv @ V^T and P @ V -> 1.6x less GDDR7 traffic!)

    Uses tile_m=16, tile_n=32, 128 threads (4 warps = 1 in M x 4 in N/D):
      - acc_S = 16x32 / 128 = 4 FP32 regs/thread
      - acc_O = 16x512 / 128 = 64 FP32 regs/thread (zero spills)
    """

    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        head_dim: int = 512,
        head_dim_v: int = 512,
        qhead_per_kvhead: int = 1,
        is_causal: bool = False,
        pack_gqa: bool = True,
        is_split_kv: bool = False,
        has_qv: bool = False,
        mask_mod: Optional[Callable] = None,
    ):
        assert dtype in (cutlass.BFloat16, cutlass.Float16), f"Unsupported dtype {dtype}"
        assert head_dim_v == 512
        if has_qv:
            assert head_dim == 128, f"has_qv=True requires head_dim=128, got {head_dim}"
        else:
            assert head_dim == 512, f"has_qv=False requires head_dim=512, got {head_dim}"
        _check_mask_mod(mask_mod)
        self.dtype = dtype
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v
        self.qhead_per_kvhead = qhead_per_kvhead
        self.is_causal = is_causal
        self.pack_gqa = pack_gqa
        self.is_split_kv = is_split_kv
        self.has_qv = has_qv
        self.tile_m = 16
        self.tile_n = 32
        self.num_threads = 128
        self.mask_mod = mask_mod
        self.ptxas_options = ""

    def _get_tiled_mma(self):
        mma_op = warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16))
        tiled_mma_qk = cute.make_tiled_mma(
            mma_op,
            cute.make_layout((1, 4, 1)),
            permutation_mnk=(16, 32, 16),
        )
        tiled_mma_pv = cute.make_tiled_mma(
            mma_op,
            cute.make_layout((1, 4, 1)),
            permutation_mnk=(16, 32, 16),
        )
        return tiled_mma_qk, tiled_mma_pv

    def _get_smem_layouts(self):
        swz64 = cute.make_swizzle(3, 3, 3)
        atom64 = cute.make_composed_layout(
            swz64, 0, cute.make_ordered_layout((8, 64), order=(1, 0))
        )
        sQ_layout = cute.tile_to_shape(atom64, (self.tile_m, self.head_dim), (0, 1))
        sQv_layout = cute.tile_to_shape(atom64, (self.tile_m, self.head_dim_v), (0, 1))
        sK_layout = cute.tile_to_shape(atom64, (self.tile_n, self.head_dim), (0, 1))
        sV_layout = cute.tile_to_shape(atom64, (self.tile_n, self.head_dim_v), (0, 1))
        swz32 = cute.make_swizzle(2, 3, 3)
        atom32 = cute.make_composed_layout(
            swz32, 0, cute.make_ordered_layout((8, 32), order=(1, 0))
        )
        sP_layout = cute.tile_to_shape(atom32, (self.tile_m, self.tile_n), (0, 1))
        sRed_layout = cute.make_ordered_layout((self.tile_m, 8), order=(1, 0))
        return sQ_layout, sQv_layout, sK_layout, sV_layout, sP_layout, sRed_layout

    def _get_gmem_copies(self):
        async_op = cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
        atom_async = cute.make_copy_atom(async_op, self.dtype, num_bits_per_copy=128)
        atom_store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=128
        )
        t_128 = cute.make_ordered_layout((16, 8), order=(1, 0))
        v_copy = cute.make_layout((1, 8))
        gmem_copy_in = cute.make_tiled_copy_tv(atom_async, t_128, v_copy)
        gmem_copy_out = cute.make_tiled_copy_tv(atom_store, t_128, v_copy)
        return gmem_copy_in, gmem_copy_out

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        softmax_scale: Float32,
        mQv: Optional[cute.Tensor] = None,
        mCuSeqlensQ: Optional[cute.Tensor] = None,
        mCuSeqlensK: Optional[cute.Tensor] = None,
        mSeqUsedQ: Optional[cute.Tensor] = None,
        mSeqUsedK: Optional[cute.Tensor] = None,
        mPageTable: Optional[cute.Tensor] = None,
        learnable_sink: Optional[cute.Tensor] = None,
        aux_data: AuxData = AuxData(),
        stream: cuda.CUstream = None,
    ):
        tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()
        sQ_layout, sQv_layout, sK_layout, sV_layout, sP_layout, sRed_layout = (
            self._get_smem_layouts()
        )
        gmem_copy_in, gmem_copy_out = self._get_gmem_copies()

        @cute.struct
        class SharedStorage:
            sQ: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sQ_layout)], 1024]
            sQv: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(sQv_layout) if self.has_qv else 0],
                1024,
            ]
            sK: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sV_layout)], 1024]
            sP: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sP_layout)], 128]
            sRed: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sRed_layout)], 128]

        mQ, mK, mV = [assume_tensor_aligned(t) for t in (mQ, mK, mV)]
        if const_expr(self.has_qv):
            mQv = assume_tensor_aligned(mQv)
        o_align = 32 if const_expr(self.is_split_kv) else 128
        mO = assume_tensor_aligned(mO, align_bits=o_align)

        q_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
        kv_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]
        mQ = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=q_perm))
        if const_expr(self.has_qv):
            mQv = cute.make_tensor(mQv.iterator, cute.select(mQv.layout, mode=q_perm))
        mK = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=kv_perm))
        mV = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=kv_perm))

        if const_expr(not self.is_split_kv):
            num_splits = Int32(1)
            mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=q_perm))
            if const_expr(mLSE is not None):
                if const_expr(self.has_qv):
                    # MLA LSE is (batch, seqlen_q, nheads) or (total_q, nheads)
                    lse_perm = [1, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 1]
                else:
                    lse_perm = [2, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 0]
                mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=lse_perm))
        else:
            num_splits = Int32(mO.shape[0])
            o_perm = [2, 4, 3, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 3, 2, 0]
            mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=o_perm))
            if const_expr(mLSE is not None):
                lse_perm = [3, 2, 1, 0] if const_expr(mCuSeqlensQ is None) else [2, 1, 0]
                mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=lse_perm))

        if const_expr(self.pack_gqa):
            nheads_kv = mK.shape[2]
            mQ = pack_gqa_layout(mQ, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            if const_expr(self.has_qv):
                mQv = pack_gqa_layout(mQv, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            mO = pack_gqa_layout(mO, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            if const_expr(mLSE is not None):
                mLSE = pack_gqa_layout(mLSE, self.qhead_per_kvhead, nheads_kv, head_idx=1)

        if const_expr(mCuSeqlensQ is not None):
            TileScheduler = SingleTileVarlenScheduler
        else:
            TileScheduler = SingleTileScheduler

        num_batch = (
            mCuSeqlensQ.shape[0] - 1
            if const_expr(mCuSeqlensQ is not None)
            else cute.size(mQ.shape[3])
        )
        tile_sched_args = TileSchedulerArguments(
            num_block=cute.ceil_div(cute.size(mQ.shape[0]), self.tile_m),
            num_head=cute.size(mQ.shape[2]),
            num_batch=num_batch,
            num_splits=num_splits,
            seqlen_k=cute.size(mK.shape[0])
            if const_expr(mPageTable is None)
            else cute.size(mK.shape[0]) * cute.size(mPageTable.shape[1]),
            headdim=self.head_dim,
            headdim_v=self.head_dim_v,
            total_q=cute.size(mQ.shape[0]),
            tile_shape_mn=(self.tile_m, self.tile_n),
            mCuSeqlensQ=mCuSeqlensQ,
            mSeqUsedQ=mSeqUsedQ,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            element_size=self.dtype.width // 8,
            is_persistent=False,
            lpt=False,
            is_split_kv=self.is_split_kv,
        )
        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)
        softmax_scale_log2 = Float32(softmax_scale * math.log2(math.e))

        self.kernel(
            mQ,
            mQv,
            mK,
            mV,
            mO,
            mLSE,
            mCuSeqlensQ,
            mCuSeqlensK,
            mSeqUsedQ,
            mSeqUsedK,
            mPageTable,
            learnable_sink,
            softmax_scale_log2,
            num_splits,
            sQ_layout,
            sQv_layout,
            sK_layout,
            sV_layout,
            sP_layout,
            sRed_layout,
            gmem_copy_in,
            gmem_copy_out,
            tiled_mma_qk,
            tiled_mma_pv,
            SharedStorage,
            tile_sched_params,
            TileScheduler,
            aux_data,
        ).launch(
            grid=grid_dim,
            block=[self.num_threads, 1, 1],
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.jit
    def _load_tile_dense(
        self, gmem_copy, tGg, tGs, tGc, n_blk, seqlen_k, check_bounds: cutlass.Constexpr[bool]
    ):
        for m in cutlass.range_constexpr(cute.size(tGc.shape[1])):
            if const_expr(check_bounds):
                row_k = n_blk * self.tile_n + tGc[0, m, 0][0]
                if row_k < seqlen_k:
                    for k in cutlass.range_constexpr(cute.size(tGc.shape[2])):
                        cute.copy(gmem_copy, tGg[None, m, k, n_blk], tGs[None, m, k])
                else:
                    for k in cutlass.range_constexpr(cute.size(tGc.shape[2])):
                        tGs[None, m, k].fill(self.dtype(0.0))
            else:
                for k in cutlass.range_constexpr(cute.size(tGc.shape[2])):
                    cute.copy(gmem_copy, tGg[None, m, k, n_blk], tGs[None, m, k])

    @cute.jit
    def _load_tile_paged(
        self,
        gmem_copy,
        mPaged,
        mPageTable_cur,
        page_size,
        tGs,
        tGc,
        n_blk,
        seqlen_k,
        check_bounds: cutlass.Constexpr[bool],
    ):
        for m in cutlass.range_constexpr(cute.size(tGc.shape[1])):
            row_k = n_blk * self.tile_n + tGc[0, m, 0][0]
            if const_expr(not check_bounds) or row_k < seqlen_k:
                p_idx = mPageTable_cur[row_k // page_size]
                p_off = row_k % page_size
                for k in cutlass.range_constexpr(cute.size(tGc.shape[2])):
                    col = tGc[0, m, k][1]
                    src_row = cute.local_tile(mPaged[p_off, None, p_idx], (8,), (col // 8,))
                    cute.copy(gmem_copy, src_row, tGs[None, m, k])
            else:
                for k in cutlass.range_constexpr(cute.size(tGc.shape[2])):
                    tGs[None, m, k].fill(self.dtype(0.0))

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mQv: Optional[cute.Tensor],
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mSeqUsedK: Optional[cute.Tensor],
        mPageTable: Optional[cute.Tensor],
        learnable_sink: Optional[cute.Tensor],
        softmax_scale_log2: Float32,
        num_splits: Int32,
        sQ_layout: cute.ComposedLayout,
        sQv_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout,
        sRed_layout: cute.Layout,
        gmem_copy_in: cute.TiledCopy,
        gmem_copy_out: cute.TiledCopy,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        tile_sched_params,
        TileScheduler: cutlass.Constexpr[Callable],
        aux_data: AuxData,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = tidx // 32
        lane_idx = tidx % 32
        row0 = lane_idx // 4
        row1 = row0 + 8

        tile_scheduler = TileScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        if work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
            head_idx_kv = (
                head_idx if const_expr(self.pack_gqa) else head_idx // self.qhead_per_kvhead
            )
            seqlen_k_static = (
                mK.shape[0] if const_expr(mPageTable is None) else mK.shape[0] * mPageTable.shape[1]
            )
            seqlen = SeqlenInfoQK.create(
                batch_idx=batch_idx,
                seqlen_q_static=mQ.shape[0] if const_expr(not self.pack_gqa) else mQ.shape[0][1],
                seqlen_k_static=seqlen_k_static,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=mCuSeqlensK,
                mSeqUsedQ=mSeqUsedQ,
                mSeqUsedK=mSeqUsedK,
                tile_m=self.tile_m,
                tile_n=self.tile_n,
            )
            block_info = BlockInfo(
                self.tile_m,
                self.tile_n,
                is_causal=self.is_causal,
                is_local=False,
                is_split_kv=self.is_split_kv,
                window_size_left=None,
                window_size_right=None,
                qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                num_splits=num_splits,
            )
            n_block_min, n_block_max = block_info.get_n_block_min_max(seqlen, m_block, split_idx)

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sQ = storage.sQ.get_tensor(sQ_layout)
            sK = storage.sK.get_tensor(sK_layout)
            sV = storage.sV.get_tensor(sV_layout)
            sP = storage.sP.get_tensor(sP_layout)
            sRed = storage.sRed.get_tensor(sRed_layout)
            sVt = cute.make_tensor(
                sV.iterator,
                cute.make_composed_layout(
                    sV.layout.inner, 0, cute.select(sV.layout.outer, mode=[1, 0])
                ),
            )
            if const_expr(self.has_qv):
                sQv = storage.sQv.get_tensor(sQv_layout)

            thr_mma_qk = tiled_mma_qk.get_slice(tidx)
            thr_mma_pv = tiled_mma_pv.get_slice(tidx)
            acc_O = cute.make_rmem_tensor(
                thr_mma_pv.partition_shape_C((self.tile_m, self.head_dim_v)), Float32
            )
            acc_O.fill(0.0)
            row_max_0 = Float32(-Float32.inf)
            row_max_1 = Float32(-Float32.inf)
            row_sum_0 = Float32(0.0)
            row_sum_1 = Float32(0.0)

            # With seqused_q, the padded scheduler also launches tiles past the end of a sequence.
            # They own no rows, and an empty sequence has no valid q index to give to mask_mod.
            num_rows = (
                seqlen.seqlen_q * self.qhead_per_kvhead
                if const_expr(self.pack_gqa)
                else seqlen.seqlen_q
            )
            if m_block * self.tile_m < num_rows and n_block_min < n_block_max:
                gmem_thr = gmem_copy_in.get_slice(tidx)
                mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
                if const_expr(not self.pack_gqa):
                    gQ = cute.local_tile(mQ_cur, (self.tile_m, self.head_dim), (m_block, 0))
                    tQgQ = gmem_thr.partition_S(gQ)
                    tQsQ = gmem_thr.partition_D(sQ)
                    cQ = cute.make_identity_tensor((self.tile_m, self.head_dim))
                    tQcQ = gmem_thr.partition_S(cQ)
                    for m in cutlass.range_constexpr(cute.size(tQgQ.shape[1])):
                        if tQcQ[0, m, 0][0] < seqlen.seqlen_q - m_block * self.tile_m:
                            for k in cutlass.range_constexpr(cute.size(tQgQ.shape[2])):
                                cute.copy(gmem_copy_in, tQgQ[None, m, k], tQsQ[None, m, k])
                        else:
                            for k in cutlass.range_constexpr(cute.size(tQsQ.shape[2])):
                                tQsQ[None, m, k].fill(self.dtype(0.0))
                else:
                    PackGQA(self.tile_m, self.head_dim, False, self.qhead_per_kvhead).load_Q(
                        mQ_cur, sQ, gmem_copy_in, tidx, m_block, seqlen.seqlen_q
                    )
                if const_expr(self.has_qv):
                    mQv_cur = seqlen.offset_batch_Q(mQv, batch_idx, dim=3)[None, None, head_idx]
                    if const_expr(not self.pack_gqa):
                        gQv = cute.local_tile(mQv_cur, (self.tile_m, self.head_dim_v), (m_block, 0))
                        tQvgQv = gmem_thr.partition_S(gQv)
                        tQvsQv = gmem_thr.partition_D(sQv)
                        cQv = cute.make_identity_tensor((self.tile_m, self.head_dim_v))
                        tQvcQv = gmem_thr.partition_S(cQv)
                        for m in cutlass.range_constexpr(cute.size(tQvgQv.shape[1])):
                            if tQvcQv[0, m, 0][0] < seqlen.seqlen_q - m_block * self.tile_m:
                                for k in cutlass.range_constexpr(cute.size(tQvgQv.shape[2])):
                                    cute.copy(gmem_copy_in, tQvgQv[None, m, k], tQvsQv[None, m, k])
                            else:
                                for k in cutlass.range_constexpr(cute.size(tQvsQv.shape[2])):
                                    tQvsQv[None, m, k].fill(self.dtype(0.0))
                    else:
                        PackGQA(self.tile_m, self.head_dim_v, False, self.qhead_per_kvhead).load_Q(
                            mQv_cur, sQv, gmem_copy_in, tidx, m_block, seqlen.seqlen_q
                        )
                cute.arch.cp_async_commit_group()

                cK = cute.make_identity_tensor((self.tile_n, self.head_dim))
                tKcK = gmem_thr.partition_S(cK)
                tKsK = gmem_thr.partition_D(sK)
                cV = cute.make_identity_tensor((self.tile_n, self.head_dim_v))
                tVcV = gmem_thr.partition_S(cV)
                tVsV = gmem_thr.partition_D(sV)

                if const_expr(mPageTable is None):
                    mK_cur = seqlen.offset_batch_K(mK, batch_idx, dim=3)[None, None, head_idx_kv]
                    mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, head_idx_kv]
                    tKgK = gmem_thr.partition_S(
                        cute.local_tile(mK_cur, (self.tile_n, self.head_dim), (None, 0))
                    )
                    tVgV = gmem_thr.partition_S(
                        cute.local_tile(mV_cur, (self.tile_n, self.head_dim_v), (None, 0))
                    )
                else:
                    mK_paged = mK[None, None, head_idx_kv, None]
                    mV_paged = mV[None, None, head_idx_kv, None]
                    mPageTable_cur = mPageTable[batch_idx, None]
                    page_size = mK.shape[0]

                ld_qk = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
                )
                ld_v = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
                )
                st_p = utils.get_smem_store_atom(80, self.dtype)

                smem_copy_Q = utils.make_tiled_copy_A(ld_qk, tiled_mma_qk).get_slice(tidx)
                smem_copy_K = utils.make_tiled_copy_B(ld_qk, tiled_mma_qk).get_slice(tidx)
                smem_copy_P_st = cute.make_tiled_copy_C(st_p, tiled_mma_qk).get_slice(tidx)
                smem_copy_P_ld = utils.make_tiled_copy_A(ld_qk, tiled_mma_pv).get_slice(tidx)
                smem_copy_V = utils.make_tiled_copy_B(ld_v, tiled_mma_pv).get_slice(tidx)

                tSsQ = smem_copy_Q.partition_S(sQ)
                tSsK = smem_copy_K.partition_S(sK)
                tOsP = smem_copy_P_ld.partition_S(sP)
                tOsVt = smem_copy_V.partition_S(sVt)
                taccPsP = smem_copy_P_st.partition_D(sP)

                tSrQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ))
                tSrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK))
                tSrQ_cv = smem_copy_Q.retile(tSrQ)
                tSrK_cv = smem_copy_K.retile(tSrK)

                if const_expr(self.has_qv):
                    tSsQv = smem_copy_Q.partition_S(sQv)
                    tSsV_qk = smem_copy_K.partition_S(sV)
                    tSrQv = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQv))
                    tSrV_qk = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sV))
                    tSrQv_cv = smem_copy_Q.retile(tSrQv)
                    tSrV_qk_cv = smem_copy_K.retile(tSrV_qk)

                tOrP = thr_mma_pv.make_fragment_A(thr_mma_pv.partition_A(sP))
                tOrVt = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sVt))
                tOrP_cv = smem_copy_P_ld.retile(tOrP)
                tOrVt_cv = smem_copy_V.retile(tOrVt)

                acc_S = cute.make_rmem_tensor(
                    thr_mma_qk.partition_shape_C((self.tile_m, self.tile_n)), Float32
                )
                cS = cute.make_identity_tensor((self.tile_m, self.tile_n))
                tScS_mn = layout_utils.reshape_acc_to_mn(thr_mma_qk.partition_C(cS))
                causal_offset = seqlen.seqlen_k - seqlen.seqlen_q

                n_block = n_block_max - 1
                if const_expr(mPageTable is None):
                    self._load_tile_dense(
                        gmem_copy_in, tKgK, tKsK, tKcK, n_block, seqlen.seqlen_k, True
                    )
                    self._load_tile_dense(
                        gmem_copy_in, tVgV, tVsV, tVcV, n_block, seqlen.seqlen_k, True
                    )
                else:
                    self._load_tile_paged(
                        gmem_copy_in,
                        mK_paged,
                        mPageTable_cur,
                        page_size,
                        tKsK,
                        tKcK,
                        n_block,
                        seqlen.seqlen_k,
                        True,
                    )
                    self._load_tile_paged(
                        gmem_copy_in,
                        mV_paged,
                        mPageTable_cur,
                        page_size,
                        tVsV,
                        tVcV,
                        n_block,
                        seqlen.seqlen_k,
                        True,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()

                for it in cutlass.range(n_block_max - n_block_min, unroll=1):
                    cur_n = n_block - it
                    acc_S.fill(0.0)
                    for kb in cutlass.range_constexpr(cute.size(tSrQ.shape[2])):
                        cute.copy(smem_copy_Q, tSsQ[None, None, kb], tSrQ_cv[None, None, kb])
                        cute.copy(smem_copy_K, tSsK[None, None, kb], tSrK_cv[None, None, kb])
                        cute.gemm(
                            tiled_mma_qk, acc_S, tSrQ[None, None, kb], tSrK[None, None, kb], acc_S
                        )
                    if const_expr(self.has_qv):
                        for kb in cutlass.range_constexpr(cute.size(tSrQv.shape[2])):
                            cute.copy(smem_copy_Q, tSsQv[None, None, kb], tSrQv_cv[None, None, kb])
                            cute.copy(
                                smem_copy_K, tSsV_qk[None, None, kb], tSrV_qk_cv[None, None, kb]
                            )
                            cute.gemm(
                                tiled_mma_qk,
                                acc_S,
                                tSrQv[None, None, kb],
                                tSrV_qk[None, None, kb],
                                acc_S,
                            )

                    acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
                    if const_expr(self.mask_mod is not None):
                        batch_ssa = utils.scalar_to_ssa(batch_idx, Int32)
                        for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                            g_row = m_block * self.tile_m + tScS_mn[r, 0][0]
                            q_idx = (
                                g_row // self.qhead_per_kvhead
                                if const_expr(self.pack_gqa)
                                else g_row
                            )
                            h_idx = (
                                head_idx * self.qhead_per_kvhead + (g_row % self.qhead_per_kvhead)
                                if const_expr(self.pack_gqa)
                                else head_idx
                            )
                            q_safe = (
                                cutlass.min(q_idx, seqlen.seqlen_q - 1)
                                if const_expr(aux_data.tensors is not None)
                                else q_idx
                            )
                            h_ssa = utils.scalar_to_ssa(h_idx, Int32)
                            q_ssa = utils.scalar_to_ssa(q_safe, Int32)
                            for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                                kv_idx = cur_n * self.tile_n + tScS_mn[r, j][1]
                                kv_safe = (
                                    cutlass.min(kv_idx, seqlen.seqlen_k - 1)
                                    if const_expr(aux_data.tensors is not None)
                                    else kv_idx
                                )
                                kv_ssa = utils.scalar_to_ssa(kv_safe, Int32)
                                keep = cutlass.Boolean(
                                    utils.ssa_to_scalar(
                                        call_mask_mod(
                                            self.mask_mod,
                                            batch_ssa,
                                            h_ssa,
                                            q_ssa,
                                            kv_ssa,
                                            seqlen,
                                            aux_data,
                                        )
                                    )
                                )
                                if (
                                    not keep
                                    or kv_idx >= seqlen.seqlen_k
                                    or q_idx >= seqlen.seqlen_q
                                ):
                                    acc_S_mn[r, j] = -Float32.inf
                    elif const_expr(self.is_causal):
                        tile_q_min = (
                            (m_block * self.tile_m) // self.qhead_per_kvhead
                            if const_expr(self.pack_gqa)
                            else m_block * self.tile_m
                        )
                        if it == 0 or (cur_n + 1) * self.tile_n > tile_q_min + causal_offset:
                            for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                                g_row = m_block * self.tile_m + tScS_mn[r, 0][0]
                                q_idx = (
                                    g_row // self.qhead_per_kvhead
                                    if const_expr(self.pack_gqa)
                                    else g_row
                                )
                                col_lim = cutlass.min(seqlen.seqlen_k, q_idx + 1 + causal_offset)
                                for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                                    kv_idx = cur_n * self.tile_n + tScS_mn[r, j][1]
                                    if kv_idx >= col_lim:
                                        acc_S_mn[r, j] = -Float32.inf
                    elif it == 0:
                        for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                            for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                                kv_idx = cur_n * self.tile_n + tScS_mn[r, j][1]
                                if kv_idx >= seqlen.seqlen_k:
                                    acc_S_mn[r, j] = -Float32.inf

                    lm0 = Float32(-Float32.inf)
                    lm1 = Float32(-Float32.inf)
                    for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                        lm0 = cutlass.max(lm0, acc_S_mn[0, j])
                        lm1 = cutlass.max(lm1, acc_S_mn[1, j])
                    lm0 = cutlass.max(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=1))
                    lm0 = cutlass.max(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=2))
                    lm1 = cutlass.max(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=1))
                    lm1 = cutlass.max(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=2))
                    if lane_idx % 4 == 0:
                        sRed[row0, warp_idx] = lm0
                        sRed[row1, warp_idx] = lm1
                    cute.arch.barrier()
                    gm0 = cutlass.max(
                        cutlass.max(sRed[row0, 0], sRed[row0, 1]),
                        cutlass.max(sRed[row0, 2], sRed[row0, 3]),
                    )
                    gm1 = cutlass.max(
                        cutlass.max(sRed[row1, 0], sRed[row1, 1]),
                        cutlass.max(sRed[row1, 2], sRed[row1, 3]),
                    )
                    new_max_0 = cutlass.max(row_max_0, gm0)
                    new_max_1 = cutlass.max(row_max_1, gm1)
                    scale_0 = (
                        cute.math.exp2((row_max_0 - new_max_0) * softmax_scale_log2, fastmath=True)
                        if row_max_0 > -Float32.inf
                        else Float32(0.0)
                    )
                    scale_1 = (
                        cute.math.exp2((row_max_1 - new_max_1) * softmax_scale_log2, fastmath=True)
                        if row_max_1 > -Float32.inf
                        else Float32(0.0)
                    )
                    if new_max_0 == -Float32.inf:
                        scale_0 = Float32(1.0)
                    if new_max_1 == -Float32.inf:
                        scale_1 = Float32(1.0)
                    row_max_0 = new_max_0
                    row_max_1 = new_max_1
                    row_sum_0 = row_sum_0 * scale_0
                    row_sum_1 = row_sum_1 * scale_1

                    o_mn = layout_utils.reshape_acc_to_mn(acc_O)
                    for j in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                        o_mn[0, j] = o_mn[0, j] * scale_0
                        o_mn[1, j] = o_mn[1, j] * scale_1

                    ls0 = Float32(0.0)
                    ls1 = Float32(0.0)
                    m0_s = (
                        Float32(0.0)
                        if row_max_0 == -Float32.inf
                        else row_max_0 * softmax_scale_log2
                    )
                    m1_s = (
                        Float32(0.0)
                        if row_max_1 == -Float32.inf
                        else row_max_1 * softmax_scale_log2
                    )
                    for j in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                        p0 = cute.math.exp2(
                            acc_S_mn[0, j] * softmax_scale_log2 - m0_s, fastmath=True
                        )
                        p1 = cute.math.exp2(
                            acc_S_mn[1, j] * softmax_scale_log2 - m1_s, fastmath=True
                        )
                        acc_S_mn[0, j] = p0
                        acc_S_mn[1, j] = p1
                        ls0 += p0
                        ls1 += p1
                    ls0 += cute.arch.shuffle_sync_bfly(ls0, offset=1)
                    ls0 += cute.arch.shuffle_sync_bfly(ls0, offset=2)
                    ls1 += cute.arch.shuffle_sync_bfly(ls1, offset=1)
                    ls1 += cute.arch.shuffle_sync_bfly(ls1, offset=2)

                    rP = cute.make_fragment_like(acc_S, self.dtype)
                    rP.store(acc_S.load().to(self.dtype))
                    cute.copy(st_p, smem_copy_P_st.retile(rP), taccPsP)
                    if lane_idx % 4 == 0:
                        sRed[row0, 4 + warp_idx] = ls0
                        sRed[row1, 4 + warp_idx] = ls1
                    cute.arch.barrier()
                    row_sum_0 += sRed[row0, 4] + sRed[row0, 5] + sRed[row0, 6] + sRed[row0, 7]
                    row_sum_1 += sRed[row1, 4] + sRed[row1, 5] + sRed[row1, 6] + sRed[row1, 7]

                    if it + 1 < n_block_max - n_block_min:
                        nxt_n = cur_n - 1
                        if const_expr(mPageTable is None):
                            self._load_tile_dense(
                                gmem_copy_in, tKgK, tKsK, tKcK, nxt_n, seqlen.seqlen_k, False
                            )
                        else:
                            self._load_tile_paged(
                                gmem_copy_in,
                                mK_paged,
                                mPageTable_cur,
                                page_size,
                                tKsK,
                                tKcK,
                                nxt_n,
                                seqlen.seqlen_k,
                                False,
                            )
                        cute.arch.cp_async_commit_group()

                    for kb in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                        cute.copy(smem_copy_P_ld, tOsP[None, None, kb], tOrP_cv[None, None, kb])
                        cute.copy(smem_copy_V, tOsVt[None, None, kb], tOrVt_cv[None, None, kb])
                        cute.gemm(
                            tiled_mma_pv, acc_O, tOrP[None, None, kb], tOrVt[None, None, kb], acc_O
                        )

                    cute.arch.barrier()
                    if it + 1 < n_block_max - n_block_min:
                        nxt_n = cur_n - 1
                        if const_expr(mPageTable is None):
                            self._load_tile_dense(
                                gmem_copy_in, tVgV, tVsV, tVcV, nxt_n, seqlen.seqlen_k, False
                            )
                        else:
                            self._load_tile_paged(
                                gmem_copy_in,
                                mV_paged,
                                mPageTable_cur,
                                page_size,
                                tVsV,
                                tVcV,
                                nxt_n,
                                seqlen.seqlen_k,
                                False,
                            )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.barrier()

            # Test zero before adding sink so NaN inputs (NaN == 0.0 is False) stay visible.
            zero_0 = row_sum_0 == Float32(0.0)
            zero_1 = row_sum_1 == Float32(0.0)
            lse_empty_0 = Float32(-Float32.inf)
            lse_empty_1 = Float32(-Float32.inf)
            row_max_0_log2 = row_max_0 * softmax_scale_log2
            row_max_1_log2 = row_max_1 * softmax_scale_log2
            # O is scaled by these when the sink exceeds the row max.
            sink_corr_0 = Float32(1.0)
            sink_corr_1 = Float32(1.0)
            if const_expr(learnable_sink is not None):
                if not self.is_split_kv or split_idx == 0:
                    if const_expr(self.pack_gqa):
                        h0 = (
                            head_idx * self.qhead_per_kvhead
                            + (m_block * self.tile_m + row0) % self.qhead_per_kvhead
                        )
                        h1 = (
                            head_idx * self.qhead_per_kvhead
                            + (m_block * self.tile_m + row1) % self.qhead_per_kvhead
                        )
                        sink0 = Float32(learnable_sink[h0])
                        sink1 = Float32(learnable_sink[h1])
                    else:
                        sink0 = Float32(learnable_sink[head_idx])
                        sink1 = sink0
                    lse_empty_0 = sink0
                    lse_empty_1 = sink1
                    if not zero_0:
                        row_max_0_log2, row_sum_0, sink_corr_0 = apply_learnable_sink(
                            row_max_0_log2, row_sum_0, sink0
                        )
                    if not zero_1:
                        row_max_1_log2, row_sum_1, sink_corr_1 = apply_learnable_sink(
                            row_max_1_log2, row_sum_1, sink1
                        )

            inv_sum_0 = Float32(0.0) if zero_0 else sink_corr_0 / row_sum_0
            inv_sum_1 = Float32(0.0) if zero_1 else sink_corr_1 / row_sum_1
            o_mn = layout_utils.reshape_acc_to_mn(acc_O)
            for j in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                o_mn[0, j] = Float32(0.0) if zero_0 else o_mn[0, j] * inv_sum_0
                o_mn[1, j] = Float32(0.0) if zero_1 else o_mn[1, j] * inv_sum_1

            ln2 = Float32(math.log(2.0))
            lse0 = (
                lse_empty_0
                if zero_0
                else row_max_0_log2 * ln2 + cute.math.log(row_sum_0, fastmath=True)
            )
            lse1 = (
                lse_empty_1
                if zero_1
                else row_max_1_log2 * ln2 + cute.math.log(row_sum_1, fastmath=True)
            )

            if const_expr(mLSE is not None):
                mLSE_b = seqlen.offset_batch_Q(mLSE, batch_idx, dim=2)
                mLSE_cur = (
                    mLSE_b[None, head_idx, split_idx]
                    if const_expr(self.is_split_kv)
                    else mLSE_b[None, head_idx]
                )
                if warp_idx == 0 and lane_idx % 4 == 0:
                    lim = (
                        seqlen.seqlen_q * self.qhead_per_kvhead
                        if const_expr(self.pack_gqa)
                        else seqlen.seqlen_q
                    )
                    r0_g = m_block * self.tile_m + row0
                    r1_g = m_block * self.tile_m + row1
                    if r0_g < lim:
                        mLSE_cur[r0_g] = lse0
                    if r1_g < lim:
                        mLSE_cur[r1_g] = lse1

            mO_b = seqlen.offset_batch_Q(mO, batch_idx, dim=3)
            mO_cur = (
                mO_b[None, None, head_idx, split_idx]
                if const_expr(self.is_split_kv)
                else mO_b[None, None, head_idx]
            )

            if const_expr(not self.is_split_kv):
                cute.arch.barrier()
                sO_view = cute.local_tile(sV, (self.tile_m, self.head_dim_v), (0, 0))
                st_o = utils.get_smem_store_atom(80, self.dtype)
                smem_copy_O = cute.make_tiled_copy_C(st_o, tiled_mma_pv).get_slice(tidx)
                rO = cute.make_fragment_like(acc_O, self.dtype)
                rO.store(acc_O.load().to(self.dtype))
                cute.copy(st_o, smem_copy_O.retile(rO), smem_copy_O.partition_D(sO_view))
                cute.arch.barrier()
                gmem_thr_o = gmem_copy_out.get_slice(tidx)
                tOsO = gmem_thr_o.partition_S(sO_view)
                tOrO = cute.make_fragment_like(tOsO, self.dtype)
                cute.autovec_copy(tOsO, tOrO)
                if const_expr(not self.pack_gqa):
                    gO = cute.local_tile(mO_cur, (self.tile_m, self.head_dim_v), (m_block, 0))
                    tOgO = gmem_thr_o.partition_D(gO)
                    cO = cute.make_identity_tensor((self.tile_m, self.head_dim_v))
                    tOcO = gmem_thr_o.partition_S(cO)
                    for m in cutlass.range_constexpr(cute.size(tOrO.shape[1])):
                        if tOcO[0, m, 0][0] < seqlen.seqlen_q - m_block * self.tile_m:
                            for k in cutlass.range_constexpr(cute.size(tOrO.shape[2])):
                                cute.copy(gmem_copy_out, tOrO[None, m, k], tOgO[None, m, k])
                else:
                    PackGQA(self.tile_m, self.head_dim_v, False, self.qhead_per_kvhead).store_O(
                        mO_cur, tOrO, gmem_copy_out, tidx, m_block, seqlen.seqlen_q
                    )
            else:
                cO = cute.make_identity_tensor((self.tile_m, self.head_dim_v))
                tOcO = layout_utils.reshape_acc_to_mn(thr_mma_pv.partition_C(cO))
                lim = (
                    seqlen.seqlen_q * self.qhead_per_kvhead
                    if const_expr(self.pack_gqa)
                    else seqlen.seqlen_q
                )
                for m_i in cutlass.range_constexpr(cute.size(o_mn.shape[0])):
                    r_g = m_block * self.tile_m + tOcO[m_i, 0][0]
                    if r_g < lim:
                        for j in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                            mO_cur[r_g, tOcO[m_i, j][1]] = o_mn[m_i, j]
