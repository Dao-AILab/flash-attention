# Copyright (c) 2026, FlashAttention contributors.
"""1CTA SM100/SM103/SM107 forward kernel for symmetric head_dim = head_dim_v = 512 (K != V).

Built on the Q-in-TMEM + 64-key-block dual-packed `.ws` TS architecture of
`FlashAttentionMLAForward1CtaKb64Sm100`, generalized to separate K and V tensors and arbitrary
prefill / decode sequence lengths and GQA ratios (e.g., Gemma 4 global attention):

- TMEM (448 / 512 cols, Layout E `.ws` M=64):
    O0 (128 cols) + O1 (128 cols) + S (64 cols) + Q dual-packed (128 cols) = 448 cols.
- SMEM (~218 / 227 KB):
    Q stages through sK[0] once per tile and copies into TMEM via `tcgen05.cp.128x256b`, leaving
    192 KB of KV ring SMEM split between sK (num_stages_K x 64 KB) and sV (num_stages_V x 64 KB),
    plus sP (8 KB), sX (16 KB), and softmax/epilogue stats buffers (~2 KB).
- Pipeline:
    S(n) streams behind 4x16 KB TMA parts of sK[n] and immediately releases pipeline_K so K(n+1)
    prefetches; V(n) loads into pipeline_V (double-buffered by default: num_stages_K=1,
    num_stages_V=2) and is released after PV(n).
- Supports:
    BF16/FP16, causal & non-causal, GQA (pack_gqa when qhead_per_kvhead | 64, else unpacked),
    varlen (cu_seqlens_q / cu_seqlens_k / seqused_q / seqused_k), paged KV (TMA when
    page_size % 64 == 0), Split-KV (FP32 partials + LSE for flash_fwd_combine), learnable_sink,
    and safe zero-output on empty/fully-masked rows (even with NaN-poisoned unused KV rows).
"""

import math
from functools import partial
from typing import Callable, Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64, Int32, const_expr
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute import FastDivmodDivisorV2
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.utils import ClcDynamicPersistentTileScheduler

from flash_attn.cute.compat import SmemAllocator, TmemAllocator
from flash_attn.cute.pack_gqa import pack_gqa_layout
from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from flash_attn.cute.block_info import BlockInfo
import flash_attn.cute.blackwell_helpers as fa_sm100_utils
from flash_attn.cute.softmax import SoftmaxSm100, apply_learnable_sink, load_learnable_sink
from flash_attn.cute.tile_scheduler import (
    SchedulerState,
    SingleTileScheduler,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
    TileSchedulerProtocol,
    ParamsBase,
)
from flash_attn.cute.named_barrier import NamedBarrierFwdSm100_MLA2CTA
from flash_attn.cute.topk_gather_kv import CpasyncGatherKVManagerH64
from flash_attn.cute.flash_fwd_mla_1cta_sm100 import FlashAttentionMLAForward1CtaSm100
from flash_attn.cute.flash_fwd_mla_1cta_kb64_sm100 import pair_barrier_sync
from flash_attn.cute.flash_fwd_decode_sm100 import mask_mod_keep
from flash_attn.cute.mask import AuxData
from flash_attn.cute.tensormap_utils import acquire_tensormap, bound_rows, cta_tensormap_slot
from flash_attn.cute.utils import scalar_to_ssa


class FlashAttentionForwardHd512Sm100(FlashAttentionMLAForward1CtaSm100):
    # Inherited from FlashAttentionMLAForward1CtaSm100: -O2 avoids excessive register spilling
    # and cuts ptxas compile time on the 1CTA 512-dim loop.
    ptxas_options = "-O2"

    def __init__(
        self,
        is_causal: bool = False,
        qhead_per_kvhead: int = 1,
        nheads_kv: int = 1,
        hdim: int = 512,
        hdimv: int = 512,
        pack_gqa: bool = True,
        use_clc_scheduler: bool = True,
        has_seqused_q: bool = False,
        has_cu_seqlens_q: bool = False,
        rescale_threshold: float = 8.0,
        is_split_kv: bool = False,
        paged_kv_tma: Optional[bool] = None,
        num_stages_K: int = 1,
        num_stages_V: int = 2,
        mask_mod: Optional[Callable] = None,
    ):
        assert hdim == 512 and hdimv == 512, (
            f"FlashAttentionForwardHd512Sm100 requires hdim == hdimv == 512, got ({hdim}, {hdimv})"
        )
        assert num_stages_K >= 1 and num_stages_V >= 1 and num_stages_K + num_stages_V <= 3, (
            f"KV stage budget is at most 3 (192 KB), got K={num_stages_K}, V={num_stages_V}"
        )
        use_cpasync_kv = paged_kv_tma is False
        self.mask_mod = mask_mod
        self.mask_mod_vec_size = getattr(mask_mod, "__vec_size__", 1) if mask_mod is not None else 1
        # Pack GQA when qhead_per_kvhead > 1 and divides tile_m (64) so TMA / cp.async loads the
        # packed layout ((ratio, s_q), 512, h_kv, b) directly.
        use_pack_gqa = bool(pack_gqa and qhead_per_kvhead > 1 and 64 % qhead_per_kvhead == 0)

        super().__init__(
            is_causal=is_causal,
            qhead_per_kvhead=qhead_per_kvhead,
            nheads_kv=nheads_kv,
            hdim=64,
            hdimv=512,
            use_clc_scheduler=use_clc_scheduler,
            has_qk=False,
            pack_gqa=use_pack_gqa,
            has_seqused_q=has_seqused_q,
            has_cu_seqlens_q=has_cu_seqlens_q,
            use_cpasync_load_KV=use_cpasync_kv,
            is_split_kv=is_split_kv,
            is_fp8=False,
            is_topk_gather=False,
            topk_length=0,
            rescale_threshold=rescale_threshold,
        )
        # Multi-token tiles cannot use packed-varlen (which assumes 1 tile == 1 token).
        self.use_packed_varlen_sched = False
        if has_cu_seqlens_q:
            self.use_clc_scheduler = False
            self.TileScheduler = SingleTileVarlenScheduler
        elif not self.use_clc_scheduler:
            self.TileScheduler = SingleTileScheduler
        self.pad_qheads = False
        self.qhead_per_kvhead_valid = qhead_per_kvhead
        self.use_cpasync_kv = use_cpasync_kv
        self.use_tma_O = False
        self.o_store_bits = 256

        # ==== warps ====
        # 0-3 softmax, 4-7 epilogue, 8 TMA (or idle under cp.async), 9 MMA, 10 CLC, 11 idle,
        # 12-15 cp.async gather (when paged_kv_tma is False)
        self.empty_warp_ids = tuple(
            w
            for w, active in [
                (self.load_warp_id, use_cpasync_kv),
                (11, True),
                (self.clc_scheduler_warp_id, not self.use_clc_scheduler),
            ]
            if active
        )
        if use_cpasync_kv:
            self.num_warps = 16
            self.threads_per_cta = self.num_warps * cute.arch.WARP_SIZE
            self.num_regs_per_thread = 128
            self.num_regs_softmax = 192
            self.num_regs_epilogue = 128
            self.num_regs_load = 112
            self.num_regs_mma = 112
            self.num_regs_other = 112
            self.num_regs_cpasync = 80
            self.num_regs_total = 512
        else:
            self.num_warps = 12
            self.threads_per_cta = self.num_warps * cute.arch.WARP_SIZE
            self.num_regs_per_thread = 168
            self.num_regs_softmax = 200
            self.num_regs_epilogue = 128
            self.num_regs_load = 48
            self.num_regs_mma = 48
            self.num_regs_other = 48
            self.num_regs_cpasync = 0
            self.num_regs_total = 504
        assert (
            self.num_regs_softmax
            + self.num_regs_epilogue
            + max(self.num_regs_load, self.num_regs_mma, self.num_regs_other)
            + self.num_regs_cpasync
            <= self.num_regs_total
        )
        self.tmem_alloc_sync_bar_id = NamedBarrierFwdSm100_MLA2CTA.TmemPtr.value
        self.sm_stats_barrier_full = pipeline.NamedBarrier(
            barrier_id=NamedBarrierFwdSm100_MLA2CTA.SoftmaxStatsFull.value,
            num_threads=self.num_softmax_threads + self.num_epilogue_threads,
        )
        self.sm_stats_barrier_empty = pipeline.NamedBarrier(
            barrier_id=NamedBarrierFwdSm100_MLA2CTA.SoftmaxStatsEmpty.value,
            num_threads=self.num_softmax_threads + self.num_epilogue_threads,
        )
        self.pair_barrier_id0 = max(int(b) for b in NamedBarrierFwdSm100_MLA2CTA) + 1

        # ==== tile geometry (64x64 K/V blocks, 512 dim) ====
        self.tile_n = 64
        self.threads_per_row = self.num_softmax_threads // self.cta_tile_m  # 2
        self.hdimv_split = self.hdimv // self.num_hdimv_splits  # 256
        self.n_dual = 2 * self.tile_n  # 128: two 64-key lane halves
        self.mma_tiler_stage = (self.cta_tile_m, self.tile_n, self.hdimv)  # (64, 64, 512)
        self.mma_tiler_Sd = (self.cta_tile_m, self.n_dual, self.hdimv // 2)  # (64, 128, 256)
        self.mma_tiler_PV = (self.cta_tile_m, self.hdimv_split, self.tile_n)  # (64, 256, 64)
        self.tile_P = (self.cta_tile_m, self.tile_n)  # (64, 64)
        self.sVt_ntile_offset = self.tile_n * self.hdimv_split  # 16384 elems

        # ==== pipeline stages (K + V share the 192 KB = 3 x 64 KB budget) ====
        self.num_stages_K = num_stages_K
        self.num_stages_V = num_stages_V
        self.num_kv_parts = 4  # 4 x (64 x 128) = 4 x 16 KB parts per 64x512 block
        self.col_blocks_per_part = 2  # 2 x 64-col SW128 tiles per part
        self.k_per_part = 4  # 4 k-steps of 16 elems per part in dual GEMM (16 total)
        self.num_k_part_mbars = (
            self.num_kv_parts - 1
        )  # parts 0..2 on part-mbars, part 3 on pipeline_K
        self.num_stages_S = 1
        self.num_stages_P = 1
        self.num_stages_Oi = 1
        self.num_stages_sm_stats = 2
        self.tx_part = self.tile_n * self.col_blocks_per_part * 128  # 64 * 128 * 2B = 16384 B
        self.tx_v_block = self.tile_n * self.hdimv * 2  # 64 * 512 * 2B = 65536 B

        # ==== TMEM (448 / 512 cols) ====
        self.tmem_cols_Oi = self.hdimv_split // 2  # 128
        self.tmem_cols_S = self.n_dual // 2  # 64
        self.tmem_cols_Q = self.hdimv // 4  # 128 (64 x 512 bf16 dual-packed)
        self.tmem_offset_O0 = 0
        self.tmem_offset_O1 = self.tmem_offset_O0 + self.tmem_cols_Oi
        self.tmem_offsets_O = [self.tmem_offset_O0, self.tmem_offset_O1]
        self.tmem_offset_S = self.tmem_offset_O1 + self.tmem_cols_Oi
        self.tmem_offset_Q = self.tmem_offset_S + self.tmem_cols_S
        self.total_tmem = self.tmem_offset_Q + self.tmem_cols_Q
        assert self.total_tmem <= self.tmem_alloc_cols
        for off in (self.tmem_offset_O1, self.tmem_offset_S, self.tmem_offset_Q):
            assert off % 32 == 0

    @staticmethod
    def tmem_acc_layout(n: int) -> cute.Layout:
        return cute.make_layout(((64, (n // 2, 2)), 1, 1), stride=((1 << 16, (1, 64 << 16)), 0, 0))

    def _get_shared_storage_cls(self):
        self.buffer_align_bytes = 1024

        def smem_struct_align(dtype, staged_layout):
            return cute.struct.Align[
                cute.struct.MemRange[dtype, cute.cosize(staged_layout)],
                self.buffer_align_bytes,
            ]

        def mbar_struct(num_stages):
            return cute.struct.MemRange[Int64, 2 * num_stages]

        sK_struct = smem_struct_align(self.dtype_K, self.sK_layout_staged)
        sV_struct = smem_struct_align(self.dtype_V, self.sV_layout_staged)
        sP_struct = smem_struct_align(self.dtype_P, self.sP_layout_staged)
        sX_struct = cute.struct.Align[
            cute.struct.MemRange[Float32, cute.cosize(self.sX_layout)], self.buffer_align_bytes
        ]
        sStats_struct = cute.struct.MemRange[Float32, cute.cosize(self.sStats_layout)]
        sRowMax_struct = cute.struct.MemRange[Float32, cute.cosize(self.sRowMax_layout)]
        sScale_struct = cute.struct.MemRange[Float32, cute.cosize(self.sScale_layout)]

        mbar_ptr_K_struct = mbar_struct(self.num_stages_K)
        mbar_ptr_V_struct = mbar_struct(self.num_stages_V)
        mbar_ptr_S_struct = mbar_struct(self.num_stages_S)
        mbar_ptr_P_struct = mbar_struct(self.num_stages_P)
        mbar_ptr_O0_struct = mbar_struct(self.num_stages_Oi)
        mbar_ptr_O1_struct = mbar_struct(self.num_stages_Oi)
        mbar_sm_stats_struct = mbar_struct(self.num_stages_sm_stats)

        clc_response_size = self.sched_stages * 4 if self.use_clc_scheduler else 0
        clc_mbar_size = self.sched_stages * 2 if self.use_clc_scheduler else 0
        num_part_mbars = self.num_k_part_mbars * self.num_stages_K

        @cute.struct
        class SharedStorage:
            mbar_ptr_K: mbar_ptr_K_struct
            mbar_ptr_K_part: cute.struct.MemRange[Int64, num_part_mbars]
            mbar_ptr_V: mbar_ptr_V_struct
            mbar_ptr_S: mbar_ptr_S_struct
            mbar_ptr_P: mbar_ptr_P_struct
            mbar_ptr_O0: mbar_ptr_O0_struct
            mbar_ptr_O1: mbar_ptr_O1_struct
            mbar_ptr_sm_stats: mbar_sm_stats_struct
            mbar_ptr_utccp: Int64
            tmem_holding_buf: Int32
            clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, clc_mbar_size]
            clc_response: cute.struct.Align[cute.struct.MemRange[Int32, clc_response_size], 16]

            sRowMax: sRowMax_struct
            sRowSum: sStats_struct
            sScale: sScale_struct
            sX: sX_struct
            sP: sP_struct
            sK: sK_struct
            sV: sV_struct

        return SharedStorage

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
        tensormap_workspace: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = cuda.CUstream(0),
    ):
        self.dtype_Q = mQ.element_type
        self.dtype_K = mK.element_type
        self.dtype_V = mV.element_type
        self.dtype_O = mO.element_type
        self.dtype_P = self.dtype_V
        assert self.dtype_Q == self.dtype_K == self.dtype_V and self.dtype_V in (
            cutlass.BFloat16,
            cutlass.Float16,
        ), (
            f"Expected matching BF16/FP16 Q/K/V, got ({self.dtype_Q}, {self.dtype_K}, {self.dtype_V})"
        )

        mQ, mK, mV = [assume_tensor_aligned(t) for t in (mQ, mK, mV)]
        mO = assume_tensor_aligned(mO, align_bits=self.o_store_bits)

        # Transpose to kernel layouts:
        #   Q: (b, s_q, h, d) -> (s_q, d, h, b), or varlen (total_q, h, d) -> (total_q, d, h)
        #   K, V: (b, s_k, h_kv, d) -> (s_k, d, h_kv, b), or varlen (total_k, h_kv, d) -> (total_k, d, h_kv)
        #   O: non-split same as Q; split-KV adds trailing split mode.
        QO_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
        if const_expr(self.is_split_kv):
            O_layout_transpose = (
                [2, 4, 3, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 3, 2, 0]
            )
            num_splits = mO.shape[0]
        else:
            O_layout_transpose = QO_layout_transpose
            num_splits = Int32(1)
        KV_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]

        mQ = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=QO_layout_transpose))
        mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=O_layout_transpose))
        mK = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=KV_layout_transpose))
        mV = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=KV_layout_transpose))

        if const_expr(self.is_split_kv):
            LSE_layout_transpose = [3, 2, 1, 0] if const_expr(mCuSeqlensQ is None) else [2, 1, 0]
        else:
            LSE_layout_transpose = [2, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 0]
        mLSE = (
            cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=LSE_layout_transpose))
            if mLSE is not None
            else None
        )

        if const_expr(self.pack_gqa):
            nheads_kv_dyn = mK.shape[2]
            mQ = pack_gqa_layout(mQ, self.qhead_per_kvhead, nheads_kv_dyn, head_idx=2)
            mO = pack_gqa_layout(mO, self.qhead_per_kvhead, nheads_kv_dyn, head_idx=2)
            if const_expr(mLSE is not None):
                mLSE = pack_gqa_layout(mLSE, self.qhead_per_kvhead, nheads_kv_dyn, head_idx=1)

        # ==== MMAs ====
        K_mode, MN_mode = cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN
        make_mma = sm100_utils.make_trivial_tiled_mma
        tiled_mma_64 = make_mma(
            self.dtype_K,
            self.dtype_K,
            K_mode,
            K_mode,
            self.dtype_acc,
            self.cta_group,
            (self.cta_tile_m, self.tile_n),
        )
        tiled_mma_Sd = make_mma(
            self.dtype_Q,
            self.dtype_K,
            K_mode,
            K_mode,
            self.dtype_acc,
            self.cta_group,
            (self.cta_tile_m, self.n_dual),
        )
        tiled_mma_PV = make_mma(
            self.dtype_P,
            self.dtype_V,
            K_mode,
            MN_mode,
            self.dtype_acc,
            self.cta_group,
            (self.cta_tile_m, self.hdimv_split),
        )

        # ==== SMEM layouts ====
        sK_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_64, self.mma_tiler_stage, self.dtype_K, self.num_stages_K
        )
        sKd_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_Sd, self.mma_tiler_Sd, self.dtype_K, self.num_stages_K
        )
        sV_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_64, self.mma_tiler_stage, self.dtype_V, self.num_stages_V
        )
        sVt_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_PV, self.mma_tiler_PV, self.dtype_V, self.num_stages_V
        )
        sP_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma_PV, self.mma_tiler_PV, self.dtype_P, self.num_stages_P
        )
        self.sK_layout_staged = sK_layout_staged
        self.sV_layout_staged = sV_layout_staged
        self.sP_layout_staged = sP_layout_staged

        # MN-major view of each 256-dim N-tile inside a 64x512 sV stage (stage stride = 32768 elems)
        sVt_stage = cute.select(sVt_layout_staged, mode=[0, 1, 2])
        sVt_layout_outer = cute.make_layout(
            (*sVt_stage.outer.shape, self.num_stages_V),
            stride=(
                *sVt_stage.outer.stride,
                cute.cosize(cute.select(sV_layout_staged, mode=[0, 1, 2])),
            ),
        )

        # 4-part TMA view: split the 8 SW128 column tiles of a 64x512 block into 4 parts of 2 tiles
        part_tiler = (
            self.cta_tile_m,
            self.tile_n,
            self.hdimv // self.num_kv_parts,
        )  # (64, 64, 128)
        sK_part_layout = sm100_utils.make_smem_layout_b(tiled_mma_64, part_tiler, self.dtype_K, 1)
        sK_part = cute.select(sK_part_layout, mode=[0, 1, 2])
        sK_parts_layout = cute.make_layout(
            (*sK_part.outer.shape, self.num_stages_K * self.num_kv_parts),
            stride=(*sK_part.outer.stride, cute.cosize(sK_part)),
        )
        sV_part_layout = sm100_utils.make_smem_layout_b(tiled_mma_64, part_tiler, self.dtype_V, 1)
        sV_part = cute.select(sV_part_layout, mode=[0, 1, 2])
        sV_parts_layout = cute.make_layout(
            (*sV_part.outer.shape, self.num_stages_V * self.num_kv_parts),
            stride=(*sV_part.outer.stride, cute.cosize(sV_part)),
        )
        assert cute.size_in_bytes(self.dtype_K, sK_part) == self.tx_part
        assert cute.size_in_bytes(self.dtype_V, sV_part) * self.num_kv_parts == self.tx_v_block

        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma_64.thr_id.shape,)
        )
        tma_atom_Q = tma_atom_K = tma_atom_V = None
        tma_tensor_Q, tma_tensor_K, tma_tensor_V = mQ, mK, mV
        # Bound V loads by the logical sequence length: the load warp rewrites its CTA's copy
        # of the V TMA descriptor per work tile (tensormap.replace) so rows at or past the
        # sequence end are out of bounds for TMA and arrive zero-filled.
        self.ragged_tma_V = (
            (not self.use_cpasync_kv)
            and mPageTable is None
            and (mCuSeqlensK is not None or mSeqUsedK is not None)
            and not (isinstance(mV.stride[0], int) and mV.stride[0] == 0)
        )
        if const_expr(self.ragged_tma_V):
            assert tensormap_workspace is not None, "ragged V TMA loads need a tensormap workspace"
        mV_gmem = mV if const_expr(self.ragged_tma_V) else None
        if const_expr(not self.use_cpasync_kv):
            tma_load_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op, mQ, sK_part, part_tiler, tiled_mma_64, cta_layout_vmnk.shape
            )
            tma_atom_K, tma_tensor_K = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op, mK, sK_part, part_tiler, tiled_mma_64, cta_layout_vmnk.shape
            )
            tma_atom_V, tma_tensor_V = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op, mV, sV_part, part_tiler, tiled_mma_64, cta_layout_vmnk.shape
            )

        self.sStats_layout = cute.make_layout((self.cta_tile_m, self.threads_per_row))
        self.sRowMax_layout = cute.make_layout((self.cta_tile_m, 2 * self.threads_per_row))
        self.sScale_layout = cute.make_layout((self.cta_tile_m, self.num_stages_sm_stats))
        self.sX_layout = cute.make_layout(
            (self.num_softmax_threads, self.tile_n // 2), stride=(1, self.num_softmax_threads)
        )

        atom_universal_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.dtype_O, num_bits_per_copy=self.o_store_bits
        )
        tiled_copy_O_r2g = cute.make_tiled_copy_tv(
            atom=atom_universal_copy,
            thr_layout=cute.make_layout(
                (self.cta_tile_m, self.threads_per_row), stride=(1, self.cta_tile_m)
            ),
            val_layout=cute.make_layout((1, self.hdimv_split // self.threads_per_row)),
        )

        SharedStorage = self._get_shared_storage_cls()
        self.shared_storage_cls = SharedStorage
        assert SharedStorage.size_in_bytes() <= 232448, (
            f"hd512 smem {SharedStorage.size_in_bytes()} B exceeds the 227 KB cap"
        )

        # ==== Tile scheduler ====
        TileScheduler = self.TileScheduler
        num_batch_sched = (
            cute.size(mCuSeqlensQ.shape[0] - 1)
            if const_expr(mCuSeqlensQ is not None)
            else cute.size(mQ.shape[3])
        )
        num_heads_sched = cute.size(mQ.shape[2])  # nheads_kv if pack_gqa else nheads_q
        num_m_blocks = cute.ceil_div(cute.size(mQ.shape[0]), self.cta_tile_m)
        total_q_sched = cute.size(mQ.shape[0]) * (
            1 if const_expr(mCuSeqlensQ is not None) else cute.size(mQ.shape[3])
        )
        tile_sched_args = TileSchedulerArguments(
            num_block=num_m_blocks,
            num_head=num_heads_sched,
            num_batch=num_batch_sched,
            num_splits=num_splits,
            seqlen_k=cute.size(mK.shape[0])
            if const_expr(mPageTable is None)
            else cute.size(mK.shape[0]) * cute.size(mPageTable.shape[1]),
            headdim=self.hdimv,
            headdim_v=self.hdimv,
            total_q=total_q_sched,
            tile_shape_mn=(self.cta_tile_m, self.tile_n),
            mCuSeqlensQ=mCuSeqlensQ,
            mSeqUsedQ=mSeqUsedQ,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            element_size=self.dtype_V.width // 8,
            is_persistent=self.is_persistent,
            lpt=False,
            is_split_kv=self.is_split_kv,
            cluster_shape_mn=self.cluster_shape_mn,
            use_cluster_idx=True,
        )
        tile_sched_params = TileScheduler.to_underlying_arguments(
            tile_sched_args, scheduling_mode=self.scheduling_mode
        )
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)
        softmax_scale_log2 = Float32(softmax_scale * math.log2(math.e))

        self.kernel(
            mO,
            mLSE,
            mCuSeqlensQ,
            mCuSeqlensK,
            mSeqUsedQ,
            mSeqUsedK,
            mPageTable,
            tma_tensor_Q,
            tma_tensor_K,
            tma_tensor_V,
            tma_atom_Q,
            tma_atom_K,
            tma_atom_V,
            tiled_mma_64,
            tiled_mma_Sd,
            tiled_mma_PV,
            sK_layout_staged,
            sKd_layout_staged,
            sK_parts_layout,
            sV_layout_staged,
            sVt_layout_staged,
            sVt_layout_outer,
            sV_parts_layout,
            sP_layout_staged,
            tiled_copy_O_r2g,
            cta_layout_vmnk,
            softmax_scale_log2,
            tile_sched_params,
            TileScheduler,
            learnable_sink,
            num_splits,
            aux_data,
            mV_gmem,
            tensormap_workspace if const_expr(self.ragged_tma_V) else None,
        ).launch(
            grid=grid_dim,
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mSeqUsedK: Optional[cute.Tensor],
        mPageTable: Optional[cute.Tensor],
        tma_tensor_Q: cute.Tensor,
        tma_tensor_K: cute.Tensor,
        tma_tensor_V: cute.Tensor,
        tma_atom_Q: Optional[cute.CopyAtom],
        tma_atom_K: Optional[cute.CopyAtom],
        tma_atom_V: Optional[cute.CopyAtom],
        tiled_mma_64: cute.TiledMma,
        tiled_mma_Sd: cute.TiledMma,
        tiled_mma_PV: cute.TiledMma,
        sK_layout_staged: cute.ComposedLayout,
        sKd_layout_staged: cute.ComposedLayout,
        sK_parts_layout: cute.Layout,
        sV_layout_staged: cute.ComposedLayout,
        sVt_layout_staged: cute.ComposedLayout,
        sVt_layout_outer: cute.Layout,
        sV_parts_layout: cute.Layout,
        sP_layout_staged: cute.ComposedLayout,
        tiled_copy_O_r2g: cute.TiledCopy,
        cta_layout_vmnk: cute.Layout,
        softmax_scale_log2: Float32,
        tile_sched_params: ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
        learnable_sink: Optional[cute.Tensor],
        num_splits: Int32,
        aux_data: AuxData,
        mV_gmem: Optional[cute.Tensor],
        tensormap_workspace: Optional[cute.Tensor],
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if const_expr(not self.use_cpasync_kv):
            if warp_idx == self.load_warp_id:
                cpasync.prefetch_descriptor(tma_atom_Q)
                cpasync.prefetch_descriptor(tma_atom_K)
                cpasync.prefetch_descriptor(tma_atom_V)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage_cls)

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=cute.arch.WARP_SIZE
            * (1 + len(self.softmax_warp_indices) + len(self.epilogue_warp_indices)),
        )
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
        )

        # ==== Pipelines ====
        TmaUmma = pipeline.PipelineTmaUmma
        AsyncUmma = pipeline.PipelineAsyncUmma
        UmmaAsync = pipeline.PipelineUmmaAsync
        Async = pipeline.PipelineAsync
        Thread = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mma_warp = Thread
        tma_warp = Thread
        sm_threads = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_softmax_threads)
        epi_threads = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_epilogue_threads)

        def make_pipeline(cls, mbar_ptr, num_stages, producer, consumer, tx_count=None):
            return cls.create(
                barrier_storage=mbar_ptr.data_ptr(),
                num_stages=num_stages,
                producer_group=producer,
                consumer_group=consumer,
                defer_sync=True,
                **({"cta_layout_vmnk": cta_layout_vmnk} if cls is not Async else {}),
                **({"tx_count": tx_count} if tx_count is not None else {}),
            )

        if const_expr(self.use_cpasync_kv):
            cpasync_threads = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_cpasync_load_threads
            )
            pipeline_K = make_pipeline(
                AsyncUmma, storage.mbar_ptr_K, self.num_stages_K, cpasync_threads, mma_warp
            )
            pipeline_V = make_pipeline(
                AsyncUmma, storage.mbar_ptr_V, self.num_stages_V, cpasync_threads, mma_warp
            )
        else:
            pipeline_K = make_pipeline(
                TmaUmma, storage.mbar_ptr_K, self.num_stages_K, tma_warp, mma_warp, self.tx_part
            )
            pipeline_V = make_pipeline(
                TmaUmma, storage.mbar_ptr_V, self.num_stages_V, tma_warp, mma_warp, self.tx_v_block
            )
        pipeline_S = make_pipeline(
            UmmaAsync, storage.mbar_ptr_S, self.num_stages_S, mma_warp, sm_threads
        )
        pipeline_P = make_pipeline(
            AsyncUmma, storage.mbar_ptr_P, self.num_stages_P, sm_threads, mma_warp
        )
        pipeline_O0 = make_pipeline(
            UmmaAsync, storage.mbar_ptr_O0, self.num_stages_Oi, mma_warp, epi_threads
        )
        pipeline_O1 = make_pipeline(
            UmmaAsync, storage.mbar_ptr_O1, self.num_stages_Oi, mma_warp, epi_threads
        )
        pipeline_sm_stats = make_pipeline(
            Async, storage.mbar_ptr_sm_stats, self.num_stages_sm_stats, sm_threads, epi_threads
        )

        mbar_K_part = storage.mbar_ptr_K_part.data_ptr()
        mbar_utccp = storage.mbar_ptr_utccp.ptr
        if warp_idx == 0:
            if cute.arch.lane_idx() == 0:
                for i in range(self.num_k_part_mbars * self.num_stages_K):
                    cute.arch.mbarrier_init(mbar_K_part + i, 1)
                cute.arch.mbarrier_init(mbar_utccp, 1)

        pipeline.pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

        # ==== SMEM tensors ====
        sK = storage.sK.get_tensor(sK_layout_staged.outer, swizzle=sK_layout_staged.inner)
        sKd = cute.make_tensor(
            cute.recast_ptr(sK.iterator, sKd_layout_staged.inner, self.dtype_K),
            sKd_layout_staged.outer,
        )
        sKp = cute.make_tensor(
            cute.recast_ptr(sK.iterator, sK_layout_staged.inner, self.dtype_K),
            sK_parts_layout,
        )
        sV = storage.sV.get_tensor(sV_layout_staged.outer, swizzle=sV_layout_staged.inner)
        sVp = cute.make_tensor(
            cute.recast_ptr(sV.iterator, sV_layout_staged.inner, self.dtype_V),
            sV_parts_layout,
        )
        sVt0 = cute.make_tensor(
            cute.recast_ptr(sV.iterator, sVt_layout_staged.inner, self.dtype_V),
            sVt_layout_outer,
        )
        sVt1 = cute.make_tensor(
            cute.recast_ptr(
                sV.iterator + self.sVt_ntile_offset, sVt_layout_staged.inner, self.dtype_V
            ),
            sVt_layout_outer,
        )
        sP_stage_layout = cute.select(sP_layout_staged, mode=[0, 1, 2])
        sP = storage.sP.get_tensor(sP_stage_layout.outer, swizzle=sP_stage_layout.inner)
        sRowMax = storage.sRowMax.get_tensor(
            cute.make_layout((self.cta_tile_m, 2 * self.threads_per_row))
        )
        sRowSum = storage.sRowSum.get_tensor(
            cute.make_layout((self.cta_tile_m, self.threads_per_row))
        )
        sScale = storage.sScale.get_tensor(
            cute.make_layout((self.cta_tile_m, self.num_stages_sm_stats))
        )
        sX = storage.sX.get_tensor(
            cute.make_layout(
                (self.num_softmax_threads, self.tile_n // 2), stride=(1, self.num_softmax_threads)
            )
        )

        # ==== Scheduler & metadata ====
        if const_expr(self.use_clc_scheduler):
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_mbar_ptr = storage.clc_mbar_ptr.data_ptr()
            clc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            num_clc_consumer_warps = self.threads_per_cta // cute.arch.WARP_SIZE
            clc_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, cute.arch.WARP_SIZE * num_clc_consumer_warps
            )
            sched_ctx = SchedulerState.create_clc(
                hw_scheduler=ClcDynamicPersistentTileScheduler.create(
                    TileScheduler.clc_problem_shape(tile_sched_params),
                    cute.arch.block_idx(),
                    cute.arch.grid_dim(),
                    clc_response_ptr,
                ),
                pipeline=pipeline.PipelineClcFetchAsync.create(
                    barrier_storage=clc_mbar_ptr,
                    num_stages=self.sched_stages,
                    producer_group=clc_pipeline_producer_group,
                    consumer_group=clc_pipeline_consumer_group,
                    tx_count=16,
                    cta_layout_vmnk=cta_layout_vmnk,
                ),
                consumer_state=pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.sched_stages
                ),
                producer_state=pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.sched_stages
                ),
            )
            tile_scheduler = TileScheduler.create(tile_sched_params, ctx=sched_ctx)
        else:
            tile_scheduler = TileScheduler.create(tile_sched_params)

        pipeline.pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

        seqlen_q_static = (
            tma_tensor_Q.shape[0]
            if const_expr(mCuSeqlensQ is None and not self.pack_gqa)
            else tma_tensor_Q.shape[0][1]
            if const_expr(mCuSeqlensQ is None and self.pack_gqa)
            else 0
        )
        seqlen_k_static = (
            tma_tensor_K.shape[0]
            if const_expr(mCuSeqlensK is None and mPageTable is None)
            else tma_tensor_K.shape[0] * mPageTable.shape[1]
            if const_expr(mPageTable is not None)
            else 0
        )
        SeqlenInfoCls = partial(
            SeqlenInfoQK.create,
            seqlen_q_static=seqlen_q_static,
            seqlen_k_static=seqlen_k_static,
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=mCuSeqlensK,
            mSeqUsedQ=mSeqUsedQ,
            mSeqUsedK=mSeqUsedK,
            tile_m=self.cta_tile_m,
            tile_n=self.tile_n,
        )
        block_info = BlockInfo(
            tile_m=self.cta_tile_m,
            tile_n=self.tile_n,
            is_causal=self.is_causal,
            is_local=False,
            is_split_kv=self.is_split_kv,
            window_size_left=None,
            window_size_right=None,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            num_splits=num_splits,
        )

        # ==== Warp specialization ====
        if const_expr(self.use_clc_scheduler):
            if warp_idx == self.clc_scheduler_warp_id:
                if const_expr(self.num_regs_other < self.num_regs_per_thread):
                    cute.arch.setmaxregister_decrease(self.num_regs_other)
                self.clc_scheduler_warp(tile_scheduler)
        for i in cutlass.range_constexpr(len(self.empty_warp_ids)):
            if warp_idx == self.empty_warp_ids[i]:
                if const_expr(self.num_regs_other < self.num_regs_per_thread):
                    cute.arch.setmaxregister_decrease(self.num_regs_other)
                self.empty_warp(tile_scheduler)

        if const_expr(not self.use_cpasync_kv):
            if warp_idx == self.load_warp_id:
                if const_expr(self.num_regs_load < self.num_regs_per_thread):
                    cute.arch.setmaxregister_decrease(self.num_regs_load)
                self.load_tma(
                    tma_tensor_Q,
                    tma_tensor_K,
                    tma_tensor_V,
                    mV_gmem,
                    tensormap_workspace,
                    mPageTable,
                    tma_atom_Q,
                    tma_atom_K,
                    tma_atom_V,
                    tiled_mma_64,
                    sKp,
                    sVp,
                    pipeline_K,
                    pipeline_V,
                    mbar_K_part,
                    block_info,
                    SeqlenInfoCls,
                    tile_scheduler=tile_scheduler,
                )
        else:
            if warp_idx >= self.cpasync_load_warp_indices[0]:
                if const_expr(self.num_regs_cpasync < self.num_regs_per_thread):
                    cute.arch.setmaxregister_decrease(self.num_regs_cpasync)
                self.load_paged_cpasync(
                    tma_tensor_Q,
                    tma_tensor_K,
                    tma_tensor_V,
                    mPageTable,
                    sK,
                    sV,
                    pipeline_K,
                    pipeline_V,
                    block_info,
                    SeqlenInfoCls,
                    tile_scheduler=tile_scheduler,
                )

        if warp_idx == self.mma_warp_id:
            if const_expr(self.num_regs_mma < self.num_regs_per_thread):
                cute.arch.setmaxregister_decrease(self.num_regs_mma)
            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)
            self.mma(
                sKd,
                sVt0,
                sVt1,
                sP,
                tmem_ptr,
                tiled_mma_Sd,
                tiled_mma_PV,
                pipeline_K,
                pipeline_V,
                mbar_K_part,
                mbar_utccp,
                pipeline_S,
                pipeline_P,
                pipeline_O0,
                pipeline_O1,
                block_info,
                SeqlenInfoCls,
                tile_scheduler=tile_scheduler,
            )
            tmem.relinquish_alloc_permit()
            tmem_alloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        if warp_idx < self.epilogue_warp_indices[0]:
            if const_expr(self.num_regs_softmax > self.num_regs_per_thread):
                cute.arch.setmaxregister_increase(self.num_regs_softmax)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)
            tStS_layout = self.tmem_acc_layout(self.tile_n)
            tStS0 = cute.make_tensor(tmem_ptr + self.tmem_offset_S, tStS_layout)
            tStS1 = cute.make_tensor(tmem_ptr + self.tmem_offset_S + self.tile_n // 2, tStS_layout)
            self.softmax_loop(
                softmax_scale_log2,
                sRowMax,
                sRowSum,
                sScale,
                sX,
                sP,
                tStS0,
                tStS1,
                pipeline_S,
                pipeline_P,
                pipeline_sm_stats,
                block_info,
                SeqlenInfoCls,
                tile_scheduler=tile_scheduler,
                aux_data=aux_data,
            )
            tmem_alloc_barrier.arrive()

        if warp_idx >= self.epilogue_warp_indices[0] and warp_idx < self.load_warp_id:
            if const_expr(self.num_regs_epilogue < self.num_regs_per_thread):
                cute.arch.setmaxregister_decrease(self.num_regs_epilogue)
            elif const_expr(self.num_regs_epilogue > self.num_regs_per_thread):
                cute.arch.setmaxregister_increase(self.num_regs_epilogue)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)
            tOtO_layout = self.tmem_acc_layout(self.hdimv_split)
            tOtO0 = cute.make_tensor(tmem_ptr + self.tmem_offset_O0, tOtO_layout)
            tOtO1 = cute.make_tensor(tmem_ptr + self.tmem_offset_O1, tOtO_layout)
            self.correction_loop(
                softmax_scale_log2,
                mO,
                mLSE,
                sRowMax,
                sRowSum,
                sScale,
                tOtO0,
                tOtO1,
                pipeline_O0,
                pipeline_O1,
                pipeline_sm_stats,
                tiled_copy_O_r2g,
                block_info,
                SeqlenInfoCls,
                tile_scheduler=tile_scheduler,
                learnable_sink=learnable_sink,
            )
            tmem_alloc_barrier.arrive()

    @cute.jit
    def _hd512_blocks(
        self, block_info: BlockInfo, seqlen: SeqlenInfoQK, m_block: Int32, split_idx: Int32
    ):
        n_block_min, n_block_max = block_info.get_n_block_min_max(
            seqlen, m_block, split_idx=split_idx
        )
        has_work = block_info.has_kv_work(n_block_min, n_block_max)
        num_n_blocks = cutlass.max(n_block_max - n_block_min, 1)
        n_block_first = cutlass.max(n_block_max - 1, 0)
        return n_block_first, num_n_blocks, has_work

    @cute.jit
    def load_tma(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mV_gmem: Optional[cute.Tensor],
        tensormap_workspace: Optional[cute.Tensor],
        mPageTable: Optional[cute.Tensor],
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K: cute.CopyAtom,
        tma_atom_V: cute.CopyAtom,
        tiled_mma_64: cute.TiledMma,
        sKp: cute.Tensor,
        sVp: cute.Tensor,
        pipeline_K: pipeline.PipelineTmaUmma,
        pipeline_V: pipeline.PipelineTmaUmma,
        mbar_K_part: cute.Pointer,
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        tile_scheduler: TileSchedulerProtocol,
    ):
        Producer = pipeline.PipelineUserType.Producer
        k_state = pipeline.make_pipeline_state(Producer, stages=self.num_stages_K)
        v_state = pipeline.make_pipeline_state(Producer, stages=self.num_stages_V)
        thr_mma = tiled_mma_64.get_slice(0)
        part_cols = self.hdimv // self.num_kv_parts

        tensormap_manager = None
        tensormap_V_gmem = None
        v_desc_ptr = None
        if const_expr(self.ragged_tma_V):
            tensormap_manager, tensormap_V_gmem, v_desc_ptr = cta_tensormap_slot(
                tensormap_workspace
            )
            tensormap_manager.init_tensormap_from_atom(
                tma_atom_V, tensormap_V_gmem, self.load_warp_id
            )
            tensormap_manager.fence_tensormap_initialization()
        v_desc_batch_idx = Int32(-1)
        v_desc_acquire = Int32(0)

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = self._tile_coords(
                work_tile.tile_idx, SeqlenInfoCls.keywords["mCuSeqlensQ"]
            )
            seqlen = SeqlenInfoCls(batch_idx)
            n_block_first, num_n_blocks, has_work = self._hd512_blocks(
                block_info, seqlen, m_block, split_idx
            )
            if has_work:
                if const_expr(self.ragged_tma_V) and batch_idx != v_desc_batch_idx:
                    v_desc_batch_idx = batch_idx
                    v_desc_acquire = Int32(1)
                    v_rows_end = (
                        seqlen.offset_k + seqlen.seqlen_k
                        if const_expr(seqlen.has_cu_seqlens_k)
                        else seqlen.seqlen_k
                    )
                    tensormap_manager.update_tensormap(
                        (bound_rows(mV_gmem, v_rows_end, mode=0),),
                        (tma_atom_V,),
                        (tensormap_V_gmem,),
                        self.load_warp_id,
                        (None,),
                    )
                kv_head_idx = (
                    head_idx if const_expr(self.pack_gqa) else head_idx // self.qhead_per_kvhead
                )
                mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
                gQ = cute.local_tile(mQ_cur, (self.cta_tile_m, part_cols), (m_block, None))
                tQsQ, tQgQ = cpasync.tma_partition(
                    tma_atom_Q,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sKp, 0, 3),
                    cute.group_modes(thr_mma.partition_B(gQ), 0, 3),
                )

                if const_expr(mPageTable is None):
                    mK_cur = seqlen.offset_batch_K(mK, batch_idx, dim=3)[None, None, kv_head_idx]
                    mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, kv_head_idx]
                    gK = cute.local_tile(mK_cur, (self.tile_n, part_cols), (None, None))
                    gV = cute.local_tile(mV_cur, (self.tile_n, part_cols), (None, None))
                else:
                    gK = cute.local_tile(
                        mK[None, None, kv_head_idx, None],
                        (self.tile_n, part_cols),
                        (None, None, None),
                    )
                    gV = cute.local_tile(
                        mV[None, None, kv_head_idx, None],
                        (self.tile_n, part_cols),
                        (None, None, None),
                    )

                tKsK, tKgK = cpasync.tma_partition(
                    tma_atom_K,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sKp, 0, 3),
                    cute.group_modes(thr_mma.partition_B(gK), 0, 3),
                )
                tVsV, tVgV = cpasync.tma_partition(
                    tma_atom_V,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sVp, 0, 3),
                    cute.group_modes(thr_mma.partition_B(gV), 0, 3),
                )

                # ==== Q pseudo-block via sK ====
                stage_q = k_state.index
                pipeline_K.producer_acquire(k_state)
                full_bar_q = pipeline_K.producer_get_barrier(k_state)
                for p in cutlass.range_constexpr(self.num_kv_parts):
                    bar = full_bar_q
                    if const_expr(p < self.num_k_part_mbars):
                        bar = mbar_K_part + (p * self.num_stages_K + stage_q)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(bar, self.tx_part)
                    cute.copy(
                        tma_atom_Q,
                        tQgQ[None, p],
                        tQsQ[None, stage_q * self.num_kv_parts + p],
                        tma_bar_ptr=bar,
                    )
                k_state.advance()

                # ==== K & V blocks, descending ====
                if const_expr(mPageTable is not None):
                    page_blocks = mK.shape[0] // self.tile_n
                for i in cutlass.range(num_n_blocks, unroll=1):
                    n_block = n_block_first - i
                    if const_expr(mPageTable is not None):
                        page = mPageTable[batch_idx, n_block // page_blocks]
                        sub = n_block % page_blocks

                    # K block (4 parts: 0..2 on part-mbars, 3 on pipeline_K)
                    stage_k = k_state.index
                    pipeline_K.producer_acquire(k_state)
                    full_bar_k = pipeline_K.producer_get_barrier(k_state)
                    for p in cutlass.range_constexpr(self.num_kv_parts):
                        bar = full_bar_k
                        if const_expr(p < self.num_k_part_mbars):
                            bar = mbar_K_part + (p * self.num_stages_K + stage_k)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(bar, self.tx_part)
                        src_k = (
                            tKgK[None, n_block, p]
                            if const_expr(mPageTable is None)
                            else tKgK[None, sub, p, page]
                        )
                        cute.copy(
                            tma_atom_K,
                            src_k,
                            tKsK[None, stage_k * self.num_kv_parts + p],
                            tma_bar_ptr=bar,
                        )
                    k_state.advance()

                    # V block (all 4 parts onto pipeline_V full barrier)
                    if const_expr(self.ragged_tma_V) and v_desc_acquire == 1:
                        acquire_tensormap(tensormap_manager, tensormap_V_gmem)
                        v_desc_acquire = Int32(0)
                    stage_v = v_state.index
                    pipeline_V.producer_acquire(v_state)
                    full_bar_v = pipeline_V.producer_get_barrier(v_state)
                    desc_kwargs = {"tma_desc_ptr": v_desc_ptr} if const_expr(self.ragged_tma_V) else {}
                    for p in cutlass.range_constexpr(self.num_kv_parts):
                        src_v = (
                            tVgV[None, n_block, p]
                            if const_expr(mPageTable is None)
                            else tVgV[None, sub, p, page]
                        )
                        cute.copy(
                            tma_atom_V,
                            src_v,
                            tVsV[None, stage_v * self.num_kv_parts + p],
                            tma_bar_ptr=full_bar_v,
                            **desc_kwargs,
                        )
                    v_state.advance()

            work_tile = tile_scheduler.advance_to_next_work()

        pipeline_K.producer_tail(k_state)
        pipeline_V.producer_tail(v_state)

    @cute.jit
    def load_paged_cpasync(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mPageTable: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        pipeline_K: pipeline.PipelineAsyncUmma,
        pipeline_V: pipeline.PipelineAsyncUmma,
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        tile_scheduler: TileSchedulerProtocol,
    ):
        tidx = cute.arch.thread_idx()[0] % self.num_cpasync_load_threads
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % (
            self.num_cpasync_load_threads // 32
        )
        Producer = pipeline.PipelineUserType.Producer
        k_state = pipeline.make_pipeline_state(Producer, stages=self.num_stages_K)
        v_state = pipeline.make_pipeline_state(Producer, stages=self.num_stages_V)

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = self._tile_coords(
                work_tile.tile_idx, SeqlenInfoCls.keywords["mCuSeqlensQ"]
            )
            kv_head_idx = (
                head_idx if const_expr(self.pack_gqa) else head_idx // self.qhead_per_kvhead
            )
            seqlen = SeqlenInfoCls(batch_idx)
            n_block_first, num_n_blocks, has_work = self._hd512_blocks(
                block_info, seqlen, m_block, split_idx
            )
            if has_work:
                gather = CpasyncGatherKVManagerH64.create(
                    None,
                    tidx,
                    warp_idx,
                    seqlen.seqlen_k,
                    self.tile_n,
                    64,
                    self.hdimv,
                    self.num_cpasync_load_threads,
                    mV.element_type,
                    disable_bitmask=True,
                    page_size_divmod=FastDivmodDivisorV2(mK.shape[0]),
                    mPageTable=mPageTable[batch_idx, None],
                )
                mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
                gQ = cute.local_tile(mQ_cur, (self.cta_tile_m, self.hdimv), (m_block, 0))
                seqlen_q_packed = seqlen.seqlen_q * (
                    self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1
                )
                num_valid_q = cutlass.min(
                    Int32(self.cta_tile_m), seqlen_q_packed - m_block * self.cta_tile_m
                )
                mK_cur = mK[None, None, kv_head_idx, None]
                mV_cur = mV[None, None, kv_head_idx, None]

                # Q pseudo-block via sK
                stage_q = k_state.index
                pipeline_K.producer_acquire(k_state)
                gather.load_X(
                    gQ,
                    sK[None, None, None, stage_q],
                    "V",
                    0,
                    identity_rows=True,
                    num_valid_rows=num_valid_q,
                )
                cute.arch.cp_async_commit_group()
                pipeline_K.sync_object_full.arrive_cp_async_mbarrier(stage_q)
                k_state.advance()

                # K & V blocks, descending, double-buffered page-table index prefetch
                n_block = Int32(n_block_first)
                gather.load_index_paged(n_block, 0)
                gather.load_index_paged(cutlass.max(n_block - 1, 0), 1)
                for _ in cutlass.range(num_n_blocks // 2, unroll=1):
                    for buf in cutlass.range_constexpr(2):
                        stage_k = k_state.index
                        pipeline_K.producer_acquire(k_state)
                        gather.load_X(
                            mK_cur,
                            sK[None, None, None, stage_k],
                            "V",
                            buf,
                            num_valid_rows=seqlen.seqlen_k - n_block * self.tile_n,
                        )
                        cute.arch.cp_async_commit_group()
                        pipeline_K.sync_object_full.arrive_cp_async_mbarrier(stage_k)
                        k_state.advance()

                        stage_v = v_state.index
                        pipeline_V.producer_acquire(v_state)
                        gather.load_X(
                            mV_cur,
                            sV[None, None, None, stage_v],
                            "V",
                            buf,
                            num_valid_rows=seqlen.seqlen_k - n_block * self.tile_n,
                        )
                        cute.arch.cp_async_commit_group()
                        pipeline_V.sync_object_full.arrive_cp_async_mbarrier(stage_v)
                        v_state.advance()

                        gather.load_index_paged(cutlass.max(n_block - 2, 0), buf)
                        n_block -= 1
                if num_n_blocks % 2 == 1:
                    stage_k = k_state.index
                    pipeline_K.producer_acquire(k_state)
                    gather.load_X(
                        mK_cur,
                        sK[None, None, None, stage_k],
                        "V",
                        0,
                        num_valid_rows=seqlen.seqlen_k - n_block * self.tile_n,
                    )
                    cute.arch.cp_async_commit_group()
                    pipeline_K.sync_object_full.arrive_cp_async_mbarrier(stage_k)
                    k_state.advance()

                    stage_v = v_state.index
                    pipeline_V.producer_acquire(v_state)
                    gather.load_X(
                        mV_cur,
                        sV[None, None, None, stage_v],
                        "V",
                        0,
                        num_valid_rows=seqlen.seqlen_k - n_block * self.tile_n,
                    )
                    cute.arch.cp_async_commit_group()
                    pipeline_V.sync_object_full.arrive_cp_async_mbarrier(stage_v)
                    v_state.advance()

            work_tile = tile_scheduler.advance_to_next_work()

        pipeline_K.producer_tail(k_state)
        pipeline_V.producer_tail(v_state)

    @cute.jit
    def mma(
        self,
        sKd: cute.Tensor,
        sVt0: cute.Tensor,
        sVt1: cute.Tensor,
        sP: cute.Tensor,
        tmem_ptr: cute.Pointer,
        tiled_mma_Sd: cute.TiledMma,
        tiled_mma_PV: cute.TiledMma,
        pipeline_K: pipeline.PipelineAsync,
        pipeline_V: pipeline.PipelineAsync,
        mbar_K_part: cute.Pointer,
        mbar_utccp: cute.Pointer,
        pipeline_S: pipeline.PipelineAsync,
        pipeline_P: pipeline.PipelineAsync,
        pipeline_O0: pipeline.PipelineAsync,
        pipeline_O1: pipeline.PipelineAsync,
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        tile_scheduler: TileSchedulerProtocol,
    ):
        tmem_base = tmem_ptr.toint()
        tSrKd = tiled_mma_Sd.make_fragment_B(sKd)
        tOrP = tiled_mma_PV.make_fragment_A(sP)
        tOrVt0 = tiled_mma_PV.make_fragment_B(sVt0)
        tOrVt1 = tiled_mma_PV.make_fragment_B(sVt1)

        gemm_ts = fa_sm100_utils.gemm_ws_ts_ptx_partial
        gemm_ws = fa_sm100_utils.gemm_ws_ptx_partial
        utccp = fa_sm100_utils.utccp_128x256b_ptx
        acc_S = Int32(tmem_base + self.tmem_offset_S)
        a_Q = Int32(tmem_base + self.tmem_offset_Q)
        gemm_Sd = partial(gemm_ts, tiled_mma_Sd.op, acc_S, a_Q)
        gemm_PV0 = partial(gemm_ws, tiled_mma_PV.op, Int32(tmem_base + self.tmem_offset_O0))
        gemm_PV1 = partial(gemm_ws, tiled_mma_PV.op, Int32(tmem_base + self.tmem_offset_O1))

        mma_S = partial(self.mma_S, gemm_Sd, tSrKd, sKd, pipeline_K, mbar_K_part, pipeline_S)
        mma_PV = partial(
            self.mma_PV,
            gemm_PV0,
            gemm_PV1,
            tOrP,
            sP,
            tOrVt0,
            sVt0,
            tOrVt1,
            sVt1,
            pipeline_V,
            pipeline_P,
            pipeline_O0,
            pipeline_O1,
        )

        Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
        k_state = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_K)
        v_state = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_V)
        producer_state_S = pipeline.make_pipeline_state(Producer, stages=self.num_stages_S)
        consumer_state_P = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_P)
        producer_state_O0 = pipeline.make_pipeline_state(Producer, stages=self.num_stages_Oi)
        producer_state_O1 = pipeline.make_pipeline_state(Producer, stages=self.num_stages_Oi)
        utccp_phase = Int32(0)

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = self._tile_coords(
                work_tile.tile_idx, SeqlenInfoCls.keywords["mCuSeqlensQ"]
            )
            seqlen = SeqlenInfoCls(batch_idx)
            _, num_n_blocks, has_work = self._hd512_blocks(block_info, seqlen, m_block, split_idx)
            if has_work:
                # ---- Q -> TMEM from sK pseudo-block ----
                stage_q = k_state.index
                if const_expr(self.use_cpasync_kv):
                    pipeline_K.consumer_wait(k_state)
                    cute.arch.fence_view_async_shared()
                    fa_sm100_utils.tcgen05_fence_after_thread_sync()
                    utccp(a_Q, tSrKd[None, None, None, stage_q], sKd[None, None, None, stage_q])
                else:
                    for p in cutlass.range_constexpr(self.num_kv_parts):
                        if const_expr(p < self.num_k_part_mbars):
                            cute.arch.mbarrier_wait(
                                mbar_K_part + (p * self.num_stages_K + stage_q), phase=k_state.phase
                            )
                        else:
                            pipeline_K.consumer_wait(k_state)
                        fa_sm100_utils.tcgen05_fence_after_thread_sync()
                        utccp(
                            a_Q,
                            tSrKd[None, None, None, stage_q],
                            sKd[None, None, None, stage_q],
                            k_range=(p * self.k_per_part, (p + 1) * self.k_per_part),
                        )
                pipeline_K.consumer_release(k_state)
                k_state.advance()
                with cute.arch.elect_one():
                    tcgen05.commit(mbar_utccp)
                cute.arch.mbarrier_wait(mbar_utccp, phase=utccp_phase)
                utccp_phase ^= 1
                fa_sm100_utils.tcgen05_fence_after_thread_sync()

                # S(0); then S(n) before PV(n-1); PV(N-1) last.
                k_state, producer_state_S = mma_S(k_state, producer_state_S)
                if num_n_blocks > 1:
                    k_state, producer_state_S = mma_S(k_state, producer_state_S)
                    v_state, consumer_state_P, producer_state_O0, producer_state_O1 = mma_PV(
                        v_state, consumer_state_P, producer_state_O0, producer_state_O1, True
                    )
                    for _ in cutlass.range(num_n_blocks - 2, unroll=1):
                        k_state, producer_state_S = mma_S(k_state, producer_state_S)
                        v_state, consumer_state_P, producer_state_O0, producer_state_O1 = mma_PV(
                            v_state, consumer_state_P, producer_state_O0, producer_state_O1, False
                        )
                    v_state, consumer_state_P, producer_state_O0, producer_state_O1 = mma_PV(
                        v_state, consumer_state_P, producer_state_O0, producer_state_O1, False
                    )
                else:
                    v_state, consumer_state_P, producer_state_O0, producer_state_O1 = mma_PV(
                        v_state, consumer_state_P, producer_state_O0, producer_state_O1, True
                    )

            work_tile = tile_scheduler.advance_to_next_work()

        pipeline_S.producer_tail(producer_state_S)
        pipeline_O0.producer_tail(producer_state_O0)
        pipeline_O1.producer_tail(producer_state_O1)

    @cute.jit
    def mma_S(
        self,
        gemm_Sd,
        tSrKd: cute.Tensor,
        sKd: cute.Tensor,
        pipeline_K: pipeline.PipelineAsync,
        mbar_K_part: cute.Pointer,
        pipeline_S: pipeline.PipelineAsync,
        k_state: pipeline.PipelineState,
        s_state: pipeline.PipelineState,
    ):
        pipeline_S.producer_acquire(s_state)
        stage = k_state.index
        if const_expr(self.use_cpasync_kv):
            pipeline_K.consumer_wait(k_state)
            cute.arch.fence_view_async_shared()
            fa_sm100_utils.tcgen05_fence_after_thread_sync()
            gemm_Sd(
                tCrB=tSrKd[None, None, None, stage],
                sB=sKd[None, None, None, stage],
                zero_init=True,
            )
        else:
            for p in cutlass.range_constexpr(self.num_kv_parts):
                if const_expr(p < self.num_k_part_mbars):
                    cute.arch.mbarrier_wait(
                        mbar_K_part + (p * self.num_stages_K + stage), phase=k_state.phase
                    )
                else:
                    pipeline_K.consumer_wait(k_state)
                gemm_Sd(
                    tCrB=tSrKd[None, None, None, stage],
                    sB=sKd[None, None, None, stage],
                    zero_init=p == 0,
                    k_range=(p * self.k_per_part, (p + 1) * self.k_per_part),
                )
        # Release K stage immediately after S finishes (separate from V!)
        pipeline_K.consumer_release(k_state)
        k_state.advance()
        pipeline_S.producer_commit(s_state)
        s_state.advance()
        return k_state, s_state

    @cute.jit
    def mma_PV(
        self,
        gemm_PV0,
        gemm_PV1,
        tOrP: cute.Tensor,
        sP: cute.Tensor,
        tOrVt0: cute.Tensor,
        sVt0: cute.Tensor,
        tOrVt1: cute.Tensor,
        sVt1: cute.Tensor,
        pipeline_V: pipeline.PipelineAsync,
        pipeline_P: pipeline.PipelineAsync,
        pipeline_O0: pipeline.PipelineAsync,
        pipeline_O1: pipeline.PipelineAsync,
        v_state: pipeline.PipelineState,
        p_state: pipeline.PipelineState,
        o0_state: pipeline.PipelineState,
        o1_state: pipeline.PipelineState,
        zero_init: cutlass.Constexpr[bool],
    ):
        pipeline_P.consumer_wait(p_state)
        pipeline_V.consumer_wait(v_state)
        if const_expr(self.use_cpasync_kv):
            cute.arch.fence_view_async_shared()
        fa_sm100_utils.tcgen05_fence_after_thread_sync()
        stage = v_state.index
        pipeline_O0.producer_acquire(o0_state)
        gemm_PV0(
            tCrA=tOrP,
            tCrB=tOrVt0[None, None, None, stage],
            sA=sP,
            sB=sVt0[None, None, None, stage],
            zero_init=zero_init,
        )
        pipeline_O0.producer_commit(o0_state)
        o0_state.advance()
        pipeline_O1.producer_acquire(o1_state)
        gemm_PV1(
            tCrA=tOrP,
            tCrB=tOrVt1[None, None, None, stage],
            sA=sP,
            sB=sVt1[None, None, None, stage],
            zero_init=zero_init,
        )
        pipeline_O1.producer_commit(o1_state)
        o1_state.advance()
        pipeline_V.consumer_release(v_state)
        v_state.advance()
        pipeline_P.consumer_release(p_state)
        p_state.advance()
        return v_state, p_state, o0_state, o1_state

    @cute.jit
    def softmax_loop(
        self,
        softmax_scale_log2: Float32,
        sRowMax: cute.Tensor,
        sRowSum: cute.Tensor,
        sScale: cute.Tensor,
        sX: cute.Tensor,
        sP: cute.Tensor,
        tStS0: cute.Tensor,
        tStS1: cute.Tensor,
        pipeline_S: pipeline.PipelineAsync,
        pipeline_P: pipeline.PipelineAsync,
        pipeline_sm_stats: pipeline.PipelineAsync,
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        tile_scheduler: TileSchedulerProtocol,
        aux_data: AuxData = AuxData(),
    ):
        tidx = cute.arch.thread_idx()[0] % self.num_softmax_threads
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % (
            self.num_softmax_threads // 32
        )
        row_in_tile = tidx % self.cta_tile_m

        tSAcc0 = tStS0[(None, None), 0, 0]
        tSAcc1 = tStS1[(None, None), 0, 0]
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.dtype_acc
        )
        tmem_load_tiled = tcgen05.make_tmem_copy(tmem_load_atom, tSAcc0)
        tmem_load_thr = tmem_load_tiled.get_slice(tidx)
        tStS0_t2r = tmem_load_thr.partition_S(tSAcc0)
        tStS1_t2r = tmem_load_thr.partition_S(tSAcc1)
        tScS_t2r = tmem_load_thr.partition_D(cute.make_identity_tensor(tSAcc0.shape))
        tSrS_t2r = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
        tSrS_A = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
        tSrS_B = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)

        smem_store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.dtype_P, num_bits_per_copy=128
        )
        smem_store_thr = cute.make_tiled_copy_D(smem_store_atom, tmem_load_tiled).get_slice(tidx)
        sP_smem_view = smem_store_thr.partition_D(
            cute.composition(sP, cute.make_ordered_layout(self.tile_P, order=(0, 1)))
        )

        Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
        consumer_state_S = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_S)
        producer_state_P = pipeline.make_pipeline_state(Producer, stages=self.num_stages_P)
        producer_state_sm_stats = pipeline.make_pipeline_state(
            Producer, stages=self.num_stages_sm_stats
        )

        pair_bar = Int32(self.pair_barrier_id0 + warp_idx % 2)
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = self._tile_coords(
                work_tile.tile_idx, SeqlenInfoCls.keywords["mCuSeqlensQ"]
            )
            seqlen = SeqlenInfoCls(batch_idx)
            n_block_first, num_n_blocks, has_work = self._hd512_blocks(
                block_info, seqlen, m_block, split_idx
            )
            if has_work:
                # Per-row key limit (supports multi-token tiles under both pack_gqa and unpacked!)
                q_row = m_block * self.cta_tile_m + row_in_tile
                q_idx = q_row // self.qhead_per_kvhead if const_expr(self.pack_gqa) else q_row
                key_limit = seqlen.seqlen_k
                if const_expr(self.is_causal):
                    key_limit = cutlass.min(
                        key_limit, q_idx + 1 + seqlen.seqlen_k - seqlen.seqlen_q
                    )
                if const_expr(self.mask_mod is not None):
                    logical_head = (
                        head_idx * self.qhead_per_kvhead + (q_row % self.qhead_per_kvhead)
                        if const_expr(self.pack_gqa)
                        else head_idx
                    )
                    q_idx_safe = (
                        cutlass.min(q_idx, seqlen.seqlen_q - 1)
                        if const_expr(aux_data.tensors is not None)
                        else q_idx
                    )
                    batch_ssa = scalar_to_ssa(batch_idx, Int32)
                    head_ssa = scalar_to_ssa(logical_head, Int32)
                    q_ssa = scalar_to_ssa(q_idx_safe, Int32)
                else:
                    batch_ssa = None
                    head_ssa = None
                    q_ssa = None
                softmax = SoftmaxSm100.create(
                    softmax_scale_log2,
                    rescale_threshold=self.rescale_threshold,
                    max_offset=self.max_offset,
                )
                softmax.reset()
                softmax_step_fn = partial(
                    self.softmax_step,
                    softmax,
                    sRowMax,
                    sScale,
                    sX,
                    tStS0_t2r,
                    tStS1_t2r,
                    tSrS_t2r,
                    tSrS_A,
                    tSrS_B,
                    sP_smem_view,
                    tmem_load_thr,
                    smem_store_thr,
                    pipeline_S,
                    pipeline_P,
                    pipeline_sm_stats,
                    tidx,
                    warp_idx,
                    key_limit=key_limit,
                    seqlen=seqlen,
                    q_idx=q_idx,
                    batch_ssa=batch_ssa,
                    head_ssa=head_ssa,
                    q_ssa=q_ssa,
                    aux_data=aux_data,
                )
                states = (consumer_state_S, producer_state_P, producer_state_sm_stats)
                n_block = Int32(n_block_first)
                states = softmax_step_fn(*states, 0, True, n_block=n_block)
                for _ in cutlass.range((num_n_blocks - 1) // 2, unroll=1):
                    for parity in cutlass.range_constexpr(2):
                        n_block -= 1
                        states = softmax_step_fn(*states, 1 - parity, False, n_block=n_block)
                if (num_n_blocks - 1) % 2 == 1:
                    n_block -= 1
                    states = softmax_step_fn(*states, 1, False, n_block=n_block)
                consumer_state_S, producer_state_P, producer_state_sm_stats = states

                pair_barrier_sync(pair_bar, 2 * cute.arch.WARP_SIZE)
                sRowSum[row_in_tile, warp_idx // self.threads_per_row] = softmax.row_sum[0]
                if tidx < self.cta_tile_m:
                    sRowMax[tidx, 0] = softmax.row_max[0]
                self.sm_stats_barrier_full.arrive()

            work_tile = tile_scheduler.advance_to_next_work()
            if has_work:
                self.sm_stats_barrier_empty.arrive_and_wait()

        pipeline_P.producer_tail(producer_state_P)
        pipeline_sm_stats.producer_tail(producer_state_sm_stats)

    @cute.jit
    def softmax_step(
        self,
        softmax: SoftmaxSm100,
        sRowMax: cute.Tensor,
        sScale: cute.Tensor,
        sX: cute.Tensor,
        tStS0_t2r: cute.Tensor,
        tStS1_t2r: cute.Tensor,
        tSrS_t2r: cute.Tensor,
        tSrS_A: cute.Tensor,
        tSrS_B: cute.Tensor,
        sP_smem_view: cute.Tensor,
        tmem_load_thr,
        smem_store_thr,
        pipeline_S: pipeline.PipelineAsync,
        pipeline_P: pipeline.PipelineAsync,
        pipeline_sm_stats: pipeline.PipelineAsync,
        tidx: Int32,
        warp_idx: Int32,
        consumer_state_S: pipeline.PipelineState,
        producer_state_P: pipeline.PipelineState,
        producer_state_sm_stats: pipeline.PipelineState,
        parity: cutlass.Constexpr[int],
        is_first: cutlass.Constexpr[bool],
        n_block: Int32,
        key_limit: Int32,
        seqlen=None,
        q_idx: Int32 = Int32(0),
        batch_ssa=None,
        head_ssa=None,
        q_ssa=None,
        aux_data: AuxData = AuxData(),
    ):
        row = tidx % self.cta_tile_m
        half = warp_idx // self.threads_per_row
        tSrP = cute.make_rmem_tensor(tSrS_t2r.shape, self.dtype_P)
        rP_smem_view = smem_store_thr.retile(tSrP)
        num_valid = key_limit - n_block * self.tile_n - (self.tile_n // 2) * half

        pipeline_sm_stats.producer_acquire(producer_state_sm_stats)
        pipeline_S.consumer_wait(consumer_state_S)
        cute.copy(tmem_load_thr, tStS0_t2r, tSrS_A)
        cute.copy(tmem_load_thr, tStS1_t2r, tSrS_B)
        cute.arch.fence_view_async_tmem_load()
        pipeline_S.consumer_release(consumer_state_S)

        partner = tidx ^ self.cta_tile_m
        keep_lo = half == 0
        pair_bar = Int32(self.pair_barrier_id0 + warp_idx % 2)
        for j in cutlass.range_constexpr(cute.size(tSrS_A)):
            sX[partner, j] = tSrS_B[j] if keep_lo else tSrS_A[j]
        pair_barrier_sync(pair_bar, 2 * cute.arch.WARP_SIZE)
        for j in cutlass.range_constexpr(cute.size(tSrS_A)):
            mine = tSrS_A[j] if keep_lo else tSrS_B[j]
            tSrS_t2r[j] = mine + sX[tidx, j]

        if const_expr(self.mask_mod is not None):
            kv_base = n_block * self.tile_n + (self.tile_n // 2) * half
            q_in_bounds = q_idx < seqlen.seqlen_q
            for j in cutlass.range_constexpr(cute.size(tSrS_t2r)):
                kv_idx = kv_base + j
                kv_idx_safe = (
                    cutlass.min(kv_idx, seqlen.seqlen_k - 1)
                    if const_expr(aux_data.tensors is not None)
                    else kv_idx
                )
                keep = mask_mod_keep(
                    self.mask_mod,
                    self.mask_mod_vec_size,
                    batch_ssa,
                    head_ssa,
                    q_ssa,
                    kv_idx_safe,
                    seqlen.seqlen_k,
                    seqlen,
                    aux_data,
                )
                tSrS_t2r[j] = (
                    tSrS_t2r[j] if (keep and q_in_bounds and kv_idx < seqlen.seqlen_k) else -Float32.inf
                )
        elif num_valid < self.tile_n // 2:
            for j in cutlass.range_constexpr(cute.size(tSrS_t2r)):
                tSrS_t2r[j] = tSrS_t2r[j] if j < num_valid else -Float32.inf

        row_max = softmax.compute_row_max_local(tSrS_t2r.load(), is_first)
        xcol = self.threads_per_row * parity
        sRowMax[row, xcol + half] = row_max
        pair_barrier_sync(pair_bar, 2 * cute.arch.WARP_SIZE)
        row_max = max(sRowMax[row, xcol], sRowMax[row, xcol + 1])
        row_max, acc_scale = softmax.update_row_max_from_local(row_max, is_first)

        if warp_idx < self.threads_per_row:
            sScale[row, producer_state_sm_stats.index] = acc_scale
        pipeline_sm_stats.producer_commit(producer_state_sm_stats)

        softmax.scale_subtract_rowmax(tSrS_t2r, row_max)
        softmax.apply_exp2_convert(tSrS_t2r, tSrP)
        pipeline_P.producer_acquire(producer_state_P)
        cute.copy(smem_store_thr, rP_smem_view, sP_smem_view)
        cute.arch.fence_view_async_shared()
        pipeline_P.producer_commit(producer_state_P)

        consumer_state_S.advance()
        producer_state_P.advance()
        producer_state_sm_stats.advance()
        softmax.update_row_sum(tSrS_t2r.load(), acc_scale, is_first)
        return consumer_state_S, producer_state_P, producer_state_sm_stats

    @cute.jit
    def correction_loop(
        self,
        softmax_scale_log2: Float32,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        sRowMax: cute.Tensor,
        sRowSum: cute.Tensor,
        sScale: cute.Tensor,
        tOtO0: cute.Tensor,
        tOtO1: cute.Tensor,
        pipeline_O0: pipeline.PipelineAsync,
        pipeline_O1: pipeline.PipelineAsync,
        pipeline_sm_stats: pipeline.PipelineAsync,
        tiled_copy_O_r2g: cute.TiledCopy,
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        tile_scheduler: TileSchedulerProtocol,
        learnable_sink: Optional[cute.Tensor] = None,
    ):
        tidx = cute.arch.thread_idx()[0] % self.num_epilogue_threads

        tOtOs = [tOtO0[(None, None), 0, 0], tOtO1[(None, None), 0, 0]]
        corr_tile_size = math.gcd(32, self.tmem_cols_Oi)
        tmem_load_atom_O = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr_tile_size)), self.dtype_acc
        )
        tmem_store_atom_O = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr_tile_size)), self.dtype_acc
        )
        thr_tmem_load_O = tcgen05.make_tmem_copy(tmem_load_atom_O, tOtOs[0]).get_slice(tidx)
        thr_tmem_store_O = tcgen05.make_tmem_copy(tmem_store_atom_O, tOtOs[0]).get_slice(tidx)
        tOtOs_t2r = [thr_tmem_load_O.partition_S(tOtOs[s]) for s in range(self.num_hdimv_splits)]
        tOtOs_r2t = [thr_tmem_store_O.partition_D(tOtOs[s]) for s in range(self.num_hdimv_splits)]

        cOi = cute.make_identity_tensor((self.cta_tile_m, self.hdimv_split))
        thr_tiled_copy_O_r2g = tiled_copy_O_r2g.get_slice(tidx)
        tOicOi = thr_tiled_copy_O_r2g.partition_S(cOi)
        tOicOi_t2r = thr_tmem_load_O.partition_D(tOicOi[(None, None), 0, 0])

        pipelines_O = [pipeline_O0, pipeline_O1]
        Consumer = pipeline.PipelineUserType.Consumer
        consumer_state_O0 = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_Oi)
        consumer_state_O1 = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_Oi)
        consumer_state_sm_stats = pipeline.make_pipeline_state(
            Consumer, stages=self.num_stages_sm_stats
        )
        do_correction_rescale = partial(
            self.correction_rescale, thr_tmem_load_O, thr_tmem_store_O, tOicOi_t2r
        )

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = self._tile_coords(
                work_tile.tile_idx, SeqlenInfoCls.keywords["mCuSeqlensQ"]
            )
            seqlen = SeqlenInfoCls(batch_idx)
            _, num_n_blocks, has_work = self._hd512_blocks(block_info, seqlen, m_block, split_idx)
            if has_work:
                consumer_states_O = [consumer_state_O0, consumer_state_O1]

                pipeline_sm_stats.consumer_wait(consumer_state_sm_stats)
                pipeline_sm_stats.consumer_release(consumer_state_sm_stats)
                consumer_state_sm_stats.advance()
                for _ in cutlass.range(num_n_blocks - 1, unroll=1):
                    pipeline_sm_stats.consumer_wait(consumer_state_sm_stats)
                    scale = sScale[tidx % self.cta_tile_m, consumer_state_sm_stats.index]
                    should_rescale = cute.arch.vote_ballot_sync(scale < 1.0) != 0
                    pipeline_sm_stats.consumer_release(consumer_state_sm_stats)
                    consumer_state_sm_stats.advance()
                    for split in cutlass.range_constexpr(self.num_hdimv_splits):
                        consumer_state_Oi = consumer_states_O[split]
                        pipelines_O[split].consumer_wait(consumer_state_Oi)
                        if should_rescale:
                            do_correction_rescale(tOtOs_t2r[split], tOtOs_r2t[split], scale)
                        pipelines_O[split].consumer_release(consumer_state_Oi)
                        consumer_state_Oi.advance()
                        consumer_states_O[split] = consumer_state_Oi

                mO_batch = seqlen.offset_batch_Q(mO, batch_idx, dim=3)
                mO_cur = (
                    mO_batch[None, None, head_idx]
                    if const_expr(not self.is_split_kv)
                    else mO_batch[None, None, head_idx, split_idx]
                )
                tOgO = thr_tiled_copy_O_r2g.partition_D(
                    cute.local_tile(mO_cur, (self.cta_tile_m, self.hdimv_split), (m_block, None))
                )

                self.sm_stats_barrier_full.arrive_and_wait()
                row_sum = sRowSum[tidx % self.cta_tile_m, 0] + sRowSum[tidx % self.cta_tile_m, 1]
                row_max_log2 = sRowMax[tidx % self.cta_tile_m, 0] * softmax_scale_log2
                # A fully masked row (before the sink is added) has O = 0, even if the V rows that
                # were loaded hold NaN. A NaN row sum comes from NaN inputs: O must stay NaN.
                zero_O = row_sum == 0.0
                output_correction = Float32(1.0)
                if const_expr(learnable_sink is not None):
                    if const_expr(not self.is_split_kv) or split_idx == 0:
                        sink_val = load_learnable_sink(
                            learnable_sink,
                            head_idx,
                            m_block * self.cta_tile_m + tidx % self.cta_tile_m,
                            self.qhead_per_kvhead,
                            self.pack_gqa,
                            qhead_per_kvhead_valid=self.qhead_per_kvhead_valid,
                        )
                        row_max_log2, row_sum, output_correction = apply_learnable_sink(
                            row_max_log2, row_sum, sink_val
                        )
                self.sm_stats_barrier_empty.arrive()
                acc_O_mn_row_is_zero_or_nan = row_sum == 0.0 or row_sum != row_sum
                scale = cute.arch.rcp_approx(row_sum if not acc_O_mn_row_is_zero_or_nan else 1.0)
                scale = scale * output_correction

                if const_expr(mLSE is not None):
                    LN2 = math.log(2.0)
                    lse = (
                        (row_max_log2 + cute.math.log2(row_sum, fastmath=True)) * LN2
                        if not acc_O_mn_row_is_zero_or_nan
                        else -Float32.inf
                    )
                    self.store_lse(mLSE, seqlen, head_idx, batch_idx, split_idx, m_block, tidx, lse)

                row_limit = seqlen.seqlen_q * (
                    self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1
                )
                store_row = m_block * self.cta_tile_m + tOicOi[0][0] < row_limit

                tOrO_chunk_f32 = cute.make_rmem_tensor_like(
                    tOicOi_t2r[None, None, 0], self.dtype_acc
                )
                tOrO_chunk = cute.make_rmem_tensor_like(tOrO_chunk_f32, self.dtype_O)
                elems_per_store = self.o_store_bits // self.dtype_O.width
                n_atoms = cute.size(tOrO_chunk) // elems_per_store
                tOrO_chunk_v = cute.make_tensor(
                    tOrO_chunk.iterator, cute.make_layout((elems_per_store, n_atoms))
                )
                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                    consumer_state_Oi = consumer_states_O[split]
                    pipelines_O[split].consumer_wait(consumer_state_Oi)
                    tOgO_cur = tOgO[None, None, None, split]
                    for i in cutlass.range_constexpr(cute.size(tOtOs_t2r[split], mode=[2])):
                        cute.copy(thr_tmem_load_O, tOtOs_t2r[split][None, None, i], tOrO_chunk_f32)
                        if zero_O:
                            tOrO_chunk_f32.fill(0.0)
                        o_f32 = tOrO_chunk_f32.load() * scale
                        o_lp = o_f32.to(self.dtype_O)
                        tOrO_chunk.store(o_lp)
                        if store_row:
                            for j in cutlass.range_constexpr(n_atoms):
                                cute.copy(
                                    thr_tiled_copy_O_r2g,
                                    tOrO_chunk_v[None, j],
                                    tOgO_cur[(None, i * n_atoms + j), 0, 0],
                                )
                    cute.arch.fence_view_async_tmem_load()
                    pipelines_O[split].consumer_release(consumer_state_Oi)
                    consumer_state_Oi.advance()
                    consumer_states_O[split] = consumer_state_Oi
                consumer_state_O0, consumer_state_O1 = consumer_states_O
            else:
                # Only split-KV has tiles without KV work (BlockInfo.has_kv_work).
                if const_expr(self.is_split_kv and mLSE is not None):
                    self.store_empty_split(
                        mO,
                        mLSE,
                        learnable_sink,
                        seqlen,
                        head_idx,
                        batch_idx,
                        split_idx,
                        m_block,
                        tidx,
                    )

            work_tile = tile_scheduler.advance_to_next_work()
