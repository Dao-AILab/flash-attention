# Copyright (c) 2026, Colfax International.

"""
CuTe DSL implementation of dQ+dQv gemm for DSA backward.
Performs both dQ = dS @ K and dQv = dS @ V, where K and V are
gathered according to index tensor mIdxTopK.

This uses MQA with 1 to 128 heads and a fixed 128-row GEMM tile.

Inputs:
    - dS:      [batch, seqlen_q, nheads, top_k] or [total_q, nheads, top_k]
    - K:       [batch, seqlen_k, hdim]          or [total_k, hdim]
    - V:       [batch, seqlen_k, hdim_v]        or [total_k, hdim_v]
    - IdxTopK: [batch, seqlen_q, top_k]         or [total_q, top_k]

Outputs:
    - dQ:  [batch, seqlen_q, nheads, hdim]   or [total_q, nheads, hdim]
    - dQv: [batch, seqlen_q, nheads, hdim_v] or [total_q, nheads, hdim_v]

All sizes are known at compile time except seqlen_q, which is the batch dimension.
Representative numbers are:
    - nheads = 128
    - hdim   = 64
    - hdim_v = 512
    - top_k  = 2048

We launch a cluster of shape (1, 2) with mma tile 128x256x64, so that one cluster
covers the full dQv mma. dS is loaded via TMA and multicast across the CTAs.
CTA 0 also performs the dQ mma with tile size 128x64x64.

K and V are gathered asynchronously in 64-key stages via CpasyncGatherKVManagerH64
(two-block-ahead index prefetch and cp.async.mbarrier.arrive.noinc into a 3-stage
SMEM ring), with dedicated 2-stage epilogue SMEM tiles so the next token's gather
overlaps the epilogue.
"""

from functools import partial
from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass import Int32, const_expr
from cutlass.cute import FastDivmodDivisorV2
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from flash_attn.cute.compat import (
    LayoutEnum,
    SmemAllocator,
    TmemAllocator,
    get_smem_capacity_in_bytes,
)
from flash_attn.cute.config import sparse_mla_qhead_tile
from flash_attn.cute.topk_gather_kv import CpasyncGatherKVManagerH64
from flash_attn.cute.utils import get_batch_from_cu_tensor


class dQdQvGemmKernel:
    # Extra ptxas flags (part of the compile key): 4064 B/thread spilled at the default level,
    # 0 at -O2, 3.0-4.2x faster on GB300.
    ptxas_options = "-O2"

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        nheads: int,
        head_dim_k: Optional[int],
        head_dim_v: int,
        top_k: int,
    ):
        self.acc_dtype: Type[cutlass.Numeric] = acc_dtype
        self.nheads = nheads
        # Head padding: see pack_gqa.qheads_first_tma_view.
        self.tile_m = sparse_mla_qhead_tile(nheads)
        self.head_dim_k = head_dim_k or 0  # when head_dim_k not provided, dQ is not computed
        self.head_dim_v = head_dim_v
        self.top_k = top_k
        self.tile_k = 64
        assert self.top_k >= 2 * self.tile_k and self.top_k % (2 * self.tile_k) == 0, (
            "top_k must be a positive multiple of 128"
        )

        self.cluster_shape_mn = (1, 2)
        self.hdimv_cta = self.head_dim_v // 2
        self.mma_tiler_dQ = (self.tile_m, self.head_dim_k, self.tile_k)
        self.mma_tiler_dQv = (self.tile_m, self.hdimv_cta, self.tile_k)
        self.num_mainloop_iters = self.top_k // self.tile_k
        self.arch = "sm_100"

        self.cta_group = tcgen05.CtaGroup.ONE

        self.occupancy = 1
        self.threads_per_warp = cute.arch.WARP_SIZE

        # ---- Set specialized warp ids ----
        self.epilogue_warp_ids = (0, 1, 2, 3)
        self.kv_load_warp_ids = (4, 5, 6, 7)
        self.mma_warp_id = 8
        self.tma_warp_id = 9
        self.sched_warp_id = 10
        self.threads_per_cta = 32 * len(
            (
                self.mma_warp_id,
                self.tma_warp_id,
                self.sched_warp_id,
                *self.epilogue_warp_ids,
                *self.kv_load_warp_ids,
            )
        )
        self.num_kv_load_threads = 32 * len(self.kv_load_warp_ids)
        # ---- Set barrier id for epilogue sync and tmem ptr sync ----
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2

        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id,
            num_threads=self.threads_per_warp * len(self.epilogue_warp_ids),
        )

        # ---- pipeline stages ----
        # 3 KV stages (32 KiB V + 8 KiB K = 40 KiB each -> 120 KiB) + 5 dS stages (80 KiB) +
        # shared 2-stage epilogue (16 KiB, used sequentially by dQ then dQv) = 216 KiB <= 232 KiB.
        self.num_stages_dS = 5 if self.head_dim_k in (0, 64) else 4
        self.num_stages_KV = 3
        self.num_stages_acc = 1
        self.num_stages_epi = 2
        self.num_stages_clc = 1

    @cute.jit
    def __call__(
        self,
        mdS: cute.Tensor,
        mK: Optional[cute.Tensor],
        mV: cute.Tensor,
        mdQ: cute.Tensor,
        mdQv: cute.Tensor,
        mIdxTopK: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor] = None,
        mCuSeqlensK: Optional[cute.Tensor] = None,
        # Always keep stream as the last parameter (EnvStream: obtained implicitly via TVM FFI).
        stream: cuda.CUstream = None,
    ):
        self.compute_dQ = const_expr(mK is not None)

        # ---- dtype info ----
        self.ds_dtype: Type[cutlass.Numeric] = mdS.element_type
        self.kv_dtype: Type[cutlass.Numeric] = mV.element_type
        self.dq_dtype: Type[cutlass.Numeric] = mdQv.element_type
        if const_expr(self.compute_dQ):
            assert self.kv_dtype == mK.element_type
            assert self.dq_dtype == mdQ.element_type

        varlen_q = const_expr(mCuSeqlensQ is not None)
        varlen_k = const_expr(mCuSeqlensK is not None)

        # ------------------------------------------------------------------ #
        # Reshape GMEM layouts for static strides                            #
        # ------------------------------------------------------------------ #
        seqlen_q = Int32(0) if const_expr(varlen_q) else mdS.shape[1]
        seqlen_q_divmod = FastDivmodDivisorV2(seqlen_q)
        seqlen_k = Int32(0) if const_expr(varlen_k) else mV.shape[1]

        # ---- group batch and seqlen modes in nonvarlen case ----
        def group_batch_seqlen(t: cute.Tensor, varlen: bool) -> cute.Tensor:
            if const_expr(not varlen):
                t = cute.make_tensor(
                    t.iterator,
                    cute.make_layout(
                        (t.shape[1], t.shape[0], *t.shape[2:]),
                        stride=(t.stride[1], t.stride[0], *t.stride[2:]),
                    ),
                )
                t = cute.group_modes(t, 0, 2)
            return t

        mdS = group_batch_seqlen(mdS, varlen_q)
        mdQv = group_batch_seqlen(mdQv, varlen_q)
        mV = group_batch_seqlen(mV, varlen_k)
        mIdxTopK = group_batch_seqlen(mIdxTopK, varlen_q)
        if const_expr(self.compute_dQ):
            mdQ = group_batch_seqlen(mdQ, varlen_q)
            mK = group_batch_seqlen(mK, varlen_k)

        # ---- transpose and make static modes static ----
        def static_reshape(t: cute.Tensor, *static_shapes) -> cute.Tensor:
            static_modes = range(1, len(t.shape))
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (*static_shapes, t.shape[0]),
                    stride=(*(t.stride[i] for i in static_modes), t.stride[0]),
                ),
            )

        # (tokens, head_dim) with a static head dim: CpasyncGatherKVManagerH64 addresses rows.
        def rows_static_hdim(t: cute.Tensor, head_dim: int) -> cute.Tensor:
            return cute.make_tensor(
                t.iterator,
                cute.make_layout((t.shape[0], head_dim), stride=(t.stride[0], t.stride[1])),
            )

        # Dynamic head extent for the fixed tile; see pack_gqa.qheads_first_tma_view.
        nheads = self.nheads if self.nheads == self.tile_m else Int32(self.nheads)
        mdS = static_reshape(mdS, nheads, self.top_k)
        mdQv = static_reshape(mdQv, nheads, self.head_dim_v)
        mV = rows_static_hdim(mV, self.head_dim_v)
        mIdxTopK = static_reshape(mIdxTopK, self.top_k)
        if const_expr(self.compute_dQ):
            mdQ = static_reshape(mdQ, nheads, self.head_dim_k)
            mK = rows_static_hdim(mK, self.head_dim_k)

        # ---- layout info ----
        self.ds_major_mode = LayoutEnum.from_tensor(mdS).mma_major_mode()
        assert self.ds_major_mode == cute.nvgpu.OperandMajorMode.K
        # gathered rows are dims-contiguous: MN-major B of both GEMMs
        self.kv_major_mode = cute.nvgpu.OperandMajorMode.MN
        self.dq_layout = LayoutEnum.from_tensor(mdQv)
        if const_expr(self.compute_dQ):
            assert self.dq_layout == LayoutEnum.from_tensor(mdQ)

        # ------------------------------------------------------------------ #
        # Setup attributes that depend on kernel inputs                      #
        # ------------------------------------------------------------------ #
        tiled_mma_v = utils.sm100.make_trivial_tiled_mma(
            self.ds_dtype,
            self.ds_dtype,
            self.ds_major_mode,
            self.kv_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_dQv[:2],
        )
        tiled_mma_k = None
        if const_expr(self.compute_dQ):
            tiled_mma_k = utils.sm100.make_trivial_tiled_mma(
                self.ds_dtype,
                self.ds_dtype,
                self.ds_major_mode,
                self.kv_major_mode,
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_dQ[:2],
            )
        # Dummy K-major MMA solely to construct the 64-key gather SMEM layouts matching the
        # MN-major MMA views (same bytes and SW128 swizzle).
        tiled_mma_gather_v = utils.sm100.make_trivial_tiled_mma(
            self.kv_dtype,
            self.kv_dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            (64, self.tile_k),
        )

        self.cta_tile_shape_dQv = (
            self.mma_tiler_dQv[0],
            self.mma_tiler_dQv[1],
            self.mma_tiler_dQv[2],
        )

        # ---- Compute cluster layout ----
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_v.thr_id.shape,),
        )

        # ---- Compute number of multicast CTAs for A/B ----
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])

        # ---- Compute epi tiles for dQ/dQv ----
        self.epi_tile_dQv = utils.sm100.compute_epilogue_tile_shape(
            self.cta_tile_shape_dQv,
            False,  # use_2cta_instrs
            self.dq_layout,
            self.dq_dtype,
        )
        self.epi_tile_dQ = None
        if const_expr(self.compute_dQ):
            self.epi_tile_dQ = utils.sm100.compute_epilogue_tile_shape(
                self.mma_tiler_dQ,
                False,
                self.dq_layout,
                self.dq_dtype,
            )

        # ---- Device-specific attributes ----
        self.smem_capacity = get_smem_capacity_in_bytes()
        self.num_tmem_alloc_cols = 512

        # ------------------------------------------------------------------ #
        # Make SMEM layouts                                                  #
        # ------------------------------------------------------------------ #
        sdS_layout = utils.sm100.make_smem_layout_a(
            tiled_mma_v,
            self.mma_tiler_dQv,
            self.ds_dtype,
            self.num_stages_dS,
        )
        # Gather view: 64 keys x 256 dims, K-major SW128
        sV_layout = utils.sm100.make_smem_layout_b(
            tiled_mma_gather_v,
            (64, self.tile_k, self.hdimv_cta),
            self.kv_dtype,
            self.num_stages_KV,
        )
        # MMA view: 256 dims x 64 keys, MN-major SW128 (same bytes and swizzle)
        sVt_layout = utils.sm100.make_smem_layout_b(
            tiled_mma_v,
            self.mma_tiler_dQv,
            self.kv_dtype,
            self.num_stages_KV,
        )
        assert cute.cosize(sV_layout) == cute.cosize(sVt_layout)
        assert sV_layout.inner == sVt_layout.inner, "gather / MMA views must share the swizzle"

        sdQv_layout = utils.sm100.make_smem_layout_epi(
            self.dq_dtype,
            self.dq_layout,
            self.epi_tile_dQv,
            self.num_stages_epi,
        )
        sK_layout, sKt_layout, sdQ_layout = None, None, None
        if const_expr(self.compute_dQ):
            sK_layout = utils.sm100.make_smem_layout_b(
                tiled_mma_gather_v,
                (64, self.tile_k, self.head_dim_k),
                self.kv_dtype,
                self.num_stages_KV,
            )
            sKt_layout = utils.sm100.make_smem_layout_b(
                tiled_mma_k,
                self.mma_tiler_dQ,
                self.kv_dtype,
                self.num_stages_KV,
            )
            assert cute.cosize(sK_layout) == cute.cosize(sKt_layout)
            assert sK_layout.inner == sKt_layout.inner
            sdQ_layout = utils.sm100.make_smem_layout_epi(
                self.dq_dtype,
                self.dq_layout,
                self.epi_tile_dQ,
                self.num_stages_epi,
            )

        # ------------------------------------------------------------------ #
        # Set up TMA load/stores                                             #
        # ------------------------------------------------------------------ #
        atom_thr_size = cute.size(tiled_mma_v.thr_id.shape)

        # ---- Setup TMA load for dS ----
        dS_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma_v.thr_id)
        dS_smem_layout = cute.slice_(sdS_layout, (None, None, None, 0))
        tma_atom_dS, tma_tensor_dS = cute.nvgpu.make_tiled_tma_atom_A(
            dS_op,
            mdS,
            dS_smem_layout,
            self.mma_tiler_dQv,
            tiled_mma_v,
            self.cluster_layout_vmnk.shape,
        )

        dS_copy_size = cute.size_in_bytes(self.ds_dtype, dS_smem_layout)
        self.num_tma_load_bytes = dS_copy_size * atom_thr_size

        # ---- Setup TMA store for dQ and dQv ----
        dQv_epi_smem_layout = cute.select(sdQv_layout, mode=[0, 1])
        tma_atom_dQv, tma_tensor_dQv = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mdQv, dQv_epi_smem_layout, self.epi_tile_dQv
        )
        tma_atom_dQ, tma_tensor_dQ = None, None
        if const_expr(self.compute_dQ):
            dQ_epi_smem_layout = cute.select(sdQ_layout, mode=[0, 1])
            tma_atom_dQ, tma_tensor_dQ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mdQ, dQ_epi_smem_layout, self.epi_tile_dQ
            )

        # ------------------------------------------------------------------ #
        # Set up shared storage for SMEM                                     #
        # ------------------------------------------------------------------ #
        self.buffer_align_bytes = 1024

        sdS_size = cute.cosize(sdS_layout)
        sK_size = cute.cosize(sK_layout) if const_expr(self.compute_dQ) else 0
        sV_size = cute.cosize(sV_layout)
        # Share the 2-stage epilogue SMEM buffer between dQ and dQv when their epi tiles match
        # (both use the same sequential pipeline_epi with one counter).
        self.share_epi_smem = const_expr(
            self.compute_dQ and self.epi_tile_dQ == self.epi_tile_dQv
        )
        sdQ_size = (
            0
            if const_expr(not self.compute_dQ or self.share_epi_smem)
            else cute.cosize(sdQ_layout)
        )
        sdQv_size = cute.cosize(sdQv_layout)

        @cute.struct
        class SharedStorage:
            mbar_ptr_dS: cute.struct.MemRange[cutlass.Int64, self.num_stages_dS * 2]
            mbar_ptr_KV: cute.struct.MemRange[cutlass.Int64, self.num_stages_KV * 2]
            mbar_ptr_dQ_dQv: cute.struct.MemRange[cutlass.Int64, self.num_stages_acc * 2]
            # Tmem holding buffer
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # Clc pointers
            clc_ptr: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, self.num_stages_clc * 2], 16
            ]
            clc_response_ptr: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            # Smem tensors
            sdS: cute.struct.Align[
                cute.struct.MemRange[self.ds_dtype, sdS_size],
                self.buffer_align_bytes,
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.kv_dtype, sK_size],
                self.buffer_align_bytes,
            ]
            sV: cute.struct.Align[
                cute.struct.MemRange[self.kv_dtype, sV_size],
                self.buffer_align_bytes,
            ]
            sdQ: cute.struct.Align[
                cute.struct.MemRange[self.dq_dtype, sdQ_size],
                self.buffer_align_bytes,
            ]
            sdQv: cute.struct.Align[
                cute.struct.MemRange[self.dq_dtype, sdQv_size],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage
        assert self.shared_storage.size_in_bytes() <= self.smem_capacity, (
            f"smem {self.shared_storage.size_in_bytes()} > {self.smem_capacity}"
        )

        # ---- Compute grid size ----
        self.tile_sched_params, grid = self._compute_grid(
            mdQv,
            self.cta_tile_shape_dQv,
            self.cluster_shape_mn,
        )
        self.num_clc_response_bytes = 16
        # permute grid to conform to grid_dim_z <= 65536 constraint;
        # this is undone in the kernel
        grid = (grid[2], grid[1], grid[0])

        # ---- Launch the kernel synchronously ----
        self.kernel(
            tiled_mma_k,
            tiled_mma_v,
            tma_atom_dS,
            tma_tensor_dS,
            mK,
            mV,
            tma_atom_dQ,
            tma_tensor_dQ,
            tma_atom_dQv,
            tma_tensor_dQv,
            mIdxTopK,
            mCuSeqlensQ,
            mCuSeqlensK,
            seqlen_q_divmod,
            self.cluster_layout_vmnk,
            sdS_layout,
            sK_layout,
            sKt_layout,
            sV_layout,
            sVt_layout,
            sdQ_layout,
            sdQv_layout,
            self.epi_tile_dQ,
            self.epi_tile_dQv,
            self.tile_sched_params,
            seqlen_k,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

    # GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma_k: Optional[cute.TiledMma],
        tiled_mma_v: cute.TiledMma,
        tma_atom_dS: cute.CopyAtom,
        mdS: cute.Tensor,
        mK: Optional[cute.Tensor],
        mV: cute.Tensor,
        tma_atom_dQ: Optional[cute.CopyAtom],
        mdQ: Optional[cute.Tensor],
        tma_atom_dQv: cute.CopyAtom,
        mdQv: cute.Tensor,
        mIdxTopK: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        seqlen_q_divmod: FastDivmodDivisorV2,
        cluster_layout_vmnk: cute.Layout,
        sdS_layout: cute.ComposedLayout,
        sK_layout: Optional[cute.ComposedLayout],
        sKt_layout: Optional[cute.ComposedLayout],
        sV_layout: cute.ComposedLayout,
        sVt_layout: cute.ComposedLayout,
        sdQ_layout: Optional[cute.ComposedLayout],
        sdQv_layout: cute.ComposedLayout,
        epi_tile_dQ: Optional[cute.Tile],
        epi_tile_dQv: cute.Tile,
        tile_sched_params: utils.ClcDynamicPersistentTileSchedulerParams,
        seqlen_k_static: Int32,
    ):
        """
        GPU device kernel performing the Persistent batched GEMM computation.
        """
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        # ------------------------------------------------------------------ #
        # Prefetch TMA descriptors                                           #
        # ------------------------------------------------------------------ #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_dS)
            cpasync.prefetch_descriptor(tma_atom_dQv)
            if const_expr(self.compute_dQ):
                cpasync.prefetch_descriptor(tma_atom_dQ)

        # ------------------------------------------------------------------ #
        # Cluster coordinates                                                #
        # ------------------------------------------------------------------ #
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_v_tile_coord_v = bidx % cute.size(tiled_mma_v.thr_id.shape)
        if const_expr(self.compute_dQ):
            mma_k_tile_coord_v = bidx % cute.size(tiled_mma_k.thr_id.shape)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        is_first_cta = cta_rank_in_cluster == 0
        tidx, _, _ = cute.arch.thread_idx()

        # ------------------------------------------------------------------ #
        # Shared storage allocation                                          #
        # ------------------------------------------------------------------ #
        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # ------------------------------------------------------------------ #
        # Initialize pipelines                                               #
        # ------------------------------------------------------------------ #
        ThreadCooperativeGroup = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
        clc_producer_group = ThreadCooperativeGroup(1)
        num_clc_consumer_threads = 32 * (
            1  # sched warp on CTA0 only
            + cute.size(self.cluster_shape_mn)
            * (1 + len(self.epilogue_warp_ids) + len(self.kv_load_warp_ids) + 1)
            # tma + epi + kv_load + mma, on BOTH CTAs
        )
        clc_consumer_group = ThreadCooperativeGroup(num_clc_consumer_threads)
        mma_warp = ThreadCooperativeGroup(1)
        tma_warp = ThreadCooperativeGroup(cute.size(self.cluster_shape_mn))
        epilogue_warps = ThreadCooperativeGroup(len(self.epilogue_warp_ids))
        gather_threads = ThreadCooperativeGroup(self.num_kv_load_threads)

        pipeline_dS = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.mbar_ptr_dS.data_ptr(),
            num_stages=self.num_stages_dS,
            producer_group=mma_warp,
            consumer_group=tma_warp,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Local per-CTA gather pipeline: 128 gather threads arrive via cp.async.mbarrier.arrive.noinc
        pipeline_KV = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.mbar_ptr_KV.data_ptr(),
            num_stages=self.num_stages_KV,
            producer_group=gather_threads,
            consumer_group=mma_warp,
            defer_sync=True,
        )

        pipeline_dQ_dQv = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.mbar_ptr_dQ_dQv.data_ptr(),
            num_stages=self.num_stages_acc,
            producer_group=mma_warp,
            consumer_group=epilogue_warps,
            defer_sync=True,
        )

        pipeline_clc = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=storage.clc_ptr.data_ptr(),
            num_stages=self.num_stages_clc,
            producer_group=clc_producer_group,
            consumer_group=clc_consumer_group,
            tx_count=self.num_clc_response_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # ------------------------------------------------------------------ #
        # TMEM Allocation                                                    #
        # ------------------------------------------------------------------ #
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_ids)),
        )
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_ids[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        # ---- Cluster arrive after barrier init ----
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        clc_response_ptr = storage.clc_response_ptr.data_ptr()
        clc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_stages_clc
        )

        # ------------------------------------------------------------------ #
        # SMEM tensors                                                       #
        # ------------------------------------------------------------------ #
        sdS = storage.sdS.get_tensor(sdS_layout.outer, swizzle=sdS_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sVt = cute.make_tensor(
            cute.recast_ptr(sV.iterator, sVt_layout.inner, self.kv_dtype), sVt_layout.outer
        )
        sK, sKt, sdQ = None, None, None
        if const_expr(self.compute_dQ):
            sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
            sKt = cute.make_tensor(
                cute.recast_ptr(sK.iterator, sKt_layout.inner, self.kv_dtype), sKt_layout.outer
            )
            if const_expr(self.share_epi_smem):
                sdQ = storage.sdQv.get_tensor(sdQ_layout.outer, swizzle=sdQ_layout.inner)
            else:
                sdQ = storage.sdQ.get_tensor(sdQ_layout.outer, swizzle=sdQ_layout.inner)
        sdQv = storage.sdQv.get_tensor(sdQv_layout.outer, swizzle=sdQv_layout.inner)

        dS_full_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
        )

        # ------------------------------------------------------------------ #
        # Global tile partitioning                                           #
        # ------------------------------------------------------------------ #
        gdS = cute.local_tile(
            mdS, cute.slice_(self.mma_tiler_dQv, (None, 0, None)), (None, None, None)
        )
        gdQ = None
        if const_expr(self.compute_dQ):
            gdQ = cute.local_tile(
                mdQ, cute.slice_(self.mma_tiler_dQ, (None, None, 0)), (None, None, None)
            )
        gdQv = cute.local_tile(
            mdQv, cute.slice_(self.mma_tiler_dQv, (None, None, 0)), (None, None, None)
        )
        k_tile_cnt = cute.size(gdS, mode=[3])

        # ------------------------------------------------------------------ #
        # TiledMMA partitioning                                              #
        # ------------------------------------------------------------------ #
        thr_mma_v = tiled_mma_v.get_slice(mma_v_tile_coord_v)
        tdQvgdS = thr_mma_v.partition_A(gdS)
        tdQvgdQv = thr_mma_v.partition_C(gdQv)
        tdQgdQ = None
        if const_expr(self.compute_dQ):
            thr_mma_k = tiled_mma_k.get_slice(mma_k_tile_coord_v)
            tdQgdQ = thr_mma_k.partition_C(gdQ)

        # ------------------------------------------------------------------ #
        # TMA partition for dS                                               #
        # ------------------------------------------------------------------ #
        dS_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tdSsdS, tdSgdS = cpasync.tma_partition(
            tma_atom_dS,
            block_in_cluster_coord_vmnk[2],
            dS_cta_layout,
            cute.group_modes(sdS, 0, 3),
            cute.group_modes(tdQvgdS, 0, 3),
        )

        # ------------------------------------------------------------------ #
        # MMA fragments                                                      #
        # ------------------------------------------------------------------ #
        tdQvrdS = tiled_mma_v.make_fragment_A(sdS)
        tdQvrV = tiled_mma_v.make_fragment_B(sVt)
        acc_v_shape = tiled_mma_v.partition_shape_C(self.mma_tiler_dQv[:2])
        tdQvtAcc_fake = tiled_mma_v.make_fragment_C(cute.append(acc_v_shape, self.num_stages_acc))
        tdQrK, tdQtAcc_fake = None, None
        if const_expr(self.compute_dQ):
            tdQrK = tiled_mma_k.make_fragment_B(sKt)
            acc_k_shape = tiled_mma_k.partition_shape_C(self.mma_tiler_dQ[:2])
            tdQtAcc_fake = tiled_mma_k.make_fragment_C(
                cute.append(acc_k_shape, self.num_stages_acc)
            )

        # ------------------------------------------------------------------ #
        # Cluster wait before tensor memory alloc                            #
        # ------------------------------------------------------------------ #
        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        # ------------------------------------------------------------------ #
        # Tile Scheduler                                                     #
        # ------------------------------------------------------------------ #
        tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
            tile_sched_params,
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
            clc_response_ptr,
        )
        work_tile = tile_sched.initial_work_tile_info()

        # ------------------------------------------------------------------ #
        # TMA load warp                                                      #
        # ------------------------------------------------------------------ #
        if warp_idx == self.tma_warp_id:
            producer_state_dS = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, stages=self.num_stages_dS
            )

            while work_tile.is_valid_tile:
                token, _, _ = work_tile.tile_idx
                tdSgdS_slice = tdSgdS[(None, 0, None, token)]

                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    pipeline_dS.producer_acquire(producer_state_dS)
                    index_dS = producer_state_dS.index

                    cute.copy(
                        tma_atom_dS,
                        tdSgdS_slice[(None, k_tile)],
                        tdSsdS[(None, index_dS)],
                        tma_bar_ptr=pipeline_dS.producer_get_barrier(producer_state_dS),
                        mcast_mask=dS_full_mcast_mask,
                    )

                    producer_state_dS.advance()

                pipeline_clc.consumer_wait(clc_consumer_state)
                work_tile = tile_sched.get_current_work()
                pipeline_clc.consumer_release(clc_consumer_state)
                clc_consumer_state.advance()

            pipeline_dS.producer_tail(producer_state_dS)

        # ------------------------------------------------------------------ #
        # Clc Scheduler warp                                                 #
        # ------------------------------------------------------------------ #
        if warp_idx == self.sched_warp_id and is_first_cta:
            clc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.ProducerConsumer, self.num_stages_clc
            )

            while work_tile.is_valid_tile:
                pipeline_clc.producer_acquire(clc_producer_state)
                mbar_addr = pipeline_clc.producer_get_barrier(clc_producer_state)
                tile_sched.advance_to_next_work(mbar_addr)
                clc_producer_state.advance()

                pipeline_clc.consumer_wait(clc_consumer_state)
                work_tile = tile_sched.get_current_work()
                pipeline_clc.consumer_release(clc_consumer_state)
                clc_consumer_state.advance()

            pipeline_clc.producer_tail(clc_producer_state)

        # ------------------------------------------------------------------ #
        # CpAsync KV gather warps: 64 keys/stage, 2-block index prefetch     #
        # ------------------------------------------------------------------ #
        if warp_idx >= self.kv_load_warp_ids[0] and warp_idx <= self.kv_load_warp_ids[-1]:
            find_batch = partial(
                self.find_batch_from_q, seqlen_q_divmod=seqlen_q_divmod, mCuSeqlensQ=mCuSeqlensQ
            )

            producer_state_KV = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, stages=self.num_stages_KV
            )

            kv_tidx = tidx % self.num_kv_load_threads
            kv_warp_idx = warp_idx % len(self.kv_load_warp_ids)
            mV_cta = cute.domain_offset((0, cta_rank_in_cluster * self.hdimv_cta), mV)

            while work_tile.is_valid_tile:
                token, _, _ = work_tile.tile_idx

                batch_idx = find_batch(token)
                k_batch_offset = (
                    mCuSeqlensK[batch_idx] if const_expr(mCuSeqlensK is not None) else Int32(0)
                )
                seqlen_k = (
                    mCuSeqlensK[batch_idx + 1] - k_batch_offset
                    if const_expr(mCuSeqlensK is not None)
                    else seqlen_k_static
                )
                mK_cur = None
                if const_expr(mCuSeqlensK is not None):
                    if const_expr(self.compute_dQ):
                        mK_cur = cute.domain_offset((k_batch_offset, 0), mK)
                    mV_cur = cute.domain_offset((k_batch_offset, 0), mV_cta)
                else:
                    if const_expr(self.compute_dQ):
                        mK_cur = cute.domain_offset(((0, batch_idx), 0), mK)
                    mV_cur = cute.domain_offset(((0, batch_idx), 0), mV_cta)
                mIdxTopK_cur = mIdxTopK[None, token]

                gather = CpasyncGatherKVManagerH64.create(
                    mIdxTopK_cur,
                    kv_tidx,
                    kv_warp_idx,
                    seqlen_k,
                    self.tile_k,
                    self.head_dim_k if const_expr(self.compute_dQ) else 64,
                    self.hdimv_cta,
                    self.num_kv_load_threads,
                    mV.element_type,
                    None,
                    False,
                    None,
                    None,
                )

                gather.load_index_topk(Int32(0), 0)
                gather.load_index_topk(Int32(1), 1)
                for it in cutlass.range(k_tile_cnt // 2, unroll=1):
                    for buf in cutlass.range_constexpr(2):
                        stage = producer_state_KV.index
                        pipeline_KV.producer_acquire(producer_state_KV)
                        if const_expr(self.compute_dQ):
                            if is_first_cta:
                                gather.load_X(mK_cur, sK[None, None, None, stage], "K", buf)
                        gather.load_X(mV_cur, sV[None, None, None, stage], "V", buf)
                        cute.arch.cp_async_commit_group()
                        pipeline_KV.sync_object_full.arrive_cp_async_mbarrier(stage)
                        producer_state_KV.advance()
                        n_prefetch = 2 * it + buf + 2
                        n_prefetch = (
                            n_prefetch if n_prefetch < k_tile_cnt else Int32(k_tile_cnt - 1)
                        )
                        gather.load_index_topk(n_prefetch, buf)

                pipeline_clc.consumer_wait(clc_consumer_state)
                work_tile = tile_sched.get_current_work()
                pipeline_clc.consumer_release(clc_consumer_state)
                clc_consumer_state.advance()

            pipeline_KV.producer_tail(producer_state_KV)

        # ------------------------------------------------------------------ #
        # MMA warp                                                           #
        # ------------------------------------------------------------------ #
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tdQtAcc_base = None
            if const_expr(self.compute_dQ):
                tdQtAcc_base = cute.make_tensor(tmem_ptr, tdQtAcc_fake.layout)
            tdQvtAcc_ptr = tmem_ptr + (
                tcgen05.find_tmem_tensor_col_offset(tdQtAcc_base)
                if const_expr(self.compute_dQ)
                else 0
            )
            tdQvtAcc_base = cute.make_tensor(tdQvtAcc_ptr, tdQvtAcc_fake.layout)

            consumer_state_dS = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, stages=self.num_stages_dS
            )
            consumer_state_KV = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, stages=self.num_stages_KV
            )
            producer_state_dQ_dQv = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages_acc
            )

            while work_tile.is_valid_tile:
                tdQvtAcc = tdQvtAcc_base[(None, None, None, producer_state_dQ_dQv.index)]
                if const_expr(self.compute_dQ):
                    tdQtAcc = tdQtAcc_base[(None, None, None, producer_state_dQ_dQv.index)]

                pipeline_dQ_dQv.producer_acquire(producer_state_dQ_dQv)

                tiled_mma_v.set(tcgen05.Field.ACCUMULATE, False)
                if const_expr(self.compute_dQ):
                    tiled_mma_k.set(tcgen05.Field.ACCUMULATE, False)

                for _ in cutlass.range(k_tile_cnt, unroll=1):
                    pipeline_dS.consumer_wait(consumer_state_dS)
                    pipeline_KV.consumer_wait(consumer_state_KV)
                    dS_stage = consumer_state_dS.index
                    KV_stage = consumer_state_KV.index

                    num_kblocks = cute.size(tdQvrdS, mode=[2])
                    for kblk_idx in cutlass.range(num_kblocks, unroll_full=True):
                        cute.gemm(
                            tiled_mma_v,
                            tdQvtAcc,
                            tdQvrdS[(None, None, kblk_idx, dS_stage)],
                            tdQvrV[(None, None, kblk_idx, KV_stage)],
                            tdQvtAcc,
                        )
                        tiled_mma_v.set(tcgen05.Field.ACCUMULATE, True)

                        if const_expr(self.compute_dQ):
                            if is_first_cta:
                                cute.gemm(
                                    tiled_mma_k,
                                    tdQtAcc,
                                    tdQvrdS[(None, None, kblk_idx, dS_stage)],
                                    tdQrK[(None, None, kblk_idx, KV_stage)],
                                    tdQtAcc,
                                )
                                tiled_mma_k.set(tcgen05.Field.ACCUMULATE, True)

                    pipeline_dS.consumer_release(consumer_state_dS)
                    pipeline_KV.consumer_release(consumer_state_KV)
                    consumer_state_dS.advance()
                    consumer_state_KV.advance()

                pipeline_dQ_dQv.producer_commit(producer_state_dQ_dQv)
                producer_state_dQ_dQv.advance()

                pipeline_clc.consumer_wait(clc_consumer_state)
                work_tile = tile_sched.get_current_work()
                pipeline_clc.consumer_release(clc_consumer_state)
                clc_consumer_state.advance()

            pipeline_dQ_dQv.producer_tail(producer_state_dQ_dQv)

        # ------------------------------------------------------------------ #
        # Epilogue warps                                                     #
        # ------------------------------------------------------------------ #
        if warp_idx >= self.epilogue_warp_ids[0] and warp_idx <= self.epilogue_warp_ids[-1]:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tdQtAcc_base = None
            if const_expr(self.compute_dQ):
                tdQtAcc_base = cute.make_tensor(tmem_ptr, tdQtAcc_fake.layout)
            tdQvtAcc_ptr = tmem_ptr + (
                tcgen05.find_tmem_tensor_col_offset(tdQtAcc_base)
                if const_expr(self.compute_dQ)
                else 0
            )
            tdQvtAcc_base = cute.make_tensor(tdQvtAcc_ptr, tdQvtAcc_fake.layout)

            epi_idx = tidx
            tiled_copy_dQv_t2r, tTR_dQvtAcc_base, tTR_dQvrAcc = (
                self.epilogue_tmem_copy_and_partition(
                    epi_idx,
                    tdQvtAcc_base,
                    tdQvgdQv,
                    epi_tile_dQv,
                    self.mma_tiler_dQv,
                    self.dq_layout,
                    self.dq_dtype,
                )
            )
            tTR_rdQv = cute.make_rmem_tensor(tTR_dQvrAcc.shape, self.dq_dtype)
            tiled_copy_dQv_r2s, tRS_rdQv, tRS_sdQv = self.epilogue_smem_copy_and_partition(
                self.dq_layout,
                self.dq_dtype,
                tiled_copy_dQv_t2r,
                tTR_rdQv,
                epi_idx,
                sdQv,
            )
            bSG_sdQv, bSG_gdQv_partitioned = self.epilogue_gmem_copy_and_partition(
                tma_atom_dQv,
                tdQvgdQv,
                epi_tile_dQv,
                sdQv,
            )
            if const_expr(self.compute_dQ):
                tiled_copy_dQ_t2r, tTR_dQtAcc_base, tTR_dQrAcc = (
                    self.epilogue_tmem_copy_and_partition(
                        epi_idx,
                        tdQtAcc_base,
                        tdQgdQ,
                        epi_tile_dQ,
                        self.mma_tiler_dQ,
                        self.dq_layout,
                        self.dq_dtype,
                    )
                )
                tTR_rdQ = cute.make_rmem_tensor(tTR_dQrAcc.shape, self.dq_dtype)
                tiled_copy_dQ_r2s, tRS_rdQ, tRS_sdQ = self.epilogue_smem_copy_and_partition(
                    self.dq_layout,
                    self.dq_dtype,
                    tiled_copy_dQ_t2r,
                    tTR_rdQ,
                    epi_idx,
                    sdQ,
                )
                bSG_sdQ, bSG_gdQ_partitioned = self.epilogue_gmem_copy_and_partition(
                    tma_atom_dQ,
                    tdQgdQ,
                    epi_tile_dQ,
                    sdQ,
                )

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages_acc
            )
            epi_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                cute.arch.WARP_SIZE,
            )
            pipeline_epi = pipeline.PipelineTmaStore.create(
                num_stages=self.num_stages_epi,
                producer_group=epi_producer_group,
            )
            epi_subtile_counter = 0

            while work_tile.is_valid_tile:
                token, cta, bid_x = work_tile.tile_idx

                bSG_gdQv = bSG_gdQv_partitioned[
                    (None, None, None, bid_x, cta_rank_in_cluster, token)
                ]
                tTR_dQvtAcc = tTR_dQvtAcc_base[
                    (None, None, None, None, None, acc_consumer_state.index)
                ]
                tTR_dQvtAcc = cute.group_modes(tTR_dQvtAcc, 3, cute.rank(tTR_dQvtAcc))
                bSG_gdQv = cute.group_modes(bSG_gdQv, 1, cute.rank(bSG_gdQv))
                subtile_cnt_v = cute.size(tTR_dQvtAcc.shape, mode=[3])

                if const_expr(self.compute_dQ):
                    bSG_gdQ = bSG_gdQ_partitioned[(None, None, None, bid_x, cta, token)]
                    tTR_dQtAcc = tTR_dQtAcc_base[
                        (None, None, None, None, None, acc_consumer_state.index)
                    ]
                    tTR_dQtAcc = cute.group_modes(tTR_dQtAcc, 3, cute.rank(tTR_dQtAcc))
                    bSG_gdQ = cute.group_modes(bSG_gdQ, 1, cute.rank(bSG_gdQ))
                    subtile_cnt_k = cute.size(tTR_dQtAcc.shape, mode=[3])

                pipeline_dQ_dQv.consumer_wait(acc_consumer_state)

                if const_expr(self.compute_dQ):
                    if is_first_cta:
                        for subtile_idx in cutlass.range(subtile_cnt_k, unroll_full=True):
                            tTR_dQtAcc_mn = tTR_dQtAcc[(None, None, None, subtile_idx)]
                            cute.copy(tiled_copy_dQ_t2r, tTR_dQtAcc_mn, tTR_dQrAcc)
                            cute.arch.fence_view_async_tmem_load()
                            tRS_rdQ.store(
                                tiled_copy_dQ_r2s.retile(tTR_dQrAcc).load().to(self.dq_dtype)
                            )
                            epi_buffer = epi_subtile_counter % self.num_stages_epi
                            if warp_idx == self.epilogue_warp_ids[0]:
                                pipeline_epi.producer_acquire()
                            self.epilog_sync_barrier.arrive_and_wait()
                            cute.copy(
                                tiled_copy_dQ_r2s,
                                tRS_rdQ,
                                tRS_sdQ[(None, None, None, epi_buffer)],
                            )
                            cute.arch.fence_proxy("async.shared", space="cta")
                            self.epilog_sync_barrier.arrive_and_wait()
                            if warp_idx == self.epilogue_warp_ids[0]:
                                cute.copy(
                                    tma_atom_dQ,
                                    bSG_sdQ[(None, epi_buffer)],
                                    bSG_gdQ[(None, subtile_idx)],
                                )
                                pipeline_epi.producer_commit()
                            epi_subtile_counter += 1

                for subtile_idx in cutlass.range(subtile_cnt_v, unroll_full=True):
                    tTR_dQvtAcc_mn = tTR_dQvtAcc[(None, None, None, subtile_idx)]
                    cute.copy(tiled_copy_dQv_t2r, tTR_dQvtAcc_mn, tTR_dQvrAcc)
                    cute.arch.fence_view_async_tmem_load()
                    tRS_rdQv.store(
                        tiled_copy_dQv_r2s.retile(tTR_dQvrAcc).load().to(self.dq_dtype)
                    )
                    epi_buffer = epi_subtile_counter % self.num_stages_epi
                    if warp_idx == self.epilogue_warp_ids[0]:
                        pipeline_epi.producer_acquire()
                    self.epilog_sync_barrier.arrive_and_wait()
                    cute.copy(
                        tiled_copy_dQv_r2s, tRS_rdQv, tRS_sdQv[(None, None, None, epi_buffer)]
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self.epilog_sync_barrier.arrive_and_wait()
                    if warp_idx == self.epilogue_warp_ids[0]:
                        cute.copy(
                            tma_atom_dQv,
                            bSG_sdQv[(None, epi_buffer)],
                            bSG_gdQv[(None, subtile_idx)],
                        )
                        pipeline_epi.producer_commit()
                    epi_subtile_counter += 1

                with cute.arch.elect_one():
                    pipeline_dQ_dQv.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()

                pipeline_clc.consumer_wait(clc_consumer_state)
                work_tile = tile_sched.get_current_work()
                pipeline_clc.consumer_release(clc_consumer_state)
                clc_consumer_state.advance()

            tmem.relinquish_alloc_permit()
            self.epilog_sync_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)
            pipeline_epi.producer_tail()

    def epilogue_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        mma_tiler_mnk,
        c_layout,
        c_dtype,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        copy_atom_t2r = utils.sm100.get_tmem_load_op(
            mma_tiler_mnk,
            c_layout,
            c_dtype,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs=False,
        )

        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, STAGE)
        tAcc_epi = cute.flat_divide(tAcc[((None, None), 0, 0, None)], epi_tile)

        # (EPI_TILE_M, EPI_TILE_N)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)

        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, STAGE)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)

        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, RestM, RestN, RestL)
        gC_mnl_epi = cute.flat_divide(gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, RestM, RestN, RestL)
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)

        # (T2R, T2R_M, T2R_N)
        rAcc_shape = tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape
        tTR_rAcc = cute.make_rmem_tensor(rAcc_shape, self.acc_dtype)

        return (tiled_copy_t2r, tTR_tAcc, tTR_rAcc)

    def epilogue_smem_copy_and_partition(
        self,
        c_layout,
        c_dtype: Type[cutlass.Numeric],
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rC: cute.Tensor,
        tidx: cutlass.Int32,
        sC: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        copy_atom_r2s = utils.sm100.get_smem_store_op(
            c_layout, c_dtype, self.acc_dtype, tiled_copy_t2r
        )
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        # (R2S, R2S_M, R2S_N, PIPE_D)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        # (R2S, R2S_M, R2S_N)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return tiled_copy_r2s, tRS_rC, tRS_sC

    def epilogue_gmem_copy_and_partition(
        self,
        tma_atom,
        gC,
        epi_tile,
        sC,
    ) -> Tuple[cute.Tensor, cute.Tensor]:
        gC_epi = cute.flat_divide(gC[((None, None), 0, 0, None, None, None)], epi_tile)
        sC_for_tma_partition = cute.group_modes(sC, 0, 2)
        gC_for_tma_partition = cute.group_modes(gC_epi, 0, 2)
        bSG_sC, bSG_gC = cpasync.tma_partition(
            tma_atom,
            0,
            cute.make_layout(1),
            sC_for_tma_partition,
            gC_for_tma_partition,
        )
        return bSG_sC, bSG_gC

    @cute.jit
    def find_batch_from_q(
        self,
        token: Int32,
        seqlen_q_divmod: FastDivmodDivisorV2,
        mCuSeqlensQ: Optional[cute.Tensor],
    ) -> Int32:
        """Find batch index from q token (binary search for varlen, divmod otherwise)"""
        if const_expr(mCuSeqlensQ is not None):
            return get_batch_from_cu_tensor(token, mCuSeqlensQ)
        else:
            batch, _ = divmod(token, seqlen_q_divmod)
            return batch

    @staticmethod
    def _compute_grid(c, cta_tile_shape_mnk, cluster_shape_mn):
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        c_logical_shape = gc[(0, (None, None, None))].shape

        num_ctas_mnl = (
            cute.size(c_logical_shape[0]),
            cute.size(c_logical_shape[1]),
            cute.size(c_logical_shape[2]),
        )

        tile_sched_params = utils.ClcDynamicPersistentTileSchedulerParams(
            num_ctas_mnl, (*cluster_shape_mn, 1)
        )
        grid = utils.ClcDynamicPersistentTileScheduler.get_grid_shape(tile_sched_params)
        return tile_sched_params, grid
