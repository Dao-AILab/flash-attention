# Modified from CUTLASS example file, original copyright:
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from typing import Callable, Optional, Tuple, Union
import cuda.bindings.driver as cuda

import cutlass
from cutlass import Int32, const_expr
from cutlass.cutlass_dsl import dsl_user_op
import cutlass.cute as cute
import cutlass.testing as testing
import cutlass.utils as utils
from cutlass.utils.gemm.sm100 import (
    transform_partitioned_tensor_layout,
    epilogue_smem_copy_and_partition,
    epilogue_tmem_copy_and_partition,
)
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.cute.nvgpu import cpasync, tcgen05

from flash_attn.cute.compat import (
    LayoutEnum,
    SmemAllocator,
    TmemAllocator,
    get_smem_capacity_in_bytes,
)
from flash_attn.cute.copy_utils import atomic_add_fp32x4, tiled_copy_2d
from flash_attn.cute.flash_bwd_mla_det_reduce import (
    DUP_NEXT_SHIFT,
    DUP_OWNER_MASK,
    build_smem_dup_chain,
)
from flash_attn.cute.tile_scheduler import (
    DeterministicFoldedPartitionScheduler,
    SchedulingMode,
    TileSchedulerArguments,
)
from flash_attn.cute.utils import get_batch_from_cu_tensor


@dsl_user_op
def elem_pointer(x: cute.Tensor, coord, *, loc=None, ip=None) -> cute.Pointer:
    """
    Get a pointer to an element at the specified coordinate in a tensor.

    Args:
        x: The tensor (typically a shared memory tensor)
        coord: The coordinate tuple, can be hierarchical like (row, (col, cluster_idx))

    Returns:
        Pointer to the element at the specified coordinate
    """
    return x.iterator + cute.crd2idx(coord, x.layout, loc=loc, ip=ip)


class dKGemmKernel:
    # Extra ptxas flags (part of the compile key): no spills either way, -O2 +3-4%.
    ptxas_options = "-O2"

    def __init__(
        self,
        topk: int,
        heads: int,
        dim: int,
        varlen: bool,
        deterministic: bool = False,
    ):
        self.varlen = varlen
        self.topk = topk
        self.heads = heads
        self.dim = dim
        self.deterministic = deterministic
        # A operand dS'^T: (total_q, heads, topk), topk-major
        self.ab_dtype = cutlass.BFloat16
        self.a_major_mode = cute.nvgpu.OperandMajorMode.MN
        # B operand Q: (total_q, heads, dim), dim-major
        self.b_major_mode = cute.nvgpu.OperandMajorMode.MN
        # Index operand I: (total_q, seqlen_k)
        self.idx_dtype = cutlass.Int32

        # Output dKaccum: (total_q, seqlen_k, dim), dim-major
        self.c_dtype = cutlass.Float32
        self.c_layout = LayoutEnum.ROW_MAJOR

        self.acc_dtype = cutlass.Float32

        if self.topk % 256 == 1:
            # The kernel schedule requires 2CTA instructions with this tile shape
            self.cluster_shape_mn = (2, 1)
            self.use_2cta_instrs = True
        else:
            self.cluster_shape_mn = (1, 1)
            self.use_2cta_instrs = False
        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        self.atom_thr_size = 2 if self.use_2cta_instrs else 1
        self.cta_tile_shape_mnk = (128, 64, 1)
        self.mma_tiler_dK = (
            self.cta_tile_shape_mnk[0] * self.atom_thr_size,
            self.cta_tile_shape_mnk[1],
            1,
        )
        self.arch = "sm_100"

        self.occupancy = 1
        # Set specialized warp ids
        self.epilogue_warp_id = [0, 1, 2, 3]
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.threads_per_cta = 32 * len(
            [
                self.mma_warp_id,
                self.tma_warp_id,
                self.sched_warp_id,
                *self.epilogue_warp_id,
            ]
        )
        # Set barrier id for cta sync, epilogue sync and tmem ptr sync
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.I_load_bar_id = 3

    @cute.jit
    def __call__(
        self,
        dS: cute.Tensor,  # (batch, seqlen_q, heads, topk) or (total_q, heads, topk)
        I: cute.Tensor,  # (batch, seqlen_q, heads, topk) or (total_q, heads, topk)
        Q: cute.Tensor,  # (batch, seqlen_q, heads, dim) or (total_q, heads, dim)
        dKaccum: cute.Tensor,  # (batch, seqlen_k, dim) or (total_k, dim)
        cuSeqlensQ: Optional[cute.Tensor],  # (batch + 1,)
        cuSeqlensK: Optional[cute.Tensor],  # (batch + 1,)
        stream: cuda.CUstream,
    ):
        if const_expr(self.ab_dtype != dS.element_type):
            raise TypeError(f"Type must match: {self.ab_dtype} != {dS.element_type}")
        if const_expr(self.ab_dtype != Q.element_type):
            raise TypeError(f"Type must match: {self.ab_dtype} != {Q.element_type}")
        if const_expr(self.c_dtype != dKaccum.element_type):
            raise TypeError(f"Type must match: {self.c_dtype} != {dKaccum.element_type}")

        if const_expr(self.varlen):
            assert cuSeqlensQ is not None
            assert cuSeqlensK is not None

        num_det_workers = Int32(1)
        dk_worker_stride = cutlass.Int64(0)
        if const_expr(self.deterministic):
            assert not self.use_2cta_instrs, "deterministic dK kernel requires 1-CTA mode"
            num_det_workers = dKaccum.shape[0]
            dk_worker_stride = cutlass.Int64(dKaccum.stride[0])
            # Strip the leading worker mode here so downstream layout setup stays unchanged;
            # each CTA offsets by Int64(worker_idx) * dk_worker_stride (supports >2**31 elems).
            dKaccum = cute.make_tensor(
                dKaccum.iterator, cute.make_layout(dKaccum.shape[1:], stride=dKaccum.stride[1:])
            )

        # For non-varlen, group batch and seqlen modes into token mode
        if const_expr(not self.varlen):
            batch_size_q = dS.shape[0]
            seqlen_q_per_batch = dS.shape[1]
            batch_divmod = cute.FastDivmodDivisorV2(batch_size_q)
            seqlen_k_static = dKaccum.shape[1]
            dS = cute.group_modes(dS, 0, 2)
            I = cute.group_modes(I, 0, 2)
            Q = cute.group_modes(Q, 0, 2)
            dKaccum = cute.group_modes(dKaccum, 0, 2)
        else:
            batch_size_q = Int32(1)
            seqlen_q_per_batch = dS.shape[0]
            batch_divmod = cute.FastDivmodDivisorV2(0)
            seqlen_k_static = Int32(0)

        # Permute everything to (_, heads, tokens) for MMA
        dS_mkl = cute.make_tensor(dS.iterator, cute.select(dS.layout, [2, 1, 0]))
        I_ml = cute.make_tensor(I.iterator, cute.select(I.layout, [1, 0]))
        Q_nkl = cute.make_tensor(Q.iterator, cute.select(Q.layout, [2, 1, 0]))
        dKaccum_nl = cute.make_tensor(dKaccum.iterator, cute.select(dKaccum.layout, [1, 0]))

        # Configure tiled mma
        self.tiled_mma_dK = utils.sm100.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_dK[:2],
        )

        # Compute mma/cluster/tile shapes
        mma_inst_shape_k = cute.size(self.tiled_mma_dK.shape_mnk, mode=[2])
        mma_inst_tile_k = 4 if self.heads <= 64 else 8
        self.mma_tiler_dK = (
            self.mma_tiler_dK[0],
            self.mma_tiler_dK[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk_dK = (
            self.mma_tiler_dK[0] // self.atom_thr_size,
            self.mma_tiler_dK[1],
            self.mma_tiler_dK[2],
        )

        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (self.atom_thr_size,),
        )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        # Compute epilogue subtile shape for TMA store
        # self.epi_tile_dK = utils.sm100.compute_epilogue_tile_shape(
        #     self.cta_tile_shape_mnk_dK,
        #     self.use_2cta_instrs,
        #     self.c_layout,
        #     self.c_dtype,
        # )
        self.epi_tile_dK = (cute.make_layout(128), cute.make_layout(32))
        self.epi_tile_dK_width = cute.size(self.epi_tile_dK[1].shape)

        self.dK_smem_layout = utils.sm100.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile_dK, 1
        )

        smem_capacity = get_smem_capacity_in_bytes()

        # TMEM pipeline stages
        # 64 TMEM columns per stage, 8 stages can fit in TMEM
        self.num_acc_stage = 8
        self.num_tmem_alloc_cols = 512

        # SMEM pipeline stages
        # TMA load Q (persists for the whole token)
        self.num_Q_stage = 1
        assert const_expr(self.mma_tiler_dK[1] * self.num_Q_stage == self.dim)
        Q_smem_layout_stage_one = utils.sm100.make_smem_layout_b(
            self.tiled_mma_dK, self.mma_tiler_dK, self.ab_dtype, 1
        )
        Q_bytes = cute.size_in_bytes(self.ab_dtype, Q_smem_layout_stage_one) * self.num_Q_stage

        # TMA store-reduce dK
        self.num_c_stage = 2
        dK_bytes_per_stage = cute.size_in_bytes(self.c_dtype, self.dK_smem_layout)
        dK_bytes = dK_bytes_per_stage * self.num_c_stage

        # cp.async load I
        self.num_I_stage = 2
        self.I_smem_layout_staged = cute.make_layout(
            (self.mma_tiler_dK[0] // self.atom_thr_size, self.num_I_stage)
        )
        I_bytes = cute.size_in_bytes(self.idx_dtype, self.I_smem_layout_staged)

        # TMA load dS
        dS_smem_layout_stage_one = utils.sm100.make_smem_layout_a(
            self.tiled_mma_dK, self.mma_tiler_dK, self.ab_dtype, 1
        )
        dS_bytes_per_stage = cute.size_in_bytes(self.ab_dtype, dS_smem_layout_stage_one)

        mbar_helpers_bytes = 1024

        # Increase dS stages to fill SMEM
        self.num_dS_stage = (
            smem_capacity // self.occupancy - (mbar_helpers_bytes + dK_bytes + Q_bytes + I_bytes)
        ) // dS_bytes_per_stage
        dS_bytes = self.num_dS_stage * dS_bytes_per_stage

        # Increase dK stages to fill remainder
        self.num_c_stage += (
            smem_capacity // self.occupancy
            - (mbar_helpers_bytes + dK_bytes + dS_bytes + Q_bytes + I_bytes)
        ) // dK_bytes_per_stage

        # Increase I stages to fill remainder

        # Compute shared memory layout
        self.dS_smem_layout_staged = utils.sm100.make_smem_layout_a(
            self.tiled_mma_dK, self.mma_tiler_dK, self.ab_dtype, self.num_dS_stage
        )
        self.Q_smem_layout_staged = utils.sm100.make_smem_layout_b(
            self.tiled_mma_dK, self.mma_tiler_dK, self.ab_dtype, self.num_Q_stage
        )
        self.dK_smem_layout_staged = utils.sm100.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile_dK, self.num_c_stage
        )

        # TMA load for dS
        dS_op = utils.sm100.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, self.tiled_mma_dK.thr_id
        )
        self.dS_smem_layout = cute.slice_(self.dS_smem_layout_staged, (None, None, None, 0))
        tma_atom_dS, tma_tensor_dS = cute.nvgpu.make_tiled_tma_atom_A(
            dS_op,
            dS_mkl,
            self.dS_smem_layout,
            self.mma_tiler_dK,
            self.tiled_mma_dK,
            self.cluster_layout_vmnk.shape,
        )

        # TMA load for Q
        Q_op = utils.sm100.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, self.tiled_mma_dK.thr_id
        )
        self.Q_smem_layout = cute.slice_(self.Q_smem_layout_staged, (None, None, None, 0))
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_B(
            Q_op,
            Q_nkl,
            self.Q_smem_layout,
            self.mma_tiler_dK,
            self.tiled_mma_dK,
            self.cluster_layout_vmnk.shape,
        )
        self.Q_load_bytes = (
            cute.size_in_bytes(self.ab_dtype, self.Q_smem_layout) * self.atom_thr_size
        )

        self.dS_load_bytes = (
            cute.size_in_bytes(self.ab_dtype, self.dS_smem_layout) * self.atom_thr_size
        )

        # Vectorized 128-bit SMEM read-back for dKaccum: 8 threads x float4 = 128B (1 row of
        # 32 fp32 cols) per wave, 4 rows per warp per red.global.add.v4.f32 instruction.
        tiled_copy_dK = tiled_copy_2d(
            self.c_dtype, self.epi_tile_dK_width, 32 * len(self.epilogue_warp_id)
        )

        # cp.async load I: 1 warp copies 32 values, 4 warps copy 128 values
        copy_atom_I = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(),
            self.idx_dtype,
            num_bits_per_copy=32,
        )
        vI = cute.make_layout((1,))
        tI = cute.make_layout((128,))
        tiled_copy_I = cute.make_tiled_copy_tv(copy_atom_I, tI, vI)

        # Setup clc stage by default
        self.num_clc_stage = 1
        assert self.num_clc_stage == 1, "Only single-stage CLC pipeline is supported"

        # Response size is 4B * 4 elements
        self.num_clc_response_bytes = 16

        # Compute grid size and set up tile scheduler
        total_q = cute.size(dS_mkl.shape[2])
        cluster_shape_mnl = (*self.cluster_shape_mn, 1)
        if const_expr(self.deterministic):
            det_sched_args = TileSchedulerArguments(
                num_block=seqlen_q_per_batch,
                num_head=Int32(1),
                num_batch=batch_size_q,
                num_splits=num_det_workers,
                seqlen_k=Int32(0),
                headdim=self.dim,
                headdim_v=self.dim,
                total_q=total_q,
                tile_shape_mn=(1, 1),
                cluster_shape_mn=self.cluster_shape_mn,
                use_cluster_idx=False,
            )
            self.tile_sched_params = DeterministicFoldedPartitionScheduler.to_underlying_arguments(
                det_sched_args, scheduling_mode=SchedulingMode.STATIC
            )
            grid = DeterministicFoldedPartitionScheduler.get_grid_shape(self.tile_sched_params)
        else:
            num_ctas_mnl = (self.cluster_shape_mn[0] * total_q, self.cluster_shape_mn[1], 1)
            self.tile_sched_params = utils.ClcDynamicPersistentTileSchedulerParams(
                num_ctas_mnl, cluster_shape_mnl
            )
            grid = utils.ClcDynamicPersistentTileScheduler.get_grid_shape(self.tile_sched_params)

        # Define shared storage for kernel
        buffer_align_bytes = 1024
        clc_mbar_size = 0 if self.deterministic else 2
        clc_resp_size = 0 if self.deterministic else 4
        det_dup_size = self.mma_tiler_dK[0] if self.deterministic else 0
        det_flag_size = len(self.epilogue_warp_id) if self.deterministic else 0

        @cute.struct
        class SharedStorage:
            dS_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_dS_stage * 2]
            Q_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_Q_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, clc_mbar_size]
            clc_response: cute.struct.MemRange[cutlass.Int32, clc_resp_size]
            sEpiDupInfo: cute.struct.MemRange[Int32, det_dup_size]
            sEpiHasDup: cute.struct.MemRange[Int32, det_flag_size]
            sI: cute.struct.Align[
                cute.struct.MemRange[self.idx_dtype, cute.cosize(self.I_smem_layout_staged)],
                buffer_align_bytes,
            ]
            sdS: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(self.dS_smem_layout_staged)],
                buffer_align_bytes,
            ]
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(self.Q_smem_layout_staged)],
                buffer_align_bytes,
            ]
            sdK: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.dK_smem_layout_staged)],
                buffer_align_bytes,
            ]

        smem_cap = cutlass.memory.get_smem_capacity_in_bytes("sm_100")
        assert SharedStorage.size_in_bytes() <= smem_cap, (
            f"SharedStorage {SharedStorage.size_in_bytes()} B exceeds sm_100 capacity {smem_cap} B"
        )

        # Launch the kernel synchronously
        self.kernel(
            self.tiled_mma_dK,
            tma_atom_dS,
            tma_tensor_dS,
            tma_atom_Q,
            tma_tensor_Q,
            tiled_copy_dK,
            dKaccum_nl,
            tiled_copy_I,
            I_ml,
            batch_divmod,
            seqlen_k_static,
            cuSeqlensQ,
            cuSeqlensK,
            self.cluster_layout_vmnk,
            self.dS_smem_layout_staged,
            self.Q_smem_layout_staged,
            self.dK_smem_layout_staged,
            self.I_smem_layout_staged,
            self.epi_tile_dK,
            self.tile_sched_params,
            batch_size_q,
            dk_worker_stride,
            SharedStorage,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
        )

    # GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma_dK: cute.TiledMma,
        tma_atom_dS: cute.CopyAtom,
        mdS_mkl: cute.Tensor,
        tma_atom_Q: Optional[cute.CopyAtom],
        mQ_nkl: Optional[cute.Tensor],
        tiled_copy_dK: cute.TiledCopy,
        mdKaccum_nl: Optional[cute.Tensor],
        tiled_copy_I: cute.TiledCopy,
        mI_ml: cute.Tensor,
        batch_divmod: cute.FastDivmodDivisorV2,
        seqlen_k_static: Int32,
        cuSeqlensQ: Optional[cute.Tensor],
        cuSeqlensK: Optional[cute.Tensor],
        cluster_layout_vmnk: cute.Layout,
        dS_smem_layout_staged: cute.ComposedLayout,
        Q_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        dK_smem_layout_staged: Union[cute.ComposedLayout, cute.Layout],
        I_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        epi_tile_dK: cute.Tile,
        tile_sched_params: Union[
            utils.ClcDynamicPersistentTileSchedulerParams,
            DeterministicFoldedPartitionScheduler.Params,
        ],
        batch_size_q: Int32,
        dk_worker_stride: cutlass.Int64,
        SharedStorage: cutlass.Constexpr[Callable],
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_dS)
            cpasync.prefetch_descriptor(tma_atom_Q)

        #
        # Setup cta/thread coordinates
        #
        # Coords inside cluster
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % self.atom_thr_size
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_first_cta_in_cluster = cta_rank_in_cluster == 0
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        #

        smem = SmemAllocator()
        storage = smem.allocate(SharedStorage)

        # Initialize mainloop ab_pipeline (barrier) and states
        dS_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        dS_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        dS_producer, dS_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.dS_full_mbar_ptr.data_ptr(),
            num_stages=self.num_dS_stage,
            producer_group=dS_pipeline_producer_group,
            consumer_group=dS_pipeline_consumer_group,
            tx_count=self.dS_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()

        Q_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        Q_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        Q_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.Q_full_mbar_ptr.data_ptr(),
            num_stages=self.num_Q_stage,
            producer_group=Q_pipeline_producer_group,
            consumer_group=Q_pipeline_consumer_group,
            tx_count=self.Q_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if self.use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Initialize clc_pipeline (barrier) and states
        clc_pipeline = None
        clc_response_ptr = None
        clc_consumer_state = None
        if const_expr(not self.deterministic):
            clc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            cluster_size = cute.size(self.cluster_shape_mn)
            num_clc_consumer_threads = 32 * (
                1 + cluster_size * (1 + len(self.epilogue_warp_id) + 1)
            )
            clc_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_clc_consumer_threads
            )
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=self.num_clc_stage,
                producer_group=clc_pipeline_producer_group,
                consumer_group=clc_pipeline_consumer_group,
                tx_count=self.num_clc_response_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        # Tensor memory dealloc barrier init
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=self.use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        if const_expr(not self.deterministic):
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_clc_stage
            )

        #
        # Setup smem tensor A/B/C
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        sdS = storage.sdS.get_tensor(
            dS_smem_layout_staged.outer,
            swizzle=dS_smem_layout_staged.inner,
        )
        # (MMA_M, STAGE)
        sI = storage.sI.get_tensor(I_smem_layout_staged)

        sQ = storage.sQ.get_tensor(
            Q_smem_layout_staged.outer,
            swizzle=Q_smem_layout_staged.inner,
        )
        sdK = storage.sdK.get_tensor(
            dK_smem_layout_staged.outer,
            swizzle=dK_smem_layout_staged.inner,
        )

        #
        # Compute multicast mask for A/B buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if const_expr(self.is_a_mcast or self.is_b_mcast or self.use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, RestM, RestK, RestL)
        gdS_mkl = cute.local_tile(
            mdS_mkl, cute.slice_(self.mma_tiler_dK, (None, 0, None)), (None, None, None)
        )
        # (bM, RestM, RestL)
        gI_ml = cute.local_tile(mI_ml, cute.slice_(self.mma_tiler_dK, (None, 0, 0)), (None, None))
        # (bN, bK, RestN, RestK, RestL)
        gQ_nkl = cute.local_tile(
            mQ_nkl,
            cute.slice_(self.mma_tiler_dK, (0, None, None)),
            (None, None, None),
        )
        n_tile_cnt = cute.size(gQ_nkl, mode=[2])
        # (bN, RestN, RestL)
        gdKaccum_nl = cute.local_tile(
            mdKaccum_nl,
            cute.slice_(self.mma_tiler_dK, (0, None, 0)),
            (None, None),
        )

        m_tile_cnt = cute.size(gdS_mkl, mode=[2])
        k_tile_cnt = cute.size(gdS_mkl, mode=[3])
        assert const_expr(k_tile_cnt == 1)

        #
        # Partition global tensor for TiledMMA_A/B/C
        #
        thr_mma_dK = tiled_mma_dK.get_slice(mma_tile_coord_v)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgQ = thr_mma_dK.partition_B(gQ_nkl)

        # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
        tCgdKaccum_fake = thr_mma_dK.partition_C(
            cute.make_identity_tensor(
                cute.append(cute.slice_(self.mma_tiler_dK, (None, None, 0)), 1, up_to_rank=5)
            )
        )

        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgdS = thr_mma_dK.partition_A(gdS_mkl)

        #
        # Partition global/shared tensor for TMA load A/B
        #
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsdS, tAgdS = cpasync.tma_partition(
            tma_atom_dS,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sdS, 0, 3),
            cute.group_modes(tCgdS, 0, 3),
        )
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tBsQ, tBgQ = cpasync.tma_partition(
            tma_atom_Q,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(tCgQ, 0, 3),
        )

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrdS = tiled_mma_dK.make_fragment_A(sdS)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrQ = tiled_mma_dK.make_fragment_B(sQ)
        # (MMA, MMA_M, MMA_N)
        acc_shape_dK = tiled_mma_dK.partition_shape_C(self.mma_tiler_dK[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
        tCtdK_fake = tiled_mma_dK.make_fragment_C(cute.append(acc_shape_dK, self.num_acc_stage))

        #
        # Cluster wait before tensor memory alloc
        #
        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        #
        # Construct the scheduler
        #
        if const_expr(self.deterministic):
            tile_sched = DeterministicFoldedPartitionScheduler.create(tile_sched_params)
        else:
            tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                tile_sched_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
                clc_response_ptr,
            )
        work_tile = tile_sched.initial_work_tile_info()

        #
        # Specialized TMA load warp
        #

        if warp_idx == self.tma_warp_id:
            Q_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_Q_stage
            )
            #
            # Persistent tile scheduling loop
            #

            dS_producer.reset()
            peek_dS_empty_status = dS_producer.try_acquire()

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                if const_expr(self.deterministic):
                    if const_expr(self.varlen):
                        total_q_coord = cur_tile_coord[0]
                    else:
                        total_q_coord = cur_tile_coord[0] * batch_size_q + cur_tile_coord[2]
                else:
                    total_q_coord = cur_tile_coord[0] // self.cluster_shape_mn[0]

                #
                # Slice to per mma tile index
                #
                # ((atom_v, rest_v), RestM, RestK)
                tAgdS_slice = tAgdS[(None, None, None, total_q_coord)]
                # ((atom_v, rest_v), RestN, RestK)
                tBgQ_slice = tBgQ[(None, None, None, total_q_coord)]

                #
                # Tma load loop -- fully unrolled as all sizes are static
                #
                for m_tile in cutlass.range_constexpr(m_tile_cnt):
                    # Conditionally wait for AB buffer empty
                    dS_handle = dS_producer.acquire_and_advance(peek_dS_empty_status)

                    # TMA load dS
                    cute.copy(
                        tma_atom_dS,
                        tAgdS_slice[(None, m_tile, 0)],
                        tAsdS[(None, dS_handle.index)],
                        tma_bar_ptr=dS_handle.barrier,
                        mcast_mask=a_full_mcast_mask,
                    )

                    peek_dS_empty_status = dS_producer.try_acquire()

                    if m_tile == 0:
                        # TMA load Q only on first m-tile
                        for n_tile in cutlass.range_constexpr(n_tile_cnt):
                            Q_pipeline.producer_acquire(Q_producer_state)
                            Q_load_barrier = Q_pipeline.producer_get_barrier(Q_producer_state)
                            cute.copy(
                                tma_atom_Q,
                                tBgQ_slice[(None, n_tile, 0)],
                                tBsQ[(None, n_tile)],
                                tma_bar_ptr=Q_load_barrier,
                                mcast_mask=b_full_mcast_mask,
                            )
                            Q_pipeline.producer_commit(Q_producer_state)
                            Q_producer_state.advance()

                #
                # Advance to next tile
                #
                if const_expr(self.deterministic):
                    work_tile = tile_sched.advance_to_next_work()
                else:
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
            #
            # Wait A/B buffer empty
            #
            dS_producer.tail()
            Q_pipeline.producer_tail(Q_producer_state)

        #
        # Sched warp
        #
        elif warp_idx == self.sched_warp_id and is_first_cta_in_cluster:
            if const_expr(not self.deterministic):
                clc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.ProducerConsumer, self.num_clc_stage
                )
                while work_tile.is_valid_tile:
                    clc_pipeline.producer_acquire(clc_producer_state)
                    mbarrier_addr = clc_pipeline.producer_get_barrier(clc_producer_state)
                    tile_sched.advance_to_next_work(mbarrier_addr)
                    clc_producer_state.advance()

                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                clc_pipeline.producer_tail(clc_producer_state)

        #
        # Specialized MMA warp
        #
        elif warp_idx == self.mma_warp_id:
            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtdK_base = cute.make_tensor(tmem_ptr, tCtdK_fake.layout)

            #
            # Persistent tile scheduling loop
            #
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            Q_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_Q_stage
            )

            # Peek (try_wait) AB buffer full for k_tile = 0
            dS_consumer.reset()
            peek_dS_full_status = cutlass.Boolean(1)
            if is_leader_cta:
                peek_dS_full_status = dS_consumer.try_wait()

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                if const_expr(self.deterministic):
                    if const_expr(self.varlen):
                        total_q_coord = cur_tile_coord[0]
                    else:
                        total_q_coord = cur_tile_coord[0] * batch_size_q + cur_tile_coord[2]
                else:
                    total_q_coord = cur_tile_coord[0] // self.cluster_shape_mn[0]

                #
                # Mma mainloop
                #
                Q_consumer_state_wait = Q_consumer_state.clone()
                for m_tile in cutlass.range(m_tile_cnt):
                    if is_leader_cta:
                        # Conditionally wait for AB buffer full
                        dS_handle = dS_consumer.wait_and_advance(peek_dS_full_status)
                        for n_tile in cutlass.range_constexpr(n_tile_cnt):
                            tCtdK = tCtdK_base[(None, None, None, acc_producer_state.index)]
                            tiled_mma_dK.set(tcgen05.Field.ACCUMULATE, False)
                            acc_pipeline.producer_acquire(acc_producer_state)

                            if m_tile == 0:
                                Q_pipeline.consumer_wait(Q_consumer_state_wait)
                                Q_consumer_state_wait.advance()

                            num_kblocks = cute.size(tCrdS, mode=[2])
                            for kblk_idx in cutlass.range(num_kblocks, unroll_full=True):
                                cute.gemm(
                                    tiled_mma_dK,
                                    tCtdK,
                                    tCrdS[(None, None, kblk_idx, dS_handle.index)],
                                    tCrQ[(None, None, kblk_idx, n_tile)],
                                    tCtdK,
                                )
                                # Enable accumulate on tCtdK after first kblock
                                tiled_mma_dK.set(tcgen05.Field.ACCUMULATE, True)

                            if m_tile == m_tile_cnt - 1:
                                Q_pipeline.consumer_release(Q_consumer_state)
                                Q_consumer_state.advance()

                            acc_pipeline.producer_commit(acc_producer_state)
                            acc_producer_state.advance()
                        # Async arrive AB buffer empty
                        dS_handle.release()

                        peek_dS_full_status = dS_consumer.try_wait()
                    else:
                        for n_tile in cutlass.range_constexpr(n_tile_cnt):
                            acc_producer_state.advance()

                #
                # Advance to next tile
                #
                if const_expr(self.deterministic):
                    work_tile = tile_sched.advance_to_next_work()
                else:
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)

        #
        # Specialized epilogue warps
        #
        elif warp_idx < self.mma_warp_id:
            #
            # Alloc tensor memory buffer
            #
            tmem.allocate(self.num_tmem_alloc_cols)

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtdK_base = cute.make_tensor(tmem_ptr, tCtdK_fake.layout)

            # Both gemms share accumulator and TMA store pipelines
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                32 * len(self.epilogue_warp_id),
            )

            I_load_barrier = pipeline.NamedBarrier(
                barrier_id=self.I_load_bar_id,
                num_threads=32 * len(self.epilogue_warp_id),
            )

            # (EPI_TOPK, REST_TOPK, TOKENS)
            gI_tile = cute.local_tile(
                gI_ml,
                (epi_tile_dK[0],),
                (0 if is_leader_cta else 1, None, None),
            )

            thr_copy_I = tiled_copy_I.get_slice(tidx)
            # (COPY_ATOM, EPI_TOPK, REST_TOPK, TOKENS)
            tIgI = thr_copy_I.partition_S(gI_tile)
            # (COPY_ATOM, EPI_TOPK, STAGE)
            tIsI = thr_copy_I.partition_D(sI)

            if const_expr(self.deterministic):
                worker_idx = cute.arch.make_warp_uniform(cute.arch.block_idx()[0])
                gdKaccum_worker = cute.make_tensor(
                    gdKaccum_nl.iterator + cutlass.Int64(worker_idx) * dk_worker_stride,
                    gdKaccum_nl.layout,
                )
                sEpiDupInfo = storage.sEpiDupInfo.get_tensor(
                    cute.make_layout(self.mma_tiler_dK[0])
                )
                sEpiHasDup = storage.sEpiHasDup.get_tensor(
                    cute.make_layout(len(self.epilogue_warp_id))
                )
            else:
                gdKaccum_worker = gdKaccum_nl
                sEpiDupInfo = None
                sEpiHasDup = None

            num_subtiles_executed = 0
            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                if const_expr(self.deterministic):
                    if const_expr(self.varlen):
                        token = cutlass.Int64(cur_tile_coord[0])
                        batch = get_batch_from_cu_tensor(token, cuSeqlensQ)
                        seqlen_k_offset = cuSeqlensK[batch]
                        seqlen_k_limit = cuSeqlensK[batch + 1] - seqlen_k_offset
                    else:
                        batch = cur_tile_coord[2]
                        token = (
                            cutlass.Int64(cur_tile_coord[0]) * cutlass.Int64(batch_size_q)
                            + cutlass.Int64(batch)
                        )
                        seqlen_k_offset = Int32(0)  # unused
                        seqlen_k_limit = seqlen_k_static
                else:
                    token = cutlass.Int64(cur_tile_coord[0]) // self.cluster_shape_mn[0]
                    if const_expr(self.varlen):
                        batch = get_batch_from_cu_tensor(token, cuSeqlensQ)
                        seqlen_k_offset = cuSeqlensK[batch]
                        seqlen_k_limit = cuSeqlensK[batch + 1] - seqlen_k_offset
                    else:
                        _, batch = divmod(token, batch_divmod)
                        seqlen_k_offset = Int32(0)  # unused
                        seqlen_k_limit = seqlen_k_static

                sI_read_stage = 0
                sI_write_stage = 0

                # Prefetch load I
                I_load_barrier.arrive_and_wait()
                for m_tile in cutlass.range_constexpr(min(m_tile_cnt, self.num_I_stage - 1)):
                    cute.copy(
                        tiled_copy_I,
                        tIgI[(None, None, m_tile, token)],
                        tIsI[(None, None, sI_write_stage)],
                    )
                    cute.arch.cp_async_commit_group()
                    sI_write_stage = (sI_write_stage + 1) % self.num_I_stage

                for m_tile in cutlass.range(m_tile_cnt):
                    # cp.async load I for next m_tile (previous iteration's epilogue
                    # barriers ensure all threads have finished reading sI_write_stage)
                    if m_tile < m_tile_cnt - 1:
                        cute.copy(
                            tiled_copy_I,
                            tIgI[(None, None, m_tile + 1, token)],
                            tIsI[(None, None, sI_write_stage)],
                        )
                    cute.arch.cp_async_commit_group()
                    sI_write_stage = (sI_write_stage + 1) % self.num_I_stage
                    cute.arch.cp_async_wait_group(self.num_I_stage - 1)
                    I_load_barrier.arrive_and_wait()

                    sI_tile = sI[(None, sI_read_stage)]

                    for n_tile in cutlass.range_constexpr(n_tile_cnt):
                        # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
                        mma_tile_coord_mnl = (
                            m_tile,
                            n_tile,
                            token,
                        )
                        acc_consumer_state = self.epilogue_scatter_reduce(
                            tidx,
                            0 if is_leader_cta else 1,
                            tiled_copy_dK,
                            tCtdK_base,
                            sdK,
                            sI_tile,
                            gdKaccum_worker,
                            tCgdKaccum_fake,
                            batch,
                            seqlen_k_offset,
                            seqlen_k_limit,
                            epi_tile_dK,
                            num_subtiles_executed,
                            mma_tile_coord_mnl,
                            acc_consumer_state,
                            acc_pipeline,
                            sEpiDupInfo,
                            sEpiHasDup,
                        )
                        num_subtiles_executed += self.mma_tiler_dK[1] // cute.size(epi_tile_dK[1])
                    # Advance I consumer pipeline
                    sI_read_stage = (sI_read_stage + 1) % self.num_I_stage

                cute.arch.cp_async_wait_group(0)
                #
                # Advance to next tile
                #
                if const_expr(self.deterministic):
                    work_tile = tile_sched.advance_to_next_work()
                else:
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()

            # # Wait for C store complete
            # dK_pipeline.producer_tail()
            #
            # Dealloc the tensor memory buffer
            #
            tmem.relinquish_alloc_permit()
            I_load_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

    @cute.jit
    def epilogue_scatter_reduce(
        self,
        epi_tidx: Int32,
        cta_idx: Int32,
        tiled_copy_c: cute.TiledCopy,
        tCtAcc_base: cute.Tensor,
        sC: cute.Tensor,
        sI_tile: cute.Tensor,
        gC_base: cute.Tensor,
        tCgC_fake: cute.Tensor,
        batch: Int32,
        seqlen_k_offset: Int32,
        seqlen_k_limit: Int32,
        epi_tile: cute.Tile,
        num_subtiles_executed: Int32,
        mma_tile_coord_mnl: Tuple[Int32, Int32, cutlass.Int64],
        acc_consumer_state: pipeline.PipelineState,
        acc_pipeline: pipeline.PipelineAsync,
        sEpiDupInfo: Optional[cute.Tensor] = None,
        sEpiHasDup: Optional[cute.Tensor] = None,
    ) -> pipeline.PipelineState:
        # Layout transformation for tCgC_base
        # ((MMA_ATOM_M, MMA_ATOM_N), MMA_M, MMA_N, REST_M, REST_N, REST_L)
        # -> ((MMA_ATOM_M, MMA_M), (MMA_ATOM_N, MMA_N), REST_M, REST_N, REST_L)
        tCgC_fake = transform_partitioned_tensor_layout(tCgC_fake)

        # Layout transformation for tCtAcc_base
        # ((MMA_ATOM_M, MMA_ATOM_N), MMA_M, MMA_N, STAGE)
        # -> ((MMA_ATOM_M, MMA_M), (MMA_ATOM_N, MMA_N), STAGE)
        tCtAcc = transform_partitioned_tensor_layout(tCtAcc_base)

        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = epilogue_tmem_copy_and_partition(
            self,
            epi_tidx,
            tCtAcc,
            tCgC_fake,
            epi_tile,
            self.use_2cta_instrs,
        )

        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        tiled_copy_r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(
            self, tiled_copy_t2r, tTR_rC, epi_tidx, sC
        )

        # (EPI_TILE_N, EPI_N, RestN, RestL) -> (EPI_TILE_N, EPI_N, SEQLEN_K)
        gC_epi = cute.flat_divide(gC_base, (epi_tile[1],))
        gC_epi = gC_epi[None, None, mma_tile_coord_mnl[1], None]

        # Partition swizzled sC (128, 32, STAGE) for 128-bit LDS.128 read-back:
        # 8 threads per 32-float row (128B), 16 rows per wave -> 8 rows/thread.
        thr_copy_s2r = tiled_copy_c.get_slice(epi_tidx)
        # ((4, 1), 8, 1, STAGE)
        tSR_sC = thr_copy_s2r.partition_S(sC)
        tSR_rC = cute.make_fragment_like(tSR_sC[None, None, None, 0])
        cC = cute.make_identity_tensor(cute.product_each(sC.shape[:2]))
        tSR_cC = thr_copy_s2r.partition_S(cC)
        rows_per_thread = cute.size(tSR_sC.shape[1])
        col_in_subtile = tSR_cC[0, 0, 0][1]

        epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id,
            num_threads=32 * len(self.epilogue_warp_id),
        )

        # Cache this thread's 8 row indices once across both subtiles.
        rIdx = cute.make_rmem_tensor((rows_per_thread,), self.idx_dtype)
        for r in cutlass.range_constexpr(rows_per_thread):
            rIdx[r] = sI_tile[tSR_cC[0, r, 0][0]]

        # In deterministic mode, build a per-key duplicate linked list across the 128 keys in
        # sI_tile while waiting on the MMA accumulator. Duplicate chains merge in SMEM in fixed
        # slot order before a single vectorized red.global.add.v4.f32 per distinct key.
        rDupInfo = cute.make_rmem_tensor((rows_per_thread,), Int32)
        cta_has_dup = Int32(0)
        tile_m_keys = self.mma_tiler_dK[0]
        if const_expr(self.deterministic):
            cta_has_dup = build_smem_dup_chain(
                epi_tidx,
                sI_tile,
                sEpiDupInfo,
                sEpiHasDup,
                seqlen_k_limit,
                epilog_sync_barrier,
                tile_m_keys,
            )
            for r in cutlass.range_constexpr(rows_per_thread):
                rDupInfo[r] = sEpiDupInfo[tSR_cC[0, r, 0][0]]

        # Set tensor memory buffer for current tile
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N)
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]

        # Wait for accumulator buffer full
        acc_pipeline.consumer_wait(acc_consumer_state)

        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

        # Drain accumulator through swizzled SMEM and scatter with 16-B red.global.add.v4.f32.
        # Because num_c_stage >= 2, rotating c_buffer guarantees the previous subtile's SMEM
        # read has completed before its buffer is reused (separated by the next subtile's barrier).
        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
        for subtile_idx in cutlass.range_constexpr(subtile_cnt):
            tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
            cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()

            acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
            acc_vec = acc_vec.to(self.c_dtype)
            tRS_rC.store(acc_vec)

            c_buffer = (num_subtiles_executed + subtile_idx) % self.num_c_stage
            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
            cute.arch.fence_view_async_shared()
            epilog_sync_barrier.arrive_and_wait()

            # Release TMEM accumulator as soon as all epilogue threads finish the last t2r load.
            if const_expr(subtile_idx == subtile_cnt - 1):
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)

            cute.copy(tiled_copy_c, tSR_sC[(None, None, None, c_buffer)], tSR_rC)

            if const_expr(self.deterministic):
                if cta_has_dup != Int32(0):
                    for r in cutlass.range_constexpr(rows_per_thread):
                        seqlen_k_idx_in_batch = rIdx[r]
                        r_self = tSR_cC[0, r, 0][0]
                        info = rDupInfo[r]
                        owner_r = info & Int32(DUP_OWNER_MASK)
                        if (
                            (seqlen_k_idx_in_batch >= 0)
                            & (seqlen_k_idx_in_batch < seqlen_k_limit)
                            & (owner_r == r_self)
                        ):
                            a = tSR_rC[0, r, 0]
                            b = tSR_rC[1, r, 0]
                            c_val = tSR_rC[2, r, 0]
                            d_val = tSR_rC[3, r, 0]
                            q = info >> Int32(DUP_NEXT_SHIFT)
                            while q < Int32(tile_m_keys):
                                a = a + sC[q, col_in_subtile, c_buffer]
                                b = b + sC[q, col_in_subtile + Int32(1), c_buffer]
                                c_val = c_val + sC[q, col_in_subtile + Int32(2), c_buffer]
                                d_val = d_val + sC[q, col_in_subtile + Int32(3), c_buffer]
                                q = sEpiDupInfo[q] >> Int32(DUP_NEXT_SHIFT)
                            if const_expr(self.varlen):
                                seqlen_k_idx = seqlen_k_idx_in_batch + seqlen_k_offset
                            else:
                                seqlen_k_idx = (batch, seqlen_k_idx_in_batch)
                            ptr = elem_pointer(gC_epi, (col_in_subtile, subtile_idx, seqlen_k_idx))
                            atomic_add_fp32x4(a, b, c_val, d_val, ptr)
                else:
                    for r in cutlass.range_constexpr(rows_per_thread):
                        seqlen_k_idx_in_batch = rIdx[r]
                        if (seqlen_k_idx_in_batch >= 0) & (seqlen_k_idx_in_batch < seqlen_k_limit):
                            if const_expr(self.varlen):
                                seqlen_k_idx = seqlen_k_idx_in_batch + seqlen_k_offset
                            else:
                                seqlen_k_idx = (batch, seqlen_k_idx_in_batch)
                            ptr = elem_pointer(gC_epi, (col_in_subtile, subtile_idx, seqlen_k_idx))
                            atomic_add_fp32x4(
                                tSR_rC[0, r, 0],
                                tSR_rC[1, r, 0],
                                tSR_rC[2, r, 0],
                                tSR_rC[3, r, 0],
                                ptr,
                            )
            else:
                for r in cutlass.range_constexpr(rows_per_thread):
                    seqlen_k_idx_in_batch = rIdx[r]
                    if (seqlen_k_idx_in_batch >= 0) & (seqlen_k_idx_in_batch < seqlen_k_limit):
                        if const_expr(self.varlen):
                            seqlen_k_idx = seqlen_k_idx_in_batch + seqlen_k_offset
                        else:
                            seqlen_k_idx = (batch, seqlen_k_idx_in_batch)
                        ptr = elem_pointer(gC_epi, (col_in_subtile, subtile_idx, seqlen_k_idx))
                        atomic_add_fp32x4(
                            tSR_rC[0, r, 0],
                            tSR_rC[1, r, 0],
                            tSR_rC[2, r, 0],
                            tSR_rC[3, r, 0],
                            ptr,
                        )

        if const_expr(self.deterministic):
            # Order all reductions from this m_tile before any warp in the next m_tile can touch
            # the same key in this CTA's private accumulator slice, and before sEpiDupInfo reuse.
            cute.arch.fence_acq_rel_cta()
            epilog_sync_barrier.arrive_and_wait()

        acc_consumer_state.advance()
        return acc_consumer_state

    def check_can_implement(self):
        """Check if parameters are valid.

        :raises testing.CantImplementError: If the mma tiler, cluster shape, or alignments are invalid
        """
        if self.dim != 64:
            raise testing.CantImplementError(f"Only dim = 64 supported for dK gemm, got {self.dim}")
        # Check valid MMA tile shape and cluster shape
        if not (
            (not self.use_2cta_instrs and self.mma_tiler_dK[0] in [64, 128])
            or (self.use_2cta_instrs and self.mma_tiler_dK[0] in [128, 256])
        ):
            raise testing.CantImplementError(
                f"Invalid mma tiler & use_2cta_instrs: {self.mma_tiler_dK}, {self.use_2cta_instrs}"
            )
        if self.mma_tiler_dK[1] not in range(32, 257, 32):
            raise testing.CantImplementError(f"Invalid mma tiler N: {self.mma_tiler_dK[1]}")
        # Skip illegal cluster shape
        if self.cluster_shape_mn[0] % (2 if self.use_2cta_instrs else 1) != 0:
            raise testing.CantImplementError(f"Invalid cluster shape M: {self.cluster_shape_mn[0]}")
        # Skip invalid cluster shape
        is_power_of_2 = lambda x: x > 0 and (x & (x - 1)) == 0
        if (
            self.cluster_shape_mn[0] * self.cluster_shape_mn[1] > 16
            or self.cluster_shape_mn[0] <= 0
            or self.cluster_shape_mn[1] <= 0
            or not is_power_of_2(self.cluster_shape_mn[0])
            or not is_power_of_2(self.cluster_shape_mn[1])
        ):
            raise testing.CantImplementError(f"Invalid cluster shape: {self.cluster_shape_mn}")

        # Check that all tensors are 16B aligned for TMA

        def check_contiguous_16B_alignment(dtype, num_major_elements):
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0

        if (
            not check_contiguous_16B_alignment(self.ab_dtype, self.topk)
            or not check_contiguous_16B_alignment(self.ab_dtype, self.dim)
            or not check_contiguous_16B_alignment(self.c_dtype, self.dim)
        ):
            raise testing.CantImplementError(
                f"Invalid tensor alignment: {self.ab_dtype=}, {self.c_dtype=}, {self.topk=}, {self.dim=}"
            )
