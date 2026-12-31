# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
# SM120/SM121 (Blackwell GeForce / RTX PRO 6000 / DGX Spark) block-scaled MXFP8 QK forward pass
# with BF16 PV (E4M3FN Q/K, UE8M0 scales per 32 head_dim elements, BF16 V/P/O).

from functools import partial
from types import SimpleNamespace
from typing import Callable, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.utils import blackwell_helpers as sm120_utils
from cutlass.utils import blockscaled_layout
from quack import layout_utils

from flash_attn.cute import ampere_helpers as sm80_utils
from flash_attn.cute import utils
from flash_attn.cute.block_info import BlockInfo
from flash_attn.cute.compat import SmemAllocator
from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
from flash_attn.cute.mask import AttentionMask
from flash_attn.cute.named_barrier import NamedBarrierFwd
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from flash_attn.cute.softmax import Softmax, apply_score_mod_inner
from flash_attn.cute.tile_scheduler import SingleTileScheduler, TileSchedulerArguments
from flash_attn.cute.utils import AuxData

MXFP8_SF_VEC_SIZE = 32
MXFP8_SF_CHUNK_BYTES = 512


def _fp8_smem_layout_atom(tile_k: int) -> cute.ComposedLayout:
    kind = (
        warpgroup.SmemLayoutAtomKind.K_SW128
        if tile_k % 128 == 0
        else warpgroup.SmemLayoutAtomKind.K_SW64
    )
    return warpgroup.make_smem_layout_atom(kind, cutlass.Float8E4M3FN)


@cute.jit
def _gemm_mxfp8_sm120(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCrSFA: cute.Tensor,
    tCrSFB: cute.Tensor,
    tCsA: cute.Tensor,
    tCsB: cute.Tensor,
    tCsSFA_f: cute.Tensor,
    tCsSFB_f: cute.Tensor,
    smem_thr_copy_A: cute.TiledCopy,
    smem_thr_copy_B: cute.TiledCopy,
    smem_tiled_copy_SFA: cute.TiledCopy,
    smem_tiled_copy_SFB: cute.TiledCopy,
    tCrSFA_f: cute.Tensor,
    tCrSFB_f: cute.Tensor,
) -> None:
    tCrA_cv = smem_thr_copy_A.retile(tCrA)
    tCrB_cv = smem_thr_copy_B.retile(tCrB)
    num_k = cute.size(tCsA.shape[2])
    cute.copy(smem_thr_copy_A, tCsA[None, None, 0], tCrA_cv[None, None, 0])
    cute.copy(smem_thr_copy_B, tCsB[None, None, 0], tCrB_cv[None, None, 0])
    cute.copy(
        smem_tiled_copy_SFA,
        cute.filter_zeros(tCsSFA_f[None, None, 0, 0]),
        cute.filter_zeros(tCrSFA_f[None, None, 0]),
    )
    cute.copy(
        smem_tiled_copy_SFB,
        cute.filter_zeros(tCsSFB_f[None, None, 0, 0]),
        cute.filter_zeros(tCrSFB_f[None, None, 0]),
    )
    for k in cutlass.range_constexpr(num_k):
        if const_expr(k < num_k - 1):
            cute.copy(smem_thr_copy_A, tCsA[None, None, k + 1], tCrA_cv[None, None, k + 1])
            cute.copy(smem_thr_copy_B, tCsB[None, None, k + 1], tCrB_cv[None, None, k + 1])
            cute.copy(
                smem_tiled_copy_SFA,
                cute.filter_zeros(tCsSFA_f[None, None, k + 1, 0]),
                cute.filter_zeros(tCrSFA_f[None, None, k + 1]),
            )
            cute.copy(
                smem_tiled_copy_SFB,
                cute.filter_zeros(tCsSFB_f[None, None, k + 1, 0]),
                cute.filter_zeros(tCrSFB_f[None, None, k + 1]),
            )
        cute.gemm(
            tiled_mma,
            acc,
            [tCrA[None, None, k], tCrSFA[None, None, k]],
            [tCrB[None, None, k], tCrSFB[None, None, k]],
            acc,
        )


# n-pipelining pv lowers register pressure while iterating both mma atoms per ldmatrix copy
# unit stride-0 n mode keeps warp.MmaF16BF16Op cute.gemm rank-valid without copying
@cute.jit
def _gemm_pv_sm120(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCsB: cute.Tensor,
    smem_thr_copy_B: cute.TiledCopy,
) -> None:
    tCrB_cv = smem_thr_copy_B.retile(tCrB)
    num_n_copy = cute.size(tCsB.shape[1])
    num_n_mma = cute.size(tCrB.shape[1])
    n_per_copy = num_n_mma // num_n_copy
    num_k = cute.size(tCrA.shape[2])
    if const_expr(num_n_mma != num_n_copy * n_per_copy or cute.size(acc.shape[2]) != num_n_mma):
        raise ValueError("unexpected N-mode tiling in _gemm_pv_sm120")
    one_layout = cute.make_layout((1,), stride=(0,))
    for k in cutlass.range_constexpr(num_k):
        cute.copy(smem_thr_copy_B, tCsB[None, 0, k], tCrB_cv[None, 0, k])
        tCrA_k = tCrA[None, None, k]
        for n_c in cutlass.range_constexpr(num_n_copy):
            if const_expr(n_c < num_n_copy - 1):
                cute.copy(smem_thr_copy_B, tCsB[None, n_c + 1, k], tCrB_cv[None, n_c + 1, k])
            for n_sub in cutlass.range_constexpr(n_per_copy):
                n = n_c * n_per_copy + n_sub
                tCrB_nk = cute.make_tensor(
                    tCrB[None, n, k].iterator,
                    cute.append(tCrB[None, n, k].layout, one_layout),
                )
                acc_n = cute.make_tensor(
                    acc[None, None, n].iterator,
                    cute.append(acc[None, None, n].layout, one_layout),
                )
                cute.gemm(tiled_mma, acc_n, tCrA_k, tCrB_nk, acc_n)


class FlashAttentionForwardMxfp8Sm120:
    ptxas_options = ""

    def __init__(
        self,
        head_dim: int,
        head_dim_v: Optional[int] = None,
        qhead_per_kvhead: int = 1,
        is_causal: bool = False,
        is_local: bool = False,
        tile_m: int = 128,
        tile_n: int = 128,
        num_threads: int = 256,
        score_mod: Optional[cutlass.Constexpr] = None,
        mask_mod: Optional[cutlass.Constexpr] = None,
        has_aux_tensors: bool = False,
    ):
        self.q_dtype = cutlass.Float8E4M3FN
        self.k_dtype = cutlass.Float8E4M3FN
        self.v_dtype = cutlass.BFloat16
        self.o_dtype = cutlass.BFloat16
        self.sf_dtype = cutlass.Float8E8M0FNU
        head_dim_v = head_dim_v if head_dim_v is not None else head_dim
        if head_dim not in (64, 128) or head_dim_v not in (64, 128):
            raise ValueError(
                f"SM120 MXFP8 QK forward supports head dims 64 and 128, got ({head_dim}, {head_dim_v})"
            )
        if tile_m != 128 or tile_n != 128 or num_threads != 256:
            raise ValueError(
                "SM120 MXFP8 QK forward requires tile_m=128, tile_n=128, num_threads=256"
            )
        if qhead_per_kvhead < 1:
            raise ValueError(f"qhead_per_kvhead must be >= 1, got {qhead_per_kvhead}")
        self.tile_hdim = head_dim
        self.tile_hdimv = head_dim_v
        self.num_epilogue_threads = num_threads
        self.qhead_per_kvhead = qhead_per_kvhead
        self.is_causal = is_causal
        self.is_local = is_local
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.num_threads = num_threads
        self.score_mod = score_mod
        self.mask_mod = mask_mod
        self.qk_acc_dtype = Float32
        self.score_vec_size: cutlass.Constexpr = getattr(
            score_mod, "__vec_size__", 1 if cutlass.const_expr(has_aux_tensors) else 2
        )
        if self.score_vec_size > 2:
            raise ValueError(
                f"score_mod vec_size {self.score_vec_size} not supported on SM120 MXFP8"
            )
        self.mask_vec_size: cutlass.Constexpr = getattr(mask_mod, "__vec_size__", 1)
        if self.mask_vec_size > 1:
            raise ValueError("mask_mod vec_size > 1 not supported on SM120 MXFP8")
        self.sf_k = max(128, head_dim)

    def _get_tiled_mma(self):
        tiled_mma_qk = cute.make_tiled_mma(
            warp.MmaMXF8Op(cutlass.Float8E4M3FN, Float32, cutlass.Float8E8M0FNU),
            (8, 1, 1),
            permutation_mnk=(128, 16, 32),
        )
        tiled_mma_pv = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)),
            (8, 1, 1),
            permutation_mnk=(128, 16, 16),
        )
        return tiled_mma_qk, tiled_mma_pv

    def _setup_attributes(self, tiled_mma_qk: cute.TiledMma):
        sQ_atom = _fp8_smem_layout_atom(self.tile_hdim)
        sK_atom = _fp8_smem_layout_atom(self.tile_hdim)
        sV_atom = sm80_utils.get_smem_layout_atom(cutlass.BFloat16, self.tile_hdimv)
        self.sQ_layout = cute.tile_to_shape(sQ_atom, (self.tile_m, self.tile_hdim), (0, 1))
        self.sK_layout = cute.tile_to_shape(sK_atom, (self.tile_n, self.tile_hdim, 1), (0, 1, 2))
        self.sV_layout = cute.tile_to_shape(sV_atom, (self.tile_n, self.tile_hdimv, 1), (0, 1, 2))
        self.sO_layout = cute.tile_to_shape(sV_atom, (self.tile_m, self.tile_hdimv), (0, 1))
        self.sSFQ_layout = blockscaled_layout.sm120_make_smem_layout_sfa(
            tiled_mma_qk, (self.tile_m, self.tile_n, self.sf_k), MXFP8_SF_VEC_SIZE, 1
        )
        self.sSFK_layout = blockscaled_layout.sm120_make_smem_layout_sfb(
            tiled_mma_qk, (self.tile_m, self.tile_n, self.sf_k), MXFP8_SF_VEC_SIZE, 1
        )
        atom_fp8 = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.Float8E4M3FN,
            num_bits_per_copy=128,
        )
        atom_bf16 = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.BFloat16,
            num_bits_per_copy=128,
        )
        atom_o = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        tQK_dim1 = sQ_atom.outer.shape[1] // 16
        tV_dim1 = sV_atom.outer.shape[1] // 8
        assert self.num_threads % tQK_dim1 == 0
        assert self.num_threads % tV_dim1 == 0
        assert self.tile_m % (self.num_threads // tQK_dim1) == 0
        assert self.tile_m % (self.num_threads // tV_dim1) == 0
        self.gmem_tiled_copy_Q = cute.make_tiled_copy_tv(
            atom_fp8,
            cute.make_ordered_layout((self.num_threads // tQK_dim1, tQK_dim1), order=(1, 0)),
            cute.make_layout((1, 16)),
        )
        self.gmem_tiled_copy_K = cute.make_tiled_copy_tv(
            atom_fp8,
            cute.make_ordered_layout((self.num_threads // tQK_dim1, tQK_dim1), order=(1, 0)),
            cute.make_layout((1, 16)),
        )
        self.gmem_tiled_copy_V = cute.make_tiled_copy_tv(
            atom_bf16,
            cute.make_ordered_layout((self.num_threads // tV_dim1, tV_dim1), order=(1, 0)),
            cute.make_layout((1, 8)),
        )
        self.gmem_tiled_copy_O = cute.make_tiled_copy_tv(
            atom_o,
            cute.make_ordered_layout((self.num_threads // tV_dim1, tV_dim1), order=(1, 0)),
            cute.make_layout((1, 8)),
        )

    def _get_shared_storage_cls(self):
        sV_struct = cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, cute.cosize(self.sV_layout)], 1024
        ]
        sQ_struct = cute.struct.Align[
            cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(self.sQ_layout)], 1024
        ]
        sK_struct = cute.struct.Align[
            cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(self.sK_layout)], 1024
        ]
        sSFQ_struct = cute.struct.Align[
            cute.struct.MemRange[cutlass.Float8E8M0FNU, MXFP8_SF_CHUNK_BYTES], 128
        ]
        sSFK_struct = cute.struct.Align[
            cute.struct.MemRange[cutlass.Float8E8M0FNU, MXFP8_SF_CHUNK_BYTES], 128
        ]

        @cute.struct
        class SharedStorage:
            sV: sV_struct
            sQ: sQ_struct
            sK: sK_struct
            sSFQ: sSFQ_struct
            sSFK: sSFK_struct

        return SharedStorage

    @cute.jit
    def load_Q(self, gmem_thr_copy, gQ, sQ, block, seqlen):
        tQsQ, tQgQ = gmem_thr_copy.partition_D(sQ), gmem_thr_copy.partition_S(gQ)
        cQ = cute.make_identity_tensor((self.tile_m, self.tile_hdim))
        tQcQ = gmem_thr_copy.partition_S(cQ)
        t0QcQ = gmem_thr_copy.get_slice(0).partition_S(cQ)
        for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
            if t0QcQ[0, m, 0][0] < seqlen - block * self.tile_m - tQcQ[0][0]:
                cute.copy(
                    gmem_thr_copy,
                    tQgQ[None, m, None],
                    tQsQ[None, m, None],
                )

    @cute.jit
    def load_K(self, gmem_tiled_copy, tKgK, tKsK, tKcK, t0KcK, block, seqlen, need_predicates):
        if const_expr(need_predicates):
            seqlen_limit = seqlen - block * self.tile_n - tKcK[0][0]
            for n in cutlass.range_constexpr(cute.size(tKsK.shape[1])):
                if t0KcK[0, n, 0][0] < seqlen_limit:
                    cute.copy(
                        gmem_tiled_copy,
                        tKgK[None, n, None, block],
                        tKsK[None, n, None, 0],
                    )
        else:
            cute.copy(
                gmem_tiled_copy,
                tKgK[None, None, None, block],
                tKsK[None, None, None, 0],
            )

    @cute.jit
    def load_V(self, gmem_tiled_copy, tVgV, tVsV, tVcV, t0VcV, block, seqlen, need_predicates):
        if const_expr(need_predicates):
            for n in cutlass.range_constexpr(cute.size(tVsV.shape[1])):
                predicate_n = t0VcV[0, n, 0][0] < seqlen - block * self.tile_n - tVcV[0][0]
                predicate = cute.make_rmem_tensor(
                    cute.make_layout(
                        (cute.size(tVcV, mode=[0, 1]), cute.size(tVcV, mode=[2])),
                        stride=(cute.size(tVcV, mode=[2]), 1),
                    ),
                    cutlass.Boolean,
                )
                for k in cutlass.range_constexpr(cute.size(predicate.shape[1])):
                    for i in cutlass.range_constexpr(cute.size(predicate.shape[0])):
                        predicate[i, k] = predicate_n
                cute.copy(
                    gmem_tiled_copy,
                    tVgV[None, n, None, block],
                    tVsV[None, n, None, 0],
                    pred=predicate,
                )
        else:
            cute.copy(
                gmem_tiled_copy,
                tVgV[None, None, None, block],
                tVsV[None, None, None, 0],
            )

    @cute.jit
    def load_sf(self, mSF, sSF, offset_bytes, tidx):
        if tidx < 32:
            atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                cutlass.Uint8,
                num_bits_per_copy=128,
            )
            tiled_copy = cute.make_tiled_copy_tv(
                atom,
                cute.make_ordered_layout((32, 1), order=(1, 0)),
                cute.make_layout((1, 16)),
            )
            sf_layout = cute.make_layout((32, 16), stride=(16, 1))
            g = cute.make_tensor(cute.recast_ptr(mSF.iterator, dtype=cutlass.Uint8), sf_layout)
            g = cute.domain_offset((offset_bytes // 16, 0), g)
            s = cute.make_tensor(cute.recast_ptr(sSF.iterator, dtype=cutlass.Uint8), sf_layout)
            thr = tiled_copy.get_slice(tidx)
            cute.copy(tiled_copy, thr.partition_S(g), thr.partition_D(s))

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mSFQ: cute.Tensor,
        mSFK: cute.Tensor,
        softmax_scale: Float32,
        window_size_left: Int32 | int | None = None,
        window_size_right: Int32 | int | None = None,
        learnable_sink: Optional[cute.Tensor] = None,
        aux_data: AuxData = AuxData(),
        stream: cuda.CUstream = None,
    ):
        if const_expr(
            mQ.element_type != cutlass.Float8E4M3FN or mK.element_type != cutlass.Float8E4M3FN
        ):
            raise TypeError("Q/K must be Float8E4M3FN")
        if const_expr(mV.element_type != cutlass.BFloat16 or mO.element_type != cutlass.BFloat16):
            raise TypeError("V/O must be BFloat16")
        tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()
        self._setup_attributes(tiled_mma_qk)
        SharedStorage = self._get_shared_storage_cls()
        mQ, mK, mV, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mO)]
        mQ, mO = [
            cute.make_tensor(t.iterator, cute.select(t.layout, mode=[1, 3, 2, 0])) for t in (mQ, mO)
        ]
        mK, mV = [
            cute.make_tensor(t.iterator, cute.select(t.layout, mode=[1, 3, 2, 0])) for t in (mK, mV)
        ]
        if const_expr(mLSE is not None):
            mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=[2, 1, 0]))
        tile_sched_args = TileSchedulerArguments(
            num_block=cute.ceil_div(cute.size(mQ.shape[0]), self.tile_m),
            num_head=cute.size(mQ.shape[2]),
            num_batch=cute.size(mQ.shape[3]),
            num_splits=1,
            seqlen_k=0,
            headdim=mQ.shape[1],
            headdim_v=mV.shape[1],
            total_q=cute.size(mQ.shape[0]) * cute.size(mQ.shape[3]),
            tile_shape_mn=(self.tile_m, self.tile_n),
            qhead_per_kvhead_packgqa=1,
        )
        tile_sched_params = SingleTileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = SingleTileScheduler.get_grid_shape(tile_sched_params)
        softmax_scale_log2, softmax_scale = utils.compute_softmax_scale_log2(
            softmax_scale, self.score_mod
        )
        self.kernel(
            mQ,
            mK,
            mV,
            mO,
            mLSE,
            mSFQ,
            mSFK,
            softmax_scale_log2,
            softmax_scale,
            window_size_left,
            window_size_right,
            learnable_sink,
            self.sQ_layout,
            self.sK_layout,
            self.sV_layout,
            self.sO_layout,
            self.sSFQ_layout,
            self.sSFK_layout,
            self.gmem_tiled_copy_Q,
            self.gmem_tiled_copy_K,
            self.gmem_tiled_copy_V,
            self.gmem_tiled_copy_O,
            tiled_mma_qk,
            tiled_mma_pv,
            SharedStorage,
            tile_sched_params,
            SingleTileScheduler,
            aux_data,
        ).launch(
            grid=grid_dim,
            block=[self.num_threads, 1, 1],
            smem=max(
                SharedStorage.size_in_bytes(),
                cute.cosize(self.sO_layout) * self.o_dtype.width // 8,
            ),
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
        mSFQ: cute.Tensor,
        mSFK: cute.Tensor,
        softmax_scale_log2: Float32,
        softmax_scale: Optional[Float32],
        window_size_left: Int32 | int | None,
        window_size_right: Int32 | int | None,
        learnable_sink: Optional[cute.Tensor],
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        sSFQ_layout: cute.Layout,
        sSFK_layout: cute.Layout,
        gmem_tiled_copy_Q: cute.TiledCopy,
        gmem_tiled_copy_K: cute.TiledCopy,
        gmem_tiled_copy_V: cute.TiledCopy,
        gmem_tiled_copy_O: cute.TiledCopy,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        tile_sched_params,
        TileScheduler: cutlass.Constexpr[Callable],
        aux_data: AuxData = AuxData(),
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tile_scheduler = TileScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        if work_tile.is_valid_tile:
            m_block, num_head, batch_idx, _ = work_tile.tile_idx
            block_info = BlockInfo(
                self.tile_m,
                self.tile_n,
                self.is_causal,
                self.is_local,
                False,
                window_size_left,
                window_size_right,
                qhead_per_kvhead_packgqa=1,
            )
            seqlen = SeqlenInfoQK.create(
                batch_idx=batch_idx,
                seqlen_q_static=mQ.shape[0],
                seqlen_k_static=mK.shape[0],
                tile_m=self.tile_m,
                tile_n=self.tile_n,
            )
            n_block_min, n_block_max = block_info.get_n_block_min_max(seqlen, m_block)
            num_head_kv = num_head // self.qhead_per_kvhead
            mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, num_head]
            mK_cur = mK[None, None, num_head_kv, batch_idx]
            mV_cur = mV[None, None, num_head_kv, batch_idx]
            gQ = cute.local_tile(mQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
            gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (None, 0))
            gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdimv), (None, 0))
            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sQ = storage.sQ.get_tensor(sQ_layout)
            sK = storage.sK.get_tensor(sK_layout)
            sV = storage.sV.get_tensor(sV_layout)
            sSFQ = storage.sSFQ.get_tensor(sSFQ_layout)
            sSFK = storage.sSFK.get_tensor(sSFK_layout)
            sVt = layout_utils.transpose_view(sV)
            gmem_thr_copy_K = gmem_tiled_copy_K.get_slice(tidx)
            gmem_thr_copy_V = gmem_tiled_copy_V.get_slice(tidx)
            tKsK = gmem_thr_copy_K.partition_D(sK)
            tVsV = gmem_thr_copy_V.partition_D(sV)
            tKgK = gmem_thr_copy_K.partition_S(gK)
            tVgV = gmem_thr_copy_V.partition_S(gV)
            thr_mma_qk = tiled_mma_qk.get_slice(tidx)
            thr_mma_pv = tiled_mma_pv.get_slice(tidx)
            tSrQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ))
            tSrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK[None, None, 0]))
            tOrVt = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sVt[None, None, 0]))
            acc_shape_O = thr_mma_pv.partition_shape_C((self.tile_m, self.tile_hdimv))
            acc_O = cute.make_rmem_tensor(acc_shape_O, Float32)
            acc_O.fill(0.0)
            smem_copy_atom_QK = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.Float8E4M3FN
            )
            smem_copy_atom_V = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16
            )
            smem_thr_copy_Q = utils.make_tiled_copy_A(smem_copy_atom_QK, tiled_mma_qk).get_slice(
                tidx
            )
            smem_thr_copy_K = utils.make_tiled_copy_B(smem_copy_atom_QK, tiled_mma_qk).get_slice(
                tidx
            )
            smem_thr_copy_V = utils.make_tiled_copy_B(smem_copy_atom_V, tiled_mma_pv).get_slice(
                tidx
            )
            tSsQ = smem_thr_copy_Q.partition_S(sQ)
            tSsK = smem_thr_copy_K.partition_S(sK)
            tOsVt = smem_thr_copy_V.partition_S(sVt)
            raw_SFQ = sm120_utils.partition_fragment_SFA(sSFQ[None, None, 0], thr_mma_qk, tidx)
            tSrSFQ = cute.group_modes(raw_SFQ, 2, cute.rank(raw_SFQ))
            raw_SFK = sm120_utils.partition_fragment_SFB(sSFK[None, None, 0], thr_mma_qk, tidx)
            tSrSFK = cute.group_modes(raw_SFK, 2, cute.rank(raw_SFK))
            atom_copy_SF = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.sf_dtype)
            smem_tiled_copy_SFA = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFA_TV(tiled_mma_qk),
                (
                    cute.size(tiled_mma_qk.permutation_mnk[0]),
                    cute.size(tiled_mma_qk.permutation_mnk[2]),
                ),
            )
            smem_tiled_copy_SFB = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFB_TV(tiled_mma_qk),
                (
                    cute.size(tiled_mma_qk.permutation_mnk[1]),
                    cute.size(tiled_mma_qk.permutation_mnk[2]),
                ),
            )
            thr_copy_SFA = smem_tiled_copy_SFA.get_slice(tidx)
            thr_copy_SFB = smem_tiled_copy_SFB.get_slice(tidx)
            tCsSFA_f = thr_copy_SFA.partition_S(sSFQ)
            tCsSFB_f = thr_copy_SFB.partition_S(sSFK)
            tCrSFA_f = thr_copy_SFA.retile(tSrSFQ)
            tCrSFB_f = thr_copy_SFB.retile(tSrSFK)
            cK = cute.make_identity_tensor((self.tile_n, self.tile_hdim))
            tKcK = gmem_thr_copy_K.partition_S(cK)
            t0KcK = gmem_thr_copy_K.get_slice(0).partition_S(cK)
            cV = cute.make_identity_tensor((self.tile_n, self.tile_hdimv))
            tVcV = gmem_thr_copy_V.partition_S(cV)
            t0VcV = gmem_thr_copy_V.get_slice(0).partition_S(cV)
            softmax = Softmax.create(
                softmax_scale_log2,
                num_rows=acc_O.shape[0][0] * acc_O.shape[1],
                softmax_scale=softmax_scale,
            )
            softmax.reset()
            mma_params = SimpleNamespace(
                thr_mma_qk=thr_mma_qk,
                thr_mma_pv=thr_mma_pv,
                tSrQ=tSrQ,
                tSrK=tSrK,
                tSrSFQ=tSrSFQ,
                tSrSFK=tSrSFK,
                tOrVt=tOrVt,
                acc_O=acc_O,
            )
            smem_copy_params = SimpleNamespace(
                smem_thr_copy_Q=smem_thr_copy_Q,
                smem_thr_copy_K=smem_thr_copy_K,
                smem_thr_copy_V=smem_thr_copy_V,
                smem_tiled_copy_SFA=smem_tiled_copy_SFA,
                smem_tiled_copy_SFB=smem_tiled_copy_SFB,
                tSsQ=tSsQ,
                tSsK=tSsK[None, None, None, 0],
                tOsVt=tOsVt[None, None, None, 0],
                tCsSFA_f=tCsSFA_f,
                tCsSFB_f=tCsSFB_f,
                tCrSFA_f=tCrSFA_f,
                tCrSFB_f=tCrSFB_f,
            )
            load_K = partial(
                self.load_K,
                gmem_tiled_copy_K,
                tKgK,
                tKsK,
                tKcK,
                t0KcK,
                seqlen=seqlen.seqlen_k,
            )
            load_V = partial(
                self.load_V,
                gmem_tiled_copy_V,
                tVgV,
                tVsV,
                tVcV,
                t0VcV,
                seqlen=seqlen.seqlen_k,
            )
            load_sf_k = partial(self.load_sf, mSFK, sSFK)
            compute_one = partial(
                self._compute_one_n_block,
                mma_params=mma_params,
                smem_copy_params=smem_copy_params,
                softmax=softmax,
                load_K=load_K,
                load_V=load_V,
                load_sf_k=load_sf_k,
                batch_idx=batch_idx,
                head_idx=num_head,
                m_block=m_block,
                n_block_min=n_block_min,
                num_heads_kv=cute.size(mK.shape[2]),
                tidx=tidx,
                seqlen=seqlen,
                aux_data=aux_data,
                mask=AttentionMask(
                    self.tile_m,
                    self.tile_n,
                    seqlen,
                    window_size_left,
                    window_size_right,
                    1,
                ),
            )
            if n_block_max > n_block_min:
                gmem_thr_copy_Q = gmem_tiled_copy_Q.get_slice(tidx)
                self.load_Q(gmem_thr_copy_Q, gQ, sQ, m_block, seqlen=seqlen.seqlen_q)
                load_K(n_block_max - 1, need_predicates=True)
                rest_m_q = cute.ceil_div(seqlen.seqlen_q, 128)
                rest_m_k = cute.ceil_div(seqlen.seqlen_k, 128)
                self.load_sf(
                    mSFQ,
                    sSFQ,
                    Int64(
                        (
                            (Int64(batch_idx) * Int64(cute.size(mQ.shape[2])) + Int64(num_head))
                            * Int64(rest_m_q)
                            + Int64(m_block)
                        )
                        * Int64(MXFP8_SF_CHUNK_BYTES)
                    ),
                    tidx,
                )
                self.load_sf(
                    mSFK,
                    sSFK,
                    Int64(
                        (
                            (Int64(batch_idx) * Int64(cute.size(mK.shape[2])) + Int64(num_head_kv))
                            * Int64(rest_m_k)
                            + Int64(n_block_max - 1)
                        )
                        * Int64(MXFP8_SF_CHUNK_BYTES)
                    ),
                    tidx,
                )
                cute.arch.cp_async_commit_group()
                compute_one(
                    n_block_max - 1,
                    is_first_n_block=True,
                    mask_causal=self.is_causal,
                    mask_local=self.is_local,
                    mask_seqlen=True,
                    rest_m_k=rest_m_k,
                    num_head_kv=num_head_kv,
                )
                if const_expr(self.is_causal or self.is_local):
                    n_block_min_causal_local = cutlass.min(
                        n_block_max - 1,
                        block_info.get_n_block_min_causal_local_mask(seqlen, m_block, n_block_min),
                    )
                    for n_tile in cutlass.range(
                        n_block_max - 1 - n_block_min_causal_local, unroll=1
                    ):
                        compute_one(
                            n_block_max - 2 - n_tile,
                            is_first_n_block=False,
                            mask_causal=self.is_causal,
                            mask_local=self.is_local,
                            mask_seqlen=False,
                            rest_m_k=rest_m_k,
                            num_head_kv=num_head_kv,
                        )
                    next_top = n_block_min_causal_local
                else:
                    next_top = n_block_max - 1
                if const_expr(self.is_local):
                    n_block_min_before_local = cutlass.min(
                        next_top,
                        block_info.get_n_block_min_before_local_mask(seqlen, m_block, n_block_min),
                    )
                else:
                    n_block_min_before_local = n_block_min
                for n_tile in cutlass.range(next_top - n_block_min_before_local, unroll=1):
                    compute_one(
                        next_top - 1 - n_tile,
                        is_first_n_block=False,
                        mask_causal=False,
                        mask_local=False,
                        mask_seqlen=False,
                        rest_m_k=rest_m_k,
                        num_head_kv=num_head_kv,
                    )
                if const_expr(self.is_local):
                    for n_tile in cutlass.range(n_block_min_before_local - n_block_min, unroll=1):
                        compute_one(
                            n_block_min_before_local - 1 - n_tile,
                            is_first_n_block=False,
                            mask_causal=False,
                            mask_local=True,
                            mask_seqlen=False,
                            rest_m_k=rest_m_k,
                            num_head_kv=num_head_kv,
                        )
            sink_val = None
            if const_expr(learnable_sink is not None):
                sink_val = Float32(learnable_sink[num_head])
            row_scale = softmax.finalize(sink_val=sink_val)
            softmax.rescale_O(acc_O, row_scale)
            sO = cute.make_tensor(sV.iterator, sO_layout)
            self.epilogue(
                acc_O,
                softmax.row_sum,
                mO,
                mLSE,
                sO,
                seqlen,
                gmem_tiled_copy_O,
                tiled_mma_pv,
                tidx,
                m_block,
                num_head,
                batch_idx,
            )

    @cute.jit
    def _compute_one_n_block(
        self,
        n_block: Int32,
        mma_params: SimpleNamespace,
        smem_copy_params: SimpleNamespace,
        softmax: Softmax,
        load_K: Callable,
        load_V: Callable,
        load_sf_k: Callable,
        batch_idx: cutlass.Int32,
        head_idx: cutlass.Int32,
        m_block: cutlass.Int32,
        n_block_min: Int32,
        seqlen: SeqlenInfoQK,
        aux_data: AuxData,
        mask: AttentionMask,
        is_first_n_block: cutlass.Constexpr = False,
        mask_causal: cutlass.Constexpr = False,
        mask_local: cutlass.Constexpr = False,
        mask_seqlen: cutlass.Constexpr = False,
        rest_m_k: Int32 = 0,
        num_head_kv: Int32 = 0,
        num_heads_kv: Int32 = 0,
        tidx: Int32 = 0,
    ):
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        load_V(n_block, need_predicates=is_first_n_block)
        cute.arch.cp_async_commit_group()
        acc_shape_S = mma_params.thr_mma_qk.partition_shape_C((self.tile_m, self.tile_n))
        acc_S = cute.make_rmem_tensor(acc_shape_S, Float32)
        acc_S.fill(0.0)
        _gemm_mxfp8_sm120(
            mma_params.thr_mma_qk,
            acc_S,
            mma_params.tSrQ,
            mma_params.tSrK,
            mma_params.tSrSFQ,
            mma_params.tSrSFK,
            smem_copy_params.tSsQ,
            smem_copy_params.tSsK,
            smem_copy_params.tCsSFA_f,
            smem_copy_params.tCsSFB_f,
            smem_copy_params.smem_thr_copy_Q,
            smem_copy_params.smem_thr_copy_K,
            smem_copy_params.smem_tiled_copy_SFA,
            smem_copy_params.smem_tiled_copy_SFB,
            smem_copy_params.tCrSFA_f,
            smem_copy_params.tCrSFB_f,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        # defer score_mod past the barrier and prefetch past softmax to cut softcap regs
        if const_expr(self.score_mod is not None):
            if const_expr(aux_data.tensors is None) or (
                seqlen.seqlen_q > 0 and seqlen.seqlen_k > 0
            ):
                self.apply_score_mod(
                    mma_params.thr_mma_qk,
                    batch_idx,
                    head_idx,
                    m_block,
                    acc_S,
                    n_block,
                    softmax_scale=softmax.softmax_scale,
                    seqlen=seqlen,
                    aux_data=aux_data,
                )
        if const_expr(mask_causal or mask_local or mask_seqlen or self.mask_mod is not None):
            mask.apply_mask(
                acc_S,
                batch_idx=batch_idx,
                head_idx=head_idx,
                m_block=m_block,
                n_block=n_block,
                thr_mma=mma_params.thr_mma_qk,
                mask_seqlen=mask_seqlen,
                mask_causal=mask_causal,
                mask_local=mask_local,
                mask_mod=self.mask_mod,
                aux_data=aux_data,
            )
        if const_expr(self.score_mod is None):
            if n_block > n_block_min:
                load_K(n_block - 1, need_predicates=False)
                load_sf_k(
                    Int64(
                        (
                            (Int64(batch_idx) * Int64(num_heads_kv) + Int64(num_head_kv))
                            * Int64(rest_m_k)
                            + Int64(n_block - 1)
                        )
                        * Int64(MXFP8_SF_CHUNK_BYTES)
                    ),
                    tidx,
                )
                cute.arch.cp_async_commit_group()
        row_scale = softmax.online_softmax(acc_S, is_first=is_first_n_block)
        softmax.rescale_O(mma_params.acc_O, row_scale)
        if const_expr(self.score_mod is not None):
            if n_block > n_block_min:
                load_K(n_block - 1, need_predicates=False)
                load_sf_k(
                    Int64(
                        (
                            (Int64(batch_idx) * Int64(num_heads_kv) + Int64(num_head_kv))
                            * Int64(rest_m_k)
                            + Int64(n_block - 1)
                        )
                        * Int64(MXFP8_SF_CHUNK_BYTES)
                    ),
                    tidx,
                )
                cute.arch.cp_async_commit_group()
        rP = cute.make_fragment_like(acc_S, cutlass.BFloat16)
        rP.store(acc_S.load().to(cutlass.BFloat16))
        tOrP = layout_utils.reshape_acc_to_frgA(rP)
        _gemm_pv_sm120(
            mma_params.thr_mma_pv,
            mma_params.acc_O,
            tOrP,
            mma_params.tOrVt,
            smem_copy_params.tOsVt,
            smem_copy_params.smem_thr_copy_V,
        )

    @cute.jit
    def epilogue(
        self,
        acc_O: cute.Tensor,
        lse: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        sO: cute.Tensor,
        seqlen: SeqlenInfoQK,
        gmem_tiled_copy_O: cute.TiledCopy,
        tiled_mma_pv: cute.TiledMma,
        tidx: Int32,
        m_block: Int32,
        head_idx: Int32,
        batch_idx: Int32,
    ):
        rO = cute.make_fragment_like(acc_O, self.o_dtype)
        rO.store(acc_O.load().to(self.o_dtype))
        cute.arch.barrier(
            barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=self.num_epilogue_threads
        )
        smem_copy_atom_O = utils.get_smem_store_atom(120, self.o_dtype)
        smem_thr_copy_O = cute.make_tiled_copy_C(smem_copy_atom_O, tiled_mma_pv).get_slice(tidx)
        taccOrO = smem_thr_copy_O.retile(rO)
        taccOsO = smem_thr_copy_O.partition_D(sO)
        cute.copy(smem_copy_atom_O, taccOrO, taccOsO)
        cO = cute.make_identity_tensor((self.tile_m, self.tile_hdimv))
        if const_expr(mLSE is not None):
            mLSE_cur = mLSE[None, head_idx, batch_idx]
            taccOcO = layout_utils.reshape_acc_to_mn(tiled_mma_pv.get_slice(tidx).partition_C(cO))
            if taccOcO[0][1] == 0:
                for m in cutlass.range_constexpr(cute.size(lse)):
                    row = m_block * self.tile_m + taccOcO[m, 0][0]
                    if row < seqlen.seqlen_q:
                        mLSE_cur[row] = lse[m]
        mO_cur = seqlen.offset_batch_Q(mO, batch_idx, dim=3)[None, None, head_idx]
        cute.arch.barrier(
            barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=self.num_epilogue_threads
        )
        gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(tidx)
        tOsO = gmem_thr_copy_O.partition_S(sO)
        tOrO = cute.make_fragment_like(tOsO, self.o_dtype)
        cute.autovec_copy(tOsO, tOrO)
        gO = cute.local_tile(mO_cur, (self.tile_m, self.tile_hdimv), (m_block, 0))
        tOgO = gmem_thr_copy_O.partition_D(gO)
        tOcO = gmem_thr_copy_O.partition_S(cO)
        t0OcO = gmem_tiled_copy_O.get_slice(0).partition_S(cO)
        for rest_m in cutlass.range_constexpr(cute.size(tOrO.shape[1])):
            if t0OcO[0, rest_m, 0][0] < seqlen.seqlen_q - m_block * self.tile_m - tOcO[0][0]:
                cute.copy(
                    gmem_tiled_copy_O,
                    tOrO[None, rest_m, None],
                    tOgO[None, rest_m, None],
                )

    @cute.jit
    def apply_score_mod(
        self,
        thr_mma_qk,
        batch_idx,
        head_idx,
        m_block,
        acc_S,
        n_block,
        softmax_scale,
        seqlen,
        aux_data: AuxData = AuxData(),
    ):
        cS = cute.make_identity_tensor((self.tile_m, self.tile_n))
        cS = cute.domain_offset((m_block * self.tile_m, n_block * self.tile_n), cS)
        tScS = thr_mma_qk.partition_C(cS)
        apply_score_mod_inner(
            acc_S,
            tScS,
            self.score_mod,
            batch_idx,
            head_idx,
            softmax_scale,
            self.score_vec_size,
            self.qk_acc_dtype,
            aux_data,
            seqlen_info=seqlen,
            constant_q_idx=None,
            qhead_per_kvhead=1,
        )
