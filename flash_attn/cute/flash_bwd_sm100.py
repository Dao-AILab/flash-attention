# Copyright (c) 2025, Ted Zadouri, Markus Hoehnerbach, Jay Shah, Tri Dao.
import enum
import math
from dataclasses import replace
from typing import Callable, NamedTuple, Optional
from functools import partial

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute import FastDivmodDivisorV2
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.utils.blackwell_helpers as sm100_utils_basic
import cutlass.utils.blockscaled_layout as blockscaled_layout
from cutlass.pipeline import PipelineAsync

from quack import layout_utils
from flash_attn.cute.compat import (
    LayoutEnum,
    SmemAllocator,
    TensorMapManager,
    TensorMapUpdateMode,
    TmemAllocator,
)
from flash_attn.cute import utils
from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
from flash_attn.cute import copy_utils
from flash_attn.cute import pipeline
from flash_attn.cute.bwd_accum_tile import AccumTileOrder, accum_tile_layout
from flash_attn.cute.config import (
    MXFP8_BAND_BLOCK_N,
    MXFP8_BAND_ROWS,
    Mxfp8Bwd,
    Mxfp8Mirror,
    Sm100BwdRegisters,
)
from flash_attn.cute import mxfp8_bwd_utils as mxu
from flash_attn.cute.blackwell_helpers import gemm_w_idx, gemm_ptx_w_idx  # noqa
from flash_attn.cute.mask import AttentionMask
from flash_attn.cute.pack_gqa import pack_gqa_layout
from flash_attn.cute.seqlen_info import SeqlenInfoQK, sequence_row_offset
from flash_attn.cute.block_info import BlockInfo
from quack.cute_dsl_utils import ParamsBase
from flash_attn.cute.tile_scheduler import (
    TileSchedulerArguments,
    SingleTileScheduler,
    SingleTileLPTBwdScheduler,  # noqa
    SingleTileVarlenScheduler,
)

from flash_attn.cute import barrier
from flash_attn.cute.named_barrier import NamedBarrierBwdSm100
from flash_attn.cute.softmax import apply_score_mod_inner, apply_score_mod_bwd_inner
from flash_attn.cute.block_sparsity import BlockSparseTensors
from flash_attn.cute.utils import AuxData
from flash_attn.cute.block_sparse_utils import (
    get_total_q_block_count_bwd,
    get_block_sparse_iteration_info_bwd,
    get_m_block_from_iter_bwd,
    produce_block_sparse_q_loads_bwd_sm100_2cta_hdim192,
    produce_block_sparse_q_loads_bwd_sm100_default,
)


# NOTE [hdim64 dedicated P/dS TMEM slots]
# The 1-CTA hdim64 backward uses TMEM columns [0, 384), leaving room for two 64-column
# slots. With split_P_dS, P and dS live there instead of aliasing S and dP:
#   * S is released as soon as the compute warps have loaded it, so the MMA warp issues
#     QK_{t+1} while the softmax of tile t is still running; dV += P.T @ dO for tile t
#     then trails QK_{t+1} and is gated by its own pipeline_P.
#   * The compute-wide barriers that ordered the P-over-S and dS-over-dP overwrites are
#     gone. They were cross-warp hazards: a warp's P (dS) columns overlap S (dP) lanes
#     that another warp still has to load.
#   * The remaining compute-wide barriers before pipeline arrivals become sync_warp: every
#     mbarrier signalled from the compute warps expects one arrival per warp, so the
#     mbarrier itself is the cross-warp join. This is 1-CTA only: at 2-CTA the barrier
#     before the dS commit also orders every warp's sdS_xchg write ahead of the
#     single-thread DSMEM copy to the peer CTA.
# The S handshake keeps its own phase/state (producer_phase_S, consumer_state_S) so its
# parity never depends on where the other pipelines flip. Perf evidence in PR #2804; the
# aliased layout is what every other shape runs.

# NOTE [hdim64 LSE / dPsum fold into the S / dP MMA]
# With split_P_dS the compute warps compute P = exp2(S * scale_log2 - LSE) and
# dS = P * (dP - dPsum), where LSE and dPsum are per-Q-row values that every thread reads
# with broadcast LDS. Those LDS share the MIO queue with MUFU, and the FFMA2 / FADD2 that
# consume them stall on them: on GB300 MHA, dropping that work (wrong output) is worth up
# to ~10%, most of it from dPsum in the dS phase.
# The fold moves both subtractions into the MMAs as one extra K=16 block each:
#   * A_x (tile_n x 16) is [1, 1, 1, 0, ...] in every key row.
#   * B_x (tile_m x 16) holds, per Q row, [hi, mid, lo, 0, ...], the bf16 3-way split of
#     x = -LSE / softmax_scale_log2 (B_L, added to S) or x = -dPsum (B_D, added to dP).
#   * The fp32 accumulators then hold S - LSE / scale_log2 and dP - dPsum, up to MMA
#     rounding: the result is not bitwise equal to the unfolded kernel.
# Warps 14 (B_L) and 15 (B_D), otherwise idle at 1-CTA, own the LSE / dPsum bulk loads
# (issued up to 2 tiles ahead, independent of the load warp's Q / dO order) and publish
# B_x per Q tile on pipeline_Lx / pipeline_Dx. The MMA warp waits on them right before
# the extra block. With the LSE folded, the P phase touches no SMEM, so its
# fence.proxy.async.shared is dropped.
# Dispatch: BwdConfig.fold_LSE_dPsum (config.can_fold_LSE_dPsum), on for split_P_dS with bf16,
# MHA (qhead_per_kvhead == 1), and non-deterministic runs only.
#   * bf16: the split needs the fp32 exponent range. In fp16, |dPsum| (or LSE / scale_log2)
#     above 65504 makes hi = inf and the MMA sum NaN, and small values lose mid / lo to
#     subnormals.
#   * GQA and deterministic mode measured slower: in deterministic mode the serialized dQ
#     adds bind instead of the compute warps, and the GQA dS phase is already shorter, so
#     the fold's fixed costs (the extra MMA on the dQ-drain -> dP chain, the builder-warp
#     mbarriers) outweigh what it removes.
# Also off for block sparsity (that load path issues the stats loads) and with a
# score_mod or score_mod_bwd: score_mod sits between S and the LSE subtraction, and
# score_mod_bwd reads the raw S.


# NOTE [MXFP8 mirrored BF16 backward]
# The backward of an MXFP8 forward differentiates the function that forward computed in BF16 on
# this kernel: its quantizers and P roundings are straight-through, and its saved row max and
# normalizer replace recomputing them (the derivative flows through the normalizer as the D term
# and vanishes through the max by shift invariance). The interface feeds the forward's dequantized
# payloads Q-hat / K-hat / V-hat (exact in BF16) as Q / K / V (V itself for QK-only), and the
# preprocess's mirror mode turns BlockScales.stats_out (m, L) into one stat slot and a scaled dO:
#   LSE slot = fp32(m * scale_log2) - off   (off = Mxfp8Mirror.p_offset), so the kernel's
#              P~ = exp2(S * scale_log2 - slot) is the forward's exponent up to the S
#              accumulation order (and, with the hdim64 LSE fold, the fold's MMA rounding);
#   dO' = bf16(dO / L),  dPsum = rowsum(dO' * O)   (L folded into dO: no second stat slot).
# Then dV = P-hat^T dO', dS = P~ (dP - dPsum) with dP = dO' V^T, dK = scale dS^T Q-hat, and
# dQ = scale dS K-hat come out at true scale (P~ <= 2^off and L carry the same 2^off).
#
# QK-only (Mxfp8Mirror.QK: BF16 P and V) needs no kernel change: bf16(P~) is already the
# forward's PV operand. Native PV (Mxfp8Mirror.PV) rounds the dV copy of P through E4M3
# (mirror_pv_round; dS keeps the FP32 P~), and its causal BF16 band (mirror_band) runs bf16(P~)
# for dV and the original V in dP: KV block b (MXFP8_BAND_BLOCK_N keys) is BF16 for forward
# query tile t (MXFP8_BAND_ROWS rows) iff (b + 1) * 128 > 256 t + seqlen_k - seqlen_q. Visited
# in ascending m_block order, the band steps of a KV tile are a prefix [m_block_min, m_band_end)
# (mirror_band_m_block_end). There is no SMEM for a second V tile, so the load warp loads the
# original V (mV_band) for the prefix, then V-hat into the same sV at step m_band_end, on that
# step's dO stage barrier: dO has one stage and the MMA warp releases it with a commit issued
# after the step's dP MMA, so acquiring the slot for step m proves dP(m - 1), the last reader of
# the old V, done. With 2CTA both CTAs must swap at the same step (the leader's barrier counts
# both CTAs' V bytes), see config.mxfp8_band_splits_pair.
#
# P~ is recomputed at the final max. Blocks the forward visited under an earlier running max were
# rounded at that max and rescaled (native PV updates the max at every block), so their P-hat is
# reproduced only up to that rounding (BlockScales.stats_out). That is the mirror's inherent
# error, and it dominates native PV's dV error against the FP64 derivative of the online forward.


# NOTE [MXFP8 hd256 backward]
# BwdConfig.mxfp8 runs the hdim-256 tile (2CTA, 64 keys per CTA, NOTE [M=64 accumulator layout])
# as the backward of the hdim-256 native PV MXFP8 forward (BlockScales with stats_out), with
# either pv_normalizer. Like NOTE [MXFP8 mirrored BF16 backward] it differentiates the function
# that forward computed, with P recomputed from the final statistics: the quantizers are
# straight-through, and the saved row max and normalizer replace recomputing them (the derivative
# flows through L as the D term and vanishes through the max). With c = softmax_scale log2(e),
# off = Mxfp8Mirror.PV.p_offset = 8, the forward's row max M = fp32(m c) (log2 units) and
# normalizer L, P~ = 2^(S c - (M - off)) and Phat = e4m3(P~):
#     dV = (Phat / L)^T dO,   dS = (P~ / L) (dO Vhat^T - D),   D = rowsum(dO * O),
#     dQ = softmax_scale dS Khat,   dK = softmax_scale dS^T Qhat.
# S^T, dP^T, dV and dK are SS block-scaled MMAs (kind::mxf8f6f4, one UE8M0 scale per 32, K = 32 per
# instruction on every arch: the pair MMA is M = 128); dQ = dS K-hat stays the BF16 MMA on the
# exact BF16 K-hat. The operands (Mxfp8BwdTensors, built by mxfp8_hd256_prep):
#   * S: the forward's Q / K payloads and scales, unchanged;
#   * dP's V: V-hat requantized along head_dim; dK's Q^T: Q-hat requantized along queries.
#     Requantizing an E4M3 payload with power-of-two scales along another axis is exact down to
#     2^-14.8 of the new group's maximum (E4M3's normal range);
#   * dO'' = 2^8 dO / L along head_dim (dP) and along queries (dV), and the dPsum slot
#     D'' = rowsum(dequant(dO''_d) O): the 1 / L of dS and dV folded into dO, times 2^8;
#   * the LSE slot M - off: P~ <= 2^off fits E4M3 under the constant P^T scale 2^-8 and is
#     bitwise the forward's P wherever the forward used the final row max.
# So dS'' = 2^8 dS: dK drops the 2^8 in its dS^T scale bytes (- 8), dV in the P^T scale, and dQ
# in the postprocess scale (softmax_scale / 256).
# Causal: the forward ran each 256-row work tile's band (keys [256 floor(i / 256), i]) on BF16 P
# and the original V. Work tile w (keys [128 w, 128 w + 128)) meets the band exactly on the steps
# with floor(m_block / 2) == floor(w / 2) (two steps for even w, one for odd), and no other step
# holds band elements. On the band dP uses H = MX(V) and R = MX(V - H), both along head_dim:
# (H + R) approximates the original BF16 V without sharing scales across keys. Correcting V-hat
# instead would leak future keys through its 32-key scale whenever the correction rounds.
# The band is a prefix: load H and R into the two V stages, then replace H with requantized
# V-hat at the first off-band dP. Band dV uses BF16 P~ and dO / L, as the forward read BF16 P.
# Schedule: the TWO_CTA_SERIAL tile with its own MMA order (NOTE [MXFP8 hd256 schedule]). Each
# operand's scales ride its payload's ring slot and reach TMEM by tcgen05.cp from SMEM, issued by
# the MMA warp right before the MMA that reads them, into the free columns between S^T and dQ
# (tmem_sf_offsets). The compute warps write the dS^T scales (one per key and 32 queries,
# thread-local: a thread owns one key and 32 adjacent queries) and the BF16 dS of dQ, whose
# exchange half they stage in sdS_dK (no longer the dK operand).
# Scope (config.mxfp8_mirror_rejection): MHA, dense, seqlen_q = seqlen_k.
#
# Known gap: P~ is recomputed at the final max, so blocks the forward visited under an earlier
# running max are reproduced only up to that max's rounding of P (BlockScales.stats_out); it
# dominates dV's error against the FP64 derivative of the online forward.


# NOTE [MXFP8 hd256 schedule]
# Q8 and Q^T8 (dK's B operand) hold different payloads, as do dO''_d (dP's B) and dO''_q (dV's
# B), so each pair streams through a 2-slot ring (Q_stage = dO_stage = 2) instead of aliasing one
# stage like BF16 Q / Qt, and the MMA warp overlaps steps:
#     S(0), dP(0), then per step j: S(j+1), dV(j), dP(j+1), dK(j), dQ(j)
# S^T(j + 1) only needs the compute warps to have loaded S^T(j), dP(j + 1) to have loaded dP^T(j)
# (released right after its TMEM load) and dQ(j - 1) to have drained (dP^T aliases dQ's tail).
# The load warp issues per step Q(j+1), dO''_q(j), dO''_d(j+1), Q^T(j): Q^T(j)'s slot frees only
# once dK(j - 1) completed, so issuing it earlier would hold dV(j)'s dO''_q(j) behind it.


class Mxfp8BwdTensors(NamedTuple):
    """Operands of NOTE [MXFP8 hd256 backward]. E4M3 payloads are (b, s, h, 256); pair-tile
    scales are flat UE8M0 tiles of 1024 B per 64 keys (sfk, sfv) or 128 queries (sfq, sfdo);
    sfqt / sfdot are interleave_sf buffers with MN = channels. Causal: v / sfv hold V-hat (keys
    [0, s)) followed by H (keys [s, 2s)) and R (keys [2s, 3s))."""

    q: cute.Tensor  # the forward's Q payload (scales along head_dim)
    sfq: cute.Tensor
    k: cute.Tensor  # the forward's K payload
    sfk: cute.Tensor
    v: cute.Tensor  # V-hat along head_dim [+ H, R]
    sfv: cute.Tensor
    do: cute.Tensor  # dO'' along head_dim
    sfdo: cute.Tensor
    qt: cute.Tensor  # Q-hat requantized along queries
    sfqt: cute.Tensor
    dot: cute.Tensor  # dO'' along queries
    sfdot: cute.Tensor


class MxLoads(NamedTuple):
    """NOTE [MXFP8 hd256 backward]: the load warp's MXFP8 loaders of one work tile
    (FlashAttentionBackwardSm100._mx_loaders)."""

    load_V_part: Callable
    load_SFK: Callable
    load_SFQ: Callable
    load_SFdO_dP: Callable
    load_SFQt: Callable
    load_SFdO_dV: Callable
    load_dO_band: Optional[Callable]


class MxMma(NamedTuple):
    """NOTE [MXFP8 hd256 backward]: the MMA warp's block-scaled operand fragments, the
    (tmem scales, s2t copy, src, dst) tuples of each GEMM's A / B scales, and the band's BF16 dV
    MMA (FlashAttentionBackwardSm100._mx_mma_operands)."""

    tSrK: cute.Tensor
    tSrQ: cute.Tensor
    tdPrV: cute.Tensor
    tdPrdOt: cute.Tensor
    tdKrdS: cute.Tensor
    tdKrQ: cute.Tensor
    tdVrP: cute.Tensor
    tdVrdO: cute.Tensor
    sf_S: tuple
    sf_dP: tuple
    sf_dP_band: Optional[tuple]
    sf_dV: tuple
    sf_dK: tuple
    tdVrP_band: Optional[cute.Tensor]  # the band's BF16 P^T and dO / L (two K-half ring slots)
    tdVrdO_band: Optional[cute.Tensor]


class MxSmem(NamedTuple):
    """NOTE [MXFP8 hd256 backward]: the MXFP8-only SMEM views of one CTA: the E4M3 P^T / dS^T
    A operands of dV / dK, the band's BF16 dO / L (sdO's storage), and the UE8M0 scale buffers
    (sSFQ / sSFQt and sSFdOt / sSFdO alias, like the payloads that share a stage)."""

    sP: cute.Tensor
    sdSt: cute.Tensor
    sdO_band: Optional[cute.Tensor]
    sSFK: cute.Tensor
    sSFV: cute.Tensor
    sSFQ: cute.Tensor  # S's B (Q)
    sSFQt: cute.Tensor  # dK's B (Q^T)
    sSFdO_dP: cute.Tensor  # dP's B (dO'' along head_dim)
    sSFdO_dV: cute.Tensor  # dV's B (dO'' along queries)
    sSFP: cute.Tensor
    sSFdS: cute.Tensor


# NOTE [SM100 backward coordinate spaces]
# C = cta_group_size, N = tile_n; a work tile spans C * N KV rows.
#
#   physical CTA (blockIdx.x = C * cluster_slot + cta_rank)
#        |  scheduler (NOTE [SM100 backward work coordinates], tile_scheduler.py)
#   (work_n, head_idx, batch_idx)        same on every CTA of a cluster
#        |  work_kv_block(work_n, cta_rank)
#   kv_block                             N-row KV block of this CTA
#        |  * N + row_in_cta
#   kv_row                               batch-local KV row
#        |  layouts, seqlen_info offsets
#   memory
#
# Users of work_n (the C * N-row cluster tile): the BlockInfo m_block range, the mask and
# score_mod coordinates, the direct dK/dV store, the dQ semaphore lock value and the K/V/Kt
# TMA tiles; their thr_mma partitions (sliced by mma_tile_coord_v) already select the CTA's
# rows, so they take rank 0. The empty-tile dK/dV zero-fill (a local / varlen Q range or
# block sparsity leaving no Q block) is the exception: it is not an MMA partition, and both
# CTAs zero the whole C * N-row work tile, the same rows twice. Users of kv_block: the TMA
# dK/dV epilogues, the dK/dV semaphores, the direct-store row predicate and the block-sparse
# KV column. The rank also selects the CTA's dQaccum reduce stages (rows [r * M/2,
# (r+1) * M/2) of a Q tile) and its dQ semaphore slot; it never enters a head coordinate.
#
# Head spaces (qh = qhead_per_kvhead, pf = pack_factor query heads per tile, G = kv_group
# = qh // pf tiles per KV head):
#   head_idx      scheduler head: a query head (pf = 1), a packed group of pf query heads, or
#                 with head_loop the KV head itself (one tile walking its G sub-groups)
#   kv_head       bwd_kv_head(head_idx): K, V, dK, dV and the dK/dV semaphores
#   scratch head  bwd_scratch_head(head_idx, g): LSE_log2, dPsum, dQaccum, the dQ semaphores
#                 and the score_mod / mask_mod head, pf rows per token; head_idx, or under
#                 head_loop sub-group g of the KV head = head_idx * G + g
#   fold trip     bwd_fold_trip(i): the Q loop runs the n_m_blocks trips of every sub-group
#                 in sub-group order, trip i = (g, m_block) = (i // n_m_blocks, i % n_m_blocks)
#   packed row r  (token r // pf, query head = scratch head * pf + r % pf), NOTE [bwd pack_gqa]:
#                 with pf = 1 that is the query head itself, otherwise the scratch head's pf
#                 query heads interleave per token
#   kv_group_pos  bwd_kv_group_pos(head_idx) = head_idx % G: deterministic dK/dV order of the
#                 G tiles of a KV head on the postprocess path
#
# Worked example, C = 2, N = 64, qh = 4, batch 0:
#   blockIdx.x = 5 is cluster slot 2, cta_rank 1. Say the scheduler hands that cluster
#   work_n = 2 (both CTAs see it): the work tile is KV rows [256, 384), and
#   work_kv_block(2, 1) = 5 gives this CTA rows [320, 384), kv_row = 5 * 64 + row_in_cta.
#   pf = 1, head_idx = 5: kv_head 5 // 4 = 1, kv_group_pos 5 % 4 = 1, scratch head 5, packed
#   row r is token r of query head 5.
#   pf = 2 (G = 2), head_idx = 3: kv_head 3 // 2 = 1, kv_group_pos 3 % 2 = 1, scratch head 3;
#   packed row 5 is token 5 // 2 = 2 of query head 3 * 2 + 5 % 2 = 7.
#   pf = 2 with head_loop, head_idx = 1: that is kv_head 1; the trips walk sub-group 0 then 1
#   with scratch heads 1 * 2 + g = 2, 3, so in sub-group 1 packed row 5 is again token 2 of
#   query head 7.


def work_kv_block(work_n, cta_rank, *, cta_group_size: int):
    """tile_n-row KV block of one CTA of a work tile; the CTA rank is applied here only."""
    return work_n * cta_group_size + cta_rank


def bwd_kv_head(head_idx, *, kv_group: int, head_loop: bool):
    """KV head of a scheduler head: one tile per KV head (kv_group == 1, or the head loop),
    else kv_group tiles per KV head."""
    return head_idx if (kv_group == 1 or head_loop) else head_idx // kv_group


def bwd_kv_group_pos(head_idx, *, kv_group: int):
    """Position of a tile among the kv_group tiles of its KV head: the deterministic dK/dV
    accumulation order of the GQA postprocess path."""
    return head_idx % kv_group


def bwd_scratch_head(head_idx, g, *, kv_group: int, head_loop: bool):
    """Scratch head (LSE_log2, dPsum, dQaccum, dQ semaphores, score_mod / mask_mod head) of
    sub-group g of a scheduler head: the head itself, or under the head loop sub-group g of
    the KV head."""
    return head_idx * kv_group + g if head_loop else head_idx


def bwd_fold_trip(iter_idx, *, n_m_blocks, head_loop: bool):
    """(sub-group, m_block offset) of trip iter_idx of the Q loop: the head loop runs the
    n_m_blocks trips of every sub-group in sub-group order."""
    if head_loop:
        return iter_idx // n_m_blocks, iter_idx % n_m_blocks
    return 0, iter_idx


class CtaSchedule(enum.Enum):
    """Backward only: how a CTA (pair) issues the five GEMMs; see NOTE [2CTA schedules]."""

    ONE_CTA = enum.auto()
    TWO_CTA_PIPELINED = enum.auto()
    TWO_CTA_SERIAL = enum.auto()


class QSideLoaders(NamedTuple):
    """The Q-side loaders of one query head or packed group of a backward tile
    (FlashAttentionBackwardSm100._q_side_loaders): TMA producer copies for Q, dO and, 2-CTA
    only, dO.T and Q.T (None otherwise), and the LSE / dPsum tiles (one row block per
    m_block) the stats copies read."""

    load_Q: Callable
    load_dO: Callable
    load_dOt: Optional[Callable]
    load_Qt: Optional[Callable]
    gLSE: cute.Tensor
    gdPsum: cute.Tensor


class FlashAttentionBackwardSm100:
    arch = 100

    def __init__(
        self,
        head_dim: int,
        head_dim_v: Optional[int] = None,
        is_causal: bool = False,
        is_local: bool = False,
        qhead_per_kvhead: cutlass.Constexpr[int] = 1,
        tile_m: int = 128,
        tile_n: int = 128,
        is_persistent: bool = False,
        deterministic: bool = False,
        cluster_size: int = 1,
        use_2cta_instrs: bool = False,
        score_mod: cutlass.Constexpr | None = None,
        score_mod_bwd: cutlass.Constexpr | None = None,
        mask_mod: cutlass.Constexpr | None = None,
        has_aux_tensors: cutlass.Constexpr = False,
        q_subtile_factor: cutlass.Constexpr[int] = 1,
        kv_subtile_factor: cutlass.Constexpr[int] = 1,
        pack_factor: int = 1,
        head_loop: bool = False,
        *,
        spt: bool,
        registers: Sm100BwdRegisters,
        Q_stage: int,
        dO_stage: int,
        fold_LSE_dPsum: bool,
        mxfp8_mirror: Mxfp8Mirror | None = None,
        mxfp8: Mxfp8Bwd | None = None,
    ):
        # Pad head_dim to a multiple of 32 (k_block_size). Must stay a multiple of 32 so
        # that the dQ accumulator reduce (dQ_reduce_ncol up to 32) tiles evenly and matches
        # both the preprocess kernel and the interface's head_dim_rounded (also mult of 32).
        hdim_multiple_of = 32
        self.tile_hdim = int(math.ceil(head_dim / hdim_multiple_of) * hdim_multiple_of)
        head_dim_v = head_dim_v if head_dim_v is not None else head_dim
        self.same_hdim_kv = head_dim == head_dim_v
        self.tile_hdimv = int(math.ceil(head_dim_v / hdim_multiple_of) * hdim_multiple_of)
        self.check_hdim_oob = head_dim != self.tile_hdim
        self.check_hdim_v_oob = head_dim_v != self.tile_hdimv
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v

        self.tile_m = tile_m
        self.tile_n = tile_n

        is_hdim256 = self.tile_hdim == 256 and self.tile_hdimv == 256
        assert (
            self.tile_hdim <= 128
            or (self.tile_hdim == 192 and self.tile_hdimv == 128)
            or is_hdim256
        )
        assert self.tile_hdimv <= 128 or is_hdim256

        self.use_2cta_instrs = bool(use_2cta_instrs and cluster_size == 2)
        self.cta_group_size = 2 if self.use_2cta_instrs else 1
        # A cluster is the 2CTA pair and nothing else: the work tile is C * tile_n rows
        # (NOTE [SM100 backward coordinate spaces]).
        assert cluster_size == self.cta_group_size, (
            f"cluster_size={cluster_size} must equal the CTA group size {self.cta_group_size}"
        )

        assert self.tile_hdim not in (192, 256) or self.use_2cta_instrs, (
            "Must use 2CTA for hdim 192 / 256"
        )

        # NOTE [2CTA schedules]
        # Two 2CTA schedules exist and a 2CTA configuration runs exactly one of them:
        # - pipelined (hdim <= 128): own sQt / sdOt / sdS_xchg buffers, the MMA warp software-
        #   pipelines S(t+1) with dK/dP/dQ/dV, and dQ overlaps the tail of S in TMEM, so the
        #   dS pipeline also signals that S has been read.
        # - serial (hdim 192): Qt and dOt alias Q and dO (one stage), sdS_xchg aliases
        #   sdQaccum (guarded by dQaccum_empty_mbar; M=128 layout only), the MMAs run
        #   serially, and dP overlaps the tail of S, so S is released right after it is read.
        # hdim 192 and 256 need the serial schedule's SMEM aliasing; hdim <= 128 runs the
        # pipelined one.
        if not self.use_2cta_instrs:
            self.cta_schedule = CtaSchedule.ONE_CTA
        elif self.tile_hdim in (192, 256):
            self.cta_schedule = CtaSchedule.TWO_CTA_SERIAL
        else:  # hdim <= 128; in practice 128 (the interface enables 2CTA for hdim >= 128 only)
            self.cta_schedule = CtaSchedule.TWO_CTA_PIPELINED
        self.cluster_tile_n = self.cta_group_size * tile_n
        # NOTE [M=64 accumulator layout]
        # With 2CTA and a 64-row KV tile per CTA the pair MMA has M = 128, and each TMEM lane
        # holds half a row: lanes 0-63 carry columns [0, N/2) and lanes 64-127 columns [N/2, N)
        # of the same 64 rows. Every accumulator then takes N // 2 columns, and P / dS are
        # staged in SMEM as the A operands of the dV / dK MMAs instead of living in TMEM.
        self.acc_m64 = self.use_2cta_instrs and tile_n == 64
        # With P / dS^T in SMEM, the dS half the peer needs for its dQ MMA is a contiguous
        # block of sdS_dK in exactly the peer's dQ A-operand layout (checked in
        # _check_dS_exchange_layouts), so the exchange is copied from there: no sdS_xchg
        # staging buffer, and no sdS_xchg / sdQaccum alias in the serial schedule.
        self.has_sdS_xchg = self.use_2cta_instrs and not self.acc_m64
        self.xchg_aliases_dQaccum = (
            self.has_sdS_xchg and self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL
        )
        # Storage order of the fp32 accumulate tiles the postprocess reads (bwd_accum_tile).
        self.dQaccum_order, self.dKVaccum_order = self.accum_tile_orders(
            self.use_2cta_instrs, tile_n
        )
        # hdim 256: dK + dV + S + dP + dQ only fit TMEM with the M=64 layout, and only the serial
        # schedule's SMEM aliasing fits the 256-wide Q / dO / K / V tiles.
        assert not is_hdim256 or (
            self.acc_m64 and self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL
        ), "hdim 256 backward needs 2CTA with a 64-row KV tile (serial schedule)"

        # CTA tiler
        self.cta_tiler = (tile_n, tile_m, self.tile_hdim)
        # S = K @ Q.T
        self.mma_tiler_kq = (self.cta_group_size * tile_n, tile_m, self.tile_hdim)
        # dP = V @ dO.T
        self.mma_tiler_vdo = (self.cta_group_size * tile_n, tile_m, self.tile_hdimv)
        # dV = P.T @ dO
        self.mma_tiler_pdo = (self.cta_group_size * tile_n, self.tile_hdimv, tile_m)
        # dK = dS.T @ Q
        self.mma_tiler_dsq = (self.cta_group_size * tile_n, self.tile_hdim, tile_m)
        # dQ = dS @ K
        # 2-CTA: reduction dim is cluster-wide (tile_n * cta_group_size).
        self.mma_tiler_dsk = (tile_m, self.tile_hdim, self.cluster_tile_n)

        self.acc_dtype = Float32

        assert cluster_size in (1, 2), "Only cluster_size=1 or 2 is supported"
        self.cluster_shape_mn = (cluster_size, 1)
        # The MMA warp's producer_phase_acc (shared by the S/P, dP and dQ empty waits in the
        # aliased layout) is only consistent across one work tile per CTA.
        assert not is_persistent, "persistent tile scheduling is not supported"
        self.is_persistent = is_persistent
        self.is_causal = is_causal
        self.is_local = is_local
        self.qhead_per_kvhead = qhead_per_kvhead
        # pack_factor query heads per tile (NOTE [bwd pack_gqa] in pack_gqa.py); with a sub-group
        # (pack_factor < qhead_per_kvhead) a KV head gets kv_group tiles whose dK / dV go through
        # the fp32 accumulate + postprocess like unpacked GQA, unless head_loop: one tile per KV
        # head that loops over its kv_group sub-groups inside the CTA (K / V loaded once, dK / dV
        # stay in TMEM and are stored directly).
        assert tile_m % pack_factor == 0 and qhead_per_kvhead % pack_factor == 0, (
            "pack_factor must divide tile_m and qhead_per_kvhead"
        )
        self.pack_factor = pack_factor
        self.pack_gqa = pack_factor > 1
        self.kv_group = qhead_per_kvhead // pack_factor
        assert not head_loop or self.kv_group > 1, "head_loop needs more than one sub-group"
        self.head_loop = head_loop
        self.groups_per_tile = self.kv_group if head_loop else 1
        self.deterministic = deterministic
        # Deterministic dQ: tiles with fewer m_blocks (short varlen sequences, local windows)
        # release each one immediately instead of one m_block behind, see dQacc_reduce.
        self.delay_release_min_m_blocks = 16
        self.spt = spt
        # See NOTE [hdim64 LSE / dPsum fold into the S / dP MMA]
        self.fold_LSE_dPsum = fold_LSE_dPsum
        # See NOTE [MXFP8 mirrored BF16 backward]
        self.mirror_pv_round = mxfp8_mirror is Mxfp8Mirror.PV
        self.mirror_band = self.mirror_pv_round and is_causal
        assert not self.mirror_band or (
            self.cta_schedule != CtaSchedule.TWO_CTA_SERIAL
            and dO_stage == 1
            and MXFP8_BAND_BLOCK_N % tile_n == 0
            and (MXFP8_BAND_ROWS * pack_factor) % tile_m == 0
        ), "the MXFP8 band's V swap needs a pipelined schedule, one dO stage, and aligned tiles"
        # See NOTE [MXFP8 hd256 backward]; mx_band: per-key H + R for dP and BF16 dV
        self.mxfp8 = mxfp8 is not None
        self.mx_band = self.mxfp8 and is_causal
        if self.mxfp8:
            assert is_hdim256 and self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL
            assert qhead_per_kvhead == 1 and pack_factor == 1 and not head_loop
            assert not is_local and score_mod is None and mask_mod is None
            assert Q_stage == 2 and dO_stage == 2  # the Q / Q^T and dO''_d / dO''_q rings

        # Score mod and mask mod support
        self.score_mod = score_mod
        self.score_mod_bwd = score_mod_bwd
        self.mask_mod = mask_mod
        self.has_aux_tensors = has_aux_tensors
        self.q_subtile_factor = q_subtile_factor
        self.kv_subtile_factor = kv_subtile_factor
        assert self.kv_subtile_factor == 1 or self.kv_subtile_factor % self.cta_group_size == 0
        # For score_mod, use vec_size=1 (like forward) to handle per-element indices
        if cutlass.const_expr(has_aux_tensors):
            self.vec_size: cutlass.Constexpr = 1
        else:
            self.vec_size: cutlass.Constexpr = 4
        self.qk_acc_dtype = Float32

        # Speed optimizations, does not affect correctness
        self.shuffle_LSE = False
        self.shuffle_dPsum = False
        # Generally slower to use store dS in smem for dK, and doesn't work for 2cta
        self.use_smem_dS_for_mma_dK = False

        # See NOTE [hdim64 dedicated P/dS TMEM slots]
        self.split_P_dS = (
            cluster_size == 1
            and self.tile_m == 128
            and self.tile_n == 128
            and self.tile_hdim == 64
            and self.tile_hdimv == 64
            and not self.use_smem_dS_for_mma_dK
        )

        self.reduce_warp_ids = (0, 1, 2, 3)
        self.compute_warp_ids = (4, 5, 6, 7, 8, 9, 10, 11)
        self.mma_warp_id = 12
        self.load_warp_id = 13
        self.relay_warp_id = 14
        self.empty_warp_id = 15

        # 16 warps -> 512 threads
        self.threads_per_cta = cute.arch.WARP_SIZE * len(
            (
                *self.reduce_warp_ids,
                *self.compute_warp_ids,
                self.mma_warp_id,
                self.load_warp_id,
                self.relay_warp_id,
                self.empty_warp_id,
            )
        )
        # NamedBarrier
        self.compute_sync_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.Compute),
            num_threads=len(self.compute_warp_ids) * cute.arch.WARP_SIZE,
        )
        # self.epilogue_sync_barrier = pipeline.NamedBarrier(
        #     barrier_id=2,
        #     num_threads=self.num_compute_warps * self.threads_per_warp,
        # )
        self.reduce_sync_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.dQaccReduce),
            num_threads=len(self.reduce_warp_ids) * cute.arch.WARP_SIZE,
        )
        # TMEM setup
        self.tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")
        # TMEM columns per accumulator. S^T and dP^T are (tile_n, tile_m) per CTA, so their
        # width is the MMA N = tile_m; with the M=64 layout every width halves.
        lane_rows = 2 if self.acc_m64 else 1
        self.tmem_cols_S = self.tile_m // lane_rows
        self.tmem_cols_dP = self.tile_m // lane_rows
        self.tmem_cols_dV = self.tile_hdimv // lane_rows
        self.tmem_cols_dK = self.tile_hdim // lane_rows
        # dQ = dS @ K is (tile_m, hdim); in 2CTA mode each CTA holds half of it.
        self.tmem_cols_dQ = self.tile_hdim // self.cta_group_size
        # P / dS are packed 16-bit over the S / dP columns (not in TMEM at all with acc_m64).
        self.tmem_cols_P = 0 if self.acc_m64 else self.tmem_cols_S // 2
        self.tmem_cols_dS = 0 if self.acc_m64 else self.tmem_cols_dP // 2

        if self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL:
            assert self.tile_m == 128
            assert self.tile_n in (64, 128)
            self.tmem_dV_offset = 0
            self.tmem_dK_offset = self.tmem_dV_offset + self.tmem_cols_dV
            self.tmem_S_offset = self.tmem_dK_offset + self.tmem_cols_dK
            self.tmem_P_offset = self.tmem_S_offset  # overlap with S
            # dP overlaps the tail of S (S is released once read), dQ the tail of dP.
            self.tmem_dP_offset = self.tmem_alloc_cols - self.tmem_cols_dP
            self.tmem_dS_offset = self.tmem_dP_offset  # overlaps with dP
            self.tmem_dQ_offset = self.tmem_alloc_cols - self.tmem_cols_dQ
        else:
            self.tmem_S_offset = 0
            self.tmem_dV_offset = self.tmem_S_offset + self.tmem_cols_S
            self.tmem_dP_offset = self.tmem_dV_offset + self.tmem_cols_dV
            # 2CTA: dQ overlaps the tail of S (the dS pipeline signals S has been read before
            # dQ is issued); 1CTA: dQ overlaps dP.
            self.tmem_dQ_offset = (
                self.tmem_S_offset + self.tmem_cols_S - self.tmem_cols_dQ
                if self.use_2cta_instrs
                else self.tmem_dP_offset
            )
            self.tmem_dK_offset = self.tmem_dP_offset + self.tmem_cols_dP
            if self.split_P_dS:
                self.tmem_P_offset = self.tmem_dK_offset + self.tmem_cols_dK
                self.tmem_dS_offset = self.tmem_P_offset + self.tmem_cols_P
            else:
                self.tmem_P_offset = self.tmem_S_offset  # overlap with S
                self.tmem_dS_offset = self.tmem_dP_offset  # overlap with dP
        if self.mxfp8:
            # NOTE [MXFP8 hd256 backward]: the scales take the columns between S^T and dQ, 8 per
            # operand (the A scales of K = 128 MMAs, P^T and dS^T, use 4). Every slot has one
            # writer (the MMA warp's tcgen05.cp right before its MMA) and is rewritten only after
            # that MMA completed.
            widths = dict(sfk=8, sfq=8, sfv=8, sfdo=8, sfdot=8, sfqt=8, sfp=4, sfds=4)
            if self.mx_band:
                widths["sfvr"] = 8
            self.tmem_sf_offsets = {}
            col = self.tmem_S_offset + self.tmem_cols_S
            for name, width in widths.items():
                self.tmem_sf_offsets[name] = col
                col += width
            assert col <= self.tmem_dQ_offset, f"MXFP8 scales need TMEM columns up to {col}"
        tmem_end = max(
            self.tmem_S_offset + self.tmem_cols_S,
            self.tmem_dP_offset + self.tmem_cols_dP,
            self.tmem_dV_offset + self.tmem_cols_dV,
            self.tmem_dK_offset + self.tmem_cols_dK,
            self.tmem_dQ_offset + self.tmem_cols_dQ,
            self.tmem_P_offset + self.tmem_cols_P,
            self.tmem_dS_offset + self.tmem_cols_dS,
        )
        assert tmem_end <= self.tmem_alloc_cols, (
            f"TMEM map needs {tmem_end} > {self.tmem_alloc_cols} columns"
        )

        # BwdConfig.registers carries the split; config.validate_bwd_registers checks it.
        self.num_regs_reduce = registers.reduce
        self.num_regs_compute = registers.compute
        self.num_regs_load = registers.load
        self.num_regs_mma = registers.mma
        self.num_regs_empty = registers.empty
        self.Q_stage = Q_stage
        self.dO_stage = dO_stage
        self.buffer_align_bytes = 1024

    @staticmethod
    def accum_tile_orders(
        use_2cta_instrs: bool, tile_n: int
    ) -> tuple[AccumTileOrder, AccumTileOrder]:
        """(dQ, dK / dV) accumulate tile orders of a configuration; the interface compiles the
        postprocess for the same orders. dQ is reduced out of its TMEM fragment, per CTA pair
        with 2CTA. GQA dK / dV come out of the M=128 epilogue in fragment order and out of the
        M=64 one (2CTA, 64-row KV tile, NOTE [M=64 accumulator layout]) row-major."""
        acc_m64 = use_2cta_instrs and tile_n == 64
        dQaccum_order = (
            AccumTileOrder.TMEM_FRAG_2CTA if use_2cta_instrs else AccumTileOrder.TMEM_FRAG_1CTA
        )
        dKVaccum_order = AccumTileOrder.ROW_MAJOR if acc_m64 else AccumTileOrder.TMEM_FRAG_1CTA
        return dQaccum_order, dKVaccum_order

    def _dkv_stage_ncol(self, tile_hdim: int) -> int:
        """TMEM columns per load from one warpgroup's half of a padded dK or dV tile."""
        ncol = math.gcd(32, tile_hdim // 2)
        if self.use_2cta_instrs and self.dKV_postprocess and not self.acc_m64:
            # The two warpgroups stage fp32 columns in one fp16/bf16 K or V tile.
            ncol = min(ncol, tile_hdim // 4)
        return ncol

    def _check_accum_tile_orders(self):
        """The reduce epilogues stream fixed-width column stages of a TMEM fragment with 1-D
        copies (dQacc_reduce, epilogue_dK_or_dV_reduce_ncol); check on sample coordinates that
        accum_tile_layout(order) describes the storage order those copies produce. The M=64
        dK / dV epilogue derives its addresses from the layout instead (epilogue_dK_or_dV)."""
        rows, hdim = self.tile_m, self.tile_hdim
        assert len(self.reduce_warp_ids) == 4, "the 1-D copies below assume 128 threads"
        # dQ: CTA rank r streams stage s (ncol columns of its fragment) as the flat block
        # (s + stages_per_cta * r) * 128 * ncol, thread t holding lane t, 4 columns per copy.
        # Lane t is row t with one CTA; with two it is row t % 64 of CTA r's 64 rows, column
        # half t // 64.
        dQ_layout = accum_tile_layout(self.dQaccum_order, rows, hdim)
        ncol = self.dQ_reduce_ncol
        stages_per_cta = self.dQaccum_reduce_stage // self.cta_group_size
        for r in range(self.cta_group_size):
            for s in range(stages_per_cta):
                for t in (0, 1, 63, 64, 127):
                    for j in (0, 1, 3, 4, ncol - 1):
                        flat = (
                            (s + stages_per_cta * r) * 128 * ncol + 4 * t + j % 4 + 512 * (j // 4)
                        )
                        if self.cta_group_size == 1:
                            row, col = t, s * ncol + j
                        else:
                            row, col = t % 64 + 64 * r, s * ncol + j + hdim // 2 * (t // 64)
                        assert cute.crd2idx((row, col), dQ_layout) == flat, (
                            "dQaccum_order does not match the dQ reduce"
                        )
        if self.dKVaccum_order == AccumTileOrder.ROW_MAJOR:
            # M=64 dK / dV: the tile goes out as two row halves through a half-tile staging
            # buffer, so each half must be one block laid out like a half-height tile.
            rows_per_half = self.tile_n // 2
            for hd in (self.tile_hdim, self.tile_hdimv):
                tile_layout = accum_tile_layout(self.dKVaccum_order, self.tile_n, hd)
                half_layout = accum_tile_layout(self.dKVaccum_order, rows_per_half, hd)
                for half in range(2):
                    for r in (0, 1, rows_per_half - 1):
                        for c in (0, 1, 4, hd - 1):
                            assert cute.crd2idx((half * rows_per_half + r, c), tile_layout) == (
                                half * rows_per_half * hd + cute.crd2idx((r, c), half_layout)
                            ), "dKVaccum_order must store each row half of the tile as one block"
        else:
            assert self.dKVaccum_order == AccumTileOrder.TMEM_FRAG_1CTA
            # M=128 dK / dV: warpgroup w owns columns [w * hdim / 2, (w + 1) * hdim / 2) of
            # the tile_n rows as the flat block w * tile_n * hdim / 2, streamed as
            # column stages, thread t holding row t, 4 columns per copy.
            assert self.tile_n == 128
            for hd in (self.tile_hdim, self.tile_hdimv):
                ncol = self._dkv_stage_ncol(hd)
                layout = accum_tile_layout(self.dKVaccum_order, self.tile_n, hd)
                for w in range(2):
                    for s in range(hd // 2 // ncol):
                        for t in (0, 1, 127):
                            for j in (0, 1, 3, 4, ncol - 1):
                                flat = (
                                    w * self.tile_n * hd // 2
                                    + s * self.tile_n * ncol
                                    + 4 * t
                                    + j % 4
                                    + 512 * (j // 4)
                                )
                                col = w * hd // 2 + s * ncol + j
                                assert cute.crd2idx((t, col), layout) == flat, (
                                    "dKVaccum_order does not match the dK / dV reduce"
                                )

    def _setup_attributes(self):
        # fold: dPsum has its own 2-stage buffer so warp 15 can build B_D(t+1) during dP(t)
        self.dPsum_stage = 2 if self.fold_LSE_dPsum else self.dO_stage
        self.single_stage = 1
        self.P_stage = 1 if self.split_P_dS else 0  # dedicated P pipeline, else P aliases S
        # LSE_stage = Q_stage and dPsum_stage = dO_stage (2 with the fold)
        self.sdKVaccum_stage = 2
        # number of tma reduce adds per dQacc mma
        # todo: try 32/1 or 48/2 for 2cta d=192 dv=128
        if self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL:
            self.dQ_reduce_ncol_t2r = 32
            if self.tile_hdim == 192:
                # 24 tiles the 96 columns per CTA
                self.dQ_reduce_ncol = 24 if not self.is_causal else 32
                self.sdQaccum_stage = 2 if not self.is_causal else 1
            else:
                # hdim 256: 1 KB under the SMEM limit (the separate sKt tile for the cluster-wide
                # dQ reduction costs 32 KB), so 16 KB of staging as two 16-column stages, which
                # measured faster than one 32-column stage.
                assert self.tile_hdim == 256
                self.dQ_reduce_ncol = 16
                self.sdQaccum_stage = 2
        else:
            if self.use_2cta_instrs:
                self.dQ_reduce_ncol = 16 if self.deterministic else 8
                self.sdQaccum_stage = 2 if self.deterministic else 4
                self.dQ_reduce_ncol_t2r = 32
            else:
                self.dQ_reduce_ncol = 32
                self.sdQaccum_stage = 64 // self.dQ_reduce_ncol
                self.dQ_reduce_ncol_t2r = self.dQ_reduce_ncol
        assert (self.tile_hdim // self.cta_group_size) % self.dQ_reduce_ncol == 0
        self.dQaccum_reduce_stage = self.tile_hdim // self.dQ_reduce_ncol
        self.dQaccum_reduce_stage_t2r = self.tile_hdim // self.dQ_reduce_ncol_t2r
        self.cluster_reduce_dQ = False and cute.size(self.cluster_shape_mn) > 1
        self._check_accum_tile_orders()
        # CTA group for MMA operations
        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE

    def _get_tiled_mma(self):
        # S.T = K @ Q.T
        tiled_mma_S = sm100_utils_basic.make_trivial_tiled_mma(
            self.q_dtype,
            self.q_dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_kq[:2],
        )
        # dP.T = V @ dO.T
        tiled_mma_dP = sm100_utils_basic.make_trivial_tiled_mma(
            self.do_dtype,
            self.do_dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_vdo[:2],
        )
        # dV += P.T @ dO --> (K, MN) major
        tiled_mma_dV = sm100_utils_basic.make_trivial_tiled_mma(
            self.do_dtype,
            self.do_dtype,
            cute.nvgpu.OperandMajorMode.K,  # P_major_mode
            cute.nvgpu.OperandMajorMode.MN,  # dO_major_mode
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_pdo[:2],
            a_source=tcgen05.OperandSource.SMEM if self.acc_m64 else tcgen05.OperandSource.TMEM,
        )
        # dK += dS.T @ Q
        if const_expr(self.use_smem_dS_for_mma_dK or self.acc_m64):
            mma_dK_a_src = tcgen05.OperandSource.SMEM
        else:
            mma_dK_a_src = tcgen05.OperandSource.TMEM
        tiled_mma_dK = sm100_utils_basic.make_trivial_tiled_mma(
            self.do_dtype,
            self.do_dtype,
            cute.nvgpu.OperandMajorMode.K,  # dS_major_mode
            cute.nvgpu.OperandMajorMode.MN,  # Q_major_mode
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_dsq[:2],
            a_source=mma_dK_a_src,
        )
        # dQ = dS @ K
        tiled_mma_dQ = sm100_utils_basic.make_trivial_tiled_mma(
            self.k_dtype,
            self.k_dtype,
            cute.nvgpu.OperandMajorMode.MN,  # dS_major_mode
            cute.nvgpu.OperandMajorMode.MN,  # Kt_major_mode
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_dsk[:2],
        )
        return tiled_mma_S, tiled_mma_dP, tiled_mma_dK, tiled_mma_dV, tiled_mma_dQ

    def _setup_smem_layout(self):
        # S.T = K @ Q.T
        sK_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_S,
            self.mma_tiler_kq,
            self.k_dtype,
            1,
        )
        self.sK_layout = cute.slice_(sK_layout, (None, None, None, 0))
        self.sQ_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_S,
            self.mma_tiler_kq,
            self.q_dtype,
            self.Q_stage,
        )
        # dP.T = V @ dO.T
        sV_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dP,
            self.mma_tiler_vdo,
            self.v_dtype,
            1,
        )
        self.sV_layout = cute.slice_(sV_layout, (None, None, None, 0))
        self.sdOt_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_dP,
            self.mma_tiler_vdo,
            self.do_dtype,
            self.dO_stage,
        )
        # dV += P.T @ dO
        tP_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dV,
            self.mma_tiler_pdo,
            self.do_dtype,
            1,
        )
        self.tP_layout = cute.slice_(tP_layout, (None, None, None, 0))
        self.sdO_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_dV,
            self.mma_tiler_pdo,
            self.do_dtype,
            self.dO_stage,
        )
        # dK += dS.T @ Q
        sdSt_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dK,
            self.mma_tiler_dsq,
            self.ds_dtype,
            1,
        )
        self.sdSt_layout = cute.slice_(sdSt_layout, (None, None, None, 0))
        tdS_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dK,
            self.mma_tiler_dsq,
            self.ds_dtype,
            1,
        )
        self.tdS_layout = cute.slice_(tdS_layout, (None, None, None, 0))
        self.sQt_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_dK,
            self.mma_tiler_dsq,
            self.q_dtype,
            self.Q_stage,
        )
        # dQ = dS @ K
        sdS_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dQ,
            self.mma_tiler_dsk,
            self.ds_dtype,
            1,
        )
        self.sdS_layout = cute.slice_(sdS_layout, (None, None, None, 0))
        if self.acc_m64:
            self._check_dS_exchange_layouts()
        sKt_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_dQ,
            self.mma_tiler_dsk,
            self.k_dtype,
            1,
        )
        self.sKt_layout = cute.slice_(sKt_layout, (None, None, None, 0))
        self.sdS_xchg_layout = cute.make_layout(shape=(self.tile_n, self.tile_m // 2))
        # See NOTE [hdim64 LSE / dPsum fold into the S / dP MMA]
        self.sAx_layout = self.sDx_layout = self.sLx_layout = None
        if const_expr(self.fold_LSE_dPsum):
            x_tiler = (self.tile_n, self.tile_m, 16)
            sAx_layout = sm100_utils_basic.make_smem_layout_a(
                self.tiled_mma_dP, x_tiler, self.do_dtype, 1
            )
            self.sAx_layout = cute.slice_(sAx_layout, (None, None, None, 0))
            self.sDx_layout = sm100_utils_basic.make_smem_layout_b(
                self.tiled_mma_dP, x_tiler, self.do_dtype, self.dPsum_stage
            )
            self.sLx_layout = sm100_utils_basic.make_smem_layout_b(
                self.tiled_mma_S, x_tiler, self.q_dtype, self.Q_stage
            )

        self.sdQaccum_layout = cute.make_layout(
            (self.tile_m * self.dQ_reduce_ncol, self.sdQaccum_stage)
        )
        self.sLSE_layout = cute.make_layout(
            shape=(self.tile_m, self.Q_stage), stride=(1, cute.round_up(self.tile_m, 64))
        )
        self.sdPsum_layout = cute.make_layout(
            shape=(self.tile_m, self.dPsum_stage),
            stride=(1, cute.round_up(self.tile_m, 64)),
        )
        self.sdK_epi_tile = (
            self.tile_n,
            math.gcd(128 // (self.dk_dtype.width // 8), self.tile_hdim // 2),  # 64 or 32
        )  # subtiles mma_tiler_dsq[:2] = mma_tiler_pdo[:2]
        self.sdV_epi_tile = (
            self.tile_n,
            math.gcd(128 // (self.dk_dtype.width // 8), self.tile_hdimv // 2),  # 64 or 32
        )  # subtiles mma_tiler_dsq[:2] = mma_tiler_pdo[:2]
        if const_expr(self.dKV_postprocess and not self.acc_m64):
            self.sdK_epi_tile = (self.tile_n, self._dkv_stage_ncol(self.tile_hdim))
            self.sdV_epi_tile = (self.tile_n, self._dkv_stage_ncol(self.tile_hdimv))
        self.num_epi_stages = max(1, (self.tile_hdim // 2) // self.sdK_epi_tile[1])
        self.num_epi_stages_v = max(1, (self.tile_hdimv // 2) // self.sdV_epi_tile[1])
        self.sdK_flat_epi_tile = self.tile_n * (self.tile_hdim // 2) // self.num_epi_stages
        self.sdV_flat_epi_tile = self.tile_n * (self.tile_hdimv // 2) // self.num_epi_stages_v
        # fp32 staging of the dK / dV accumulate variant (dKV_postprocess); the direct-store
        # variant allocates sdO at this size as well (see sdO_alloc_bytes).
        self.sdV_accum_layout = cute.make_layout(
            (self.tile_n * self._dkv_stage_ncol(self.tile_hdimv), 2)
        )
        if const_expr(not self.dKV_postprocess):
            # One (tile_n, epi) stage per compute warpgroup; with the M=64 layout the whole CTA
            # stages the (tile_n, hdim) tile, i.e. hdim / epi stages (the same bytes for hdim 128).
            self.sdK_layout = sm100_utils_basic.make_smem_layout_epi(
                self.dk_dtype,
                LayoutEnum.ROW_MAJOR,
                self.sdK_epi_tile,
                self.tile_hdim // self.sdK_epi_tile[1] if self.acc_m64 else 2,
            )
            self.sdV_layout = sm100_utils_basic.make_smem_layout_epi(
                self.dv_dtype,
                LayoutEnum.ROW_MAJOR,
                self.sdV_epi_tile,
                self.tile_hdimv // self.sdV_epi_tile[1] if self.acc_m64 else 2,
            )
        elif self.acc_m64:
            # fp32 row-major staging of half the (tile_n, hdim) tile (NOTE [M=64 accumulator
            # layout] GQA path): all of the K / V storage.
            self.sdK_layout = cute.make_layout((self.tile_n // 2) * self.tile_hdim)
            self.sdV_layout = cute.make_layout((self.tile_n // 2) * self.tile_hdimv)
        else:
            self.sdK_layout = cute.make_layout(
                (self.tile_n * self._dkv_stage_ncol(self.tile_hdim), 2)
            )
            self.sdV_layout = self.sdV_accum_layout

    def _setup_mx_layouts(self):
        """NOTE [MXFP8 hd256 backward]: the block-scaled tiled MMAs of S^T, dP^T, dV and dK, their
        E4M3 SMEM operand layouts (staged like the BF16 ones), and the scale layouts. A scales of
        64 keys use the 128-row chunk of an M = 256 proxy MMA (key k in rows k and k + 64, lane
        quadrants 0/2 and 1/3), B scales CUTLASS's TMEM SFB layout of the pair MMA."""
        K, MN = cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN
        self.tiled_mma_S_mx = mxu.make_mx_tiled_mma(K, K, self.mma_tiler_kq[:2])
        self.tiled_mma_dP_mx = mxu.make_mx_tiled_mma(K, K, self.mma_tiler_vdo[:2])
        self.tiled_mma_dV_mx = mxu.make_mx_tiled_mma(K, MN, self.mma_tiler_pdo[:2])
        self.tiled_mma_dK_mx = mxu.make_mx_tiled_mma(K, MN, self.mma_tiler_dsq[:2])
        MX = mxu.MX_DTYPE
        layout_a = sm100_utils_basic.make_smem_layout_a
        layout_b = sm100_utils_basic.make_smem_layout_b
        no_stage = (None, None, None, 0)
        self.mx_V_stage = 2 if self.mx_band else 1  # band: H and R; off-band: V-hat
        self.mx_sK_layout = cute.slice_(
            layout_a(self.tiled_mma_S_mx, self.mma_tiler_kq, MX, 1), no_stage
        )
        self.mx_sQ_layout = layout_b(self.tiled_mma_S_mx, self.mma_tiler_kq, MX, self.Q_stage)
        self.mx_sV_layout = layout_a(self.tiled_mma_dP_mx, self.mma_tiler_vdo, MX, self.mx_V_stage)
        self.mx_sdOt_layout = layout_b(
            self.tiled_mma_dP_mx, self.mma_tiler_vdo, MX, self.dO_stage
        )  # dP's B: dO'' along head_dim
        self.mx_sP_layout = cute.slice_(
            layout_a(self.tiled_mma_dV_mx, self.mma_tiler_pdo, MX, 1), no_stage
        )
        self.mx_sdO_layout = layout_b(
            self.tiled_mma_dV_mx, self.mma_tiler_pdo, MX, self.dO_stage
        )  # dV's B: dO'' along queries
        self.mx_sdSt_layout = cute.slice_(
            layout_a(self.tiled_mma_dK_mx, self.mma_tiler_dsq, MX, 1), no_stage
        )
        self.mx_sQt_layout = layout_b(self.tiled_mma_dK_mx, self.mma_tiler_dsq, MX, self.Q_stage)
        # dV / dK: A (P^T, dS^T; K = 128 queries) and B (dO''_q, Q^T; N = 256) scales
        sfa_tiler = (256, self.mma_tiler_pdo[1], self.mma_tiler_pdo[2])
        sfa_proxy = mxu.make_mx_tiled_mma(K, MN, sfa_tiler[:2])
        self.mx_sSFA_layout = blockscaled_layout.make_smem_layout_sfa(
            sfa_proxy, sfa_tiler, mxu.SF_VEC, 1
        )
        self.mx_tSFA_layout = blockscaled_layout.make_tmem_layout_sfa(
            sfa_proxy, sfa_tiler, mxu.SF_VEC, cute.slice_(self.mx_sSFA_layout, no_stage)
        )
        assert self.Q_stage == self.dO_stage  # one scale-ring depth for both rings
        self.mx_sSFB_layout = blockscaled_layout.make_smem_layout_sfb(
            self.tiled_mma_dV_mx, self.mma_tiler_pdo, mxu.SF_VEC, self.Q_stage
        )
        self.mx_tSFB_layout = blockscaled_layout.make_tmem_layout_sfb(
            self.tiled_mma_dV_mx,
            self.mma_tiler_pdo,
            mxu.SF_VEC,
            cute.slice_(self.mx_sSFB_layout, no_stage),
        )
        # S^T / dP^T: A (K, V; K = 256) and B (Q, dO''_d; N = 128) scales
        sdp_tiler = (256, self.mma_tiler_kq[1], self.mma_tiler_kq[2])
        sdp_proxy = mxu.make_mx_tiled_mma(K, K, sdp_tiler[:2])
        self.mx_sSFK_layout = blockscaled_layout.make_smem_layout_sfa(
            sdp_proxy, sdp_tiler, mxu.SF_VEC, 1
        )
        self.mx_sSFV_layout = blockscaled_layout.make_smem_layout_sfa(
            sdp_proxy, sdp_tiler, mxu.SF_VEC, self.mx_V_stage
        )
        self.mx_tSFA_sdp_layout = blockscaled_layout.make_tmem_layout_sfa(
            sdp_proxy, sdp_tiler, mxu.SF_VEC, cute.slice_(self.mx_sSFK_layout, no_stage)
        )
        self.mx_tSFB_sdp_layout = blockscaled_layout.make_tmem_layout_sfb(
            self.tiled_mma_S_mx,
            self.mma_tiler_kq,
            mxu.SF_VEC,
            cute.slice_(
                blockscaled_layout.make_smem_layout_sfb(
                    self.tiled_mma_S_mx, self.mma_tiler_kq, mxu.SF_VEC, 1
                ),
                no_stage,
            ),
        )
        self.mx_sSFQ_layout = mxu.lane_halves_smem_layout_sfb(self.mx_tSFB_sdp_layout, self.Q_stage)
        assert cute.cosize(self.mx_sSFA_layout) == mxu.SF_TILE_BYTES // 2
        assert cute.cosize(self.mx_sSFB_layout) == mxu.SF_TILE_BYTES * self.Q_stage
        assert cute.cosize(self.mx_sSFK_layout) == mxu.SF_TILE_BYTES
        assert cute.cosize(self.mx_sSFQ_layout) == mxu.SF_TILE_BYTES * self.Q_stage
        # the causal band's dV B operand: BF16 dO / L as two 64-query halves, one dO-ring slot each
        self.mx_band_tiler = (*self.mma_tiler_pdo[:2], self.mma_tiler_pdo[2] // 2)
        tiled_mma_band = sm100_utils_basic.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            K,
            MN,
            Float32,
            tcgen05.CtaGroup.TWO,
            self.mma_tiler_pdo[:2],
            a_source=tcgen05.OperandSource.SMEM,
        )
        self.mx_sdO_band_layout = layout_b(
            tiled_mma_band, self.mx_band_tiler, cutlass.BFloat16, self.dO_stage
        )

    def _mx_tma_atoms(self, mx: Mxfp8BwdTensors, tma_load_op, transpose_sh_q):
        """NOTE [MXFP8 hd256 backward]: TMA atoms of the E4M3 payloads, in the roles of the BF16
        Q / K / V / dO (dV's B) / dOt (dP's B) / Qt loads, and of their scale tiles."""
        QO_t, KV_t = [1, 3, 2, 0], [1, 3, 2, 0]  # dense only: (b, s, h, d) -> (s, d, h, b)
        mQ, mdO_d = [layout_utils.select(t, mode=QO_t) for t in (mx.q, mx.do)]
        mK, mV = [layout_utils.select(t, mode=KV_t) for t in (mx.k, mx.v)]
        # the K = queries B operands: (s, d, h, b) -> (d, s, h, b)
        mQt, mdO_q = [
            layout_utils.select(layout_utils.select(t, mode=QO_t), mode=transpose_sh_q)
            for t in (mx.qt, mx.dot)
        ]
        vmnk = self.cluster_layout_vmnk.shape
        atom_K = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mK,
            cute.select(self.mx_sK_layout, mode=[0, 1, 2]),
            self.mma_tiler_kq,
            self.tiled_mma_S_mx,
            vmnk,
        )
        Q_tma_op = sm100_utils_basic.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mnk, self.tiled_mma_S_mx.thr_id
        )
        atom_Q = cute.nvgpu.make_tiled_tma_atom_B(
            Q_tma_op,
            mQ,
            cute.select(self.mx_sQ_layout, mode=[0, 1, 2]),
            self.mma_tiler_kq,
            self.tiled_mma_S_mx,
            vmnk,
        )
        atom_V = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mV,
            cute.select(self.mx_sV_layout, mode=[0, 1, 2]),
            self.mma_tiler_vdo,
            self.tiled_mma_dP_mx,
            vmnk,
        )
        dO_tma_op = sm100_utils_basic.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mnk, self.tiled_mma_dV_mx.thr_id
        )
        atom_dO = cute.nvgpu.make_tiled_tma_atom_B(
            dO_tma_op,
            mdO_q,
            cute.select(self.mx_sdO_layout, mode=[0, 1, 2]),
            self.mma_tiler_pdo,
            self.tiled_mma_dV_mx,
            vmnk,
        )
        atom_dOt = cute.nvgpu.make_tiled_tma_atom_B(
            dO_tma_op,
            mdO_d,
            cute.select(self.mx_sdOt_layout, mode=[0, 1, 2]),
            self.mma_tiler_vdo,
            self.tiled_mma_dP_mx,
            vmnk,
        )
        atom_Qt = cute.nvgpu.make_tiled_tma_atom_B(
            Q_tma_op,
            mQt,
            cute.select(self.mx_sQt_layout, mode=[0, 1, 2]),
            self.mma_tiler_dsq,
            self.tiled_mma_dK_mx,
            vmnk,
        )
        # Pair scale tiles (1024 B per 64 keys / 128 queries): one plain TMA per CTA and tile,
        # each CTA needs all of them.
        seqlen_q, seqlen_k = cute.size(mQ.shape[0]), cute.size(mK.shape[0])
        heads, batch = mQ.shape[2], mQ.shape[3]
        n64 = cute.ceil_div(seqlen_k, 64)
        n64_v = cute.ceil_div(cute.size(mV.shape[0]), 64)  # causal: V-hat, H, R
        n128 = cute.ceil_div(seqlen_q, 128)
        sf_box = cute.make_layout((16, 64), stride=(1, 16))
        atoms_sf = [
            cpasync.make_tiled_tma_atom(
                tma_load_op, mxu.sf_tile_tensor(sf, n, heads, batch), sf_box, (16, 64)
            )
            for sf, n in ((mx.sfk, n64), (mx.sfv, n64_v), (mx.sfq, n128), (mx.sfdo, n128))
        ]
        # The B scales of the N = 256 dV / dK MMAs: each CTA receives all 256 channels' scales
        # (multicast halves), as in CUTLASS's 2CTA block-scaled GEMM.
        self.mx_mma_tiler_sfb = (128, self.mma_tiler_pdo[1], self.mma_tiler_pdo[2])
        tiled_mma_sfb = mxu.make_mx_tiled_mma(
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            self.mx_mma_tiler_sfb[:2],
            cta_group=tcgen05.CtaGroup.ONE,
        )
        cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_sfb.thr_id.shape,)
        )
        sfb_op = sm100_utils_basic.cluster_shape_to_tma_atom_SFB(
            self.cluster_shape_mnk, self.tiled_mma_dV_mx.thr_id
        )
        sSFB_one = cute.select(self.mx_sSFB_layout, mode=[0, 1, 2])
        atoms_sfb = [
            cute.nvgpu.make_tiled_tma_atom_B(
                sfb_op,
                mxu.sf_gmem_tensor(sf, self.tile_hdim, seqlen_q, heads, batch),
                sSFB_one,
                self.mx_mma_tiler_sfb,
                tiled_mma_sfb,
                cluster_layout_sfb_vmnk.shape,
                internal_type=cutlass.Int16,
            )
            for sf in (mx.sfqt, mx.sfdot)
        ]
        C = self.cta_group_size

        def payload(layout):
            return C * cute.size_in_bytes(mxu.MX_DTYPE, cute.select(layout, mode=[0, 1, 2]))

        sf_tile = C * mxu.SF_TILE_BYTES
        sfb = C * cute.size_in_bytes(mxu.SF_DTYPE, sSFB_one)
        band_half = C * cute.size_in_bytes(
            cutlass.BFloat16, cute.select(self.mx_sdO_band_layout, mode=[0, 1, 2])
        )
        mx_bytes = dict(
            Q=payload(self.mx_sQ_layout) + sf_tile,
            K=payload(self.mx_sK_layout) + sf_tile,
            V=payload(self.mx_sV_layout) + sf_tile,
            # the dO ring's slots: dO''_q (dV) or dO''_d (dP) with scales, or a band half of
            # BF16 dO / L, which takes no scales
            dO=band_half,
            dO_sf=sf_tile,
        )
        # Q / Q^T share the Q ring's transaction count, dO''_q / dO''_d / band halves the dO ring's
        assert mx_bytes["Q"] == payload(self.mx_sQt_layout) + sfb
        assert payload(self.mx_sdO_layout) == payload(self.mx_sdOt_layout) == band_half
        assert sfb == sf_tile
        return (atom_K, atom_Q, atom_V, atom_dO, atom_dOt, atom_Qt), atoms_sf, atoms_sfb, mx_bytes

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        mdQaccum: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        softmax_scale: Float32,
        mCuSeqlensQ: Optional[cute.Tensor] = None,
        mCuSeqlensK: Optional[cute.Tensor] = None,
        mSeqUsedQ: Optional[cute.Tensor] = None,
        mSeqUsedK: Optional[cute.Tensor] = None,
        window_size_left: Int32 | int | None = None,
        window_size_right: Int32 | int | None = None,
        mdQ_semaphore: Optional[cute.Tensor] = None,
        mdK_semaphore: Optional[cute.Tensor] = None,
        mdV_semaphore: Optional[cute.Tensor] = None,
        aux_data: AuxData = AuxData(),
        # Block-sparse tensors (Q direction - for iterating m_blocks per n_block):
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        mCuTotalMBlocks: Optional[cute.Tensor] = None,
        tensormap_workspace: Optional[
            cute.Tensor
        ] = None,  # (num_ctas, n_desc, 16) Int64: ragged K/V and Q/dO descriptors per CTA
        # the original V of the MXFP8 causal band, mV holding V-hat (NOTE [MXFP8 mirrored BF16
        # backward]); same shape and layout as mV
        mV_band: Optional[cute.Tensor] = None,
        # NOTE [MXFP8 hd256 backward]; mK then holds the BF16 K-hat (dQ's Kt) and, causal, mdO
        # dO / L in BF16 (the band's dV); mQ / mV only give shapes
        mx: Optional[Mxfp8BwdTensors] = None,
        # Always keep stream as the last parameter (EnvStream: obtained implicitly via TVM FFI).
        stream: cuda.CUstream = None,
    ):
        assert (mV_band is not None) == self.mirror_band, "mV_band is the MXFP8 causal band's V"
        self.q_dtype = mQ.element_type
        self.k_dtype = mK.element_type
        self.v_dtype = mV.element_type
        self.do_dtype = mdO.element_type
        self.lse_dtype = mLSE.element_type
        self.dpsum_dtype = mdPsum.element_type
        self.dqaccum_dtype = mdQaccum.element_type
        self.dk_dtype = mdK.element_type
        self.dv_dtype = mdV.element_type
        self.ds_dtype = self.q_dtype

        self.is_varlen_k = mCuSeqlensK is not None or mSeqUsedK is not None
        self.is_varlen_q = mCuSeqlensQ is not None or mSeqUsedQ is not None
        # One tile per KV head (MHA, a full pack, or the head loop) stores dK / dV directly and
        # with a varlen K takes the predicated non-TMA store path; a partial pack (kv_group > 1
        # without the loop) accumulates them in fp32 for the postprocess.
        self.dKV_postprocess = self.kv_group > 1 and not self.head_loop
        self.use_tma_store = not (not self.dKV_postprocess and mCuSeqlensK is not None)
        if const_expr(self.head_loop):
            assert self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL, (
                "head_loop: serial schedule only"
            )
            assert blocksparse_tensors is None, "head_loop: no block sparsity (per-trip head_q)"

        if const_expr(self.dKV_postprocess):
            assert self.dk_dtype.width == 32, "Must accumulate dK in float precision for GQA"
            assert self.dv_dtype.width == 32, "Must accumulate dV in float precision for GQA"

        mdQaccum, mdK, mdV, mLSE, mdPsum = [
            assume_tensor_aligned(t) for t in (mdQaccum, mdK, mdV, mLSE, mdPsum)
        ]

        # (b, s, n, h) --> (s, h, n, b) or (t, n, h) -> (t, h, n)
        QO_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
        mQ, mdO = [layout_utils.select(t, mode=QO_layout_transpose) for t in (mQ, mdO)]

        KV_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]
        mK, mV = [layout_utils.select(t, mode=KV_layout_transpose) for t in (mK, mV)]
        if const_expr(mV_band is not None):
            mV_band = layout_utils.select(mV_band, mode=KV_layout_transpose)

        # (b, n, s) --> (s, n, b) or (n, t) --> (t, n)
        LSE_dPsum_dQaccum_transpose = [2, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 0]
        mLSE, mdPsum, mdQaccum = [
            layout_utils.select(t, mode=LSE_dPsum_dQaccum_transpose)
            for t in (mLSE, mdPsum, mdQaccum)
        ]

        if const_expr(not self.dKV_postprocess):
            layout_dKV_transpose = KV_layout_transpose
        else:
            layout_dKV_transpose = [2, 1, 0] if const_expr(mCuSeqlensK is None) else [1, 0]
        mdK, mdV = [layout_utils.select(t, mode=layout_dKV_transpose) for t in (mdK, mdV)]
        if const_expr(self.pack_gqa):
            # (s, h, n, b) -> ((qh, s), h, n_kv, b), NOTE [bwd pack_gqa]
            nheads_packed = cute.size(mQ.shape[2]) // self.pack_factor
            mQ = pack_gqa_layout(mQ, self.pack_factor, nheads_packed, head_idx=2)
            mdO = pack_gqa_layout(mdO, self.pack_factor, nheads_packed, head_idx=2)
            # LSE / dPsum / dQaccum are allocated per KV head in packed row order already
        # (s, h, n, b) --> (h, s, n, b) or (t, h, n) -> (h, t, b)
        dO_transpose = [1, 0, 2, 3] if const_expr(mCuSeqlensQ is None) else [1, 0, 2]
        mdO = layout_utils.select(mdO, mode=dO_transpose)

        # Transposes for 2-CTA K/Q paths (Q follows Q seqlens, K follows K seqlens)
        transpose_sh_q = dO_transpose
        transpose_sh_k = [1, 0, 2, 3] if const_expr(mCuSeqlensK is None) else [1, 0, 2]

        # (b, n, block, stage) -> (block, stage, n, b)
        semaphore_transpose = [2, 3, 1, 0]
        if const_expr(self.deterministic):
            assert mdQ_semaphore is not None
            mdQ_semaphore = layout_utils.select(mdQ_semaphore, mode=semaphore_transpose)

        if const_expr(self.dKV_postprocess and self.deterministic):
            assert mdK_semaphore is not None
            assert mdV_semaphore is not None
            mdK_semaphore, mdV_semaphore = [
                layout_utils.select(t, mode=semaphore_transpose)
                for t in (mdK_semaphore, mdV_semaphore)
            ]
        else:
            mdK_semaphore = None
            mdV_semaphore = None

        # BwdConfig.fold_LSE_dPsum; see NOTE [hdim64 LSE / dPsum fold into the S / dP MMA].
        # fold_stats indexes the stats by query head (no packed rows).
        assert not self.fold_LSE_dPsum or (
            self.split_P_dS
            and self.pack_factor == 1
            and not self.head_loop
            and self.q_dtype == cutlass.BFloat16
            and self.do_dtype == cutlass.BFloat16
            and blocksparse_tensors is None
            and self.score_mod is None
            and self.score_mod_bwd is None
        ), "fold_LSE_dPsum needs split_P_dS, bf16, and no pack_gqa, block sparsity, or score_mod"
        self._setup_attributes()
        (
            self.tiled_mma_S,
            self.tiled_mma_dP,
            self.tiled_mma_dK,
            self.tiled_mma_dV,
            self.tiled_mma_dQ,
        ) = self._get_tiled_mma()
        self._setup_smem_layout()
        assert (mx is not None) == self.mxfp8, "mx operands exactly with BwdConfig.mxfp8"
        if const_expr(self.mxfp8):
            self._setup_mx_layouts()

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (self.tiled_mma_S.thr_id.shape,),
        )
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_q_do_mcast = self.num_mcast_ctas_b > 1

        if const_expr(not self.dKV_postprocess):
            self.mdK_layout_enum = LayoutEnum.from_tensor(mdK)
            self.mdV_layout_enum = LayoutEnum.from_tensor(mdV)
            dK_major_mode = self.mdK_layout_enum.mma_major_mode()
            dV_major_mode = self.mdV_layout_enum.mma_major_mode()
            if const_expr(dK_major_mode != cute.nvgpu.OperandMajorMode.K):
                raise RuntimeError("The layout of mdK is wrong")
            if const_expr(dV_major_mode != cute.nvgpu.OperandMajorMode.K):
                raise RuntimeError("The layout of mdV is wrong")

        if const_expr(self.use_tma_store and not self.dKV_postprocess):
            tma_copy_op_dKV = cpasync.CopyBulkTensorTileS2GOp()
            tma_atom_dK, mdK_tma_tensor = cpasync.make_tiled_tma_atom(
                tma_copy_op_dKV,
                mdK,
                cute.select(self.sdK_layout, mode=[0, 1]),
                self.sdK_epi_tile,
                1,  # no mcast
            )
            tma_atom_dV, mdV_tma_tensor = cpasync.make_tiled_tma_atom(
                tma_copy_op_dKV,
                mdV,
                cute.select(self.sdV_layout, mode=[0, 1]),
                self.sdV_epi_tile,
                1,  # no mcast
            )
        else:
            mdV_tma_tensor = mdV
            mdK_tma_tensor = mdK
            tma_atom_dV = None
            tma_atom_dK = None

        if const_expr(not self.dKV_postprocess):
            thr_layout_r2s_dKV = cute.make_ordered_layout((128, 1), order=(1, 0))  # 128 threads
            val_layout_r2s_dKV = cute.make_ordered_layout(
                (1, 128 // self.dk_dtype.width), order=(1, 0)
            )  # 4 or 8 vals for 16 byte store
            copy_atom_r2s_dKV = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.dk_dtype,
                num_bits_per_copy=128,
            )
            tiled_copy_r2s_dKV = cute.make_tiled_copy_tv(
                copy_atom_r2s_dKV, thr_layout_r2s_dKV, val_layout_r2s_dKV
            )
        else:
            tiled_copy_r2s_dKV = copy_utils.tiled_copy_1d(
                Float32, 128, num_copy_elems=128 // Float32.width
            )

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        # Bound the K and V TMA loads by the logical seqlen_k (cu_seqlens_k and/or seqused_k) so
        # rows in [seqlen_k, tile_n) arrive zero-filled instead of as whatever the buffer holds.
        # The masked P / dS are exactly zero there, but 0 * NaN = NaN in dP = V @ dO.T and
        # dQ = dS @ K. The load warp rewrites its CTA's copies of the K, V (and Kt) descriptors
        # per work tile with the sequence's row extent (tensormap.replace); TMA then zero-fills
        # rows at or past the end and never touches memory beyond it. A descriptor with a
        # per-launch extent cannot do this: TMA prefetches past the footprint it is given (#3068).
        self.ragged_kv_tma = mCuSeqlensK is not None or mSeqUsedK is not None
        self.ragged_q_tma = mCuSeqlensQ is not None or mSeqUsedQ is not None
        if const_expr(self.ragged_kv_tma or self.ragged_q_tma):
            assert tensormap_workspace is not None, (
                "ragged Q/dO or K/V TMA loads need a tensormap workspace"
            )
        mK_tma, mV_tma = mK, mV
        mK_gmem, mV_gmem = (mK, mV) if const_expr(self.ragged_kv_tma) else (None, None)
        mKt_gmem = None
        tma_atom_dO_band = tma_tensor_dO_band = None
        mx_sf_atoms = mx_sfb_atoms = None
        # gmem tensors behind the Q/dO TMA atoms for ragged descriptors (BF16 only; MXFP8 is dense)
        mQ_gmem = mdO_gmem = mdOt_gmem = mQt_gmem = None
        if const_expr(not self.mxfp8):
            # S.T = K @ Q.T
            tma_atom_K, tma_tensor_K = cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op,
                mK_tma,
                cute.select(self.sK_layout, mode=[0, 1, 2]),
                self.mma_tiler_kq,
                self.tiled_mma_S,
                self.cluster_layout_vmnk.shape,
            )
            Q_tma_op = sm100_utils_basic.cluster_shape_to_tma_atom_B(
                self.cluster_shape_mnk, self.tiled_mma_S.thr_id
            )
            tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_B(
                Q_tma_op,
                mQ,
                cute.select(self.sQ_layout, mode=[0, 1, 2]),
                self.mma_tiler_kq,
                self.tiled_mma_S,
                self.cluster_layout_vmnk.shape,
            )
            mQ_gmem = mQ if const_expr(self.ragged_q_tma) else None
            # dP.T = V @ dO.T
            tma_atom_V, tma_tensor_V = cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op,
                mV_tma,
                cute.select(self.sV_layout, mode=[0, 1, 2]),
                self.mma_tiler_vdo,
                self.tiled_mma_dP,
                self.cluster_layout_vmnk.shape,
            )
            # dV = P.T @ dO
            dO_tma_op = sm100_utils_basic.cluster_shape_to_tma_atom_B(
                self.cluster_shape_mnk, self.tiled_mma_dV.thr_id
            )
            tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_B(
                dO_tma_op,
                mdO,
                cute.select(self.sdO_layout, mode=[0, 1, 2]),
                self.mma_tiler_pdo,
                self.tiled_mma_dV,
                self.cluster_layout_vmnk.shape,
            )
            mdO_gmem = mdO if const_expr(self.ragged_q_tma) else None
            # ------------------------------------------------------------
            # 2-CTA
            # ------------------------------------------------------------
            tma_atom_dOt = tma_tensor_dOt = None
            if const_expr(self.use_2cta_instrs):
                mdOt_gmem = layout_utils.select(mdO, mode=transpose_sh_q)
                tma_atom_dOt, tma_tensor_dOt = cute.nvgpu.make_tiled_tma_atom_B(
                    dO_tma_op,
                    mdOt_gmem,
                    cute.select(self.sdOt_layout, mode=[0, 1, 2]),
                    self.mma_tiler_vdo,
                    self.tiled_mma_dP,
                    self.cluster_layout_vmnk.shape,
                )
                if const_expr(not self.ragged_q_tma):
                    mdOt_gmem = None
            tma_atom_Qt = tma_tensor_Qt = None
            if const_expr(self.use_2cta_instrs):
                mQt_gmem = layout_utils.select(mQ, mode=transpose_sh_q)
                tma_atom_Qt, tma_tensor_Qt = cute.nvgpu.make_tiled_tma_atom_B(
                    Q_tma_op,
                    mQt_gmem,
                    cute.select(self.sQt_layout, mode=[0, 1, 2]),
                    self.mma_tiler_dsq,
                    self.tiled_mma_dK,
                    self.cluster_layout_vmnk.shape,
                )
                if const_expr(not self.ragged_q_tma):
                    mQt_gmem = None
        else:
            mx_atoms, mx_sf_atoms, mx_sfb_atoms, mx_bytes = self._mx_tma_atoms(
                mx, tma_load_op, transpose_sh_q
            )
            (
                (tma_atom_K, tma_tensor_K),
                (tma_atom_Q, tma_tensor_Q),
                (tma_atom_V, tma_tensor_V),
                (tma_atom_dO, tma_tensor_dO),
                (tma_atom_dOt, tma_tensor_dOt),
                (tma_atom_Qt, tma_tensor_Qt),
            ) = mx_atoms
            if const_expr(self.mx_band):
                # the band's dV B operand: dO / L in BF16 (the BF16 dO slot)
                tma_atom_dO_band, tma_tensor_dO_band = cute.nvgpu.make_tiled_tma_atom_B(
                    sm100_utils_basic.cluster_shape_to_tma_atom_B(
                        self.cluster_shape_mnk, self.tiled_mma_dV.thr_id
                    ),
                    mdO,
                    cute.select(self.mx_sdO_band_layout, mode=[0, 1, 2]),
                    self.mx_band_tiler,
                    self.tiled_mma_dV,
                    self.cluster_layout_vmnk.shape,
                )
        tma_atom_V_band = tma_tensor_V_band = None
        if const_expr(mV_band is not None):
            assert not self.ragged_kv_tma and blocksparse_tensors is None
            tma_atom_V_band, tma_tensor_V_band = cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op,
                mV_band,
                cute.select(self.sV_layout, mode=[0, 1, 2]),
                self.mma_tiler_vdo,
                self.tiled_mma_dP,
                self.cluster_layout_vmnk.shape,
            )
        tma_atom_Kt = tma_tensor_Kt = None
        if const_expr(self.use_2cta_instrs):
            Kt_tma_op = sm100_utils_basic.cluster_shape_to_tma_atom_B(
                self.cluster_shape_mnk, self.tiled_mma_dQ.thr_id
            )
            mKt_tma = layout_utils.select(mK, mode=transpose_sh_k)
            if const_expr(self.ragged_kv_tma):
                mKt_gmem = mKt_tma  # (hdim, seqlen_k, ...): the rows are mode 1
            tma_atom_Kt, tma_tensor_Kt = cute.nvgpu.make_tiled_tma_atom_B(
                Kt_tma_op,
                mKt_tma,
                cute.select(self.sKt_layout, mode=[0, 1, 2]),
                self.mma_tiler_dsk,
                self.tiled_mma_dQ,
                self.cluster_layout_vmnk.shape,
            )

        self.tma_copy_bytes = {
            name: self.cta_group_size
            * cute.size_in_bytes(mX.element_type, cute.select(layout, mode=[0, 1, 2]))
            for name, mX, layout in [
                ("Q", mQ, self.sQ_layout),
                ("K", mK, self.sK_layout),
                ("V", mV, self.sV_layout),
                ("dO", mdO, self.sdO_layout),
            ]
        }
        self.tma_copy_bytes["LSE"] = self.tile_m * Float32.width // 8
        self.tma_copy_bytes["dPsum"] = self.tile_m * Float32.width // 8
        self.tma_copy_bytes["dQ"] = self.tile_m * self.dQ_reduce_ncol * Float32.width // 8
        self.tma_copy_bytes["dS"] = cute.size_in_bytes(self.ds_dtype, self.sdS_layout)
        self.tma_copy_bytes["sdS_xchg"] = self.tma_copy_bytes["dS"] // 2  # Half of dS for exchange
        # Kt rides on the first Qt stage (BF16: the K bytes; MXFP8: the BF16 K-hat)
        self.tma_copy_bytes["Kt"] = self.tma_copy_bytes["K"]
        if const_expr(self.mxfp8):
            self.tma_copy_bytes.update(mx_bytes)

        # TileScheduler = SingleTileScheduler
        if const_expr(self.is_varlen_k):
            TileScheduler = SingleTileVarlenScheduler
        elif const_expr(self.deterministic):
            TileScheduler = SingleTileLPTBwdScheduler
        else:
            TileScheduler = SingleTileScheduler
        tile_sched_args = TileSchedulerArguments(
            # work tiles of C * tile_n KV rows, see NOTE [SM100 backward work coordinates]
            cute.ceil_div(cute.size(mK.shape[0]), self.cluster_tile_n),  # num_blocks
            # scheduler heads: query heads / packed groups, or KV heads with the head loop
            cute.size(mQ.shape[2]) // self.groups_per_tile,
            cute.size(mK.shape[3])
            if const_expr(mCuSeqlensK is None)
            else cute.size(mCuSeqlensK.shape[0] - 1),  # num_batches
            1,  # num_splits
            # unpacked Q rows (seqlen_q, or total_q) for seqlen_k: mQ's rows hold the packed
            # heads, pack_factor per token
            cute.size(mQ.shape[0]) // self.pack_factor,
            mQ.shape[1],  # headdim
            mV.shape[1],  # headdim_v
            total_q=cute.size(mK.shape[0])  # pass total_k for total_q
            if const_expr(mCuSeqlensK is not None)
            else cute.size(mK.shape[0]) * cute.size(mK.shape[3]),
            tile_shape_mn=self.cta_tiler[:2],  # (tile_n, tile_m)
            cluster_shape_mn=self.cluster_shape_mnk[:2],
            use_cluster_idx=self.cta_group_size > 1,
            mCuSeqlensQ=mCuSeqlensK,
            mSeqUsedQ=mSeqUsedK,
            # the backward tiles KV rows: the Q-row packing factor is for block_info / mask only
            qhead_per_kvhead_packgqa=1,
            element_size=self.k_dtype.width // 8,
            is_persistent=self.is_persistent,  # persistent mode not tested
            cu_total_m_blocks_ptr=mCuTotalMBlocks,
            lpt=self.spt,
            head_swizzle=self.deterministic,
            # the tile's Q / dO / dQaccum footprint covers its packed heads and, with the head
            # loop, every sub-group of the KV head; it sizes the deterministic L2 section
            qhead_fold=self.pack_factor * self.groups_per_tile,
        )

        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        self.tile_scheduler_cls = TileScheduler
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)

        # Compute allocation sizes for shared buffers that are reused
        # sQ is reused for sdK, sdO is reused for sdV
        sQ_alloc_bytes = max(
            cute.size_in_bytes(self.q_dtype, self.sQ_layout),
            cute.size_in_bytes(self.dk_dtype, self.sdK_layout),
        )
        # sdO also holds the dV staging. Allocate it at the fp32 staging size of the accumulate
        # variant in the direct-store variant too, so the buffers behind it (sdS, sLSE, sdPsum,
        # sdQaccum) sit at the same offsets in both variants. The offsets matter: B200 shared
        # memory behaves as two 128 KiB halves, and LSU loads (sLSE / sdPsum) and TMA reads (the
        # dQ reduce from sdQaccum) that land in the same half as the in-flight UMMA operand reads
        # (sQ / sK / sV / sdO / sdS, all in the lower half) take about twice the wavefronts. With
        # the 1 KiB reserved smem the line is at CTA offset 130048; the hdim 64 direct-store
        # layout had sLSE / sdPsum / sdQaccum below it and ran 9-14% slower (measurements and a
        # microbenchmark in #3065). hdim 96 / 128 are above the line in both variants, and the
        # 2-CTA kernels stage dK / dV in sK / sV, so only the hdim 64 layout changes (+16 KiB).
        sdO_layout_floor_bytes = cute.size_in_bytes(Float32, self.sdV_accum_layout)
        sdO_alloc_bytes = max(
            cute.size_in_bytes(self.dv_dtype, self.sdV_layout),
            cute.size_in_bytes(self.do_dtype, self.sdO_layout),
            sdO_layout_floor_bytes,
        )

        sdK_bytes = cute.size_in_bytes(self.dk_dtype, self.sdK_layout)
        sdV_bytes = cute.size_in_bytes(self.dv_dtype, self.sdV_layout)
        assert sdV_bytes <= sdO_alloc_bytes, "sdV doesn't fit in sdO storage allocation"
        assert sdK_bytes <= sQ_alloc_bytes, "sdK doesn't fit in sQ storage allocation"
        # 2-CTA: sdV reuses sV, sdK reuses sK
        sV_bytes = cute.size_in_bytes(self.v_dtype, self.sV_layout)
        sK_bytes = cute.size_in_bytes(self.k_dtype, self.sK_layout)
        if const_expr(self.use_2cta_instrs):
            assert sdV_bytes <= sV_bytes, "sdV doesn't fit in sV storage allocation (2-CTA)"
            assert sdK_bytes <= sK_bytes, "sdK doesn't fit in sK storage allocation (2-CTA)"

        if const_expr(self.mxfp8):
            # NOTE [MXFP8 hd256 backward]: sQ is the Q / Q^T ring and sdO the dO''_d / dO''_q
            # (causal: and band halves of BF16 dO / L) ring; sP holds E4M3 P^T or the band's BF16
            # P~; sdS_dK is only the BF16 dS exchange staging (the peer's half), sdS_mx the dK
            # operand; sKt also stages the dK / dV epilogue, which starts after the last MMA (dQ)
            # has completed.
            MX = mxu.MX_DTYPE
            nbytes = cute.size_in_bytes
            sQ_mx_bytes = max(nbytes(MX, self.mx_sQ_layout), nbytes(MX, self.mx_sQt_layout))
            sdO_mx_bytes = max(
                nbytes(MX, self.mx_sdO_layout),
                nbytes(MX, self.mx_sdOt_layout),
                nbytes(cutlass.BFloat16, self.mx_sdO_band_layout) if self.mx_band else 0,
            )
            sP_mx_bytes = max(
                nbytes(MX, self.mx_sP_layout),
                nbytes(self.do_dtype, self.tP_layout) if self.mx_band else 0,
            )
            sKt_mx_bytes = max(
                nbytes(self.k_dtype, self.sKt_layout),
                nbytes(self.dk_dtype, self.sdK_layout),
                nbytes(self.dv_dtype, self.sdV_layout),
            )
            sf_tile = mxu.SF_TILE_BYTES

            @cute.struct
            class SharedStorage:
                Q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_stage]
                dO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.dO_stage]
                LSE_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_stage]
                dPsum_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.dPsum_stage]
                S_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dP_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dS_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dKV_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.sdKVaccum_stage]
                dQ_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                dQ_cluster_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.dQaccum_reduce_stage // 2
                ]
                dQ_cluster_empty_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.dQaccum_reduce_stage // 2
                ]
                tmem_holding_buf: Int32
                tmem_dealloc_mbar: cutlass.Int64
                Qt_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_stage]
                Kt_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dS_cluster_empty_mbar_ptr: cutlass.Int64
                dS_cluster_full_mbar_ptr: cutlass.Int64
                dS_cluster_leader_mbar_ptr: cutlass.Int64
                dQaccum_empty_mbar_ptr: cutlass.Int64
                P_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]

                sQ: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, sQ_mx_bytes], self.buffer_align_bytes
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[MX, cute.cosize(self.mx_sK_layout)],
                    self.buffer_align_bytes,
                ]
                sV: cute.struct.Align[
                    cute.struct.MemRange[MX, cute.cosize(self.mx_sV_layout)],
                    self.buffer_align_bytes,
                ]
                sdO: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, sdO_mx_bytes], self.buffer_align_bytes
                ]
                sP: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, sP_mx_bytes], self.buffer_align_bytes
                ]
                sdS_mx: cute.struct.Align[
                    cute.struct.MemRange[MX, cute.cosize(self.mx_sdSt_layout)],
                    self.buffer_align_bytes,
                ]
                sdS_dK: cute.struct.Align[  # the peer's half only
                    cute.struct.MemRange[self.ds_dtype, cute.cosize(self.sdSt_layout) // 2],
                    self.buffer_align_bytes,
                ]
                sKt: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, sKt_mx_bytes], self.buffer_align_bytes
                ]
                sdS: cute.struct.Align[
                    cute.struct.MemRange[self.ds_dtype, cute.cosize(self.sdSt_layout)],
                    self.buffer_align_bytes,
                ]
                sLSE: cute.struct.Align[
                    cute.struct.MemRange[self.lse_dtype, cute.cosize(self.sLSE_layout)],
                    128,
                ]
                sdPsum: cute.struct.Align[
                    cute.struct.MemRange[self.dpsum_dtype, cute.cosize(self.sdPsum_layout)],
                    128,
                ]
                sdQaccum: cute.struct.Align[
                    cute.struct.MemRange[self.dqaccum_dtype, cute.cosize(self.sdQaccum_layout)],
                    self.buffer_align_bytes,
                ]
                sSFK: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, sf_tile], 128]
                sSFV: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, sf_tile * self.mx_V_stage], 128
                ]
                sSFQ: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, sf_tile * self.Q_stage], 128
                ]
                sSFdO: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, sf_tile * self.dO_stage], 128
                ]
                sSFP: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, sf_tile // 2], 128]
                sSFdS: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, sf_tile // 2], 128]

        elif const_expr(self.use_2cta_instrs):
            # The serial schedule aliases Qt / dOt into Q / dO and sdS_xchg into sdQaccum; the
            # M=64 layout has no exchange staging buffer at all (see xchg_aliases_dQaccum).
            own_xchg = const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_PIPELINED)
            sQt_size = cute.cosize(self.sQt_layout) if own_xchg else 0
            sdOt_size = cute.cosize(self.sdOt_layout) if own_xchg else 0
            sdS_xchg_size = (
                cute.cosize(self.sdS_xchg_layout) if own_xchg and self.has_sdS_xchg else 0
            )
            # M=64 layout: P^T and this CTA's dS^T are the SMEM A operands of the dV / dK MMAs.
            sP_size = cute.cosize(self.tP_layout) if const_expr(self.acc_m64) else 0
            sdS_dK_size = cute.cosize(self.sdSt_layout) if const_expr(self.acc_m64) else 0
            if const_expr(self.xchg_aliases_dQaccum):
                assert cute.size_in_bytes(
                    self.ds_dtype, self.sdS_xchg_layout
                ) <= cute.size_in_bytes(self.dqaccum_dtype, self.sdQaccum_layout), (
                    "sdS_xchg does not fit in the sdQaccum storage it aliases"
                )

            @cute.struct
            class SharedStorage:
                Q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_stage]
                dO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.dO_stage]
                LSE_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_stage]
                dPsum_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.dPsum_stage]
                S_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dP_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dS_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dKV_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.sdKVaccum_stage]
                dQ_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                dQ_cluster_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.dQaccum_reduce_stage // 2
                ]
                dQ_cluster_empty_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.dQaccum_reduce_stage // 2
                ]
                tmem_holding_buf: Int32
                tmem_dealloc_mbar: cutlass.Int64

                # 2-CTA
                Qt_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_stage]
                Kt_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dS_cluster_empty_mbar_ptr: cutlass.Int64
                dS_cluster_full_mbar_ptr: cutlass.Int64
                dS_cluster_leader_mbar_ptr: cutlass.Int64
                dQaccum_empty_mbar_ptr: cutlass.Int64

                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.q_dtype, cute.cosize(self.sQ_layout)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[self.k_dtype, cute.cosize(self.sK_layout)],
                    self.buffer_align_bytes,
                ]
                sV: cute.struct.Align[
                    cute.struct.MemRange[self.v_dtype, cute.cosize(self.sV_layout)],
                    self.buffer_align_bytes,
                ]
                sdO: cute.struct.Align[
                    cute.struct.MemRange[self.do_dtype, cute.cosize(self.sdO_layout)],
                    self.buffer_align_bytes,
                ]
                sQt: cute.struct.Align[
                    cute.struct.MemRange[self.q_dtype, sQt_size],
                    self.buffer_align_bytes,
                ]
                sdOt: cute.struct.Align[
                    cute.struct.MemRange[self.do_dtype, sdOt_size],
                    self.buffer_align_bytes,
                ]
                sdS_xchg: cute.struct.Align[
                    cute.struct.MemRange[self.ds_dtype, sdS_xchg_size],
                    self.buffer_align_bytes,
                ]
                sP: cute.struct.Align[
                    cute.struct.MemRange[self.do_dtype, sP_size],
                    self.buffer_align_bytes,
                ]
                sdS_dK: cute.struct.Align[
                    cute.struct.MemRange[self.ds_dtype, sdS_dK_size],
                    self.buffer_align_bytes,
                ]
                sKt: cute.struct.Align[
                    cute.struct.MemRange[self.k_dtype, cute.cosize(self.sKt_layout)],
                    self.buffer_align_bytes,
                ]
                sdS: cute.struct.Align[
                    cute.struct.MemRange[self.ds_dtype, cute.cosize(self.sdSt_layout)],
                    self.buffer_align_bytes,
                ]
                sLSE: cute.struct.Align[
                    cute.struct.MemRange[self.lse_dtype, cute.cosize(self.sLSE_layout)],
                    128,
                ]
                sdPsum: cute.struct.Align[
                    cute.struct.MemRange[self.dpsum_dtype, cute.cosize(self.sdPsum_layout)],
                    128,
                ]
                sdQaccum: cute.struct.Align[
                    cute.struct.MemRange[self.dqaccum_dtype, cute.cosize(self.sdQaccum_layout)],
                    self.buffer_align_bytes if sdS_xchg_size == 0 else 128,
                ]

        else:
            sAx_size = cute.cosize(self.sAx_layout) if const_expr(self.fold_LSE_dPsum) else 0
            sDx_size = cute.cosize(self.sDx_layout) if const_expr(self.fold_LSE_dPsum) else 0
            sLx_size = cute.cosize(self.sLx_layout) if const_expr(self.fold_LSE_dPsum) else 0

            @cute.struct
            class SharedStorage:
                Q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_stage]
                dO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.dO_stage]
                LSE_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_stage]
                dPsum_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.dPsum_stage]
                S_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dP_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                dS_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.single_stage]
                P_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.P_stage]
                dKV_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.sdKVaccum_stage]
                dQ_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                dQ_cluster_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.dQaccum_reduce_stage // 2
                ]
                dQ_cluster_empty_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.dQaccum_reduce_stage // 2
                ]
                tmem_holding_buf: Int32
                tmem_dealloc_mbar: Int64

                sQ: cute.struct.Align[
                    cute.struct.MemRange[cute.Uint8, sQ_alloc_bytes],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[self.k_dtype, cute.cosize(self.sK_layout)],
                    self.buffer_align_bytes,
                ]
                sV: cute.struct.Align[
                    cute.struct.MemRange[self.v_dtype, cute.cosize(self.sV_layout)],
                    self.buffer_align_bytes,
                ]
                sdO: cute.struct.Align[
                    cute.struct.MemRange[cute.Uint8, sdO_alloc_bytes],
                    self.buffer_align_bytes,
                ]
                sdS: cute.struct.Align[
                    cute.struct.MemRange[self.ds_dtype, cute.cosize(self.sdSt_layout)],
                    128,
                ]
                sLSE: cute.struct.Align[
                    cute.struct.MemRange[self.lse_dtype, cute.cosize(self.sLSE_layout)],
                    128,
                ]
                sdPsum: cute.struct.Align[
                    cute.struct.MemRange[self.dpsum_dtype, cute.cosize(self.sdPsum_layout)],
                    128,
                ]
                sdQaccum: cute.struct.Align[
                    cute.struct.MemRange[self.dqaccum_dtype, cute.cosize(self.sdQaccum_layout)],
                    self.buffer_align_bytes,
                ]

                # fold buffers (zero-sized and last unless folding, so the layout of the other
                # members never changes); see NOTE [hdim64 LSE / dPsum fold into the S / dP MMA]
                Lx_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, 2 * self.Q_stage if self.fold_LSE_dPsum else 0
                ]
                Dx_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, 2 * self.dPsum_stage if self.fold_LSE_dPsum else 0
                ]
                sAx: cute.struct.Align[
                    cute.struct.MemRange[self.do_dtype, sAx_size], self.buffer_align_bytes
                ]
                sDx: cute.struct.Align[
                    cute.struct.MemRange[self.do_dtype, sDx_size], self.buffer_align_bytes
                ]
                sLx: cute.struct.Align[
                    cute.struct.MemRange[self.q_dtype, sLx_size], self.buffer_align_bytes
                ]

        self.shared_storage = SharedStorage
        if const_expr(self.mxfp8):
            # an SMEM layout past the per-block limit does not always fail the launch
            smem_limit = 327 * 1024 if mxu.is_sm107() else 232448
            assert self.shared_storage.size_in_bytes() <= smem_limit, (
                f"MXFP8 backward SMEM {self.shared_storage.size_in_bytes()} > {smem_limit}"
            )

        LOG2_E = math.log2(math.e)
        if const_expr(self.score_mod is None):
            # Without score_mod: bake scale into log2
            softmax_scale_log2 = softmax_scale * LOG2_E
        else:
            # With score_mod: score_mod applied to S * softmax_scale, then use LOG2_E only
            softmax_scale_log2 = LOG2_E

        if const_expr(window_size_left is not None):
            window_size_left = Int32(window_size_left)
        if const_expr(window_size_right is not None):
            window_size_right = Int32(window_size_right)

        fastdiv_mods = None
        if const_expr(aux_data.tensors is not None):
            seqlen_q = cute.size(mQ.shape[0]) // self.pack_factor
            seqlen_k = cute.size(mK.shape[0])
            seqlen_q_divmod = FastDivmodDivisorV2(seqlen_q)
            seqlen_k_divmod = FastDivmodDivisorV2(seqlen_k)
            fastdiv_mods = (seqlen_q_divmod, seqlen_k_divmod)
        self.use_block_sparsity = cutlass.const_expr(blocksparse_tensors is not None)
        if const_expr(self.use_block_sparsity and self.use_2cta_instrs):
            # Both CTAs of a cluster must map to the same sparse KV column or they deadlock.
            assert self.kv_subtile_factor % self.cta_group_size == 0, (
                "2-CTA block-sparse backward requires kv_subtile_factor % cta_group_size == 0"
            )

        # 2-CTA: 231424 and 1-CTA: 232448
        # print("SMEM: ", self.shared_storage.size_in_bytes())
        if const_expr(self.use_block_sparsity):
            assert all(x is None for x in (mCuSeqlensQ, mCuSeqlensK, mSeqUsedQ, mSeqUsedK)), (
                "Variable sequence length is not supported yet for blocksparse in bwd"
            )

        self.kernel(
            tma_tensor_Q,
            tma_tensor_Qt,
            tma_tensor_K,
            tma_tensor_Kt,
            tma_tensor_V,
            mK_gmem,
            mV_gmem,
            mKt_gmem,
            mQ_gmem,
            mdO_gmem,
            mQt_gmem,
            mdOt_gmem,
            tensormap_workspace if const_expr(self.ragged_kv_tma or self.ragged_q_tma) else None,
            mLSE,
            mdPsum,
            tma_tensor_dO,
            tma_tensor_dOt,
            mdV,
            mdK,
            mdQaccum,
            mdV_tma_tensor,
            mdK_tma_tensor,
            mdQ_semaphore,
            mdK_semaphore,
            mdV_semaphore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mSeqUsedQ,
            mSeqUsedK,
            tma_atom_Q,
            tma_atom_Qt,
            tma_atom_K,
            tma_atom_Kt,
            tma_atom_V,
            tma_atom_dO,
            tma_atom_dOt,
            tma_atom_dV,
            tma_atom_dK,
            self.sQ_layout,
            self.sQt_layout,
            self.sK_layout,
            self.sKt_layout,
            self.sV_layout,
            self.sLSE_layout,
            self.sdPsum_layout,
            self.sdO_layout,
            self.sdOt_layout,
            self.sdSt_layout,
            self.sdS_layout,
            self.sdS_xchg_layout,
            self.sdQaccum_layout,
            self.sdK_layout,
            self.sdV_layout,
            self.tP_layout,
            self.tdS_layout,
            self.sAx_layout,
            self.sDx_layout,
            self.sLx_layout,
            self.tiled_mma_S,
            self.tiled_mma_dP,
            self.tiled_mma_dV,
            self.tiled_mma_dK,
            self.tiled_mma_dQ,
            tiled_copy_r2s_dKV,
            softmax_scale,
            softmax_scale_log2,
            window_size_left,
            window_size_right,
            tile_sched_params,
            aux_data,
            fastdiv_mods,
            blocksparse_tensors,
            tma_tensor_V_band,
            tma_atom_V_band,
            *(
                (
                    self.tiled_mma_S_mx,
                    self.tiled_mma_dP_mx,
                    self.tiled_mma_dV_mx,
                    self.tiled_mma_dK_mx,
                    *(x for atom_tensor in (*mx_sf_atoms, *mx_sfb_atoms) for x in atom_tensor),
                    tma_atom_dO_band,
                    tma_tensor_dO_band,
                )
                if const_expr(self.mxfp8)
                else ()
            ),
        ).launch(
            grid=grid_dim,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk if cute.size(self.cluster_shape_mnk) > 1 else None,
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

    def _generate_attention_mask_cls(self, window_size_left, window_size_right):
        return partial(
            AttentionMask,
            self.tile_m,
            self.cluster_tile_n,
            swap_AB=True,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            qhead_per_kvhead_packgqa=self.pack_factor,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mQt: Optional[cute.Tensor],
        mK: cute.Tensor,
        mKt: Optional[cute.Tensor],
        mV: cute.Tensor,
        mK_gmem: Optional[cute.Tensor],  # gmem tensors behind tma_atom_K/V/Kt (ragged K/V only)
        mV_gmem: Optional[cute.Tensor],
        mKt_gmem: Optional[cute.Tensor],
        mQ_gmem: Optional[cute.Tensor],
        mdO_gmem: Optional[cute.Tensor],
        mQt_gmem: Optional[cute.Tensor],
        mdOt_gmem: Optional[cute.Tensor],
        tensormap_workspace: Optional[cute.Tensor],
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        mdO: cute.Tensor,
        mdOt: Optional[cute.Tensor],
        mdV: cute.Tensor,
        mdK: cute.Tensor,
        mdQaccum: cute.Tensor,
        mdV_tma_tensor: Optional[cute.Tensor],
        mdK_tma_tensor: Optional[cute.Tensor],
        mdQ_semaphore: Optional[cute.Tensor],
        mdK_semaphore: Optional[cute.Tensor],
        mdV_semaphore: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mSeqUsedK: Optional[cute.Tensor],
        tma_atom_Q: cute.CopyAtom,
        tma_atom_Qt: Optional[cute.CopyAtom],
        tma_atom_K: cute.CopyAtom,
        tma_atom_Kt: Optional[cute.CopyAtom],
        tma_atom_V: cute.CopyAtom,
        tma_atom_dO: cute.CopyAtom,
        tma_atom_dOt: Optional[cute.CopyAtom],
        tma_atom_dV: Optional[cute.CopyAtom],
        tma_atom_dK: Optional[cute.CopyAtom],
        sQ_layout: cute.ComposedLayout,
        sQt_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sKt_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sLSE_layout: cute.Layout,
        sdPsum_layout: cute.Layout,
        sdO_layout: cute.ComposedLayout,
        sdOt_layout: cute.ComposedLayout,
        sdSt_layout: cute.ComposedLayout,
        sdS_layout: cute.ComposedLayout,
        sdS_xchg_layout: cute.Layout,
        sdQaccum_layout: cute.Layout,
        sdK_layout: cute.ComposedLayout | cute.Layout,
        sdV_layout: cute.ComposedLayout | cute.Layout,
        tP_layout: cute.ComposedLayout,
        tdS_layout: cute.ComposedLayout,
        sAx_layout: Optional[cute.ComposedLayout],
        sDx_layout: Optional[cute.ComposedLayout],
        sLx_layout: Optional[cute.ComposedLayout],
        tiled_mma_S: cute.TiledMma,
        tiled_mma_dP: cute.TiledMma,
        tiled_mma_dV: cute.TiledMma,
        tiled_mma_dK: cute.TiledMma,
        tiled_mma_dQ: cute.TiledMma,
        tiled_copy_r2s_dKV: cute.TiledCopy,
        softmax_scale: cutlass.Float32,
        softmax_scale_log2: cutlass.Float32,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        tile_sched_params: ParamsBase,
        aux_data: AuxData = AuxData(),
        fastdiv_mods=(None, None),
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        mV_band: Optional[cute.Tensor] = None,
        tma_atom_V_band: Optional[cute.CopyAtom] = None,
        # NOTE [MXFP8 hd256 backward]: block-scaled tiled MMAs, the scale-tile TMA atoms and
        # tensors, and the band's BF16 dO / L load
        tiled_mma_S_mx: Optional[cute.TiledMma] = None,
        tiled_mma_dP_mx: Optional[cute.TiledMma] = None,
        tiled_mma_dV_mx: Optional[cute.TiledMma] = None,
        tiled_mma_dK_mx: Optional[cute.TiledMma] = None,
        tma_atom_SFK: Optional[cute.CopyAtom] = None,
        mSFK: Optional[cute.Tensor] = None,
        tma_atom_SFV: Optional[cute.CopyAtom] = None,
        mSFV: Optional[cute.Tensor] = None,
        tma_atom_SFQ: Optional[cute.CopyAtom] = None,
        mSFQ: Optional[cute.Tensor] = None,
        tma_atom_SFdO_dP: Optional[cute.CopyAtom] = None,
        mSFdO_dP: Optional[cute.Tensor] = None,
        tma_atom_SFQt: Optional[cute.CopyAtom] = None,
        mSFQt: Optional[cute.Tensor] = None,
        tma_atom_SFdO_dV: Optional[cute.CopyAtom] = None,
        mSFdO_dV: Optional[cute.Tensor] = None,
        tma_atom_dO_band: Optional[cute.CopyAtom] = None,
        mdO_band: Optional[cute.Tensor] = None,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        if const_expr(self.mxfp8):
            # rebuild the MXFP8 layouts in the kernel region (the host's are not visible here)
            self._setup_mx_layouts()
        # The CTA rank of a 2CTA pair; NOTE [SM100 backward coordinate spaces].
        mma_tile_coord_v = bidx % self.cta_group_size
        is_leader_cta = mma_tile_coord_v == 0

        # Prefetch tma descriptor
        if warp_idx == self.load_warp_id:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_atom_Q)
                if const_expr(tma_atom_Qt is not None):
                    cpasync.prefetch_descriptor(tma_atom_Qt)
                cpasync.prefetch_descriptor(tma_atom_K)
                if const_expr(tma_atom_Kt is not None):
                    cpasync.prefetch_descriptor(tma_atom_Kt)
                cpasync.prefetch_descriptor(tma_atom_V)
                if const_expr(tma_atom_V_band is not None):
                    cpasync.prefetch_descriptor(tma_atom_V_band)
                if const_expr(tma_atom_dOt is not None):
                    cpasync.prefetch_descriptor(tma_atom_dOt)
                cpasync.prefetch_descriptor(tma_atom_dO)
                if const_expr(tma_atom_dV is not None):
                    cpasync.prefetch_descriptor(tma_atom_dV)
                if const_expr(tma_atom_dK is not None):
                    cpasync.prefetch_descriptor(tma_atom_dK)
                if const_expr(self.mxfp8):
                    for atom in (
                        tma_atom_SFK,
                        tma_atom_SFV,
                        tma_atom_SFQ,
                        tma_atom_SFdO_dP,
                        tma_atom_SFQt,
                        tma_atom_SFdO_dV,
                    ):
                        cpasync.prefetch_descriptor(atom)
                    if const_expr(self.mx_band):
                        cpasync.prefetch_descriptor(tma_atom_dO_band)

        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma_S.thr_id.shape,),
        )

        # Alloc
        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        if const_expr(self.mxfp8):
            if warp_idx == self.mma_warp_id:
                # the constant P^T scale 2^-8 for every (key, 32-query) group; the leader's
                # tcgen05.cp reads it after the pipeline-init cluster sync below
                sSFP_u32 = cute.make_tensor(
                    cute.recast_ptr(storage.sSFP.data_ptr(), dtype=cutlass.Uint32),
                    cute.make_layout(mxu.SF_TILE_BYTES // 8),
                )
                lane = cute.arch.lane_idx()
                for i in cutlass.range_constexpr(mxu.SF_TILE_BYTES // 8 // 32):
                    sSFP_u32[lane * (mxu.SF_TILE_BYTES // 8 // 32) + i] = cutlass.Uint32(
                        mxu.SF_P_BYTE * 0x01010101
                    )
                cute.arch.fence_view_async_shared()

        dQ_cluster_full_mbar_ptr = storage.dQ_cluster_full_mbar_ptr.data_ptr()
        dQ_cluster_empty_mbar_ptr = storage.dQ_cluster_empty_mbar_ptr.data_ptr()

        if const_expr(self.use_2cta_instrs):
            dS_cluster_full_mbar_ptr = storage.dS_cluster_full_mbar_ptr.ptr
            dS_cluster_empty_mbar_ptr = storage.dS_cluster_empty_mbar_ptr.ptr
            dS_cluster_leader_mbar_ptr = storage.dS_cluster_leader_mbar_ptr.ptr
        else:
            dS_cluster_full_mbar_ptr = None
            dS_cluster_empty_mbar_ptr = None
            dS_cluster_leader_mbar_ptr = None
        # The dQaccum_empty handshake exists only where sdS_xchg aliases sdQaccum; the roles
        # specialize on this handle (and on sdS_xchg) rather than on the configuration.
        if const_expr(self.xchg_aliases_dQaccum):
            dQaccum_empty_mbar_ptr = storage.dQaccum_empty_mbar_ptr.ptr
        else:
            dQaccum_empty_mbar_ptr = None

        # Barrier initialization
        if const_expr(self.use_2cta_instrs):
            if const_expr(dQaccum_empty_mbar_ptr is not None):
                if warp_idx == 2:
                    cute.arch.mbarrier_init(
                        dQaccum_empty_mbar_ptr,
                        len(self.reduce_warp_ids),
                    )
            if warp_idx == 4:
                cute.arch.mbarrier_init(dS_cluster_full_mbar_ptr, 1)
                cute.arch.mbarrier_init(dS_cluster_empty_mbar_ptr, 1)
                cute.arch.mbarrier_init(dS_cluster_leader_mbar_ptr, 2)

        if const_expr(self.cluster_reduce_dQ):
            if warp_idx == 4:
                for i in range(self.dQaccum_reduce_stage // 2):
                    cute.arch.mbarrier_init(dQ_cluster_full_mbar_ptr + i, 1)
                    cute.arch.mbarrier_init(dQ_cluster_empty_mbar_ptr + i, 1)

        tmem_alloc_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.TmemPtr),
            num_threads=cute.arch.WARP_SIZE
            * len((self.mma_warp_id, *self.compute_warp_ids, *self.reduce_warp_ids)),
        )
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=self.use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        # UMMA producers and AsyncThread consumers
        pipeline_producer_group_MMA_AsyncThread = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len([self.mma_warp_id])
        )
        pipeline_consumer_group_MMA_AsyncThread = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len(self.compute_warp_ids) * self.cta_group_size
        )
        # With split_P_dS, this pipeline guards only the S TMEM buffer (P has pipeline_P).
        pipeline_S_P = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline_producer_group_MMA_AsyncThread,
            consumer_group=pipeline_consumer_group_MMA_AsyncThread,
            barrier_storage=storage.S_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dP = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline_producer_group_MMA_AsyncThread,
            consumer_group=pipeline_consumer_group_MMA_AsyncThread,
            barrier_storage=storage.dP_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dKV = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline_producer_group_MMA_AsyncThread,
            consumer_group=pipeline_consumer_group_MMA_AsyncThread,
            barrier_storage=storage.dKV_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_consumer_group_MMA_AsyncThread_dQ = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread,
            len(self.reduce_warp_ids) * self.cta_group_size,
        )  # Compute
        pipeline_dQ = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline_producer_group_MMA_AsyncThread,
            consumer_group=pipeline_consumer_group_MMA_AsyncThread_dQ,
            barrier_storage=storage.dQ_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # AsyncThread producers and UMMA consumers
        # Only 1 thread per warp will signal
        pipeline_PdS_producer_group = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread,
            len(self.compute_warp_ids) * self.cta_group_size,
        )  # Compute
        pipeline_PdS_consumer_group = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len([self.mma_warp_id])
        )  # MMA
        pipeline_dS = cutlass.pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=pipeline_PdS_producer_group,
            consumer_group=pipeline_PdS_consumer_group,
            barrier_storage=storage.dS_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        if const_expr(self.split_P_dS or self.mxfp8):
            # MXFP8: P^T in SMEM ready for dV, which its schedule issues before dK
            pipeline_P = cutlass.pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=pipeline_PdS_producer_group,
                consumer_group=pipeline_PdS_consumer_group,
                barrier_storage=storage.P_mbar_ptr.data_ptr(),
                cta_layout_vmnk=cluster_layout_vmnk,
            )
        else:
            pipeline_P = None
        if const_expr(self.cta_group_size == 2 and cute.size(cluster_layout_vmnk) == 2):
            # The only UMMA pair in a two-CTA cluster is ranks (0, 1):
            # arrivals target leader rank 0, and UMMA commits multicast to both.
            # Keep these destinations constant so pipeline arrivals need no
            # runtime rank or multicast-mask arithmetic.
            pipeline_S_P = replace(pipeline_S_P, producer_mask=Int32(3), consumer_mask=Int32(0))
            pipeline_dP = replace(pipeline_dP, producer_mask=Int32(3), consumer_mask=Int32(0))
            pipeline_dKV = replace(pipeline_dKV, producer_mask=Int32(3), consumer_mask=Int32(0))
            pipeline_dQ = replace(pipeline_dQ, producer_mask=Int32(3), consumer_mask=Int32(0))
            pipeline_dS = replace(pipeline_dS, producer_mask=Int32(0), consumer_mask=Int32(3))

        # B_L / B_D ready for the extra K=16 MMA blocks (one builder thread -> MMA warp)
        pipeline_Lx = pipeline_Dx = None
        fold_group = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
        if const_expr(self.fold_LSE_dPsum):
            pipeline_Lx = cutlass.pipeline.PipelineAsyncUmma.create(
                num_stages=self.Q_stage,
                producer_group=fold_group,
                consumer_group=pipeline_PdS_consumer_group,
                barrier_storage=storage.Lx_mbar_ptr.data_ptr(),
                cta_layout_vmnk=cluster_layout_vmnk,
            )
            pipeline_Dx = cutlass.pipeline.PipelineAsyncUmma.create(
                num_stages=self.dPsum_stage,
                producer_group=fold_group,
                consumer_group=pipeline_PdS_consumer_group,
                barrier_storage=storage.Dx_mbar_ptr.data_ptr(),
                cta_layout_vmnk=cluster_layout_vmnk,
            )

        # TMA producer and UMMA consumers
        pipeline_producer_group = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len([self.load_warp_id])
        )
        # The arrive count is the number of mcast size
        pipeline_consumer_group = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len([self.mma_warp_id]) * self.num_mcast_ctas_b
        )
        pipeline_consumer_group_compute = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread,
            len(self.compute_warp_ids) * 1,
        )
        # fold: the builder warps 14 (LSE) and 15 (dPsum) are the only stats consumers
        stats_consumer_group = (
            fold_group if const_expr(self.fold_LSE_dPsum) else pipeline_consumer_group_compute
        )
        pipeline_LSE = cutlass.pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.LSE_mbar_ptr.data_ptr(),
            num_stages=self.Q_stage,
            producer_group=pipeline_producer_group,
            consumer_group=stats_consumer_group,
            tx_count=self.tma_copy_bytes["LSE"],
            # cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_dPsum = cutlass.pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.dPsum_mbar_ptr.data_ptr(),
            num_stages=self.dPsum_stage,
            producer_group=pipeline_producer_group,
            consumer_group=stats_consumer_group,
            tx_count=self.tma_copy_bytes["dPsum"],
            # cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_Q = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.Q_mbar_ptr.data_ptr(),
            num_stages=self.Q_stage,
            producer_group=pipeline_producer_group,
            consumer_group=pipeline_consumer_group,
            tx_count=self.tma_copy_bytes["Q"],
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        if const_expr(self.use_2cta_instrs):
            if const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL):
                pipeline_Qt = pipeline_Q
            else:
                pipeline_Qt = pipeline.PipelineTmaUmma.create(
                    barrier_storage=storage.Qt_mbar_ptr.data_ptr(),
                    num_stages=self.Q_stage,
                    producer_group=pipeline_producer_group,
                    consumer_group=pipeline_consumer_group,
                    tx_count=self.tma_copy_bytes["Q"],
                    cta_layout_vmnk=cluster_layout_vmnk,
                    defer_sync=True,
                )
            pipeline_Kt = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.Kt_mbar_ptr.data_ptr(),
                num_stages=self.single_stage,
                producer_group=pipeline_producer_group,
                consumer_group=pipeline_consumer_group,
                tx_count=self.tma_copy_bytes["K"],
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
        else:
            pipeline_Qt = pipeline_Kt = pipeline_Q

        pipeline_dO = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.dO_mbar_ptr.data_ptr(),
            num_stages=self.dO_stage,
            producer_group=pipeline_producer_group,
            consumer_group=pipeline_consumer_group,
            tx_count=self.tma_copy_bytes["dO"],
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=False,
        )

        if const_expr(self.cta_group_size == 2 and cute.size(cluster_layout_vmnk) == 2):
            # TMA/UMMA empty-buffer commits also multicast to the whole pair.
            pipeline_Q = replace(pipeline_Q, producer_mask=Int32(3), consumer_mask=Int32(3))
            pipeline_Qt = replace(pipeline_Qt, producer_mask=Int32(3), consumer_mask=Int32(3))
            pipeline_Kt = replace(pipeline_Kt, producer_mask=Int32(3), consumer_mask=Int32(3))
            pipeline_dO = replace(pipeline_dO, producer_mask=Int32(3), consumer_mask=Int32(3))

        mx_smem = None
        if const_expr(self.mxfp8):
            # NOTE [MXFP8 hd256 backward]: E4M3 views in the BF16 operands' roles (sdO = dV's B,
            # dO'' along queries; sdOt = dP's B, dO'' along head_dim), and the MXFP8-only buffers
            MX = mxu.MX_DTYPE
            sQ = storage.sQ.get_tensor(
                self.mx_sQ_layout.outer, swizzle=self.mx_sQ_layout.inner, dtype=MX
            )
            sQt = cute.make_tensor(
                cute.recast_ptr(sQ.iterator, self.mx_sQt_layout.inner, dtype=MX),
                self.mx_sQt_layout.outer,
            )
            sK = storage.sK.get_tensor(self.mx_sK_layout.outer, swizzle=self.mx_sK_layout.inner)
            sKt = storage.sKt.get_tensor(
                sKt_layout.outer, swizzle=sKt_layout.inner, dtype=self.k_dtype
            )
            sV = storage.sV.get_tensor(self.mx_sV_layout.outer, swizzle=self.mx_sV_layout.inner)
            sdSt = storage.sdS.get_tensor(sdSt_layout.outer, swizzle=sdSt_layout.inner)
            sdS = cute.make_tensor(
                cute.recast_ptr(sdSt.iterator, sdS_layout.inner), sdS_layout.outer
            )
            sdS_xchg = None
            sP = storage.sP.get_tensor(  # BF16: the band's P~
                tP_layout.outer, swizzle=tP_layout.inner, dtype=self.do_dtype
            )
            # the BF16 dS exchange staging: storage for one Q-column half of the BF16 dS^T tile,
            # the peer's, which is the exchange source (_dS_exchange_source); the compute warps
            # store into it through per-half views (compute_loop)
            sdS_dK = storage.sdS_dK.get_tensor(sdSt_layout.outer, swizzle=sdSt_layout.inner)
            sdO = storage.sdO.get_tensor(
                self.mx_sdO_layout.outer, swizzle=self.mx_sdO_layout.inner, dtype=MX
            )
            sdOt = cute.make_tensor(
                cute.recast_ptr(sdO.iterator, self.mx_sdOt_layout.inner, dtype=MX),
                self.mx_sdOt_layout.outer,
            )
            sdV = storage.sKt.get_tensor(
                sdV_layout.outer, swizzle=sdV_layout.inner, dtype=self.dv_dtype
            )
            sdK = storage.sKt.get_tensor(
                sdK_layout.outer, swizzle=sdK_layout.inner, dtype=self.dk_dtype
            )
            sLSE = storage.sLSE.get_tensor(sLSE_layout)
            sdPsum = storage.sdPsum.get_tensor(sdPsum_layout)
            sAx = sDx = sLx = None

            def sf_view(t, layout):
                return cute.make_tensor(cute.recast_ptr(t.data_ptr(), dtype=mxu.SF_DTYPE), layout)

            mx_smem = MxSmem(
                sP=cute.make_tensor(
                    cute.recast_ptr(sP.iterator, self.mx_sP_layout.inner, dtype=MX),
                    self.mx_sP_layout.outer,
                ),
                sdSt=storage.sdS_mx.get_tensor(
                    self.mx_sdSt_layout.outer, swizzle=self.mx_sdSt_layout.inner
                ),
                sdO_band=cute.make_tensor(
                    cute.recast_ptr(
                        sdO.iterator, self.mx_sdO_band_layout.inner, dtype=cutlass.BFloat16
                    ),
                    self.mx_sdO_band_layout.outer,
                )
                if const_expr(self.mx_band)
                else None,
                sSFK=sf_view(storage.sSFK, self.mx_sSFK_layout),
                sSFV=sf_view(storage.sSFV, self.mx_sSFV_layout),
                sSFQ=sf_view(storage.sSFQ, self.mx_sSFQ_layout),
                sSFQt=sf_view(storage.sSFQ, self.mx_sSFB_layout),
                sSFdO_dP=sf_view(storage.sSFdO, self.mx_sSFQ_layout),
                sSFdO_dV=sf_view(storage.sSFdO, self.mx_sSFB_layout),
                sSFP=sf_view(storage.sSFP, self.mx_sSFA_layout),
                sSFdS=sf_view(storage.sSFdS, self.mx_sSFA_layout),
            )
        else:
            sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner, dtype=self.q_dtype)
            if const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_PIPELINED):
                sQt = storage.sQt.get_tensor(
                    sQt_layout.outer, swizzle=sQt_layout.inner, dtype=self.q_dtype
                )
            else:
                sQt = cute.make_tensor(
                    cute.recast_ptr(sQ.iterator, sQt_layout.inner, dtype=self.q_dtype),
                    sQt_layout.outer,
                )
            sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
            if const_expr(self.use_2cta_instrs):
                sKt = storage.sKt.get_tensor(sKt_layout.outer, swizzle=sKt_layout.inner)
            else:
                sKt = cute.make_tensor(
                    cute.recast_ptr(sK.iterator, sKt_layout.inner), sKt_layout.outer
                )
            sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
            sdSt = storage.sdS.get_tensor(sdSt_layout.outer, swizzle=sdSt_layout.inner)
            sdS = cute.make_tensor(
                cute.recast_ptr(sdSt.iterator, sdS_layout.inner), sdS_layout.outer
            )
            if const_expr(self.has_sdS_xchg):
                if const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_PIPELINED):
                    sdS_xchg = storage.sdS_xchg.get_tensor(sdS_xchg_layout)
                else:
                    sdS_xchg = storage.sdQaccum.get_tensor(sdS_xchg_layout, dtype=self.ds_dtype)
            else:
                sdS_xchg = None
            if const_expr(self.acc_m64):
                # P^T and this CTA's dS^T: the SMEM A operands of the dV / dK MMAs.
                sP = storage.sP.get_tensor(
                    tP_layout.outer, swizzle=tP_layout.inner, dtype=self.do_dtype
                )
                sdS_dK = storage.sdS_dK.get_tensor(sdSt_layout.outer, swizzle=sdSt_layout.inner)
            else:
                sP = None
                sdS_dK = None

            sdO = storage.sdO.get_tensor(
                sdO_layout.outer, swizzle=sdO_layout.inner, dtype=self.do_dtype
            )
            if const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_PIPELINED):
                sdOt = storage.sdOt.get_tensor(
                    sdOt_layout.outer, swizzle=sdOt_layout.inner, dtype=self.do_dtype
                )
            else:
                sdOt = cute.make_tensor(
                    cute.recast_ptr(sdO.iterator, sdOt_layout.inner, dtype=self.do_dtype),
                    sdOt_layout.outer,
                )

            sLSE = storage.sLSE.get_tensor(sLSE_layout)
            sdPsum = storage.sdPsum.get_tensor(sdPsum_layout)
            sAx = sDx = sLx = None
            if const_expr(self.fold_LSE_dPsum):
                sAx = storage.sAx.get_tensor(sAx_layout.outer, swizzle=sAx_layout.inner)
                sDx = storage.sDx.get_tensor(sDx_layout.outer, swizzle=sDx_layout.inner)
                sLx = storage.sLx.get_tensor(sLx_layout.outer, swizzle=sLx_layout.inner)
            if const_expr(self.use_2cta_instrs):
                if const_expr(not self.dKV_postprocess):
                    sdV = storage.sV.get_tensor(
                        sdV_layout.outer, swizzle=sdV_layout.inner, dtype=self.dv_dtype
                    )
                    sdK = storage.sK.get_tensor(
                        sdK_layout.outer, swizzle=sdK_layout.inner, dtype=self.dk_dtype
                    )
                else:
                    sdV = storage.sV.get_tensor(sdV_layout, dtype=self.dv_dtype)
                    sdK = storage.sK.get_tensor(sdK_layout, dtype=self.dk_dtype)
            elif const_expr(not self.dKV_postprocess):
                sdV = storage.sdO.get_tensor(
                    sdV_layout.outer, swizzle=sdV_layout.inner, dtype=self.dv_dtype
                )
                sdK = storage.sQ.get_tensor(
                    sdK_layout.outer, swizzle=sdK_layout.inner, dtype=self.dk_dtype
                )
            else:
                sdV = storage.sdO.get_tensor(sdV_layout, dtype=self.dv_dtype)
                sdK = storage.sQ.get_tensor(sdK_layout, dtype=self.dk_dtype)

        # Buffer sizing is guaranteed by max(...) in SharedStorage declarations
        # for both sQ (reused as sdK) and sdO (reused as sdV)
        sdQaccum = storage.sdQaccum.get_tensor(sdQaccum_layout)

        # TMEM
        # This is a fake tensor, by right need to retrieve tmem_ptr. But we know that we always
        # request 512 columns of tmem, so we know that it starts at 0.
        tmem_ptr = cute.make_ptr(Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16)
        # S
        thr_mma_S = tiled_mma_S.get_slice(mma_tile_coord_v)
        Sacc_shape = thr_mma_S.partition_shape_C(self.mma_tiler_kq[:2])  # (M, N)
        tStS = thr_mma_S.make_fragment_C(Sacc_shape)
        # (MMA, MMA_M, MMA_N)
        tStS = cute.make_tensor(tmem_ptr + self.tmem_S_offset, tStS.layout)
        # dP
        thr_mma_dP = tiled_mma_dP.get_slice(mma_tile_coord_v)
        dPacc_shape = thr_mma_dP.partition_shape_C(self.mma_tiler_vdo[:2])
        tdPtdP = thr_mma_dP.make_fragment_C(dPacc_shape)
        tdPtdP = cute.make_tensor(tmem_ptr + self.tmem_dP_offset, tdPtdP.layout)
        # dV
        thr_mma_dV = tiled_mma_dV.get_slice(mma_tile_coord_v)
        dvacc_shape = thr_mma_dV.partition_shape_C(self.mma_tiler_pdo[:2])
        tdVtdV = thr_mma_dV.make_fragment_C(dvacc_shape)
        tdVtdV = cute.make_tensor(tmem_ptr + self.tmem_dV_offset, tdVtdV.layout)
        tP = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.tmem_P_offset, dtype=self.do_dtype), tP_layout.outer
        )
        # dK
        thr_mma_dK = tiled_mma_dK.get_slice(mma_tile_coord_v)
        dkacc_shape = thr_mma_dK.partition_shape_C(self.mma_tiler_dsq[:2])
        tdKtdK = thr_mma_dK.make_fragment_C(dkacc_shape)
        tdKtdK = cute.make_tensor(tmem_ptr + self.tmem_dK_offset, tdKtdK.layout)
        tdS = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.tmem_dS_offset, dtype=self.ds_dtype), tdS_layout.outer
        )
        # dQ
        thr_mma_dQ = tiled_mma_dQ.get_slice(mma_tile_coord_v)
        dQacc_shape = thr_mma_dQ.partition_shape_C(self.mma_tiler_dsk[:2])
        tdQtdQ = thr_mma_dQ.make_fragment_C(dQacc_shape)
        tdQtdQ = cute.make_tensor(tmem_ptr + self.tmem_dQ_offset, tdQtdQ.layout)

        block_info = BlockInfo(
            self.tile_m,
            self.cluster_tile_n,  # m_block ranges are per work tile
            self.is_causal,
            self.is_local,
            False,  # is_split_kv
            window_size_left,
            window_size_right,
            qhead_per_kvhead_packgqa=self.pack_factor,
        )
        SeqlenInfoCls = partial(
            SeqlenInfoQK.create,
            seqlen_q_static=mQ.shape[0] if const_expr(not self.pack_gqa) else mQ.shape[0][1],
            # With ragged K/V TMA tensors mode 0 is a sentinel extent, but cu_seqlens_k or
            # seqused_k is then always present and the static length is unused.
            seqlen_k_static=mK.shape[0] if const_expr(not self.ragged_kv_tma) else Int32(0),
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=mCuSeqlensK,
            mSeqUsedQ=mSeqUsedQ,
            mSeqUsedK=mSeqUsedK,
            tile_m=self.tile_m,
            tile_n=self.cluster_tile_n,
        )
        TileSchedulerCls = partial(self.tile_scheduler_cls.create, tile_sched_params)

        AttentionMaskCls = self._generate_attention_mask_cls(window_size_left, window_size_right)
        #  EMPTY
        # (15)
        if warp_idx == self.empty_warp_id:
            if const_expr(self.fold_LSE_dPsum):
                # B_D builder, see NOTE [hdim64 LSE / dPsum fold into the S / dP MMA]
                cute.arch.setmaxregister_decrease(self.num_regs_load)
                self.fold_stats(
                    mdPsum,
                    sdPsum,
                    sAx,
                    sDx,
                    pipeline_dPsum,
                    pipeline_Dx,
                    self.dPsum_stage,
                    Float32(-1.0),
                    False,
                    block_info,
                    SeqlenInfoCls,
                    TileSchedulerCls,
                )
            else:
                cute.arch.setmaxregister_decrease(self.num_regs_empty)

        #  RELAY
        # (14)
        if warp_idx == self.relay_warp_id:
            if const_expr(self.fold_LSE_dPsum):
                # B_L builder (1-CTA has no relay work)
                cute.arch.setmaxregister_decrease(self.num_regs_load)
                self.fold_stats(
                    mLSE,
                    sLSE,
                    sAx,
                    sLx,
                    pipeline_LSE,
                    pipeline_Lx,
                    self.Q_stage,
                    -Float32(1.0) / softmax_scale_log2,
                    True,
                    block_info,
                    SeqlenInfoCls,
                    TileSchedulerCls,
                )
            else:
                cute.arch.setmaxregister_decrease(
                    self.num_regs_mma if self.use_2cta_instrs else self.num_regs_empty
                )
            if const_expr(self.use_2cta_instrs):
                self.relay(
                    dS_cluster_full_mbar_ptr,
                    dS_cluster_empty_mbar_ptr,
                    dS_cluster_leader_mbar_ptr,
                    cluster_layout_vmnk,
                    block_info,
                    SeqlenInfoCls,
                    TileSchedulerCls,
                    blocksparse_tensors,
                )

        #  LOAD
        # (13)
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            self.load(
                thr_mma_S,
                thr_mma_dP,
                thr_mma_dV,
                thr_mma_dK,
                thr_mma_dQ,
                mQ,
                mK,
                mKt,
                mV,
                mK_gmem,
                mV_gmem,
                mKt_gmem,
                mQ_gmem,
                mdO_gmem,
                mQt_gmem,
                mdOt_gmem,
                tensormap_workspace,
                mdO,
                mQt,
                mdOt,
                mLSE,
                mdPsum,
                sQ,
                sK,
                sKt,
                sV,
                sdO,
                sQt,
                sdOt,
                sLSE,
                sdPsum,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_Kt,
                tma_atom_V,
                tma_atom_dO,
                tma_atom_Qt,
                tma_atom_dOt,
                pipeline_Q,
                pipeline_Qt,
                pipeline_Kt,
                pipeline_dO,
                pipeline_LSE,
                pipeline_dPsum,
                cluster_layout_vmnk,
                block_info,
                SeqlenInfoCls,
                TileSchedulerCls,
                blocksparse_tensors,
                should_load_Q=True,
                should_load_dO=True,
                mV_band=mV_band,
                tma_atom_V_band=tma_atom_V_band,
                mx_smem=mx_smem,
                mx_tiled_mmas=(tiled_mma_S_mx, tiled_mma_dP_mx, tiled_mma_dV_mx, tiled_mma_dK_mx),
                mx_sf_loads=(
                    (tma_atom_SFK, mSFK),
                    (tma_atom_SFV, mSFV),
                    (tma_atom_SFQ, mSFQ),
                    (tma_atom_SFdO_dP, mSFdO_dP),
                    (tma_atom_SFQt, mSFQt),
                    (tma_atom_SFdO_dV, mSFdO_dV),
                ),
                dO_band_load=(tma_atom_dO_band, mdO_band),
            )

        #  MMA
        # (12)
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)

            # Alloc tmem buffer
            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)

            self.mma(
                tiled_mma_S,
                tiled_mma_dP,
                tiled_mma_dV,
                tiled_mma_dK,
                tiled_mma_dQ,
                sQ,
                sQt,
                sK,
                sKt,
                sV,
                sdO,
                sdOt,
                tP,
                sdSt,
                sdS,
                tdS,
                sP,
                sdS_dK,
                tStS,
                tdPtdP,
                tdVtdV,
                tdKtdK,
                tdQtdQ,
                dS_cluster_full_mbar_ptr,
                dS_cluster_empty_mbar_ptr,
                dS_cluster_leader_mbar_ptr,
                pipeline_Q,
                pipeline_Qt,
                pipeline_Kt,
                pipeline_dO,
                pipeline_S_P,
                pipeline_dS,
                pipeline_dKV,
                pipeline_dP,
                pipeline_dQ,
                pipeline_P,
                block_info,
                SeqlenInfoCls,
                TileSchedulerCls,
                is_leader_cta,
                blocksparse_tensors,
                sAx=sAx,
                sDx=sDx,
                sLx=sLx,
                pipeline_Lx=pipeline_Lx,
                pipeline_Dx=pipeline_Dx,
                mx_smem=mx_smem,
                mx_tiled_mmas=(tiled_mma_S_mx, tiled_mma_dP_mx, tiled_mma_dV_mx, tiled_mma_dK_mx),
            )
            # Dealloc the tensor memory buffer
            tmem.relinquish_alloc_permit()
            tmem_alloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        # Compute
        # (4, 5, 6, 7, 8, 9, 10, 11) --> 8 warps
        if warp_idx >= self.compute_warp_ids[0] and warp_idx <= self.compute_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.num_regs_compute)  # 8 warps
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            self.compute_loop(
                thr_mma_S,
                thr_mma_dP,
                thr_mma_dV,
                thr_mma_dK,
                tStS,
                tdPtdP,
                tdVtdV,
                tdKtdK,
                sLSE,
                sdPsum,
                mdV,
                mdK,
                sdS,
                sdS_xchg,
                sP,
                sdS_dK,
                pipeline_LSE,
                pipeline_dPsum,
                pipeline_S_P,
                pipeline_dS,
                pipeline_dKV,
                pipeline_dP,
                pipeline_P,
                dS_cluster_empty_mbar_ptr,
                dS_cluster_full_mbar_ptr,
                dQaccum_empty_mbar_ptr,
                softmax_scale,
                softmax_scale_log2,
                block_info,
                SeqlenInfoCls,
                AttentionMaskCls,
                TileSchedulerCls,
                sdV,
                sdK,
                mdV_tma_tensor,
                mdK_tma_tensor,
                tma_atom_dV,
                tma_atom_dK,
                tiled_copy_r2s_dKV,
                mdK_semaphore,
                mdV_semaphore,
                aux_data,
                fastdiv_mods,
                blocksparse_tensors,
                mx_smem=mx_smem,
            )
            tmem_alloc_barrier.arrive()

        # Reduce
        # (0, 1, 2, 3) - dQ
        if warp_idx >= self.reduce_warp_ids[0] and warp_idx <= self.reduce_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.num_regs_reduce)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            self.dQacc_reduce(
                mdQaccum,
                sdQaccum,
                thr_mma_dQ,
                tdQtdQ,
                pipeline_dQ,
                dQaccum_empty_mbar_ptr,
                block_info,
                SeqlenInfoCls,
                TileSchedulerCls,
                mdQ_semaphore,
                blocksparse_tensors,
            )
            tmem_alloc_barrier.arrive()

        return

    @cute.jit
    def relay(
        self,
        dS_cluster_full_mbar_ptr: cute.Pointer,
        dS_cluster_empty_mbar_ptr: cute.Pointer,
        dS_cluster_leader_mbar_ptr: cute.Pointer,
        cluster_layout_vmnk: cute.Layout,
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        TileSchedulerCls: Callable,
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
    ):
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        dS_cluster_phase = Int32(0)

        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            _, kv_block, head_idx, _, batch_idx, _, m_block_min, m_block_max, process_tile = (
                self._work_tile(work_tile, cta_rank_in_cluster, SeqlenInfoCls, block_info)
            )
            num_iters = m_block_max - m_block_min
            if const_expr(self.head_loop):
                num_iters = num_iters * self.kv_group
            if const_expr(self.use_block_sparsity):
                assert blocksparse_tensors is not None
                num_iters = get_total_q_block_count_bwd(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    kv_block // self.kv_subtile_factor,
                    q_subtile_factor=self.q_subtile_factor,
                    m_block_max=m_block_max,
                )
                process_tile = num_iters > Int32(0)

            if process_tile:
                for _ in cutlass.range(num_iters, unroll=1):
                    # Wait for dS_xchg from peer CTA
                    cute.arch.mbarrier_wait(dS_cluster_full_mbar_ptr, phase=dS_cluster_phase)

                    # Arrive on MMA leader warp
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(dS_cluster_leader_mbar_ptr, Int32(0))

                    dS_cluster_phase ^= 1

            tile_scheduler.prefetch_next_work()
            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    def _mx_loaders(
        self,
        mV_cur,
        work_n,
        kv_block,
        seqlen,
        head_idx,
        kv_head,
        batch_idx,
        thr_mma_dP,
        thr_mma_dV_bf16,
        tma_atom_V,
        sV,
        mx_smem,
        mx_sf_loads,
        dO_band_load,
        pipeline_Q,
        pipeline_dO,
        cta_rank_in_cluster,
        b_cta_layout,
        block_in_cluster_coord_vmnk,
        q_do_mcast_mask,
    ) -> "MxLoads":
        """NOTE [MXFP8 hd256 backward]: the V tile loader (V-hat, causal also H and R),
        the scale-tile loaders (Q / dO''_d / Q^T / dO''_q ones ride their payload's stage), and
        the band's BF16 dO / L loader. Plain Python: returns callables."""
        (
            (atom_SFK, mSFK),
            (atom_SFV, mSFV),
            (atom_SFQ, mSFQ),
            (atom_SFdO_dP, mSFdO_dP),
            (atom_SFQt, mSFQt),
            (atom_SFdO_dV, mSFdO_dV),
        ) = mx_sf_loads
        gV_tiles = cute.local_tile(mV_cur, cute.select(self.mma_tiler_vdo, mode=[0, 2]), (None, 0))
        load_V_tiles, _, _ = copy_utils.tma_get_copy_fn(
            tma_atom_V, 0, cute.make_layout(1), thr_mma_dP.partition_A(gV_tiles), sV
        )

        def pair_tile_loader(atom, mSF, sSF, head, stages):
            # (16 B, 64 rows, stage) bytes of the scale buffer: one 1024 B tile per stage
            sSF_bytes = cute.make_tensor(
                cute.recast_ptr(sSF.iterator, dtype=cutlass.Uint8),
                cute.make_layout((16, 64, stages), stride=(1, 16, mxu.SF_TILE_BYTES)),
            )
            load, _, _ = copy_utils.tma_get_copy_fn(
                atom, 0, cute.make_layout(1), mSF[None, None, None, head, batch_idx], sSF_bytes
            )
            return load

        # The B scales of the N = 256 dV / dK MMAs: each CTA loads half and multicasts it.
        tiled_mma_sfb = mxu.make_mx_tiled_mma(
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            self.mx_mma_tiler_sfb[:2],
            cta_group=tcgen05.CtaGroup.ONE,
        )
        layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_sfb.thr_id.shape,)
        )
        coord_sfb = layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)

        def sfb_loader(atom, mSF, sSF, pipe):
            gSF = cute.local_tile(
                mSF[None, None, head_idx, batch_idx],
                cute.select(self.mx_mma_tiler_sfb, mode=[1, 2]),
                (0, None),
            )
            load, _, _ = copy_utils.tma_get_copy_fn(
                atom,
                cta_coord=coord_sfb[1],
                cta_layout=cute.make_layout(cute.slice_(layout_sfb_vmnk, (0, None, 0, 0)).shape),
                src_tensor=thr_mma_sfb.partition_B(gSF),
                dst_tensor=sSF,
                filter_zeros=True,
                mcast_mask=cpasync.create_tma_multicast_mask(
                    layout_sfb_vmnk, coord_sfb, mcast_mode=1
                ),
            )
            return copy_utils.tma_producer_copy_fn(load, pipe)

        load_dO_band = None
        if const_expr(self.mx_band):
            atom_band, mdO_band = dO_band_load
            gdO_band = cute.local_tile(
                mdO_band[None, None, head_idx, batch_idx],
                cute.select(self.mx_band_tiler, mode=[1, 2]),
                (0, None),
            )
            load_band, _, _ = copy_utils.tma_get_copy_fn(
                atom_band,
                cta_coord=block_in_cluster_coord_vmnk[1],
                cta_layout=b_cta_layout,
                src_tensor=thr_mma_dV_bf16.partition_B(gdO_band),
                dst_tensor=mx_smem.sdO_band,
                mcast_mask=q_do_mcast_mask,
            )
            load_dO_band = copy_utils.tma_producer_copy_fn(load_band, pipeline_dO)
        load_SFV = pair_tile_loader(atom_SFV, mSFV, mx_smem.sSFV, kv_head, self.mx_V_stage)

        def load_V_part(part, stage, bar):
            # Part 0: V-hat, 1: H, 2: R. Payloads index whole clusters, scales index CTAs.
            load_V_tiles(
                src_idx=work_n + part * (seqlen.seqlen_k // self.cluster_tile_n),
                dst_idx=stage,
                tma_bar_ptr=bar,
            )
            load_SFV(
                src_idx=kv_block + part * (seqlen.seqlen_k // self.tile_n),
                dst_idx=stage,
                tma_bar_ptr=bar,
            )

        return MxLoads(
            load_V_part=load_V_part,
            load_SFK=pair_tile_loader(atom_SFK, mSFK, mx_smem.sSFK, kv_head, 1),
            load_SFQ=copy_utils.tma_producer_copy_fn(
                pair_tile_loader(atom_SFQ, mSFQ, mx_smem.sSFQ, head_idx, 1), pipeline_Q
            ),
            load_SFdO_dP=copy_utils.tma_producer_copy_fn(
                pair_tile_loader(atom_SFdO_dP, mSFdO_dP, mx_smem.sSFdO_dP, head_idx, 1),
                pipeline_dO,
            ),
            load_SFQt=sfb_loader(atom_SFQt, mSFQt, mx_smem.sSFQt, pipeline_Q),
            load_SFdO_dV=sfb_loader(atom_SFdO_dV, mSFdO_dV, mx_smem.sSFdO_dV, pipeline_dO),
            load_dO_band=load_dO_band,
        )

    @cute.jit
    def _is_mx_band(self, m_block, work_n):
        """NOTE [MXFP8 hd256 backward]: whether step m_block of work tile work_n lies on the
        forward's BF16 band (keys [256 floor(i / 256), i] of query i)."""
        return m_block * self.tile_m // 256 == work_n * self.cluster_tile_n // 256

    # Q-side loaders of one query head (or packed group). With head_loop the tile's
    # head_idx is the KV head and these are rebuilt per sub-group.
    # plain Python helper (not a nested closure: the DSL rejects captures inside staged loops)
    def _q_side_loaders(
        self,
        head_q,
        seqlen,
        batch_idx,
        q_off,
        b_cta_layout,
        mQ,
        mdO,
        mLSE,
        mdPsum,
        mQt,
        mdOt,
        thr_mma_S,
        thr_mma_dP,
        thr_mma_dV,
        thr_mma_dK,
        tma_atom_Q,
        tma_atom_dO,
        tma_atom_dOt,
        tma_atom_Qt,
        sQ,
        sdO,
        sdOt,
        sQt,
        pipeline_Q,
        pipeline_dO,
        pipeline_Qt,
        q_do_mcast_mask,
        block_in_cluster_coord_vmnk,
        q_desc_ptrs,
    ) -> "QSideLoaders":
        mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_q]
        if const_expr(not seqlen.has_cu_seqlens_q):
            mdO_cur = mdO[None, None, head_q, batch_idx]
            mLSE_cur = mLSE[None, head_q, batch_idx]
            mdPsum_cur = mdPsum[None, head_q, batch_idx]
        else:
            mdO_cur = cute.domain_offset((0, q_off), mdO[None, None, head_q])
            row_offset = sequence_row_offset(
                seqlen.offset_q, batch_idx, self.pack_factor, self.tile_m
            )
            mLSE_cur = cute.domain_offset((row_offset,), mLSE[None, head_q])
            mdPsum_cur = cute.domain_offset((row_offset,), mdPsum[None, head_q])
        if const_expr(self.use_2cta_instrs):
            if const_expr(not seqlen.has_cu_seqlens_q):
                mQt_cur = mQt[None, None, head_q, batch_idx]
                mdOt_cur = mdOt[None, None, head_q, batch_idx]
            else:
                mQt_cur = cute.domain_offset((0, q_off, 0), mQt)[None, None, head_q]
                mdOt_cur = cute.domain_offset((q_off, 0, 0), mdOt)[None, None, head_q]

        # (1) S.T = K @ Q.T
        gQ = cute.local_tile(mQ_cur, cute.select(self.mma_tiler_kq, mode=[1, 2]), (None, 0))
        tSgQ = thr_mma_S.partition_B(gQ)
        gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (None,))
        gdPsum = cute.local_tile(mdPsum_cur, (self.tile_m,), (None,))
        load_Q, _, _ = copy_utils.tma_get_copy_fn(
            tma_atom_Q,
            cta_coord=block_in_cluster_coord_vmnk[1],
            cta_layout=b_cta_layout,
            src_tensor=tSgQ,
            dst_tensor=sQ,
            mcast_mask=q_do_mcast_mask,
            **({"tma_desc_ptr": q_desc_ptrs[0]} if const_expr(self.ragged_q_tma) else {}),
        )
        load_Q = copy_utils.tma_producer_copy_fn(load_Q, pipeline_Q)

        # (2) dP = V @ dO.T
        load_dOt = None
        if const_expr(tma_atom_dOt is not None):
            gdOt = cute.local_tile(
                mdOt_cur, cute.select(self.mma_tiler_vdo, mode=[1, 2]), (None, 0)
            )
            tdPgdO = thr_mma_dP.partition_B(gdOt)
            load_dOt, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_dOt,
                cta_coord=block_in_cluster_coord_vmnk[1],
                cta_layout=b_cta_layout,
                src_tensor=tdPgdO,
                dst_tensor=sdOt,
                mcast_mask=q_do_mcast_mask,
                **({"tma_desc_ptr": q_desc_ptrs[3]} if const_expr(self.ragged_q_tma) else {}),
            )
            load_dOt = copy_utils.tma_producer_copy_fn(load_dOt, pipeline_dO)

        # (3) dV += P.T @ dO
        gdO = cute.local_tile(mdO_cur, cute.select(self.mma_tiler_pdo, mode=[1, 2]), (0, None))
        tdVgdO = thr_mma_dV.partition_B(gdO)
        load_dO, _, _ = copy_utils.tma_get_copy_fn(
            tma_atom_dO,
            cta_coord=block_in_cluster_coord_vmnk[1],
            cta_layout=b_cta_layout,
            src_tensor=tdVgdO,
            dst_tensor=sdO,
            mcast_mask=q_do_mcast_mask,
            **({"tma_desc_ptr": q_desc_ptrs[1]} if const_expr(self.ragged_q_tma) else {}),
        )
        load_dO = copy_utils.tma_producer_copy_fn(load_dO, pipeline_dO)

        # (4) dK += dS.T @ Q (2-CTA: needs separate Qt load)
        load_Qt = None
        if const_expr(tma_atom_Qt is not None):
            gQt = cute.local_tile(mQt_cur, cute.select(self.mma_tiler_dsq, mode=[1, 2]), (0, None))
            tdKgQt = thr_mma_dK.partition_B(gQt)
            load_Qt, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_Qt,
                cta_coord=block_in_cluster_coord_vmnk[1],
                cta_layout=b_cta_layout,
                src_tensor=tdKgQt,
                dst_tensor=sQt,
                mcast_mask=q_do_mcast_mask,
                **({"tma_desc_ptr": q_desc_ptrs[2]} if const_expr(self.ragged_q_tma) else {}),
            )
            load_Qt = copy_utils.tma_producer_copy_fn(load_Qt, pipeline_Qt)
        return QSideLoaders(
            load_Q=load_Q,
            load_dO=load_dO,
            load_dOt=load_dOt,
            load_Qt=load_Qt,
            gLSE=gLSE,
            gdPsum=gdPsum,
        )

    @cute.jit
    def load(
        self,
        thr_mma_S: cute.ThrMma,
        thr_mma_dP: cute.ThrMma,
        thr_mma_dV: cute.ThrMma,
        thr_mma_dK: cute.ThrMma,
        thr_mma_dQ: cute.ThrMma,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mKt: Optional[cute.Tensor],
        mV: cute.Tensor,
        mK_gmem: Optional[cute.Tensor],
        mV_gmem: Optional[cute.Tensor],
        mKt_gmem: Optional[cute.Tensor],
        mQ_gmem: Optional[cute.Tensor],
        mdO_gmem: Optional[cute.Tensor],
        mQt_gmem: Optional[cute.Tensor],
        mdOt_gmem: Optional[cute.Tensor],
        tensormap_workspace: Optional[cute.Tensor],
        mdO: cute.Tensor,
        mQt: Optional[cute.Tensor],
        mdOt: Optional[cute.Tensor],
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sKt: cute.Tensor,
        sV: cute.Tensor,
        sdO: cute.Tensor,
        sQt: cute.Tensor,
        sdOt: cute.Tensor,
        sLSE: cute.Tensor,
        sdPsum: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K: cute.CopyAtom,
        tma_atom_Kt: Optional[cute.CopyAtom],
        tma_atom_V: cute.CopyAtom,
        tma_atom_dO: cute.CopyAtom,
        tma_atom_Qt: Optional[cute.CopyAtom],
        tma_atom_dOt: Optional[cute.CopyAtom],  # 2-CTA only
        pipeline_Q: PipelineAsync,
        pipeline_Qt: PipelineAsync,
        pipeline_Kt: PipelineAsync,
        pipeline_dO: PipelineAsync,
        pipeline_LSE: PipelineAsync,
        pipeline_dPsum: PipelineAsync,
        cluster_layout_vmnk: cute.Layout,
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        TileSchedulerCls: Callable,
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        should_load_Q: bool = True,
        should_load_dO: bool = True,
        mV_band: Optional[cute.Tensor] = None,
        tma_atom_V_band: Optional[cute.CopyAtom] = None,
        mx_smem: Optional[MxSmem] = None,
        mx_tiled_mmas: tuple = (None,) * 4,
        mx_sf_loads: tuple = ((None, None),) * 6,
        dO_band_load: tuple = (None, None),
    ):
        thr_mma_dV_bf16 = thr_mma_dV  # the band's BF16 dO / L
        if const_expr(self.mxfp8):
            # NOTE [MXFP8 hd256 backward]: the payload loads partition the block-scaled MMAs
            mma_tile_coord_v = cute.arch.block_idx()[0] % self.cta_group_size
            thr_mma_S, thr_mma_dP, thr_mma_dV, thr_mma_dK = [
                t.get_slice(mma_tile_coord_v) for t in mx_tiled_mmas
            ]
        producer_state_Q_LSE = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.Q_stage
        )
        producer_state_Qt = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.Q_stage
        )
        producer_state_Kt = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.single_stage
        )
        producer_state_dO_dPsum = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.dO_stage
        )
        producer_state_Q_Qt = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.Q_stage
        )
        producer_state_O_Ot = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.dO_stage
        )
        producer_state_LSE = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.Q_stage
        )
        producer_state_dPsum = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.dO_stage
        )

        # Compute multicast mask for Q & dO buffer full
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        q_do_mcast_mask = None
        if const_expr(self.is_q_do_mcast):
            q_do_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

        tensormap_manager = None
        tensormap_gmem = ()
        kv_atoms = (
            (tma_atom_K, tma_atom_V, tma_atom_Kt)[: 3 if self.use_2cta_instrs else 2]
            if const_expr(self.ragged_kv_tma)
            else ()
        )
        q_atoms = (
            (tma_atom_Q, tma_atom_dO, tma_atom_Qt, tma_atom_dOt)[: 4 if self.use_2cta_instrs else 2]
            if const_expr(self.ragged_q_tma)
            else ()
        )
        atoms = kv_atoms + q_atoms
        kv_desc_count = len(kv_atoms)
        q_desc_count = len(q_atoms)
        kv_desc_ptrs = (None, None, None)
        q_desc_ptrs = (None, None, None, None)
        if const_expr(self.ragged_kv_tma or self.ragged_q_tma):
            tensormap_manager = TensorMapManager(TensorMapUpdateMode.GMEM, 128)
            bidx, bidy, bidz = cute.arch.block_idx()
            gdx, gdy, _ = cute.arch.grid_dim()
            cta_linear_idx = bidx + bidy * gdx + bidz * gdx * gdy
            if cta_linear_idx >= cute.size(tensormap_workspace, mode=[0]):
                # An undersized workspace would silently corrupt memory: fail loudly instead.
                cute.arch.inline_ptx("trap;", read_only_args=[])
            tensormap_gmem = tuple(
                tensormap_manager.get_tensormap_ptr(
                    tensormap_workspace[(cta_linear_idx, i, None)].iterator
                )
                for i in range(len(atoms))
            )
            desc_ptrs = tuple(
                tensormap_manager.get_tensormap_ptr(p, cute.AddressSpace.generic)
                for p in tensormap_gmem
            )
            kv_desc_ptrs = desc_ptrs[:kv_desc_count] + (None,) * (3 - kv_desc_count)
            q_desc_ptrs = desc_ptrs[kv_desc_count:] + (None,) * (4 - q_desc_count)
            for atom, gmem_ptr in zip(atoms, tensormap_gmem):
                tensormap_manager.init_tensormap_from_atom(atom, gmem_ptr, self.load_warp_id)
            tensormap_manager.fence_tensormap_initialization()
        # The K/V extent depends on the batch only: rewrite the descriptors when it changes.
        kv_desc_batch_idx = Int32(-1)
        q_desc_batch_idx = Int32(-1)
        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            (
                work_n,
                kv_block,
                head_idx,
                kv_head,
                batch_idx,
                seqlen,
                m_block_min,
                m_block_max,
                process_tile,
            ) = self._work_tile(work_tile, cta_rank_in_cluster, SeqlenInfoCls, block_info)
            if const_expr(self.ragged_kv_tma) and batch_idx != kv_desc_batch_idx:
                # Shrink the rows extent of K, V (mode 0) and Kt (mode 1) to this sequence's
                # end: packed layouts count absolute rows, dense layouts per-batch rows.
                # Extents must stay >= 1.
                kv_desc_batch_idx = batch_idx
                kv_rows_end = (
                    seqlen.offset_k + seqlen.seqlen_k
                    if const_expr(seqlen.has_cu_seqlens_k)
                    else seqlen.seqlen_k
                )
                kv_rows_end = cutlass.max(kv_rows_end, 1)
                bounded = []
                for t, rows_mode in ((mK_gmem, 0), (mV_gmem, 0), (mKt_gmem, 1)):
                    if const_expr(t is not None):
                        shape = list(t.shape)
                        shape[rows_mode] = kv_rows_end
                        bounded.append(
                            cute.make_tensor(
                                t.iterator, cute.make_layout(tuple(shape), stride=t.stride)
                            )
                        )
                tensormap_manager.update_tensormap(
                    tuple(bounded),
                    kv_atoms,
                    tensormap_gmem[:kv_desc_count],
                    self.load_warp_id,
                    (None,) * kv_desc_count,
                )
                for p in tensormap_gmem[:kv_desc_count]:
                    tensormap_manager.fence_tensormap_update(p)
                    cute.arch.inline_ptx("prefetch.tensormap [{$r0}];", read_only_args=[p.toint()])
            if const_expr(self.ragged_q_tma) and batch_idx != q_desc_batch_idx:
                q_desc_batch_idx = batch_idx
                q_rows_end = (
                    seqlen.offset_q + seqlen.seqlen_q
                    if const_expr(seqlen.has_cu_seqlens_q)
                    else seqlen.seqlen_q
                )
                q_rows_end = cutlass.max(q_rows_end, 1)
                bounded_q = []
                for t, rows_mode in zip(
                    (mQ_gmem, mdO_gmem, mQt_gmem, mdOt_gmem)[:q_desc_count],
                    (0, 1, 1, 0)[:q_desc_count],
                ):
                    shape = list(t.shape)
                    shape[rows_mode] = (
                        (self.pack_factor, q_rows_end) if const_expr(self.pack_gqa) else q_rows_end
                    )
                    bounded_q.append(
                        cute.make_tensor(
                            t.iterator, cute.make_layout(tuple(shape), stride=t.stride)
                        )
                    )
                tensormap_manager.update_tensormap(
                    tuple(bounded_q),
                    q_atoms,
                    tensormap_gmem[kv_desc_count:],
                    self.load_warp_id,
                    (None,) * q_desc_count,
                )
                for p in tensormap_gmem[kv_desc_count:]:
                    tensormap_manager.fence_tensormap_update(p)
                    cute.arch.inline_ptx("prefetch.tensormap [{$r0}];", read_only_args=[p.toint()])
            n_block_sparse = kv_block // self.kv_subtile_factor

            # GMEM tensors (varlen-aware)
            # pack_gqa: the Q row mode is ((qh, seqlen)), so a varlen offset applies to its
            # second mode; LSE / dPsum are per KV head in packed rows, pack_factor per token.
            q_off = seqlen.offset_q if const_expr(not self.pack_gqa) else (None, seqlen.offset_q)
            mK_cur, mV_cur = [
                seqlen.offset_batch_K(t, batch_idx, dim=3)[None, None, kv_head] for t in (mK, mV)
            ]
            if const_expr(self.use_2cta_instrs):
                if const_expr(not seqlen.has_cu_seqlens_k):
                    mKt_cur = mKt[None, None, kv_head, batch_idx]
                else:
                    mKt_cur = cute.domain_offset((0, seqlen.offset_k, 0), mKt)[None, None, kv_head]

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)

            # (1) S.T = K @ Q.T: K side
            gK = cute.local_tile(mK_cur, cute.select(self.mma_tiler_kq, mode=[0, 2]), (work_n, 0))
            tSgK = thr_mma_S.partition_A(gK)
            load_K, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_K,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                tSgK,
                sK,
                single_stage=True,
                **({"tma_desc_ptr": kv_desc_ptrs[0]} if const_expr(self.ragged_kv_tma) else {}),
            )

            # (2) dP = V @ dO.T: V side (MXFP8: load_V_part)
            load_V = None
            if const_expr(not self.mxfp8):
                gV = cute.local_tile(
                    mV_cur, cute.select(self.mma_tiler_vdo, mode=[0, 2]), (work_n, 0)
                )
                tdPgV = thr_mma_dP.partition_A(gV)
                load_V, _, _ = copy_utils.tma_get_copy_fn(
                    tma_atom_V,
                    0,
                    cute.make_layout(1),
                    tdPgV,
                    sV,
                    single_stage=True,
                    **({"tma_desc_ptr": kv_desc_ptrs[1]} if const_expr(self.ragged_kv_tma) else {}),
                )
            # The MXFP8 causal band: the original V for the steps before m_band_end, V-hat
            # (load_V) from there on (NOTE [MXFP8 mirrored BF16 backward])
            m_band_end = m_block_min
            if const_expr(self.mirror_band):
                mV_band_cur = mV_band[None, None, kv_head, batch_idx]
                gV_band = cute.local_tile(
                    mV_band_cur, cute.select(self.mma_tiler_vdo, mode=[0, 2]), (work_n, 0)
                )
                load_V_band, _, _ = copy_utils.tma_get_copy_fn(
                    tma_atom_V_band,
                    0,
                    cute.make_layout(1),
                    thr_mma_dP.partition_A(gV_band),
                    sV,
                    single_stage=True,
                )
                m_band_end = self.mirror_band_m_block_end(
                    seqlen, kv_block, m_block_min, m_block_max
                )

            # (5) dQ = dS @ K
            load_Kt = None
            if const_expr(self.use_2cta_instrs):
                gKt = cute.local_tile(
                    mKt_cur, cute.select(self.mma_tiler_dsk, mode=[1, 2]), (0, work_n)
                )
                tdQgK = thr_mma_dQ.partition_B(gKt)

                load_Kt, _, _ = copy_utils.tma_get_copy_fn(
                    tma_atom_Kt,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    tdQgK,
                    sKt,
                    single_stage=True,
                    **({"tma_desc_ptr": kv_desc_ptrs[2]} if const_expr(self.ragged_kv_tma) else {}),
                )

            # (plain names: a staged region treats a method-style call on a tuple as a write)
            load_V_part = load_SFK = load_SFQ = load_SFdO_dP = None
            load_SFQt = load_SFdO_dV = load_dO_band = None
            if const_expr(self.mxfp8):
                (
                    load_V_part,
                    load_SFK,
                    load_SFQ,
                    load_SFdO_dP,
                    load_SFQt,
                    load_SFdO_dV,
                    load_dO_band,
                ) = self._mx_loaders(
                    mV_cur,
                    work_n,
                    kv_block,
                    seqlen,
                    head_idx,
                    kv_head,
                    batch_idx,
                    thr_mma_dP,
                    thr_mma_dV_bf16,
                    tma_atom_V,
                    sV,
                    mx_smem,
                    mx_sf_loads,
                    dO_band_load,
                    pipeline_Q,
                    pipeline_dO,
                    cta_rank_in_cluster,
                    b_cta_layout,
                    block_in_cluster_coord_vmnk,
                    q_do_mcast_mask,
                )

            # One loader set per query-head (sub-)group of the tile (a single set without
            # head_loop). Built here, outside the staged regions: they hold Python callables,
            # which the DSL cannot carry through a run-time if / for.
            n_groups = self.groups_per_tile
            loaders_g = [
                self._q_side_loaders(
                    bwd_scratch_head(head_idx, g, kv_group=self.kv_group, head_loop=self.head_loop),
                    seqlen,
                    batch_idx,
                    q_off,
                    b_cta_layout,
                    mQ,
                    mdO,
                    mLSE,
                    mdPsum,
                    mQt,
                    mdOt,
                    thr_mma_S,
                    thr_mma_dP,
                    thr_mma_dV,
                    thr_mma_dK,
                    tma_atom_Q,
                    tma_atom_dO,
                    tma_atom_dOt,
                    tma_atom_Qt,
                    sQ,
                    sdO,
                    sdOt,
                    sQt,
                    pipeline_Q,
                    pipeline_dO,
                    pipeline_Qt,
                    q_do_mcast_mask,
                    block_in_cluster_coord_vmnk,
                    q_desc_ptrs,
                )
                for g in range(n_groups)
            ]
            load_Q, load_dO = loaders_g[0].load_Q, loaders_g[0].load_dO
            load_dOt, load_Qt = loaders_g[0].load_dOt, loaders_g[0].load_Qt
            gLSE, gdPsum = loaders_g[0].gLSE, loaders_g[0].gdPsum

            copy_atom_stats = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), Float32)
            copy_stats = partial(cute.copy, copy_atom_stats)
            # copy_atom_stats = cute.make_copy_atom(cpasync.CopyBulkG2SMulticastOp(), Float32)
            # sLSE = cute.logical_divide(sLSE, (64,))[(None, block_in_cluster_coord_vmnk[1]), None]
            # gLSE = cute.logical_divide(gLSE, (64,))[(None, block_in_cluster_coord_vmnk[1]), None]
            # sdPsum = cute.logical_divide(sdPsum, (64,))[(None, block_in_cluster_coord_vmnk[1]), None]
            # gdPsum = cute.logical_divide(gdPsum, (64,))[(None, block_in_cluster_coord_vmnk[1]), None]
            # copy_stats = partial(cute.copy, copy_atom_stats, mcast_mask=q_do_mcast_mask)

            if const_expr(not self.use_block_sparsity):
                if process_tile:
                    first_m_block = m_block_min
                    if const_expr(self.mxfp8):
                        # NOTE [MXFP8 hd256 schedule]: the Q ring carries Q(0), then per step
                        # Q(j+1), Q^T(j); the dO ring dO''_d(0), then per step dO''_q(j) (causal
                        # band: two halves of BF16 dO / L), dO''_d(j+1). K rides the first Q,
                        # Kt the first Q^T. The first dO''_d carries V-hat or the band's H and R;
                        # the last band half swaps in V-hat if needed. Per step the loads issue as
                        # Q(j+1), dO''_q(j), dO''_d(j+1), Q^T(j).
                        pipeline_Q.producer_acquire(
                            producer_state_Q_LSE, extra_tx_count=self.tma_copy_bytes["K"]
                        )
                        load_K(tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q_LSE))
                        load_SFK(
                            src_idx=kv_block,
                            dst_idx=0,
                            tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q_LSE),
                        )
                        load_Q(first_m_block, producer_state=producer_state_Q_LSE)
                        load_SFQ(first_m_block, producer_state=producer_state_Q_LSE)
                        pipeline_Q.producer_commit(producer_state_Q_LSE)
                        producer_state_Q_LSE.advance()
                        pipeline_LSE.producer_acquire(producer_state_LSE)
                        with cute.arch.elect_one():
                            copy_stats(
                                gLSE[None, first_m_block],
                                sLSE[None, producer_state_LSE.index],
                                mbar_ptr=pipeline_LSE.producer_get_barrier(producer_state_LSE),
                            )
                        producer_state_LSE.advance()
                        pipeline_dO.producer_acquire(
                            producer_state_dO_dPsum,
                            extra_tx_count=self.mx_V_stage * self.tma_copy_bytes["V"]
                            + self.tma_copy_bytes["dO_sf"],
                        )
                        V_bar = pipeline_dO.producer_get_barrier(producer_state_dO_dPsum)
                        for stage in cutlass.range_constexpr(self.mx_V_stage):
                            part = stage + 1 if const_expr(self.mx_band) else 0
                            load_V_part(part, stage, V_bar)
                        load_dOt(first_m_block, producer_state=producer_state_dO_dPsum)
                        load_SFdO_dP(first_m_block, producer_state=producer_state_dO_dPsum)
                        pipeline_dO.producer_commit(producer_state_dO_dPsum)
                        producer_state_dO_dPsum.advance()
                        pipeline_dPsum.producer_acquire(producer_state_dPsum)
                        with cute.arch.elect_one():
                            copy_stats(
                                gdPsum[None, first_m_block],
                                sdPsum[None, producer_state_dPsum.index],
                                mbar_ptr=pipeline_dPsum.producer_get_barrier(producer_state_dPsum),
                            )
                        producer_state_dPsum.advance()
                        for m_block in cutlass.range(m_block_min, m_block_max, unroll=1):
                            has_next = m_block + 1 < m_block_max
                            if has_next:
                                # Q(j+1), for S(j+1)
                                pipeline_Q.producer_acquire(producer_state_Q_LSE)
                                load_Q(m_block + 1, producer_state=producer_state_Q_LSE)
                                load_SFQ(m_block + 1, producer_state=producer_state_Q_LSE)
                                pipeline_Q.producer_commit(producer_state_Q_LSE)
                                producer_state_Q_LSE.advance()
                                pipeline_LSE.producer_acquire(producer_state_LSE)
                                with cute.arch.elect_one():
                                    copy_stats(
                                        gLSE[None, m_block + 1],
                                        sLSE[None, producer_state_LSE.index],
                                        mbar_ptr=pipeline_LSE.producer_get_barrier(
                                            producer_state_LSE
                                        ),
                                    )
                                producer_state_LSE.advance()
                            # dO''_q(j), for dV(j)
                            is_band = False
                            if const_expr(self.mx_band):
                                is_band = self._is_mx_band(m_block, work_n)
                                if is_band:
                                    for h in cutlass.range_constexpr(2):
                                        # Half 1 reacquires dP(j)'s slot, so its V reads are
                                        # done. Prefetch V-hat here for the first off-band dP.
                                        swap_V = False
                                        if const_expr(h == 1):
                                            swap_V = has_next and not self._is_mx_band(
                                                m_block + 1, work_n
                                            )
                                        if swap_V:
                                            pipeline_dO.producer_acquire(
                                                producer_state_dO_dPsum,
                                                extra_tx_count=self.tma_copy_bytes["V"],
                                            )
                                            V_bar = pipeline_dO.producer_get_barrier(
                                                producer_state_dO_dPsum
                                            )
                                            load_V_part(part=0, stage=0, bar=V_bar)
                                        else:
                                            pipeline_dO.producer_acquire(producer_state_dO_dPsum)
                                        load_dO_band(
                                            2 * m_block + h, producer_state=producer_state_dO_dPsum
                                        )
                                        pipeline_dO.producer_commit(producer_state_dO_dPsum)
                                        producer_state_dO_dPsum.advance()
                            if not is_band:
                                pipeline_dO.producer_acquire(
                                    producer_state_dO_dPsum,
                                    extra_tx_count=self.tma_copy_bytes["dO_sf"],
                                )
                                load_dO(m_block, producer_state=producer_state_dO_dPsum)
                                load_SFdO_dV(m_block, producer_state=producer_state_dO_dPsum)
                                pipeline_dO.producer_commit(producer_state_dO_dPsum)
                                producer_state_dO_dPsum.advance()
                            if has_next:
                                # dO''_d(j+1), for dP(j+1)
                                pipeline_dO.producer_acquire(
                                    producer_state_dO_dPsum,
                                    extra_tx_count=self.tma_copy_bytes["dO_sf"],
                                )
                                load_dOt(m_block + 1, producer_state=producer_state_dO_dPsum)
                                load_SFdO_dP(m_block + 1, producer_state=producer_state_dO_dPsum)
                                pipeline_dO.producer_commit(producer_state_dO_dPsum)
                                producer_state_dO_dPsum.advance()
                                pipeline_dPsum.producer_acquire(producer_state_dPsum)
                                with cute.arch.elect_one():
                                    copy_stats(
                                        gdPsum[None, m_block + 1],
                                        sdPsum[None, producer_state_dPsum.index],
                                        mbar_ptr=pipeline_dPsum.producer_get_barrier(
                                            producer_state_dPsum
                                        ),
                                    )
                                producer_state_dPsum.advance()
                            # Q^T(j), for dK(j), last: its slot frees only once dK(j - 1) has
                            # completed, and the dO'' loads must not queue behind it. Kt rides
                            # the first one
                            if m_block == m_block_min:
                                pipeline_Q.producer_acquire(
                                    producer_state_Q_LSE, extra_tx_count=self.tma_copy_bytes["Kt"]
                                )
                                load_Kt(
                                    tma_bar_ptr=pipeline_Q.producer_get_barrier(
                                        producer_state_Q_LSE
                                    )
                                )
                            else:
                                pipeline_Q.producer_acquire(producer_state_Q_LSE)
                            load_Qt(m_block, producer_state=producer_state_Q_LSE)
                            load_SFQt(m_block, producer_state=producer_state_Q_LSE)
                            pipeline_Q.producer_commit(producer_state_Q_LSE)
                            producer_state_Q_LSE.advance()
                        pipeline_Q.producer_tail(producer_state_Q_LSE)
                        pipeline_LSE.producer_tail(producer_state_LSE)
                        pipeline_dO.producer_tail(producer_state_dO_dPsum)
                        pipeline_dPsum.producer_tail(producer_state_dPsum)
                    elif const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL):
                        #### Prologue ####
                        assert should_load_Q and should_load_dO
                        assert load_dOt is not None and load_Qt is not None
                        # K & Q (for S)
                        pipeline_Q.producer_acquire(
                            producer_state_Q_Qt,
                            extra_tx_count=self.tma_copy_bytes["K"],
                        )
                        load_K(tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q_Qt))
                        load_Q(first_m_block, producer_state=producer_state_Q_Qt)
                        pipeline_Q.producer_commit(producer_state_Q_Qt)
                        producer_state_Q_Qt.advance()
                        # LSE
                        pipeline_LSE.producer_acquire(producer_state_LSE)
                        with cute.arch.elect_one():
                            copy_stats(
                                gLSE[None, first_m_block],
                                sLSE[None, producer_state_LSE.index],
                                mbar_ptr=pipeline_LSE.producer_get_barrier(producer_state_LSE),
                            )
                        producer_state_LSE.advance()

                        # dOt + V, for dP.T = V @ dO.T
                        pipeline_dO.producer_acquire(
                            producer_state_O_Ot,
                            extra_tx_count=self.tma_copy_bytes["V"],
                        )
                        load_V(tma_bar_ptr=pipeline_dO.producer_get_barrier(producer_state_O_Ot))
                        load_dOt(first_m_block, producer_state=producer_state_O_Ot)
                        pipeline_dO.producer_commit(producer_state_O_Ot)
                        producer_state_O_Ot.advance()
                        # dPsum
                        pipeline_dPsum.producer_acquire(producer_state_dPsum)
                        with cute.arch.elect_one():
                            copy_stats(
                                gdPsum[None, first_m_block],
                                sdPsum[None, producer_state_dPsum.index],
                                mbar_ptr=pipeline_dPsum.producer_get_barrier(producer_state_dPsum),
                            )
                        producer_state_dPsum.advance()

                        # Qt, for dK = dS.T @ Q
                        pipeline_Qt.producer_acquire(
                            producer_state_Q_Qt,
                            extra_tx_count=self.tma_copy_bytes["K"],
                        )
                        load_Qt(first_m_block, producer_state=producer_state_Q_Qt)
                        load_Kt(tma_bar_ptr=pipeline_Qt.producer_get_barrier(producer_state_Q_Qt))
                        pipeline_Qt.producer_commit(producer_state_Q_Qt)
                        producer_state_Q_Qt.advance()

                        # dO, for dV = P.T @ dO
                        pipeline_dO.producer_acquire(producer_state_O_Ot)
                        load_dO(first_m_block, producer_state=producer_state_O_Ot)
                        pipeline_dO.producer_commit(producer_state_O_Ot)
                        producer_state_O_Ot.advance()

                        #### Mainloop ####
                        # 2CTA: [lse | Q | dOt | dPsum | Qt | dO]; with head_loop the other
                        # query-head (sub-)groups of this KV head follow, reusing the resident
                        # K / V / Kt: only their Q side is loaded
                        for g in cutlass.range_constexpr(n_groups):
                            load_Q_g, load_dO_g = loaders_g[g].load_Q, loaders_g[g].load_dO
                            load_dOt_g, load_Qt_g = loaders_g[g].load_dOt, loaders_g[g].load_Qt
                            gLSE_g, gdPsum_g = loaders_g[g].gLSE, loaders_g[g].gdPsum
                            m_block_first = m_block_min + 1 if g == 0 else m_block_min
                            for m_block in cutlass.range(m_block_first, m_block_max, unroll=1):
                                # LSE
                                pipeline_LSE.producer_acquire(producer_state_LSE)
                                with cute.arch.elect_one():
                                    copy_stats(
                                        gLSE_g[None, m_block],
                                        sLSE[None, producer_state_LSE.index],
                                        mbar_ptr=pipeline_LSE.producer_get_barrier(
                                            producer_state_LSE
                                        ),
                                    )
                                producer_state_LSE.advance()

                                # Q
                                pipeline_Q.producer_acquire(producer_state_Q_Qt)
                                load_Q_g(m_block, producer_state=producer_state_Q_Qt)
                                pipeline_Q.producer_commit(producer_state_Q_Qt)
                                producer_state_Q_Qt.advance()

                                # dPsum
                                pipeline_dPsum.producer_acquire(producer_state_dPsum)
                                with cute.arch.elect_one():
                                    copy_stats(
                                        gdPsum_g[None, m_block],
                                        sdPsum[None, producer_state_dPsum.index],
                                        mbar_ptr=pipeline_dPsum.producer_get_barrier(
                                            producer_state_dPsum
                                        ),
                                    )
                                producer_state_dPsum.advance()

                                # dOt, for dP.T = V @ dO.T
                                pipeline_dO.producer_acquire(producer_state_O_Ot)
                                load_dOt_g(m_block, producer_state=producer_state_O_Ot)
                                pipeline_dO.producer_commit(producer_state_O_Ot)
                                producer_state_O_Ot.advance()

                                # Qt, for dK = dS.T @ Q
                                pipeline_Qt.producer_acquire(producer_state_Q_Qt)
                                load_Qt_g(m_block, producer_state=producer_state_Q_Qt)
                                pipeline_Qt.producer_commit(producer_state_Q_Qt)
                                producer_state_Q_Qt.advance()

                                # dO, for dV = P.T @ dO
                                pipeline_dO.producer_acquire(producer_state_O_Ot)
                                load_dO_g(m_block, producer_state=producer_state_O_Ot)
                                pipeline_dO.producer_commit(producer_state_O_Ot)
                                producer_state_O_Ot.advance()

                        pipeline_Q.producer_tail(producer_state_Q_Qt)
                        pipeline_LSE.producer_tail(producer_state_LSE)
                        pipeline_dO.producer_tail(producer_state_O_Ot)
                        pipeline_dPsum.producer_tail(producer_state_dPsum)
                    else:
                        #### Prologue ####
                        if const_expr(should_load_Q):
                            # K & Q (for S)
                            pipeline_Q.producer_acquire(
                                producer_state_Q_LSE, extra_tx_count=self.tma_copy_bytes["K"]
                            )
                            load_K(
                                tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q_LSE)
                            )
                            load_Q(first_m_block, producer_state=producer_state_Q_LSE)
                            pipeline_Q.producer_commit(producer_state_Q_LSE)

                            # LSE (fold: warp 14 loads it)
                            if const_expr(not self.fold_LSE_dPsum):
                                pipeline_LSE.producer_acquire(producer_state_Q_LSE)
                                with cute.arch.elect_one():
                                    copy_stats(
                                        gLSE[None, first_m_block],
                                        sLSE[None, producer_state_Q_LSE.index],
                                        mbar_ptr=pipeline_LSE.producer_get_barrier(
                                            producer_state_Q_LSE
                                        ),
                                    )
                            producer_state_Q_LSE.advance()

                        if const_expr(should_load_dO):
                            pipeline_dO.producer_acquire(
                                producer_state_dO_dPsum,
                                extra_tx_count=self.tma_copy_bytes["V"] + self.tma_copy_bytes["dO"]
                                if const_expr(load_dOt is not None)
                                else self.tma_copy_bytes["V"],
                            )
                            V_bar = pipeline_dO.producer_get_barrier(producer_state_dO_dPsum)
                            if const_expr(self.mirror_band):
                                if m_band_end > m_block_min:
                                    load_V_band(tma_bar_ptr=V_bar)
                                else:
                                    load_V(tma_bar_ptr=V_bar)
                            else:
                                load_V(tma_bar_ptr=V_bar)
                            load_dO(first_m_block, producer_state=producer_state_dO_dPsum)
                            if const_expr(load_dOt is not None):
                                load_dOt(first_m_block, producer_state=producer_state_dO_dPsum)
                            pipeline_dO.producer_commit(producer_state_dO_dPsum)

                            # dPsum (fold: warp 15 loads it)
                            if const_expr(not self.fold_LSE_dPsum):
                                pipeline_dPsum.producer_acquire(producer_state_dO_dPsum)
                                with cute.arch.elect_one():
                                    copy_stats(
                                        gdPsum[None, first_m_block],
                                        sdPsum[None, producer_state_dO_dPsum.index],
                                        mbar_ptr=pipeline_dPsum.producer_get_barrier(
                                            producer_state_dO_dPsum
                                        ),
                                    )
                            producer_state_dO_dPsum.advance()

                        if const_expr(self.use_2cta_instrs):
                            pipeline_Kt.producer_acquire(producer_state_Kt)
                            load_Kt(tma_bar_ptr=pipeline_Kt.producer_get_barrier(producer_state_Kt))
                            pipeline_Kt.producer_commit(producer_state_Kt)
                            producer_state_Kt.advance()
                        #### Main Loop ####
                        for m_block in cutlass.range(m_block_min + 1, m_block_max, unroll=1):
                            if const_expr(should_load_Q):
                                if const_expr(load_Qt is not None):
                                    pipeline_Qt.producer_acquire(producer_state_Qt)
                                    load_Qt(m_block - 1, producer_state=producer_state_Qt)
                                    pipeline_Qt.producer_commit(producer_state_Qt)
                                    producer_state_Qt.advance()

                                # Q (for S)
                                pipeline_Q.producer_acquire(producer_state_Q_LSE)
                                load_Q(m_block, producer_state=producer_state_Q_LSE)
                                pipeline_Q.producer_commit(producer_state_Q_LSE)

                                # LSE (fold: warp 14 loads it)
                                if const_expr(not self.fold_LSE_dPsum):
                                    pipeline_LSE.producer_acquire(producer_state_Q_LSE)
                                    with cute.arch.elect_one():
                                        copy_stats(
                                            gLSE[None, m_block],
                                            sLSE[None, producer_state_Q_LSE.index],
                                            mbar_ptr=pipeline_LSE.producer_get_barrier(
                                                producer_state_Q_LSE
                                            ),
                                        )
                                producer_state_Q_LSE.advance()

                            if const_expr(should_load_dO):
                                dOt_bytes = (
                                    self.tma_copy_bytes["dO"]
                                    if const_expr(load_dOt is not None)
                                    else 0
                                )
                                if const_expr(self.mirror_band):
                                    # V-hat replaces the band's V once the band steps are done
                                    if m_block == m_band_end:
                                        pipeline_dO.producer_acquire(
                                            producer_state_dO_dPsum,
                                            extra_tx_count=dOt_bytes + self.tma_copy_bytes["V"],
                                        )
                                        load_V(
                                            tma_bar_ptr=pipeline_dO.producer_get_barrier(
                                                producer_state_dO_dPsum
                                            )
                                        )
                                    else:
                                        pipeline_dO.producer_acquire(
                                            producer_state_dO_dPsum, extra_tx_count=dOt_bytes
                                        )
                                else:
                                    pipeline_dO.producer_acquire(
                                        producer_state_dO_dPsum, extra_tx_count=dOt_bytes
                                    )
                                load_dO(m_block, producer_state=producer_state_dO_dPsum)
                                if const_expr(load_dOt is not None):
                                    load_dOt(m_block, producer_state=producer_state_dO_dPsum)
                                pipeline_dO.producer_commit(producer_state_dO_dPsum)

                                # dPsum (fold: warp 15 loads it)
                                if const_expr(not self.fold_LSE_dPsum):
                                    pipeline_dPsum.producer_acquire(producer_state_dO_dPsum)
                                    with cute.arch.elect_one():
                                        copy_stats(
                                            gdPsum[None, m_block],
                                            sdPsum[None, producer_state_dO_dPsum.index],
                                            mbar_ptr=pipeline_dPsum.producer_get_barrier(
                                                producer_state_dO_dPsum
                                            ),
                                        )
                                producer_state_dO_dPsum.advance()

                        #### Tail ####
                        if const_expr(should_load_Q):
                            if const_expr(load_Qt is not None):
                                pipeline_Qt.producer_acquire(producer_state_Qt)
                                load_Qt(m_block_max - 1, producer_state=producer_state_Qt)
                                pipeline_Qt.producer_commit(producer_state_Qt)
                                producer_state_Qt.advance()

                            pipeline_Q.producer_tail(producer_state_Q_LSE.clone())
                            if const_expr(not self.fold_LSE_dPsum):
                                pipeline_LSE.producer_tail(producer_state_Q_LSE)
                            if const_expr(load_Qt is not None):
                                pipeline_Qt.producer_tail(producer_state_Qt)
                        if const_expr(should_load_dO):
                            pipeline_dO.producer_tail(producer_state_dO_dPsum.clone())
                            if const_expr(not self.fold_LSE_dPsum):
                                pipeline_dPsum.producer_tail(producer_state_dO_dPsum)

            else:
                assert blocksparse_tensors is not None
                if const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL):
                    assert should_load_Q and should_load_dO
                    assert load_dOt is not None and load_Qt is not None
                    assert load_Kt is not None and pipeline_Qt is not None
                    (
                        producer_state_Q_Qt,
                        producer_state_O_Ot,
                        producer_state_LSE,
                        producer_state_dPsum,
                    ) = produce_block_sparse_q_loads_bwd_sm100_2cta_hdim192(
                        blocksparse_tensors,
                        batch_idx,
                        head_idx,
                        n_block_sparse,
                        producer_state_Q_Qt,
                        producer_state_O_Ot,
                        producer_state_LSE,
                        producer_state_dPsum,
                        pipeline_Q,
                        pipeline_LSE,
                        pipeline_dO,
                        pipeline_dPsum,
                        pipeline_Qt,
                        load_K,
                        load_V,
                        load_Q,
                        load_dO,
                        load_Qt,
                        load_Kt,
                        load_dOt,
                        copy_stats,
                        gLSE,
                        sLSE,
                        gdPsum,
                        sdPsum,
                        self.tma_copy_bytes["K"],
                        self.tma_copy_bytes["V"],
                        q_subtile_factor=self.q_subtile_factor,
                        m_block_max=m_block_max,
                    )
                else:
                    (
                        producer_state_Q_LSE,
                        producer_state_dO_dPsum,
                        producer_state_Qt,
                        producer_state_Kt,
                    ) = produce_block_sparse_q_loads_bwd_sm100_default(
                        blocksparse_tensors,
                        batch_idx,
                        head_idx,
                        n_block_sparse,
                        producer_state_Q_LSE,
                        producer_state_dO_dPsum,
                        pipeline_Q,
                        pipeline_LSE,
                        pipeline_dO,
                        pipeline_dPsum,
                        load_K,
                        load_V,
                        load_Q,
                        load_dO,
                        copy_stats,
                        gLSE,
                        sLSE,
                        gdPsum,
                        sdPsum,
                        self.tma_copy_bytes["K"],
                        self.tma_copy_bytes["V"],
                        should_load_Q,
                        should_load_dO,
                        q_subtile_factor=self.q_subtile_factor,
                        m_block_max=m_block_max,
                        use_2cta_instrs=self.use_2cta_instrs,
                        producer_state_Qt=producer_state_Qt,
                        producer_state_Kt=producer_state_Kt,
                        pipeline_Qt=pipeline_Qt,
                        pipeline_Kt=pipeline_Kt,
                        load_Qt=load_Qt,
                        load_Kt=load_Kt,
                        load_dOt=load_dOt,
                        tma_copy_bytes_dO=self.tma_copy_bytes["dO"],
                    )
            tile_scheduler.prefetch_next_work()
            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    @cute.jit
    def mma(
        self,
        tiled_mma_S: cute.TiledMma,
        tiled_mma_dP: cute.TiledMma,
        tiled_mma_dV: cute.TiledMma,
        tiled_mma_dK: cute.TiledMma,
        tiled_mma_dQ: cute.TiledMma,
        sQ: cute.Tensor,
        sQt: cute.Tensor,
        sK: cute.Tensor,
        sKt: cute.Tensor,
        sV: cute.Tensor,
        sdO: cute.Tensor,
        sdOt: cute.Tensor,
        tP: cute.Tensor,
        sdSt: cute.Tensor,
        sdS: cute.Tensor,
        tdS: cute.Tensor,
        sP: Optional[cute.Tensor],
        sdS_dK: Optional[cute.Tensor],
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        tdVtdV: cute.Tensor,
        tdKtdK: cute.Tensor,
        tdQtdQ: cute.Tensor,
        dS_cluster_full_mbar_ptr: cute.Pointer,
        dS_cluster_empty_mbar_ptr: cute.Pointer,
        dS_cluster_leader_mbar_ptr: cute.Pointer,
        pipeline_Q: PipelineAsync,
        pipeline_Qt: PipelineAsync,
        pipeline_Kt: PipelineAsync,
        pipeline_dO: PipelineAsync,
        pipeline_S_P: PipelineAsync,
        pipeline_dS: PipelineAsync,
        pipeline_dKV: PipelineAsync,
        pipeline_dP: PipelineAsync,
        pipeline_dQ: PipelineAsync,
        pipeline_P: Optional[PipelineAsync],
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        TileSchedulerCls: Callable,
        is_leader_cta: cutlass.Boolean,
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        sAx: Optional[cute.Tensor] = None,
        sDx: Optional[cute.Tensor] = None,
        sLx: Optional[cute.Tensor] = None,
        pipeline_Lx: Optional[PipelineAsync] = None,
        pipeline_Dx: Optional[PipelineAsync] = None,
        mx_smem: Optional[MxSmem] = None,
        mx_tiled_mmas: tuple = (None,) * 4,
    ):
        # [2025-10-21] For reasons I don't understand, putting these partitioning in the main
        # kernel (before warp specialization) is a lot slower tha putting them here.
        # Partition smem / tmem tensors
        mx = None
        tiled_mma_S_mx, tiled_mma_dP_mx, tiled_mma_dV_mx, tiled_mma_dK_mx = mx_tiled_mmas
        if const_expr(not self.mxfp8):
            # S = K @ Q.T
            tSrK = tiled_mma_S.make_fragment_A(sK)
            tSrQ = tiled_mma_S.make_fragment_B(sQ)
            # dP = V @ dOt.T
            tdPrV = tiled_mma_dP.make_fragment_A(sV)
            tdPrdOt = tiled_mma_dP.make_fragment_B(sdOt)
            # dK = dS.T @ Q
            # For 2-CTA, dS (dK mma) MUST come from TMEM (cannot use SMEM)
            if const_expr(self.acc_m64):
                tdKrdS = tiled_mma_dK.make_fragment_A(sdS_dK)  # this CTA's dS^T rows, from SMEM
            elif const_expr(self.use_smem_dS_for_mma_dK and not self.use_2cta_instrs):
                tdKrdS = tiled_mma_dK.make_fragment_A(sdSt)  # From SMEM
            else:
                tdKrdS = tiled_mma_dK.make_fragment_A(tdS)  # From TMEM

            tdKrQ = tiled_mma_dK.make_fragment_B(sQt)
            # dQ = dS @ K
            tdQrdS = tiled_mma_dQ.make_fragment_A(sdS)
            tdQrK = tiled_mma_dQ.make_fragment_B(sKt)
            # dV = P @ dO.T
            tdVrdO = tiled_mma_dV.make_fragment_B(sdO)
            tdVrP = tiled_mma_dV.make_fragment_A(sP if const_expr(self.acc_m64) else tP)

            # mma_qk_fn = partial(gemm_w_idx, tiled_mma_S, tStS, tSrK, tSrQ, zero_init=True)
            mma_qk_fn = partial(
                gemm_ptx_w_idx,
                tiled_mma_S,
                tStS,
                tSrK,
                tSrQ,
                sA=sK,
                sB=sQ,
                zero_init=True,
                cta_group=self.cta_group_size,
            )
            # mma_dov_fn = partial(gemm_w_idx, tiled_mma_dP, tdPtdP, tdPrV, tdPrdOt, zero_init=True)
            mma_dov_fn = partial(
                gemm_ptx_w_idx,
                tiled_mma_dP,
                tdPtdP,
                tdPrV,
                tdPrdOt,
                sA=sV,
                sB=sdOt,
                zero_init=True,
                cta_group=self.cta_group_size,
            )
            # mma_pdo_fn = partial(gemm_w_idx, tiled_mma_dV, tdVtdV, tdVrP, tdVrdO)
            mma_pdo_fn = partial(
                gemm_ptx_w_idx,
                tiled_mma_dV,
                tdVtdV,
                tdVrP,
                tdVrdO,
                sA=sP if const_expr(self.acc_m64) else None,
                sB=sdO,
                tA_addr=None if const_expr(self.acc_m64) else self.tmem_P_offset,
                cta_group=self.cta_group_size,
            )
            # The extra K=16 blocks, see NOTE [hdim64 LSE / dPsum fold into the S / dP MMA]
            if const_expr(self.fold_LSE_dPsum):
                mma_qkx_fn = partial(
                    gemm_ptx_w_idx,
                    tiled_mma_S,
                    tStS,
                    tiled_mma_S.make_fragment_A(sAx),
                    tiled_mma_S.make_fragment_B(sLx),
                    sA=sAx,
                    sB=sLx,
                    zero_init=False,
                    cta_group=self.cta_group_size,
                )
                consumer_state_Lx = cutlass.pipeline.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.Q_stage
                )
                mma_dovx_fn = partial(
                    gemm_ptx_w_idx,
                    tiled_mma_dP,
                    tdPtdP,
                    tiled_mma_dP.make_fragment_A(sAx),
                    tiled_mma_dP.make_fragment_B(sDx),
                    sA=sAx,
                    sB=sDx,
                    zero_init=False,
                    cta_group=self.cta_group_size,
                )
                consumer_state_Dx = cutlass.pipeline.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.dPsum_stage
                )
        else:
            # dQ = dS @ K (BF16)
            tdQrdS = tiled_mma_dQ.make_fragment_A(sdS)
            tdQrK = tiled_mma_dQ.make_fragment_B(sKt)
            mx = self._mx_mma_operands(
                mx_tiled_mmas, sK, sQ, sV, sdOt, sQt, sdO, sP, mx_smem, tiled_mma_dV
            )
        num_unroll_groups = 2 if const_expr(self.use_2cta_instrs) else 1
        mma_dsk_fn = partial(
            gemm_w_idx,
            tiled_mma_dQ,
            tdQtdQ,
            tdQrdS,
            tdQrK,
            zero_init=True,
            num_unroll_groups=num_unroll_groups,
        )
        # mma_dsk_fn = partial(
        #     gemm_ptx_w_idx, tiled_mma_dQ, tdQtdQ, tdQrdS, tdQrK, sA=sdS, sB=sKt, zero_init=True
        # )
        if const_expr(self.mxfp8):
            mma_dsq_fn = None  # the block-scaled dK, see _mx_gemm
        elif const_expr(self.acc_m64):
            mma_dsq_fn = partial(
                gemm_ptx_w_idx,
                tiled_mma_dK,
                tdKtdK,
                tdKrdS,
                tdKrQ,
                sA=sdS_dK,
                sB=sQt,
                cta_group=self.cta_group_size,
            )
        elif const_expr(self.use_smem_dS_for_mma_dK and not self.use_2cta_instrs):
            mma_dsq_fn = partial(gemm_w_idx, tiled_mma_dK, tdKtdK, tdKrdS, tdKrQ)
        else:
            # Need to explicitly pass in tA_addr for correctness
            mma_dsq_fn = partial(
                gemm_ptx_w_idx,
                tiled_mma_dK,
                tdKtdK,
                tdKrdS,
                tdKrQ,
                sA=None,
                sB=sQt,
                tA_addr=self.tmem_dS_offset,
                cta_group=self.cta_group_size,
            )

        pipeline_Q_consumer = pipeline_Q.make_consumer()

        consumer_state_Qt = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.Q_stage
        )
        consumer_state_Q = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.Q_stage
        )
        consumer_state_Kt = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.single_stage
        )
        consumer_state_dO = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.dO_stage
        )
        producer_phase_acc = Int32(1)  # For S & P, dP, dQ
        producer_phase_dQ = Int32(1)  # 2-CTA: separate phase for dQ pipeline
        producer_phase_S = Int32(1)  # split_P_dS: separate phase for the S handshake
        consumer_state_P = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, 1
        )
        consumer_state_dS = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, 1
        )
        producer_phase_dKV = Int32(1)
        if const_expr(self.mxfp8):
            # NOTE [MXFP8 hd256 schedule]: the S^T-empty, dS-stored and dQ-empty waits
            phase_S_empty = Int32(1)
            phase_dP_loaded = Int32(0)
            phase_dQ_empty = Int32(1)
        cta_group = pipeline_S_P.cta_group

        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        dS_cluster_phase = Int32(0)

        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            work_n, kv_block, head_idx, _, batch_idx, _, m_block_min, m_block_max, process_tile = (
                self._work_tile(work_tile, cta_rank_in_cluster, SeqlenInfoCls, block_info)
            )

            if const_expr(self.use_block_sparsity):
                block_iter_count = get_total_q_block_count_bwd(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    kv_block // self.kv_subtile_factor,
                    q_subtile_factor=self.q_subtile_factor,
                    m_block_max=m_block_max,
                )
                process_tile = block_iter_count > Int32(0)
            else:
                block_iter_count = m_block_max - m_block_min
                if const_expr(self.head_loop):
                    block_iter_count = block_iter_count * self.kv_group

            if const_expr(self.mxfp8):
                if is_leader_cta and process_tile:
                    # NOTE [MXFP8 hd256 schedule]: S(0), dP(0), then per step j: S(j+1), dV(j),
                    # dP(j+1), dK(j), dQ(j)
                    accumulate_dK = False
                    accumulate_dV = False
                    n_iters = block_iter_count
                    # S(0)
                    pipeline_Q.consumer_wait(consumer_state_Q)
                    pipeline_S_P.sync_object_empty.wait(0, phase_S_empty)
                    phase_S_empty ^= 1
                    tiled_mma_S_mx = self._mx_gemm(
                        tiled_mma_S_mx,
                        tStS,
                        mx.tSrK,
                        mx.tSrQ,
                        mx.sf_S,
                        0,
                        consumer_state_Q.index,
                        False,
                    )
                    pipeline_S_P.sync_object_full.arrive(0, pipeline_S_P.producer_mask, cta_group)
                    pipeline_Q.consumer_release(consumer_state_Q)
                    consumer_state_Q.advance()
                    # dP(0) (TMEM and dQ are untouched yet)
                    pipeline_dO.consumer_wait(consumer_state_dO)
                    tiled_mma_dP_mx = self._mx_dP(
                        tiled_mma_dP_mx, tdPtdP, mx, consumer_state_dO.index, m_block_min, work_n
                    )
                    pipeline_dP.sync_object_full.arrive(0, pipeline_dP.producer_mask, cta_group)
                    pipeline_dO.consumer_release(consumer_state_dO)
                    consumer_state_dO.advance()

                    for it in cutlass.range(n_iters, unroll=1):
                        m_block = m_block_min + it
                        has_next = it + 1 < n_iters
                        # S(j+1): the compute warps released S^T(j) right after loading it
                        if has_next:
                            pipeline_Q.consumer_wait(consumer_state_Q)
                            pipeline_S_P.sync_object_empty.wait(0, phase_S_empty)
                            tiled_mma_S_mx = self._mx_gemm(
                                tiled_mma_S_mx,
                                tStS,
                                mx.tSrK,
                                mx.tSrQ,
                                mx.sf_S,
                                0,
                                consumer_state_Q.index,
                                False,
                            )
                            pipeline_S_P.sync_object_full.arrive(
                                0, pipeline_S_P.producer_mask, cta_group
                            )
                            pipeline_Q.consumer_release(consumer_state_Q)
                            consumer_state_Q.advance()
                            phase_S_empty ^= 1

                        # dV(j) += P^T dO''_q (causal band: BF16 P~ and dO / L, two K halves)
                        pipeline_P.consumer_wait(consumer_state_P)
                        is_band = False
                        if const_expr(self.mx_band):
                            is_band = self._is_mx_band(m_block, work_n)
                            if is_band:
                                for h in cutlass.range_constexpr(2):
                                    pipeline_dO.consumer_wait(consumer_state_dO)
                                    tiled_mma_dV = self._mx_band_dV(
                                        tiled_mma_dV,
                                        tdVtdV,
                                        mx,
                                        h,
                                        consumer_state_dO.index,
                                        accumulate_dV,
                                    )
                                    pipeline_dO.consumer_release(consumer_state_dO)
                                    consumer_state_dO.advance()
                        if not is_band:
                            pipeline_dO.consumer_wait(consumer_state_dO)
                            tiled_mma_dV_mx = self._mx_gemm(
                                tiled_mma_dV_mx,
                                tdVtdV,
                                mx.tdVrP,
                                mx.tdVrdO,
                                mx.sf_dV,
                                0,
                                consumer_state_dO.index,
                                accumulate_dV,
                            )
                            pipeline_dO.consumer_release(consumer_state_dO)
                            consumer_state_dO.advance()
                        pipeline_P.consumer_release(consumer_state_P)
                        consumer_state_P.advance()
                        accumulate_dV = True

                        # dP(j+1): dP^T(j) has been loaded, and dQ(j-1), whose tail dP^T
                        # overlaps, emptied by the reduce warps
                        if has_next:
                            pipeline_dO.consumer_wait(consumer_state_dO)
                            pipeline_dP.sync_object_empty.wait(0, phase_dP_loaded)
                            pipeline_dQ.sync_object_empty.wait(0, phase_dQ_empty)
                            tiled_mma_dP_mx = self._mx_dP(
                                tiled_mma_dP_mx,
                                tdPtdP,
                                mx,
                                consumer_state_dO.index,
                                m_block + 1,
                                work_n,
                            )
                            pipeline_dP.sync_object_full.arrive(
                                0, pipeline_dP.producer_mask, cta_group
                            )
                            pipeline_dO.consumer_release(consumer_state_dO)
                            consumer_state_dO.advance()
                        phase_dQ_empty ^= 1

                        # dK(j) += dS^T Q^T: after the compute warps stored dS^T(j) and its scales
                        pipeline_Q.consumer_wait(consumer_state_Q)
                        pipeline_dS.consumer_wait(consumer_state_dS)
                        tiled_mma_dK_mx = self._mx_gemm(
                            tiled_mma_dK_mx,
                            tdKtdK,
                            mx.tdKrdS,
                            mx.tdKrQ,
                            mx.sf_dK,
                            0,
                            consumer_state_Q.index,
                            accumulate_dK,
                        )
                        pipeline_Q.consumer_release(consumer_state_Q)
                        consumer_state_Q.advance()
                        accumulate_dK = True

                        # dQ(j) = dS K-hat (BF16), after the peer's dS half arrived. dQ(j-1) has
                        # been emptied: dP(j+1) waited for it, or on the last step wait here. It
                        # overwrites dP^T(j+1), so it also waits until the compute warps loaded that
                        cute.arch.mbarrier_wait(dS_cluster_leader_mbar_ptr, phase=dS_cluster_phase)
                        if has_next:
                            pipeline_dP.sync_object_empty.wait(0, phase_dP_loaded ^ 1)
                        else:
                            pipeline_dQ.sync_object_empty.wait(0, phase_dQ_empty ^ 1)
                        mma_dsk_fn()
                        pipeline_dQ.sync_object_full.arrive(0, pipeline_dQ.producer_mask, cta_group)
                        pipeline_dS.consumer_release(consumer_state_dS)
                        consumer_state_dS.advance()
                        dS_cluster_phase ^= 1
                        phase_dP_loaded ^= 1

                    # signal to the epilogue that dV, then dK, is ready
                    pipeline_dKV.sync_object_empty.wait(0, producer_phase_dKV)
                    pipeline_dKV.sync_object_full.arrive(0, pipeline_dKV.producer_mask, cta_group)
                    pipeline_dKV.sync_object_empty.wait(1, producer_phase_dKV)
                    pipeline_dKV.sync_object_full.arrive(1, pipeline_dKV.producer_mask, cta_group)
                    producer_phase_dKV ^= 1
            elif const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL):
                if is_leader_cta and process_tile:
                    accumulate_dK = False
                    accumulate_dV = False

                    # -----------------------------------------------------------
                    ###### MAIN LOOP
                    # -----------------------------------------------------------
                    # 1. S.T  = K    @ Q.T
                    # 2. dP.T = V    @ dO.T
                    # 3. dK   = dS.T @ Q
                    # 4. dV   = P.T  @ dO
                    # 5. dQ   = dS   @ K

                    main_loop_iters = block_iter_count

                    # empty waits
                    # pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)
                    # pipeline_dP.sync_object_empty.wait(0, producer_phase_acc)

                    for _ in cutlass.range(main_loop_iters, unroll=1):
                        # 1) S.T = K @ Q.T
                        pipeline_Q.consumer_wait(consumer_state_Q)
                        pipeline_dQ.sync_object_empty.wait(
                            0, producer_phase_acc
                        )  # dQ tmem overlaps with S
                        mma_qk_fn(B_idx=consumer_state_Q.index)
                        pipeline_S_P.sync_object_full.arrive(
                            0, pipeline_S_P.producer_mask, cta_group
                        )
                        pipeline_Q.consumer_release(consumer_state_Q)
                        consumer_state_Q.advance()

                        producer_phase_acc ^= 1

                        # 2) dP.T = V @ dO.T
                        pipeline_dO.consumer_wait(consumer_state_dO)
                        pipeline_S_P.sync_object_empty.wait(
                            0, producer_phase_acc
                        )  # dP tmem overlaps with S
                        mma_dov_fn(B_idx=consumer_state_dO.index)
                        pipeline_dP.sync_object_full.arrive(0, pipeline_dP.producer_mask, cta_group)
                        pipeline_dO.consumer_release(consumer_state_dO)
                        consumer_state_dO.advance()

                        # 3) dK = dS.T @ Q
                        pipeline_Q.consumer_wait(consumer_state_Q)
                        pipeline_dP.sync_object_empty.wait(0, producer_phase_acc)  # dP -> dS
                        mma_dsq_fn(B_idx=consumer_state_Q.index, zero_init=not accumulate_dK)
                        pipeline_Q.consumer_release(consumer_state_Q)
                        consumer_state_Q.advance()
                        accumulate_dK = True

                        # 4) dV = P.T @ dO
                        # Note: if dS is written to tmem, P must be written to tmem
                        pipeline_dO.consumer_wait(consumer_state_dO)
                        mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=not accumulate_dV)
                        pipeline_dO.consumer_release(consumer_state_dO)
                        consumer_state_dO.advance()
                        accumulate_dV = True

                        # 5) dQ = dS @ K
                        pipeline_dS.consumer_wait(consumer_state_dS)
                        cute.arch.mbarrier_wait(dS_cluster_leader_mbar_ptr, phase=dS_cluster_phase)
                        mma_dsk_fn()
                        pipeline_dQ.sync_object_full.arrive(0, pipeline_dQ.producer_mask, cta_group)
                        pipeline_dS.consumer_release(consumer_state_dS)
                        consumer_state_dS.advance()
                        dS_cluster_phase ^= 1

                    # signal to the epilogue that dV is ready
                    pipeline_dKV.sync_object_empty.wait(0, producer_phase_dKV)
                    pipeline_dKV.sync_object_full.arrive(0, pipeline_dKV.producer_mask, cta_group)
                    # signal to the epilogue that dK is ready
                    pipeline_dKV.sync_object_empty.wait(1, producer_phase_dKV)
                    pipeline_dKV.sync_object_full.arrive(1, pipeline_dKV.producer_mask, cta_group)
                    producer_phase_dKV ^= 1
            elif const_expr(self.use_2cta_instrs):
                if is_leader_cta and process_tile:
                    accumulate_dK = False
                    # -----------------------------------------------------------
                    ###### Prologue
                    # -----------------------------------------------------------
                    # 1. S  = Q0 @ K.T
                    # 2. dP = V @ dOt.T
                    # 3. dV = P @ dO

                    # 1) S = K @ Q
                    pipeline_Q.consumer_wait(consumer_state_Q)
                    pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)
                    mma_qk_fn(B_idx=consumer_state_Q.index)
                    pipeline_S_P.sync_object_full.arrive(0, pipeline_S_P.producer_mask, cta_group)
                    pipeline_Q.consumer_release(consumer_state_Q)
                    consumer_state_Q.advance()

                    # 2) dP = V @ dOt.T
                    pipeline_dO.consumer_wait(consumer_state_dO)
                    pipeline_dP.sync_object_empty.wait(0, producer_phase_acc)
                    mma_dov_fn(B_idx=consumer_state_dO.index)
                    pipeline_dP.sync_object_full.arrive(0, pipeline_dP.producer_mask, cta_group)

                    # 3) dV = P.T @ dO
                    producer_phase_acc ^= 1
                    pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)
                    mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=True)
                    pipeline_dO.consumer_release(consumer_state_dO)
                    consumer_state_dO.advance()

                    pipeline_Kt.consumer_wait(consumer_state_Kt)
                    # -----------------------------------------------------------
                    ###### MAIN LOOP
                    # -----------------------------------------------------------
                    # 1. S.T  = K    @ Q.T
                    # 2. dK   = dS.T @ Q
                    # 3. dP.T = V    @ dO.T
                    # 4. dQ   = dS   @ K
                    # 5. dV   = P.T  @ dO

                    main_loop_iters = (
                        block_iter_count - 1
                        if const_expr(self.use_block_sparsity)
                        else m_block_max - m_block_min - 1
                    )

                    for _ in cutlass.range(main_loop_iters, unroll=1):
                        # (1) S.T = K @ Q.T (next)
                        pipeline_Q.consumer_wait(consumer_state_Q)
                        pipeline_dQ.sync_object_empty.wait(0, producer_phase_dQ)
                        mma_qk_fn(B_idx=consumer_state_Q.index)
                        pipeline_S_P.sync_object_full.arrive(
                            0, pipeline_S_P.producer_mask, cta_group
                        )
                        pipeline_Q.consumer_release(consumer_state_Q)
                        consumer_state_Q.advance()

                        # pipeline_dS.consumer_wait(consumer_state_dS)
                        # (2) dK += dS.T @ Q (cur)
                        pipeline_Qt.consumer_wait(consumer_state_Qt)
                        pipeline_dP.sync_object_empty.wait(0, producer_phase_acc)  # dP -> dS
                        mma_dsq_fn(B_idx=consumer_state_Qt.index, zero_init=not accumulate_dK)
                        accumulate_dK = True
                        pipeline_Qt.consumer_release(consumer_state_Qt)
                        consumer_state_Qt.advance()

                        # (3) dP.T = V @ dO.T (next)
                        pipeline_dO.consumer_wait(consumer_state_dO)
                        mma_dov_fn(B_idx=consumer_state_dO.index)
                        pipeline_dP.sync_object_full.arrive(0, pipeline_dP.producer_mask, cta_group)

                        # (5) dQ = dS @ K (cur)
                        pipeline_dS.consumer_wait(consumer_state_dS)
                        cute.arch.mbarrier_wait(dS_cluster_leader_mbar_ptr, phase=dS_cluster_phase)
                        mma_dsk_fn()
                        pipeline_dQ.sync_object_full.arrive(0, pipeline_dQ.producer_mask, cta_group)
                        pipeline_dS.consumer_release(consumer_state_dS)
                        consumer_state_dS.advance()
                        dS_cluster_phase ^= 1
                        producer_phase_dQ ^= 1

                        # (4) dV += P.T @ dO (next)
                        producer_phase_acc ^= 1
                        pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)  # S -> P
                        mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=False)
                        pipeline_dO.consumer_release(consumer_state_dO)
                        consumer_state_dO.advance()

                    pipeline_S_P.sync_object_full.arrive(0, pipeline_S_P.producer_mask, cta_group)

                    # signal to the epilogue that dV is ready
                    pipeline_dKV.sync_object_empty.wait(0, producer_phase_dKV)
                    pipeline_dKV.sync_object_full.arrive(0, pipeline_dKV.producer_mask, cta_group)
                    pipeline_dKV.sync_object_empty.wait(1, producer_phase_dKV)

                    # -----------------------------------------------------------
                    # Tail: Remaining dK and dQ
                    # -----------------------------------------------------------
                    # pipeline_dS.consumer_wait(consumer_state_dS)
                    # dK += dS.T @ Q
                    pipeline_Qt.consumer_wait(consumer_state_Qt)
                    pipeline_dP.sync_object_empty.wait(0, producer_phase_acc)  # dP -> dS
                    mma_dsq_fn(B_idx=consumer_state_Qt.index, zero_init=not accumulate_dK)
                    pipeline_Qt.consumer_release(consumer_state_Qt)
                    consumer_state_Qt.advance()
                    # signal to the epilogue that dK is ready
                    pipeline_dKV.sync_object_full.arrive(1, pipeline_dKV.producer_mask, cta_group)
                    producer_phase_dKV ^= 1

                    # dQ = dS @ K
                    pipeline_dS.consumer_wait(consumer_state_dS)
                    cute.arch.mbarrier_wait(dS_cluster_leader_mbar_ptr, phase=dS_cluster_phase)
                    pipeline_dQ.sync_object_empty.wait(0, producer_phase_dQ)
                    mma_dsk_fn()
                    pipeline_dQ.sync_object_full.arrive(0, pipeline_dQ.producer_mask, cta_group)
                    pipeline_dS.consumer_release(consumer_state_dS)
                    pipeline_Kt.consumer_release(consumer_state_Kt)
                    consumer_state_dS.advance()
                    consumer_state_Kt.advance()
                    dS_cluster_phase ^= 1
                    producer_phase_dQ ^= 1

                    producer_phase_acc ^= 1
            else:
                if is_leader_cta and process_tile:
                    accumulate_dK = False
                    accumulate_dV = False
                    # -----------------------------------------------------------
                    ###### Prologue
                    # -----------------------------------------------------------
                    # 1. S.T  = K @ Q.T
                    # 2. dP.T = V @ dO.T
                    # 3. dV   = P.T @ dO   (split_P_dS: issued in the main loop, after QK_1)

                    # 1) S.T = K @ Q.T
                    handle_Q = pipeline_Q_consumer.wait_and_advance()
                    if const_expr(self.split_P_dS):
                        pipeline_S_P.sync_object_empty.wait(0, producer_phase_S)
                    else:
                        pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)
                    if const_expr(self.fold_LSE_dPsum):
                        pipeline_Lx.consumer_wait(consumer_state_Lx)
                    mma_qk_fn(B_idx=handle_Q.index)
                    if const_expr(self.fold_LSE_dPsum):
                        mma_qkx_fn(B_idx=consumer_state_Lx.index)
                        pipeline_Lx.consumer_release(consumer_state_Lx)
                        consumer_state_Lx.advance()
                    pipeline_S_P.sync_object_full.arrive(0, pipeline_S_P.producer_mask, cta_group)
                    if const_expr(self.split_P_dS):
                        producer_phase_S ^= 1

                    # 2) dP.T = V @ dO.T
                    pipeline_dO.consumer_wait(consumer_state_dO)
                    pipeline_dP.sync_object_empty.wait(0, producer_phase_acc)
                    pipeline_dQ.sync_object_empty.wait(0, producer_phase_acc)
                    if const_expr(self.fold_LSE_dPsum):
                        pipeline_Dx.consumer_wait(consumer_state_Dx)
                    mma_dov_fn(B_idx=consumer_state_dO.index)
                    if const_expr(self.fold_LSE_dPsum):
                        mma_dovx_fn(B_idx=consumer_state_Dx.index)
                        pipeline_Dx.consumer_release(consumer_state_Dx)
                        consumer_state_Dx.advance()
                    pipeline_dP.sync_object_full.arrive(0, pipeline_dP.producer_mask, cta_group)

                    producer_phase_acc ^= 1
                    # 3) dV = P.T @ dO
                    if const_expr(not self.split_P_dS):
                        pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)
                        mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=True)
                        pipeline_dO.consumer_release(consumer_state_dO)
                        consumer_state_dO.advance()

                    # -----------------------------------------------------------
                    ###### MAIN LOOP
                    # -----------------------------------------------------------
                    # Per trip t (the CTA owns a KV tile, so S and dP come out transposed):
                    # 1.  S.T  = K    @ Q.T    (tile t+1)
                    # 1b. dV  += P.T  @ dO     (tile t; split_P_dS only -- otherwise at 5)
                    # 2.  dK  += dS.T @ Q
                    # 3.  dQ   = dS   @ K
                    # 4.  dP.T = V    @ dO.T   (tile t+1)
                    # 5.  dV  += P.T  @ dO     (tile t+1; aliased layout only)

                    # For block sparsity, we use block_iter_count; for dense, use m_block range
                    # MMA doesn't need actual m_block indices, just the iteration count
                    main_loop_iters = (
                        block_iter_count - 1
                        if const_expr(self.use_block_sparsity)
                        else m_block_max - m_block_min - 1
                    )

                    handle_Q_next = handle_Q
                    for _ in cutlass.range(main_loop_iters, unroll=1):
                        # (1) S.T = K @ Q.T
                        handle_Q_next = pipeline_Q_consumer.wait_and_advance()
                        if const_expr(self.split_P_dS):
                            # S empty means "S_t loaded", not "P_t stored", so this QK
                            # overlaps the softmax of tile t.
                            pipeline_S_P.sync_object_empty.wait(0, producer_phase_S)
                        if const_expr(self.fold_LSE_dPsum):
                            pipeline_Lx.consumer_wait(consumer_state_Lx)
                        mma_qk_fn(B_idx=handle_Q_next.index)
                        if const_expr(self.fold_LSE_dPsum):
                            mma_qkx_fn(B_idx=consumer_state_Lx.index)
                            pipeline_Lx.consumer_release(consumer_state_Lx)
                            consumer_state_Lx.advance()
                        pipeline_S_P.sync_object_full.arrive(
                            0, pipeline_S_P.producer_mask, cta_group
                        )
                        if const_expr(self.split_P_dS):
                            producer_phase_S ^= 1
                            # (1b) dV += P_t.T @ dO_t, issued after QK_{t+1} so QK never
                            # waits behind the P store.
                            pipeline_P.consumer_wait(consumer_state_P)
                            mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=not accumulate_dV)
                            accumulate_dV = True
                            pipeline_P.consumer_release(consumer_state_P)
                            consumer_state_P.advance()
                            pipeline_dO.consumer_release(consumer_state_dO)
                            consumer_state_dO.advance()

                        # (2) dK += dS.T @ Q
                        pipeline_dS.consumer_wait(consumer_state_dS)
                        mma_dsq_fn(B_idx=handle_Q.index, zero_init=not accumulate_dK)
                        accumulate_dK = True
                        handle_Q.release()

                        # (3) dQ = dS @ K
                        mma_dsk_fn()
                        pipeline_dQ.sync_object_full.arrive(0, pipeline_dQ.producer_mask, cta_group)
                        pipeline_dS.consumer_release(consumer_state_dS)
                        consumer_state_dS.advance()

                        # (4) dP.T = V @ dO.T
                        pipeline_dO.consumer_wait(consumer_state_dO)
                        pipeline_dQ.sync_object_empty.wait(0, producer_phase_acc)
                        if const_expr(self.fold_LSE_dPsum):
                            pipeline_Dx.consumer_wait(consumer_state_Dx)
                        mma_dov_fn(B_idx=consumer_state_dO.index)
                        if const_expr(self.fold_LSE_dPsum):
                            mma_dovx_fn(B_idx=consumer_state_Dx.index)
                            pipeline_Dx.consumer_release(consumer_state_Dx)
                            consumer_state_Dx.advance()
                        pipeline_dP.sync_object_full.arrive(0, pipeline_dP.producer_mask, cta_group)

                        # (5) dV += P.T @ dO   (split_P_dS: done at (1b) of the next trip)
                        producer_phase_acc ^= 1
                        if const_expr(not self.split_P_dS):
                            pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)
                            mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=False)
                            pipeline_dO.consumer_release(consumer_state_dO)
                            consumer_state_dO.advance()

                        handle_Q = handle_Q_next

                    if const_expr(self.split_P_dS):
                        # the last tile's dV += P.T @ dO; there is no further QK to overlap
                        pipeline_P.consumer_wait(consumer_state_P)
                        mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=not accumulate_dV)
                        pipeline_P.consumer_release(consumer_state_P)
                        consumer_state_P.advance()
                        pipeline_dO.consumer_release(consumer_state_dO)
                        consumer_state_dO.advance()
                    else:
                        pipeline_S_P.sync_object_full.arrive(
                            0, pipeline_S_P.producer_mask, cta_group
                        )

                    # signal to the epilogue that dV is ready
                    # pipeline_dKV.producer_acquire(producer_state_dKV)
                    pipeline_dKV.sync_object_empty.wait(0, producer_phase_dKV)
                    # pipeline_dKV.producer_commit(producer_state_dKV)
                    pipeline_dKV.sync_object_full.arrive(0, pipeline_dKV.producer_mask, cta_group)
                    # producer_state_dKV.advance()
                    # pipeline_dKV.producer_acquire(producer_state_dKV)
                    pipeline_dKV.sync_object_empty.wait(1, producer_phase_dKV)

                    # -----------------------------------------------------------
                    # Tail: Remaining dK and dQ
                    # -----------------------------------------------------------
                    # 1) dK += dS.T @ Q
                    pipeline_dS.consumer_wait(consumer_state_dS)
                    mma_dsq_fn(B_idx=handle_Q.index, zero_init=not accumulate_dK)
                    # signal to the epilogue that dK is ready
                    pipeline_dKV.sync_object_full.arrive(1, pipeline_dKV.producer_mask, cta_group)
                    producer_phase_dKV ^= 1

                    # 2) dQ = dS @ K
                    mma_dsk_fn()
                    pipeline_dQ.sync_object_full.arrive(0, pipeline_dQ.producer_mask, cta_group)
                    handle_Q.release()
                    pipeline_dS.consumer_release(consumer_state_dS)
                    consumer_state_dS.advance()

                    producer_phase_acc ^= 1
            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()
        # Currently it hangs if we have this S_P.producer_tail, will need to understand why
        # pipeline_S_P.producer_tail(producer_state_S_P)
        # pipeline_dP.producer_tail(producer_state_dP)
        # pipeline_dKV.producer_tail(producer_state_dKV)
        # pipeline_dQ.producer_tail(producer_state_dQ)

    def _mx_mma_operands(
        self, mx_tiled_mmas, sK, sQ, sV, sdOt, sQt, sdO, sP, mx_smem, tiled_mma_dV
    ) -> "MxMma":
        """NOTE [MXFP8 hd256 backward]: the MMA warp's E4M3 operand fragments, the scales'
        SMEM -> TMEM copies (make_sf_s2t), and the band's BF16 dV MMA. Plain Python."""
        tiled_mma_S, tiled_mma_dP, tiled_mma_dV_mx, tiled_mma_dK = mx_tiled_mmas
        cols = self.tmem_sf_offsets
        sm = mx_smem
        sf_dP = (
            mxu.make_sf_s2t(sm.sSFV, self.mx_tSFA_sdp_layout, cols["sfv"]),
            mxu.make_sf_s2t(sm.sSFdO_dP, self.mx_tSFB_sdp_layout, cols["sfdo"], lane_halves=True),
        )
        sf_dP_band = tdVrP_band = tdVrdO_band = None
        if const_expr(self.mx_band):
            sf_dP_band = (
                mxu.make_sf_s2t(sm.sSFV, self.mx_tSFA_sdp_layout, cols["sfvr"]),
                sf_dP[1],
            )
            tdVrP_band = tiled_mma_dV.make_fragment_A(sP)
            tdVrdO_band = tiled_mma_dV.make_fragment_B(sm.sdO_band)
        return MxMma(
            tSrK=tiled_mma_S.make_fragment_A(sK),
            tSrQ=tiled_mma_S.make_fragment_B(sQ),
            tdPrV=tiled_mma_dP.make_fragment_A(sV),
            tdPrdOt=tiled_mma_dP.make_fragment_B(sdOt),
            tdKrdS=tiled_mma_dK.make_fragment_A(sm.sdSt),
            tdKrQ=tiled_mma_dK.make_fragment_B(sQt),
            tdVrP=tiled_mma_dV_mx.make_fragment_A(sm.sP),
            tdVrdO=tiled_mma_dV_mx.make_fragment_B(sdO),
            sf_S=(
                mxu.make_sf_s2t(sm.sSFK, self.mx_tSFA_sdp_layout, cols["sfk"]),
                mxu.make_sf_s2t(sm.sSFQ, self.mx_tSFB_sdp_layout, cols["sfq"], lane_halves=True),
            ),
            sf_dP=sf_dP,
            sf_dP_band=sf_dP_band,
            sf_dV=(
                mxu.make_sf_s2t(sm.sSFP, self.mx_tSFA_layout, cols["sfp"]),
                mxu.make_sf_s2t(sm.sSFdO_dV, self.mx_tSFB_layout, cols["sfdot"], lane_halves=True),
            ),
            sf_dK=(
                mxu.make_sf_s2t(sm.sSFdS, self.mx_tSFA_layout, cols["sfds"]),
                mxu.make_sf_s2t(sm.sSFQt, self.mx_tSFB_layout, cols["sfqt"], lane_halves=True),
            ),
            tdVrP_band=tdVrP_band,
            tdVrdO_band=tdVrdO_band,
        )

    @cute.jit
    def _mx_dP(self, tiled_mma, tdPtdP, mx, b_idx, m_block, work_n) -> cute.TiledMma:
        """NOTE [MXFP8 hd256 backward]: dP^T = (H + R) dO''^T on the band and V-hat dO''^T
        elsewhere. Stage 0 holds H or V-hat; R reuses the dO'' scales in TMEM."""
        tiled_mma = self._mx_gemm(
            tiled_mma, tdPtdP, mx.tdPrV, mx.tdPrdOt, mx.sf_dP, 0, b_idx, False
        )
        if const_expr(self.mx_band):
            if self._is_mx_band(m_block, work_n):
                tiled_mma = self._mx_gemm(
                    tiled_mma,
                    tdPtdP,
                    mx.tdPrV,
                    mx.tdPrdOt,
                    mx.sf_dP_band,
                    1,
                    b_idx,
                    True,
                    copy_b=False,
                )
        return tiled_mma

    @cute.jit
    def _mx_band_dV(self, tiled_mma, tdVtdV, mx, half: cutlass.Constexpr[int], b_idx, accumulate):
        """NOTE [MXFP8 hd256 backward]: the causal band's dV += P~^T (dO / L) in BF16, K half `half`
        (64 queries; the BF16 dO / L tile arrives as two dO-ring slots)."""
        n_kb = cute.size(mx.tdVrdO_band, mode=[2])
        for k in cutlass.range_constexpr(n_kb):
            tiled_mma.set(tcgen05.Field.ACCUMULATE, accumulate if half == 0 and k == 0 else True)
            cute.gemm(
                tiled_mma,
                tdVtdV,
                mx.tdVrP_band[None, None, half * n_kb + k],
                mx.tdVrdO_band[None, None, k, b_idx],
                tdVtdV,
            )
        return tiled_mma

    @cute.jit
    def _mx_gemm(
        self,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        sf,
        a_idx: Int32,
        b_idx: Int32,
        accumulate,
        copy_b: cutlass.Constexpr[bool] = True,
    ) -> cute.TiledMma:
        """NOTE [MXFP8 hd256 backward]: one SS block-scaled GEMM: copy the A (stage a_idx) and B
        (stage b_idx) scales SMEM -> TMEM, then one MMA per K = 32 block reading them. Returns
        the tiled MMA, whose fields it set: callers assign it back, which threads it through
        their staged regions."""
        (tSFA, cp_a, src_a, dst_a), (tSFB, cp_b, src_b, dst_b) = sf
        cute.copy(cp_a, src_a[None, None, None, None, a_idx], dst_a)
        if const_expr(copy_b):
            cute.copy(cp_b, src_b[None, None, None, None, b_idx], dst_b)
        for k in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
            tiled_mma.set(tcgen05.Field.ACCUMULATE, accumulate if k == 0 else True)
            tiled_mma.set(tcgen05.Field.SFA, tSFA[None, None, k].iterator)
            tiled_mma.set(tcgen05.Field.SFB, tSFB[None, None, k].iterator)
            tCrA_k = (
                tCrA[None, None, k]
                if const_expr(cute.rank(tCrA) == 3)
                else tCrA[None, None, k, a_idx]
            )
            cute.gemm(tiled_mma, acc, tCrA_k, tCrB[None, None, k, b_idx], acc)
        return tiled_mma

    def _check_dS_exchange_layouts(self):
        """The dS exchange of the M=64 layout copies the peer's Q-column half of this CTA's
        dS^T from sdS_dK (K-major (kv, q), q = tile_m // 2 per K block) into the peer's sdS
        (M-major (q, kv)) at this CTA's KV-row block (_dS_exchange_source). Check that
        contract on the layouts: same swizzle, both halves one contiguous block at the same
        offset, same element order."""
        src = self.sdSt_layout.outer  # ((kv, q16), 1, (q16_chunks, q_half))
        dst = cute.logical_divide(
            self.sdS_layout.outer, (None, None, cute.size(self.sdS_layout.outer.shape[2]) // 2)
        )  # ((q, kv16), 1, (kv16_chunks, kv_block))
        assert str(self.sdSt_layout.inner) == str(self.sdS_layout.inner)
        assert cute.crd2idx((0, 0, (0, 1)), src) == cute.crd2idx((0, 0, (0, 1)), dst)
        for kv in (0, 1, 17, self.tile_n - 1):
            for q in (0, 1, 15, 16, self.tile_m // 2 - 1):
                assert cute.crd2idx(((kv, q % 16), 0, (q // 16, 1)), src) == cute.crd2idx(
                    ((q, kv % 16), 0, (kv // 16, 1)), dst
                ), "dS exchange: sdS_dK half is not in the peer's dQ A-operand layout"

    def _dS_exchange_source(
        self,
        sdS_xchg: Optional[cute.Tensor],
        sdS_dK: Optional[cute.Tensor],
        peer_cta_rank_in_cluster: Int32,
    ) -> cute.Tensor:
        """The SMEM tile this CTA sends its peer in the dS exchange: the peer's Q-column half of
        this CTA's dS^T, in the layout of the peer's dQ A-operand half (sdS, M-major (q, kv))
        at this CTA's KV-row block.

        With the M=128 layout the compute warps stage that half in sdS_xchg. With P / dS^T in
        SMEM (M=64 layout) it already sits in sdS_dK, the dK A operand, as the peer's K block
        (the layout contract is checked at setup, _check_dS_exchange_layouts). MXFP8's sdS_dK
        is the exchange staging and holds only that block.
        """
        if const_expr(sdS_xchg is not None):
            return sdS_xchg
        assert sdS_dK is not None
        if const_expr(self.mxfp8):
            return sdS_dK
        return sdS_dK[None, None, (None, peer_cta_rank_in_cluster)]

    @cute.jit
    def kv_head_of(self, head_idx):
        """KV head of a scheduler head (NOTE [SM100 backward coordinate spaces])."""
        return bwd_kv_head(head_idx, kv_group=self.kv_group, head_loop=self.head_loop)

    @cute.jit
    def _work_tile(self, work_tile, cta_rank, SeqlenInfoCls, block_info):
        """Decode a scheduler work tile (NOTE [SM100 backward coordinate spaces]): the logical
        KV tile and this CTA's block of it, the scheduler and KV heads, the sequence, the
        m_block range and whether the tile has work at all (block sparsity refines that from
        its own block count)."""
        work_n, head_idx, batch_idx, _ = work_tile.tile_idx
        kv_block = work_kv_block(work_n, cta_rank, cta_group_size=self.cta_group_size)
        kv_head = self.kv_head_of(head_idx)
        seqlen = SeqlenInfoCls(batch_idx)
        m_block_min, m_block_max = block_info.get_m_block_min_max(seqlen, work_n)
        process_tile = (
            const_expr(not self.is_local and not self.is_varlen_q) or m_block_min < m_block_max
        )
        return (
            work_n,
            kv_block,
            head_idx,
            kv_head,
            batch_idx,
            seqlen,
            m_block_min,
            m_block_max,
            process_tile,
        )

    @cute.jit
    def cvt_P_for_dV(self, src: cute.Tensor, dst: cute.Tensor, band_step: cutlass.Boolean):
        """Native PV's dV operand: the forward's E4M3 P, or bf16(P) on the causal band's steps
        (NOTE [MXFP8 mirrored BF16 backward])."""
        if const_expr(self.mirror_band):
            # a select, not a branch: both conversions in one branch-free sequence spill less
            utils.cvt_bf16_maybe_through_e4m3(src, dst, Int32(band_step))
        else:
            utils.cvt_bf16_through_e4m3(src, dst)

    @cute.jit
    def mirror_band_m_block_end(self, seqlen, kv_block, m_block_min, m_block_max):
        """End of the MXFP8 causal band prefix [m_block_min, end) of this CTA's KV block (NOTE
        [MXFP8 mirrored BF16 backward]): forward block b is in the band of query tile t iff
        (b + 1) * 128 > 256 t + seqlen_k - seqlen_q, so the first non-band tile is
        t_end = ceil(((b + 1) * 128 - (seqlen_k - seqlen_q)) / 256), whose first m_block (of
        tile_m rows, pack_factor per token) is t_end * 256 * pack_factor / tile_m."""
        fwd_block = kv_block * self.tile_n // MXFP8_BAND_BLOCK_N
        first_non_band_row = (fwd_block + 1) * MXFP8_BAND_BLOCK_N - (
            seqlen.seqlen_k - seqlen.seqlen_q
        )
        t_end = (cutlass.max(first_non_band_row, 0) + MXFP8_BAND_ROWS - 1) // MXFP8_BAND_ROWS
        m_end = t_end * (MXFP8_BAND_ROWS * self.pack_factor // self.tile_m)
        return cutlass.min(cutlass.max(m_end, m_block_min), m_block_max)

    @cute.jit
    def _cluster_S_coords(self, thr_mma_S, work_n, m_block):
        """Identity coordinates of this CTA's part of the (C * tile_n, tile_m) S tile of a
        work tile: (kv_row, packed_q_row) per accumulator element."""
        cS = cute.make_identity_tensor((self.cluster_tile_n, self.tile_m))
        cS = cute.domain_offset((work_n * self.cluster_tile_n, m_block * self.tile_m), cS)
        return thr_mma_S.partition_C(cS)

    @cute.jit
    def split_wg(
        self,
        t: cute.Tensor,
        wg_idx: cutlass.Int32,
        num_wg: cutlass.Constexpr[int],
    ):
        reduced_shape = cute.product_each(t.shape)
        rank = len(reduced_shape)
        if const_expr(reduced_shape[1] > 1):
            assert rank >= 2, "Need rank >= 2 for t in split_wg"
            t = cute.logical_divide(t, (reduced_shape[0], reduced_shape[1] // num_wg))
            coord = (None, (None, wg_idx)) + (None,) * (rank - 2)
        else:
            assert rank >= 3, "Need rank >= 3 for t in split_wg"
            if const_expr(rank == 3):
                t = cute.logical_divide(
                    t, (reduced_shape[0], reduced_shape[1], reduced_shape[2] // num_wg)
                )
                coord = (
                    None,
                    None,
                    (None, wg_idx),
                ) + (None,) * (rank - 3)
            else:
                t = cute.logical_divide(
                    t,
                    (
                        reduced_shape[0],
                        reduced_shape[1],
                        reduced_shape[2],
                        reduced_shape[3] // num_wg,
                    ),
                )
                coord = (
                    None,
                    None,
                    None,
                    (None, wg_idx),
                ) + (None,) * (rank - 4)
        return t[coord]

    @cute.jit
    def apply_score_mod(
        self,
        tSrS_t2r,
        thr_copy_t2r,
        thr_mma_S,
        batch_idx,
        head_idx,
        m_block,
        work_n,
        softmax_scale,
        seqlen_info,
        aux_data: AuxData = AuxData(),
        fastdiv_mods=(None, None),
        wg_split=None,
    ):
        """Apply forward score modification for SM100 backward pass."""
        # In bwd, S is computed as K @ Q.T so dimensions are (tile_n, tile_m); the partition
        # of the work tile's coordinates gives this CTA its own rows.
        tScS = self._cluster_S_coords(thr_mma_S, work_n, m_block)
        tScS_idx = thr_copy_t2r.partition_D(tScS)
        if const_expr(wg_split is not None):
            # M=64 layout: the thread's chunk is the warpgroup's half of the partition
            tScS_idx = self.split_wg(tScS_idx, wg_split[0], wg_split[1])

        apply_score_mod_inner(
            tSrS_t2r,
            tScS_idx,
            self.score_mod,
            batch_idx,
            head_idx,
            softmax_scale,
            self.vec_size,
            self.qk_acc_dtype,
            aux_data,
            seqlen_info,
            constant_q_idx=None,
            qhead_per_kvhead=self.pack_factor,
            transpose_indices=True,
        )

    @cute.jit
    def apply_score_mod_bwd(
        self,
        grad_tensor,
        score_tensor,
        index_tensor,
        batch_idx,
        head_idx,
        softmax_scale,
        seqlen_info,
        aux_data: AuxData = AuxData(),
        fastdiv_mods=(None, None),
    ):
        """Apply backward score modification (joint graph) for SM100."""
        apply_score_mod_bwd_inner(
            grad_tensor,
            score_tensor,
            index_tensor,
            self.score_mod_bwd,
            batch_idx,
            head_idx,
            softmax_scale,
            self.vec_size,
            self.qk_acc_dtype,
            aux_data,
            fastdiv_mods,
            seqlen_info,
            constant_q_idx=None,
            qhead_per_kvhead=self.pack_factor,
            transpose_indices=True,
        )

    @cute.jit
    def fold_stats(
        self,
        mStat: cute.Tensor,
        sStat: cute.Tensor,
        sAx: cute.Tensor,
        sBx: cute.Tensor,
        pipeline_stat: PipelineAsync,
        pipeline_x: PipelineAsync,
        num_stages: cutlass.Constexpr[int],
        scale: Float32,
        write_Ax: cutlass.Constexpr[bool],
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        TileSchedulerCls: Callable,
    ):
        """Builder warp of NOTE [hdim64 LSE / dPsum fold into the S / dP MMA].

        Per Q tile, writes B_x = [hi, mid, lo, 0, ...] per Q row, the bf16 3-way split of
        x = scale * stat (stat = LSE or dPsum). With write_Ax (the B_L builder) it first writes
        A_x = [1, 1, 1, 0, ...] in every row; the MMA warp waits on B_L(0) before its first fold
        MMA (S(0) precedes dP(0) in its program order), so that commit also publishes A_x to
        the B_D block. This warp is the only producer and consumer of sStat: it issues the
        stat bulk loads up to num_stages tiles ahead. The MMA operand layouts are
        ((rows, 16), 1, 1[, stage]), so the flat index row + rows * k (+ rows * 16 * stage)
        addresses (row, k).
        """
        lane = cute.arch.lane_idx()
        n_el = self.tile_m * 16
        copy_stats = partial(cute.copy, cute.make_copy_atom(cpasync.CopyBulkG2SOp(), Float32))
        state_load = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, num_stages
        )
        state_stat = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, num_stages
        )
        state_x = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, num_stages
        )
        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            n_block, head_idx, batch_idx, _ = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            m_block_min, m_block_max = block_info.get_m_block_min_max(
                seqlen, n_block // self.cluster_shape_mnk[0]
            )
            mStat_cur = seqlen.offset_batch_Q(mStat, batch_idx, dim=2, padded=True)[None, head_idx]
            gStat = cute.local_tile(mStat_cur, (self.tile_m,), (None,))
            count = m_block_max - m_block_min
            for i in cutlass.range_constexpr(num_stages):
                if i < count:
                    pipeline_stat.producer_acquire(state_load)
                    with cute.arch.elect_one():
                        copy_stats(
                            gStat[None, m_block_min + i],
                            sStat[None, state_load.index],
                            mbar_ptr=pipeline_stat.producer_get_barrier(state_load),
                        )
                    state_load.advance()
            # Zero the operand buffers while the first stat loads are in flight: every K column
            # is read by the MMA but only hi / mid / lo are rewritten per tile. This runs per
            # work tile, which is only safe because a CTA gets one (is_persistent is not
            # supported); with several, the MMA could still be reading the previous tile's B_x.
            self._zero_smem(sBx, n_el * num_stages, lane)
            if const_expr(write_Ax):
                self._zero_smem(sAx, self.tile_n * 16, lane)
                cute.arch.sync_warp()
                for j in cutlass.range(3 * self.tile_n // 32, unroll=1):
                    sAx[lane + 32 * j] = sAx.element_type(1.0)
            cute.arch.sync_warp()
            for it in cutlass.range(count, unroll=1):
                pipeline_stat.consumer_wait(state_stat)
                pipeline_x.producer_acquire(state_x)
                for r in cutlass.range_constexpr(self.tile_m // 32):
                    row = lane + 32 * r
                    x = sStat[row, state_stat.index] * scale
                    hi = sBx.element_type(x)
                    rem = x - Float32(hi)
                    rem = Float32(0.0) if rem != rem else rem  # x = +-inf
                    mid = sBx.element_type(rem)
                    lo = sBx.element_type(rem - Float32(mid))
                    idx = row + n_el * state_x.index
                    sBx[idx] = hi
                    sBx[idx + self.tile_m] = mid
                    sBx[idx + 2 * self.tile_m] = lo
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                pipeline_stat.consumer_release(state_stat)
                with cute.arch.elect_one():
                    pipeline_x.producer_commit(state_x)
                state_stat.advance()
                state_x.advance()
                if it + num_stages < count:
                    pipeline_stat.producer_acquire(state_load)
                    with cute.arch.elect_one():
                        copy_stats(
                            gStat[None, m_block_min + it + num_stages],
                            sStat[None, state_load.index],
                            mbar_ptr=pipeline_stat.producer_get_barrier(state_load),
                        )
                    state_load.advance()
            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    @cute.jit
    def _zero_smem(self, t: cute.Tensor, n: cutlass.Constexpr[int], lane: Int32):
        """Zero the n elements of SMEM behind t, 16 B per store by one warp (t's layout ignored)."""
        ptr = cute.make_ptr(
            t.element_type, t.iterator.toint(), cute.AddressSpace.smem, assumed_align=16
        )
        chunks = cute.flat_divide(cute.make_tensor(ptr, cute.make_layout(n)), (8,))
        zeros = cute.make_rmem_tensor((8,), t.element_type)
        zeros.fill(0.0)
        for j in cutlass.range(n // (8 * 32), unroll=1):
            cute.autovec_copy(zeros, chunks[None, lane + 32 * j])

    @cute.jit
    def compute_loop(
        self,
        thr_mma_S: cute.ThrMma,
        thr_mma_dP: cute.ThrMma,
        thr_mma_dV: cute.ThrMma,
        thr_mma_dK: cute.ThrMma,
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        tdVtdV: cute.Tensor,
        tdKtdK: cute.Tensor,
        sLSE: cute.Tensor,
        sdPsum: cute.Tensor,
        mdV: cute.Tensor,
        mdK: cute.Tensor,
        sdS: cute.Tensor,
        sdS_xchg: Optional[cute.Tensor],
        sP: Optional[cute.Tensor],
        sdS_dK: Optional[cute.Tensor],
        pipeline_LSE: PipelineAsync,
        pipeline_dPsum: PipelineAsync,
        pipeline_S_P: PipelineAsync,
        pipeline_dS: PipelineAsync,
        pipeline_dKV: PipelineAsync,
        pipeline_dP: PipelineAsync,
        pipeline_P: Optional[PipelineAsync],
        dS_cluster_empty_mbar_ptr: cute.Pointer,
        dS_cluster_full_mbar_ptr: cute.Pointer,
        dQaccum_empty_mbar_ptr: Optional[cute.Pointer],
        softmax_scale: cutlass.Float32,
        softmax_scale_log2: cutlass.Float32,
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        AttentionMaskCls: Callable,
        TileSchedulerCls: Callable,
        sdV: Optional[cute.Tensor],
        sdK: Optional[cute.Tensor],
        mdV_tma_tensor: Optional[cute.Tensor],
        mdK_tma_tensor: Optional[cute.Tensor],
        tma_atom_dV: Optional[cute.CopyAtom],
        tma_atom_dK: Optional[cute.CopyAtom],
        tiled_copy_r2s_dKV: Optional[cute.TiledCopy],
        mdK_semaphore: Optional[cute.Tensor],
        mdV_semaphore: Optional[cute.Tensor],
        aux_data: AuxData = AuxData(),
        fastdiv_mods=(None, None),
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        mx_smem: Optional[MxSmem] = None,
    ):
        sLSE_2D = cute.make_tensor(
            sLSE.iterator,
            cute.make_layout(
                (self.tile_m, self.cluster_tile_n if self.acc_m64 else self.tile_n, self.Q_stage),
                stride=(1, 0, cute.round_up(self.tile_m, 64)),
            ),
        )
        sdPsum_2D = cute.make_tensor(
            sdPsum.iterator,
            cute.make_layout(
                (
                    self.tile_m,
                    self.cluster_tile_n if self.acc_m64 else self.tile_n,
                    self.dPsum_stage,
                ),
                stride=(1, 0, cute.round_up(self.tile_m, 64)),
            ),
        )
        # if const_expr(self.SdP_swapAB):
        if const_expr(True):
            sLSE_2D = layout_utils.transpose_view(sLSE_2D)
            sdPsum_2D = layout_utils.transpose_view(sdPsum_2D)

        # tix: [128...384]  8 warps
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())  # 4-11
        tidx = cute.arch.thread_idx()[0] % (cute.arch.WARP_SIZE * len(self.compute_warp_ids))
        # tidx = cute.arch.thread_idx()[0] - (cute.arch.WARP_SIZE * self.compute_warp_ids[0])
        dp_idx = tidx % 128
        num_wg = len(self.compute_warp_ids) // 4  # 2
        # wg_idx:
        # 0: [256...384]
        # 1: [128...256]

        if const_expr(not self.acc_m64):
            tileP_f32_like = self.cta_tiler[1] // 32 * self.v_dtype.width
            # tStS has shape ((128, 128), 1, 1), tStP has shape ((128, 64), 1, 1)
            tStP = cute.composition(tStS, (cute.make_layout((self.tile_n, tileP_f32_like)), 1, 1))
            # Rebase the iterator explicitly (P may alias S), otherwise the tmem address is wrong
            tStP = cute.make_tensor(
                tStS.iterator + (self.tmem_P_offset - self.tmem_S_offset), tStP.layout
            )
            tScS = thr_mma_S.partition_C(cute.make_identity_tensor(self.mma_tiler_kq[:2]))
            tScP = cute.composition(tScS, (cute.make_layout((self.tile_n, tileP_f32_like)), 1, 1))
            tdPtdS = cute.composition(
                tdPtdP, (cute.make_layout((self.tile_n, tileP_f32_like)), 1, 1)
            )
            tdPtdS = cute.make_tensor(
                tdPtdP.iterator + (self.tmem_dS_offset - self.tmem_dP_offset), tdPtdS.layout
            )
            tdPcdP = thr_mma_dP.partition_C(cute.make_identity_tensor(self.mma_tiler_vdo[:2]))
            tdPcdS = cute.composition(
                tdPcdP, (cute.make_layout((self.tile_n, tileP_f32_like)), 1, 1)
            )

            # 2-CTA assumes: repetiton should always be 32 & 16
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32
            )
            tmem_store_atom = cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32
            )

            # tmem -> rmem
            thr_copy_t2r = copy_utils.make_tmem_copy(tmem_load_atom, num_wg).get_slice(tidx)
            tStS_t2r = thr_copy_t2r.partition_S(tStS)  # (((32, 32), 1), 2, 1, 1)
            tdPtdP_t2r = thr_copy_t2r.partition_S(tdPtdP)
            tScS_t2r = thr_copy_t2r.partition_D(tScS)  # ((32, 1), 2, 1, 1)
            t0ScS_t2r = thr_copy_t2r.get_slice(0).partition_D(tScS)  # ((32, 1), 2, 1, 1)
            # ((32, 1), 2, 1, 1, STAGE)
            tSsLSE = thr_copy_t2r.partition_D(thr_mma_S.partition_C(sLSE_2D))
            tSsdPsum = thr_copy_t2r.partition_D(thr_mma_dP.partition_C(sdPsum_2D))
            # rmem -> tmem
            thr_copy_r2t = copy_utils.make_tmem_copy(tmem_store_atom, num_wg).get_slice(tidx)
            tScP_r2t = thr_copy_r2t.partition_S(tScP)
            tStP_r2t = thr_copy_r2t.partition_D(tStP)
            tdPcdS_r2t = thr_copy_r2t.partition_S(tdPcdS)
            tdPtdS_r2t = thr_copy_r2t.partition_D(tdPtdS)
            # rmem -> smem
            # This part is a bit iffy, we might be making a lot of assumptions here
            copy_atom_r2s = sm100_utils_basic.get_smem_store_op(
                LayoutEnum.ROW_MAJOR, self.ds_dtype, Float32, thr_copy_t2r
            )
            thr_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, thr_copy_t2r).get_slice(tidx)

            # We assume the swizzle (i.e. layout.inner) stays the same
            sdS_epi_layout = sm100_utils_basic.make_smem_layout_epi(
                self.ds_dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_m), 1
            )
            sdS_layout = cute.slice_(sdS_epi_layout.outer, (None, None, 0))  # ((8,16), (64,2))
            # Need to group into 1 mode to be compatible w thr_copy_r2s
            sdS_layout = cute.make_layout((sdS_layout.shape,), stride=(sdS_layout.stride,))
            sdS_epi = cute.make_tensor(sdS.iterator, sdS_layout)
            tRS_sdS = thr_copy_r2s.partition_D(sdS_epi)

            if const_expr(sdS_xchg is not None):
                sdS_xchg_epi = cute.make_tensor(
                    cute.recast_ptr(sdS_xchg.iterator, sdS_epi_layout.inner), sdS_layout
                )
                tRS_sdS_xchg = thr_copy_r2s.partition_D(sdS_xchg_epi)
        else:
            # NOTE [M=64 accumulator layout]: the layout-aware tiled copy gives each of the 128
            # lanes its 64 columns as two 32-column chunks (lanes 0-63 hold columns [0, 64),
            # lanes 64-127 columns [64, 128) of the same rows); warpgroup g takes chunk g, so
            # every thread owns one (row, 32-column) piece of S^T / dP^T and the per-thread
            # register vector is a single stage.
            wg_idx = tidx // 128
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32
            )
            tiled_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tStS)
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx % 128)
            tScS = thr_mma_S.partition_C(cute.make_identity_tensor(self.mma_tiler_kq[:2]))
            tdPcdP = thr_mma_dP.partition_C(cute.make_identity_tensor(self.mma_tiler_vdo[:2]))
            tStS_t2r = self.split_wg(thr_copy_t2r.partition_S(tStS), wg_idx, num_wg)
            tdPtdP_t2r = self.split_wg(thr_copy_t2r.partition_S(tdPtdP), wg_idx, num_wg)
            tScS_t2r = self.split_wg(thr_copy_t2r.partition_D(tScS), wg_idx, num_wg)
            t0ScS_t2r = self.split_wg(tiled_copy_t2r.get_slice(0).partition_D(tScS), 0, num_wg)
            tSsLSE = self.split_wg(
                thr_copy_t2r.partition_D(thr_mma_S.partition_C(sLSE_2D)), wg_idx, num_wg
            )
            tSsdPsum = self.split_wg(
                thr_copy_t2r.partition_D(thr_mma_dP.partition_C(sdPsum_2D)), wg_idx, num_wg
            )
            # P^T and dS^T are staged in SMEM (the A operands of the dV / dK MMAs) with the same
            # store op the dS exchange uses; the epilogue layout and the MMA A layout share the
            # 128B swizzle, so the MMA reads what the compute warps wrote.
            thr_copy_r2t = None
            tScP_r2t = tStP_r2t = tdPcdS_r2t = tdPtdS_r2t = None
            copy_atom_r2s = sm100_utils_basic.get_smem_store_op(
                LayoutEnum.ROW_MAJOR, self.ds_dtype, Float32, thr_copy_t2r
            )
            thr_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, thr_copy_t2r).get_slice(tidx % 128)
            sdS_epi_layout = sm100_utils_basic.make_smem_layout_epi(
                self.ds_dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_m), 1
            )
            sdS_layout_2d = cute.slice_(sdS_epi_layout.outer, (None, None, 0))
            # Rank 3 like the TMEM fragment, ((rows, cols), 1, 1), so the layout-aware r2s
            # tiled copy can partition it.
            sdS_layout = cute.make_layout(
                (sdS_layout_2d.shape, 1, 1), stride=(sdS_layout_2d.stride, 0, 0)
            )
            sdS_epi = cute.make_tensor(sdS.iterator, sdS_layout)
            tRS_sdS = self.split_wg(thr_copy_r2s.partition_D(sdS_epi), wg_idx, num_wg)
            sP_epi = cute.make_tensor(sP.iterator, sdS_layout)
            tRS_sP = self.split_wg(thr_copy_r2s.partition_D(sP_epi), wg_idx, num_wg)
            sdS_dK_epi = cute.make_tensor(sdS_dK.iterator, sdS_layout)
            tRS_sdS_dK = self.split_wg(thr_copy_r2s.partition_D(sdS_dK_epi), wg_idx, num_wg)
            if const_expr(self.mxfp8):
                # NOTE [MXFP8 hd256 backward]: sdS_dK backs only the exchanged Q-column half, so
                # the tile is viewed with that half h at the storage: one view per h, each at a
                # static offset (whole swizzle atoms), which keeps the r2s copy vectorized
                half = cute.cosize(sdS_layout) // 2
                tRS_sdS_xchg = [
                    self.split_wg(
                        thr_copy_r2s.partition_D(
                            cute.make_tensor(sdS_dK.iterator - h * half, sdS_layout)
                        ),
                        wg_idx,
                        num_wg,
                    )
                    for h in range(2)
                ]
            # Q-column half this thread's chunk belongs to (from its partition coordinates); the
            # CTA keeps the half it owns for dQ (the peer's half reaches it from sdS_dK, see the
            # exchange copy below).
            q_half = tScS_t2r[0][1] // (self.tile_m // 2)
            if const_expr(self.mxfp8):
                # NOTE [MXFP8 hd256 backward]: this thread's key and 32-query group, (key, query)
                # views of the E4M3 P^T / dS^T operands, and its dS^T scale bytes (rows key and
                # key + 64 of the A-scale chunk)
                mx_key = tScS_t2r[0][0] % self.tile_n
                mx_group = tScS_t2r[0][1] // 32
                sP_kq = self._mx_kq_view(mx_smem.sP)
                sdSt_kq = self._mx_kq_view(mx_smem.sdSt)
                sSFdS_u8 = cute.make_tensor(
                    cute.recast_ptr(mx_smem.sSFdS.iterator, dtype=cutlass.Uint8),
                    cute.make_layout(mxu.SF_TILE_BYTES // 2),
                )
                mx_sf_idx = 16 * (mx_key % 32) + 4 * (mx_key // 32) + mx_group

        if const_expr(
            self.is_causal
            and self.use_2cta_instrs
            and self.tile_hdim == 128
            and not self.fold_LSE_dPsum
            and not self.acc_m64
        ):
            # Materialize each complete broadcast address before the loop. On DSL
            # 4.8 this avoids per-load rematerialization of its uniform offset.
            lse_base = cute.arch.inline_ptx(
                "mov.b32 {$w0}, {$r0};",
                write_only_types=[Int32],
                read_only_args=[Int32(tSsLSE.iterator.toint())],
            )
            dpsum_base = cute.arch.inline_ptx(
                "mov.b32 {$w0}, {$r0};",
                write_only_types=[Int32],
                read_only_args=[Int32(tSsdPsum.iterator.toint())],
            )
            tSsLSE = cute.make_tensor(
                cute.make_ptr(Float32, lse_base, cute.AddressSpace.smem, assumed_align=16),
                tSsLSE.layout,
            )
            tSsdPsum = cute.make_tensor(
                cute.make_ptr(Float32, dpsum_base, cute.AddressSpace.smem, assumed_align=16),
                tSsdPsum.layout,
            )

        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        dS_cluster_empty_phase = Int32(1)
        # 2-CTA: CTA 0 exchanges stage 1 (bottom half), CTA 1 exchanges stage 0 (top half)
        exchange_stage = cta_rank_in_cluster ^ 1 if const_expr(self.use_2cta_instrs) else Int32(0)
        if const_expr(self.use_2cta_instrs):
            peer_cta_rank_in_cluster = cta_rank_in_cluster ^ 1
            sdS_xchg_src = self._dS_exchange_source(sdS_xchg, sdS_dK, peer_cta_rank_in_cluster)

        consumer_state_S_P_dP = pipeline.make_pipeline_state(  # Our impl has shortcut for stage==1
            cutlass.pipeline.PipelineUserType.Consumer, 1
        )
        # consumer_phase_S_P_dP = Int32(0)
        consumer_state_S = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, 1
        )
        producer_state_P = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, 1
        )
        producer_state_dS = pipeline.make_pipeline_state(  # Our impl has shortcut for stage==1
            cutlass.pipeline.PipelineUserType.Producer, 1
        )
        consumer_state_dKV = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, 2
        )
        consumer_state_LSE = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.Q_stage
        )
        consumer_state_dPsum = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.dPsum_stage
        )

        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            (
                work_n,
                kv_block,
                head_idx,
                kv_head,
                batch_idx,
                seqlen,
                m_block_min,
                m_block_max,
                process_tile,
            ) = self._work_tile(work_tile, cta_rank_in_cluster, SeqlenInfoCls, block_info)

            recompute_fastdiv_mods_q = const_expr(
                aux_data.tensors is not None and (seqlen.has_cu_seqlens_q or seqlen.has_seqused_q)
            )
            recompute_fastdiv_mods_k = const_expr(
                aux_data.tensors is not None and (seqlen.has_cu_seqlens_k or seqlen.has_seqused_k)
            )

            if const_expr(fastdiv_mods is not None and fastdiv_mods[0] is not None):
                seqlen_q_divmod, seqlen_k_divmod = fastdiv_mods
                fastdiv_mods = (
                    seqlen_q_divmod
                    if not recompute_fastdiv_mods_q
                    else FastDivmodDivisorV2(seqlen.seqlen_q),
                    seqlen_k_divmod
                    if not recompute_fastdiv_mods_k
                    else FastDivmodDivisorV2(seqlen.seqlen_k),
                )
            m_band_end = m_block_min  # no band steps unless mirror_band
            if const_expr(self.mirror_band):
                m_band_end = self.mirror_band_m_block_end(
                    seqlen, kv_block, m_block_min, m_block_max
                )
            mask = AttentionMaskCls(seqlen)
            # TODO: condition mask_seqlen
            mask_fn = partial(
                mask.apply_mask_sm100_transposed,
                tScS_t2r=tScS_t2r,
                t0ScS_t2r=t0ScS_t2r,
                n_block=work_n,
                mask_seqlen=True,
                mask_causal=self.is_causal,
                mask_local=self.is_local,
                mask_mod=self.mask_mod,
                batch_idx=batch_idx,
                head_idx=head_idx,
                aux_data=aux_data,
                fastdiv_mods=fastdiv_mods,
            )

            # prefetch_LSE = not self.is_causal
            prefetch_LSE = False

            curr_q_cnt = Int32(0)
            curr_q_idx = None
            curr_full_cnt = Int32(0)
            curr_full_idx = None
            loop_count = m_block_max - m_block_min
            n_m_blocks = loop_count
            if const_expr(self.head_loop):
                loop_count = loop_count * self.kv_group
            if const_expr(self.use_block_sparsity):
                assert blocksparse_tensors is not None
                (
                    curr_q_cnt,
                    curr_q_idx,
                    curr_full_cnt,
                    curr_full_idx,
                    loop_count,
                ) = get_block_sparse_iteration_info_bwd(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    kv_block // self.kv_subtile_factor,
                    q_subtile_factor=self.q_subtile_factor,
                    m_block_max=m_block_max,
                )
                process_tile = loop_count > Int32(0)

            # Mainloop
            # Block sparsity: iterate over sparse m_block count and derive actual m_block
            # from Q_IDX/FULL_Q_IDX tensors. Dense: iterate m_block_min..m_block_max directly.
            for iter_idx in cutlass.range(loop_count, unroll=1):
                # trip -> (sub-group, m_block); head_q is the trip's scratch head, what score_mod /
                # mask_mod / aux tensors index (the tile's head without the head loop)
                g, m_block = bwd_fold_trip(
                    iter_idx, n_m_blocks=n_m_blocks, head_loop=self.head_loop
                )
                m_block = m_block_min + m_block
                head_q = bwd_scratch_head(
                    head_idx, g, kv_group=self.kv_group, head_loop=self.head_loop
                )
                m_block_oob = False
                is_full_block = False
                if const_expr(self.use_block_sparsity):
                    m_block, is_full_block = get_m_block_from_iter_bwd(
                        iter_idx,
                        curr_q_cnt,
                        curr_q_idx,
                        curr_full_cnt,
                        curr_full_idx,
                        q_subtile_factor=self.q_subtile_factor,
                        m_block_max=m_block_max,
                    )
                    m_block_oob = m_block >= m_block_max
                # Prefetch 1 stage of LSE (fold: S already holds S - LSE / scale_log2)
                if const_expr(not self.fold_LSE_dPsum):
                    pipeline_LSE.consumer_wait(consumer_state_LSE)
                tSrLSE_s2r = cute.make_rmem_tensor(tScS_t2r[None, 0, 0, 0].shape, Float32)
                if const_expr(prefetch_LSE and not self.shuffle_LSE):
                    cute.autovec_copy(tSsLSE[None, 0, 0, 0, consumer_state_LSE.index], tSrLSE_s2r)

                if const_expr(self.split_P_dS):
                    pipeline_S_P.consumer_wait(consumer_state_S)
                else:
                    pipeline_S_P.consumer_wait(consumer_state_S_P_dP)
                # pipeline_S_P.sync_object_full.wait(0, consumer_phase_S_P_dP)
                #### TMEM->RMEM (Load S from TMEM)
                tSrS_t2r = cute.make_rmem_tensor(tScS_t2r.shape, Float32)
                cute.copy(thr_copy_t2r, tStS_t2r, tSrS_t2r)

                if const_expr(self.split_P_dS):
                    # S is in registers: release it before the softmax so the MMA warp can
                    # issue the next QK into the slot
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipeline_S_P.consumer_release(consumer_state_S)
                    consumer_state_S.advance()
                elif const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_SERIAL):
                    # Signal S tmem load completion using pipeline_S_P: dP overlaps S
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        pipeline_S_P.consumer_release(consumer_state_S_P_dP)
                elif const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_PIPELINED):
                    # Signal S tmem load completion using pipeline_dS: dQ overlaps S
                    if iter_idx > 0:
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            pipeline_dS.producer_commit(producer_state_dS)
                        producer_state_dS.advance()

                if const_expr(self.score_mod_bwd is not None):
                    tSrS_pre = cute.make_fragment_like(tSrS_t2r)
                    cute.autovec_copy(tSrS_t2r, tSrS_pre)

                if const_expr(self.score_mod is not None):
                    # Apply score_mod FIRST -> matches forward
                    self.apply_score_mod(
                        tSrS_t2r,
                        thr_copy_t2r,
                        thr_mma_S,
                        batch_idx,
                        head_q,
                        m_block,
                        work_n,
                        softmax_scale,
                        seqlen,
                        aux_data,
                        fastdiv_mods,
                        wg_split=(wg_idx, num_wg) if const_expr(self.acc_m64) else None,
                    )

                #### APPLY MASK (after score_mod, matching forward pass order)
                check_m_boundary = (m_block + 1) * self.tile_m > seqlen.seqlen_q
                if const_expr(
                    self.is_causal
                    and not self.is_local
                    and self.mask_mod is None
                    and not self.use_block_sparsity
                    and (self.use_2cta_instrs or self.tile_hdim < 128)
                ):
                    # Dense causal: only the tiles that touch the diagonal or a sequence
                    # boundary contain masked elements; skip the mask on the others. This
                    # pays where the compute warps bound the iteration (2CTA, and the small
                    # head dims); the 1CTA hdim 128 kernel measured 1.6% slower with it.
                    # Tile rows are packed query rows (pack_factor per position), so compare
                    # positions: the tile's first position vs the last KV row of the work tile.
                    kv_end = (work_n + 1) * self.cluster_tile_n
                    q_pos_min = (m_block * self.tile_m) // self.pack_factor
                    q_rows_end = (m_block + 1) * self.tile_m
                    need_mask = (
                        (kv_end - 1 > q_pos_min + seqlen.seqlen_k - seqlen.seqlen_q)
                        or (kv_end > seqlen.seqlen_k)
                        or (q_rows_end > seqlen.seqlen_q * self.pack_factor)
                    )
                    if need_mask:
                        mask_fn(
                            tSrS_t2r,
                            m_block=m_block,
                            is_full_block=is_full_block,
                            check_m_boundary=check_m_boundary,
                            head_idx=head_q,
                        )
                else:
                    mask_fn(
                        tSrS_t2r,
                        m_block=m_block,
                        is_full_block=is_full_block,
                        check_m_boundary=check_m_boundary,
                        head_idx=head_q,
                    )
                num_stages = cute.size(tScS_t2r, mode=[1])
                # ---------------------------------------------
                #### P = exp(S - LSE)
                # ---------------------------------------------
                lane_idx = cute.arch.lane_idx()
                if const_expr(not self.acc_m64):
                    tSrP_r2t_f32 = cute.make_rmem_tensor(tScP_r2t.shape, Float32)  # 64
                    tSrP_r2t = cute.recast_tensor(tSrP_r2t_f32, self.q_dtype)
                if const_expr(self.mxfp8):
                    # the P^T stage is free once dV(j-1) has completed
                    pipeline_P.producer_acquire(producer_state_P)
                for stage in cutlass.range_constexpr(num_stages):
                    tSrS_cur = tSrS_t2r[None, stage, 0, 0]
                    if const_expr(not self.fold_LSE_dPsum):
                        tSsLSE_cur = tSsLSE[None, stage, 0, 0, consumer_state_LSE.index]
                        if const_expr(not self.shuffle_LSE):
                            if const_expr(stage > 0 or not prefetch_LSE):
                                cute.autovec_copy(tSsLSE_cur, tSrLSE_s2r)
                            tSrLSE = tSrLSE_s2r
                        else:
                            tSrLSE = tSsLSE_cur[lane_idx]
                    for v in cutlass.range_constexpr(cute.size(tSrS_t2r, mode=[0]) // 2):
                        if const_expr(self.fold_LSE_dPsum):
                            tSrS_cur[2 * v], tSrS_cur[2 * v + 1] = cute.arch.mul_packed_f32x2(
                                (tSrS_cur[2 * v], tSrS_cur[2 * v + 1]),
                                (softmax_scale_log2, softmax_scale_log2),
                            )
                        else:
                            if const_expr(not self.shuffle_LSE):
                                lse_pair = (tSrLSE[2 * v], tSrLSE[2 * v + 1])
                            else:
                                lse_pair = (
                                    utils.shuffle_sync(tSrLSE, offset=2 * v),
                                    utils.shuffle_sync(tSrLSE, offset=2 * v + 1),
                                )
                            tSrS_cur[2 * v], tSrS_cur[2 * v + 1] = cute.arch.fma_packed_f32x2(
                                ((tSrS_cur[2 * v], tSrS_cur[2 * v + 1])),
                                (softmax_scale_log2, softmax_scale_log2),
                                (-lse_pair[0], -lse_pair[1]),
                            )
                        tSrS_cur[2 * v] = cute.math.exp2(tSrS_cur[2 * v], fastmath=True)
                        tSrS_cur[2 * v + 1] = cute.math.exp2(tSrS_cur[2 * v + 1], fastmath=True)
                    if const_expr(self.mxfp8):
                        # NOTE [MXFP8 hd256 backward]: P~ (<= 2^off) in E4M3 under the constant
                        # P^T scale 2^-8, or in BF16 on the causal band
                        self._mx_store_P(tSrS_cur, tRS_sP, sP_kq, mx_key, mx_group, m_block, work_n)
                    elif const_expr(self.acc_m64):
                        # P^T goes to SMEM; S stays untouched in TMEM until the dS pipeline
                        # releases it, so no cross-warp barrier is needed before the store.
                        tSrP_cvt = cute.make_fragment_like(tSrS_cur, self.q_dtype)
                        if const_expr(self.mirror_pv_round):
                            self.cvt_P_for_dV(tSrS_cur, tSrP_cvt, m_block < m_band_end)
                        else:
                            utils.cvt_f16(tSrS_cur, tSrP_cvt)
                        cute.autovec_copy(tSrP_cvt, tRS_sP[None, 0, 0, 0])
                    else:
                        if const_expr(self.mirror_pv_round):
                            self.cvt_P_for_dV(
                                tSrS_cur, tSrP_r2t[None, stage, 0, 0], m_block < m_band_end
                            )
                        else:
                            utils.cvt_f16(tSrS_cur, tSrP_r2t[None, stage, 0, 0])
                        if const_expr(stage == 0):
                            if const_expr(self.split_P_dS):
                                # wait until the previous pdo UMMA has consumed the P slot
                                pipeline_P.producer_acquire(producer_state_P)
                            else:
                                cute.arch.fence_view_async_tmem_load()
                                # P overwrites S lanes another warp may still be loading, so
                                # every warp must have loaded S before any stores P.
                                self.compute_sync_barrier.arrive_and_wait()
                        cute.copy(
                            thr_copy_r2t,
                            tSrP_r2t_f32[None, stage, None, None],
                            tStP_r2t[None, stage, None, None],
                        )

                if const_expr(not self.acc_m64):
                    cute.arch.fence_view_async_tmem_store()
                # fold: P goes to TMEM and the LSE is not read, so this phase touched no SMEM
                if const_expr(not self.fold_LSE_dPsum):
                    cute.arch.fence_view_async_shared()
                # The P (or S_P) and LSE mbarriers expect one arrival per compute warp
                if const_expr(self.split_P_dS):
                    cute.arch.sync_warp()
                else:
                    self.compute_sync_barrier.arrive_and_wait()
                if const_expr(self.split_P_dS or self.mxfp8):
                    with cute.arch.elect_one():
                        pipeline_P.producer_commit(producer_state_P)
                    producer_state_P.advance()
                elif const_expr(self.cta_schedule != CtaSchedule.TWO_CTA_SERIAL):
                    # Signal tmem store P completion with pipeline_S_P
                    with cute.arch.elect_one():
                        pipeline_S_P.consumer_release(consumer_state_S_P_dP)
                        # pipeline_S_P.sync_object_empty.arrive(0, pipeline_S_P.consumer_mask)
                # Normally we'd need syncwarp here since only 1 thread will signal in
                # consumer_release, but we already have the barrier or sync_warp before this
                if const_expr(not self.fold_LSE_dPsum):
                    pipeline_LSE.consumer_release(consumer_state_LSE)
                    consumer_state_LSE.advance()
                # ---------------------------------------------
                # dS.T = P.T * (dP.T - D)   (fold: dP already holds dP - D)
                # ---------------------------------------------
                if const_expr(not self.fold_LSE_dPsum):
                    pipeline_dPsum.consumer_wait(consumer_state_dPsum)
                pipeline_dP.consumer_wait(consumer_state_S_P_dP)
                # pipeline_dP.sync_object_full.wait(0, consumer_phase_S_P_dP)
                ### Now delayed to after loop
                # consumer_state_S_P_dP.advance()
                # consumer_phase_S_P_dP ^= 1

                ##### dS.T = P.T * (dP.T - Psum)
                for stage in cutlass.range_constexpr(num_stages):
                    tdPrdP_t2r = cute.make_rmem_tensor(tScS_t2r[None, 0, None, None].shape, Float32)
                    cute.copy(thr_copy_t2r, tdPtdP_t2r[None, stage, None, None], tdPrdP_t2r)
                    cute.arch.fence_view_async_tmem_load()
                    if const_expr(self.mxfp8):
                        # NOTE [MXFP8 hd256 schedule]: dP^T is in registers; its columns are free
                        # for dQ(j-1) / dP(j+1) (dS^T readiness goes through pipeline_dS)
                        with cute.arch.elect_one():
                            pipeline_dP.consumer_release(consumer_state_S_P_dP)
                    if const_expr(not self.split_P_dS):
                        # dS overwrites dP with the same cross-warp lane sharing as P over S
                        self.compute_sync_barrier.arrive_and_wait()
                    tdPrdP_cur = tdPrdP_t2r[None, 0, 0]
                    tSrS_cur = tSrS_t2r[None, stage, 0, 0]
                    if const_expr(not self.fold_LSE_dPsum):
                        tSsdPsum_cur = tSsdPsum[None, stage, 0, 0, consumer_state_dPsum.index]
                        if const_expr(not self.shuffle_dPsum):
                            tSrdPsum = cute.make_fragment_like(tSsdPsum_cur, Float32)
                            cute.autovec_copy(tSsdPsum_cur, tSrdPsum)
                        else:
                            tSrdPsum = tSsdPsum_cur[lane_idx]
                    for v in cutlass.range_constexpr(cute.size(tdPrdP_t2r, mode=[0]) // 2):
                        if const_expr(not self.fold_LSE_dPsum):
                            if const_expr(not self.shuffle_dPsum):
                                dPsum_pair = (tSrdPsum[2 * v], tSrdPsum[2 * v + 1])
                            else:
                                dPsum_pair = (
                                    utils.shuffle_sync(tSrdPsum, offset=2 * v),
                                    utils.shuffle_sync(tSrdPsum, offset=2 * v + 1),
                                )
                            tdPrdP_cur[2 * v], tdPrdP_cur[2 * v + 1] = cute.arch.sub_packed_f32x2(
                                (tdPrdP_cur[2 * v], tdPrdP_cur[2 * v + 1]), dPsum_pair
                            )
                        tdPrdP_cur[2 * v], tdPrdP_cur[2 * v + 1] = cute.arch.mul_packed_f32x2(
                            (tSrS_cur[2 * v], tSrS_cur[2 * v + 1]),
                            (tdPrdP_cur[2 * v], tdPrdP_cur[2 * v + 1]),
                        )

                    if const_expr(self.score_mod_bwd is not None):
                        tSrS_pre_cur = tSrS_pre[None, stage, 0, 0]
                        tScS_bwd = self._cluster_S_coords(thr_mma_S, work_n, m_block)
                        tScS_idx_bwd = thr_copy_t2r.partition_D(tScS_bwd)
                        if const_expr(self.acc_m64):
                            tScS_idx_bwd = self.split_wg(tScS_idx_bwd, wg_idx, num_wg)
                        tScS_idx_cur = tScS_idx_bwd[None, stage, 0, 0]
                        self.apply_score_mod_bwd(
                            tdPrdP_cur,
                            tSrS_pre_cur,
                            tScS_idx_cur,
                            batch_idx,
                            head_q,
                            softmax_scale,
                            seqlen,
                            aux_data,
                            fastdiv_mods,
                        )
                        # Zero out OOB positions (kv_idx >= seqlen_k) after score_mod_bwd
                        for i in cutlass.range(cute.size(tdPrdP_cur), unroll_full=True):
                            kv_idx = tScS_idx_cur[i][0]
                            tdPrdP_cur[i] = 0.0 if kv_idx >= seqlen.seqlen_k else tdPrdP_cur[i]

                    tdPrdS_cvt = cute.make_fragment_like(tdPrdP_cur, self.ds_dtype)
                    utils.cvt_f16(tdPrdP_cur, tdPrdS_cvt)
                    if const_expr(stage == 0):
                        pipeline_dS.producer_acquire(producer_state_dS)
                        if const_expr(self.use_2cta_instrs and not self.acc_m64):
                            tdPrdS_xchg = cute.make_fragment_like(tdPrdS_cvt, self.ds_dtype)

                    if const_expr(self.mxfp8):
                        # NOTE [MXFP8 hd256 backward]: BF16 dS for dQ, this CTA's own Q-column half
                        # into sdS, the peer's into the exchange staging; then the E4M3 dS^T
                        if q_half == cta_rank_in_cluster:
                            cute.autovec_copy(tdPrdS_cvt, tRS_sdS[None, 0, 0, 0])
                        elif q_half == 0:
                            cute.autovec_copy(tdPrdS_cvt, tRS_sdS_xchg[0][None, 0, 0, 0])
                        else:
                            cute.autovec_copy(tdPrdS_cvt, tRS_sdS_xchg[1][None, 0, 0, 0])
                        # dS'' = 2^8 dS in E4M3 with this thread's scale for its 32 queries (the
                        # dK operand); the scale byte drops the 2^8
                        self._mx_store_dSt(
                            tdPrdP_cur, sdSt_kq, sSFdS_u8, mx_key, mx_group, mx_sf_idx
                        )
                    elif const_expr(self.acc_m64):
                        # dS^T for the dK MMA: this CTA's rows, both Q-column halves; the half
                        # the peer needs for its dQ MMA is exchanged straight from here.
                        cute.autovec_copy(tdPrdS_cvt, tRS_sdS_dK[None, 0, 0, 0])
                        # dS for this CTA's own dQ MMA: the Q-column half it owns.
                        if q_half == cta_rank_in_cluster:
                            cute.autovec_copy(tdPrdS_cvt, tRS_sdS[None, 0, 0, 0])
                    else:
                        # RMEM->TMEM: always write to TMEM for MMA
                        if const_expr(not self.use_smem_dS_for_mma_dK or self.use_2cta_instrs):
                            tdPrdS_r2t_f32 = cute.recast_tensor(tdPrdS_cvt, Float32)
                            cute.copy(thr_copy_r2t, tdPrdS_r2t_f32, tdPtdS_r2t[None, stage, 0, 0])

                        # RMEM->SMEM: For 2-CTA, keep exchange stage in registers, write
                        # non-exchange to sdS
                        if const_expr(self.use_2cta_instrs):
                            if exchange_stage == stage:
                                cute.autovec_copy(tdPrdS_cvt, tdPrdS_xchg)
                            else:
                                cute.autovec_copy(tdPrdS_cvt, tRS_sdS[None, stage])
                        else:
                            cute.autovec_copy(tdPrdS_cvt, tRS_sdS[None, stage])

                if const_expr(self.acc_m64):
                    # dS^T is in SMEM: make this warp's stores visible to the async proxy before
                    # the per-warp arrival the MMA warp waits on.
                    cute.arch.fence_view_async_shared()
                elif const_expr(not self.use_smem_dS_for_mma_dK):
                    cute.arch.fence_view_async_tmem_store()

                if const_expr(self.use_2cta_instrs and not self.mxfp8):
                    # use pipeline_dP to signal the dS store (TMEM, or SMEM with acc_m64)
                    with cute.arch.elect_one():
                        pipeline_dP.consumer_release(consumer_state_S_P_dP)
                consumer_state_S_P_dP.advance()

                # After the loop: copy exchange registers to sdS_xchg buffer
                if const_expr(sdS_xchg is not None):
                    # sdS_xchg aliases sdQaccum: wait until the dQ reduce has read it
                    if const_expr(dQaccum_empty_mbar_ptr is not None):
                        cute.arch.mbarrier_wait(
                            dQaccum_empty_mbar_ptr, phase=producer_state_dS.phase
                        )
                    cute.autovec_copy(tdPrdS_xchg, tRS_sdS_xchg[None, 0])

                cute.arch.fence_view_async_shared()
                # The dS and dPsum mbarriers expect one arrival per compute warp
                if const_expr(self.split_P_dS):
                    cute.arch.sync_warp()
                else:
                    self.compute_sync_barrier.arrive_and_wait()
                # Normally we'd need syncwarp here since only 1 thread will signal in
                # consumer_release, but we already have the barrier or sync_warp before this
                if const_expr(not self.fold_LSE_dPsum):
                    pipeline_dPsum.consumer_release(consumer_state_dPsum)
                    consumer_state_dPsum.advance()
                # pipelined 2CTA schedule: pipeline_dS also signals S tmem load completion so is deferred
                if const_expr(self.cta_schedule != CtaSchedule.TWO_CTA_PIPELINED):
                    with cute.arch.elect_one():
                        pipeline_dS.producer_commit(producer_state_dS)
                    producer_state_dS.advance()

                # 2-CTA: DSMEM copy of the exchanged dS half to the peer's sdS buffer
                if const_expr(self.use_2cta_instrs):
                    stage_copy_bytes = const_expr(self.tma_copy_bytes["dS"] // 2)
                    stage_copy_elems = const_expr(stage_copy_bytes // (self.ds_dtype.width // 8))
                    if tidx == 0:
                        smem_src_ptr = sdS_xchg_src.iterator
                        # Destination is peer's sdS at our CTA's offset (exchange_stage position)
                        smem_dst_ptr = sdS.iterator + cta_rank_in_cluster * stage_copy_elems
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            dS_cluster_full_mbar_ptr,
                            stage_copy_bytes,
                            peer_cta_rank_in_cluster=peer_cta_rank_in_cluster,
                        )
                        copy_utils.cpasync_bulk_s2cluster(
                            smem_src_ptr,
                            smem_dst_ptr,
                            dS_cluster_full_mbar_ptr,
                            stage_copy_bytes,
                            peer_cta_rank_in_cluster=peer_cta_rank_in_cluster,
                        )

            # Final signal for dS smem store completion
            if const_expr(self.cta_schedule == CtaSchedule.TWO_CTA_PIPELINED):
                if process_tile:
                    with cute.arch.elect_one():
                        pipeline_dS.producer_commit(producer_state_dS)
                    producer_state_dS.advance()

            # Epilogue
            # Run epilogue if we processed any m_blocks for this n_block
            if process_tile:
                if const_expr(not self.use_tma_store):
                    consumer_state_dKV = self.epilogue_dKV(
                        dp_idx,
                        warp_idx,
                        batch_idx,
                        head_idx,
                        work_n,
                        kv_block,
                        seqlen,
                        thr_mma_dV,
                        thr_mma_dK,
                        tdVtdV,
                        tdKtdK,
                        mdV,
                        mdK,
                        pipeline_dKV,
                        consumer_state_dKV,
                        softmax_scale,
                    )
                else:
                    thr_copy_r2s_dKV = tiled_copy_r2s_dKV.get_slice(dp_idx)
                    #### STORE dV
                    consumer_state_dKV = self.epilogue_dK_or_dV_tma(
                        dp_idx,
                        batch_idx,
                        head_idx,
                        kv_head,
                        kv_block,
                        seqlen,
                        thr_mma_dV,
                        tdVtdV,
                        mdV_tma_tensor,
                        sdV,
                        tma_atom_dV,
                        thr_copy_r2s_dKV,
                        pipeline_dKV,
                        consumer_state_dKV,
                        None,  # Don't scale
                        int(NamedBarrierBwdSm100.EpilogueWG1),  # barrier_id
                        mdV_semaphore,
                        "V",
                    )
                    #### STORE dK
                    consumer_state_dKV = self.epilogue_dK_or_dV_tma(
                        dp_idx,
                        batch_idx,
                        head_idx,
                        kv_head,
                        kv_block,
                        seqlen,
                        thr_mma_dK,
                        tdKtdK,
                        mdK_tma_tensor,
                        sdK,
                        tma_atom_dK,
                        thr_copy_r2s_dKV,
                        pipeline_dKV,
                        consumer_state_dKV,
                        softmax_scale if const_expr(not self.dKV_postprocess) else None,
                        int(NamedBarrierBwdSm100.EpilogueWG1),  # barrier_id
                        mdK_semaphore,
                        "K",
                    )
            # Zero dK/dV for empty tiles (local attention or block sparsity)
            # When total_m_block_cnt == 0 for block sparsity, no Q tiles contribute to this KV tile
            if const_expr(not self.dKV_postprocess):
                should_zero_dKV = False
                if const_expr(self.is_local or self.is_varlen_q):
                    should_zero_dKV = m_block_min >= m_block_max
                if const_expr(self.use_block_sparsity):
                    # For block sparsity, zero when no m_blocks contribute to this n_block
                    if not process_tile:
                        should_zero_dKV = True

                if should_zero_dKV:
                    # Both CTAs zero the whole work tile (the same rows twice).
                    gmem_tiled_copy_zero_dK = copy_utils.tiled_copy_2d(
                        self.dk_dtype,
                        math.gcd(64, self.tile_hdim),
                        128,  # num_threads
                    )
                    gmem_tiled_copy_zero_dV = copy_utils.tiled_copy_2d(
                        self.dv_dtype,
                        math.gcd(64, self.tile_hdimv),
                        128,  # num_threads
                    )
                    gmem_thr_copy_zero_dK = gmem_tiled_copy_zero_dK.get_slice(dp_idx)
                    gmem_thr_copy_zero_dV = gmem_tiled_copy_zero_dV.get_slice(dp_idx)
                    mdV_cur = seqlen.offset_batch_K(mdV, batch_idx, dim=3)[None, None, head_idx]
                    mdK_cur = seqlen.offset_batch_K(mdK, batch_idx, dim=3)[None, None, head_idx]
                    gdK = cute.local_tile(
                        mdK_cur, (self.cluster_tile_n, self.tile_hdim), (work_n, 0)
                    )
                    gdV = cute.local_tile(
                        mdV_cur, (self.cluster_tile_n, self.tile_hdimv), (work_n, 0)
                    )
                    tdKgdK = gmem_thr_copy_zero_dK.partition_D(gdK)
                    tdVgdV = gmem_thr_copy_zero_dV.partition_D(gdV)
                    cdK = cute.make_identity_tensor((self.cluster_tile_n, self.tile_hdim))
                    cdV = cute.make_identity_tensor((self.cluster_tile_n, self.tile_hdimv))
                    tdKcdK = gmem_thr_copy_zero_dK.partition_D(cdK)
                    tdVcdV = gmem_thr_copy_zero_dV.partition_D(cdV)
                    assert cute.size(tdKgdK[None, 0, 0]) == cute.size(tdVgdV[None, 0, 0])
                    zero = cute.make_fragment_like(tdKgdK[None, 0, 0])
                    zero.fill(0.0)
                    if tidx < 128:
                        for i in cutlass.range_constexpr(tdKgdK.shape[1]):
                            row_idx = tdKcdK[0, i, 0][0]
                            if row_idx < seqlen.seqlen_k - self.cluster_tile_n * work_n:
                                for j in cutlass.range_constexpr(tdKgdK.shape[2]):
                                    cute.copy(gmem_tiled_copy_zero_dK, zero, tdKgdK[None, i, j])
                    else:
                        for i in cutlass.range_constexpr(tdVgdV.shape[1]):
                            row_idx = tdVcdV[0, i, 0][0]
                            if row_idx < seqlen.seqlen_k - self.cluster_tile_n * work_n:
                                for j in cutlass.range_constexpr(tdVgdV.shape[2]):
                                    cute.copy(gmem_tiled_copy_zero_dV, zero, tdVgdV[None, i, j])

            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    @cute.jit
    def _mx_kq_view(self, s: cute.Tensor) -> cute.Tensor:
        """NOTE [MXFP8 hd256 backward]: (key, (32, query // 32)) view of an E4M3 K-major A tile
        ((tile_n keys, 32 queries), 1, queries // 32): the 32 queries of a group of one key."""
        n_kb = cute.size(s, mode=[2])
        return cute.composition(
            s,
            cute.make_layout(
                (self.tile_n, (32, n_kb)), stride=(1, (self.tile_n, self.tile_n * 32))
            ),
        )

    @cute.jit
    def _mx_store_P(
        self,
        tSrP: cute.Tensor,
        tRS_sP: cute.Tensor,
        sP_kq: cute.Tensor,
        key: Int32,
        group: Int32,
        m_block: Int32,
        work_n: Int32,
    ):
        """NOTE [MXFP8 hd256 backward]: this thread's 32 P~ values into the E4M3 P^T operand
        (constant scale 2^-8), or as BF16 into the BF16 P^T tile on the causal band."""
        is_band = False
        if const_expr(self.mx_band):
            is_band = self._is_mx_band(m_block, work_n)
        if is_band:
            tSrP_cvt = cute.make_fragment_like(tSrP, self.q_dtype)
            utils.cvt_f16(tSrP, tSrP_cvt)
            cute.autovec_copy(tSrP_cvt, tRS_sP[None, 0, 0, 0])
        else:
            tSrP8 = cute.make_rmem_tensor((32,), mxu.MX_DTYPE)
            tSrP8.store(
                cute.make_tensor(tSrP.iterator, cute.make_layout(32)).load().to(mxu.MX_DTYPE)
            )
            cute.autovec_copy(tSrP8, sP_kq[key, (None, group)])

    @cute.jit
    def _mx_store_dSt(
        self,
        tdS: cute.Tensor,
        sdSt_kq: cute.Tensor,
        sSFdS_u8: cute.Tensor,
        key: Int32,
        group: Int32,
        sf_idx: Int32,
    ):
        """NOTE [MXFP8 hd256 backward]: this thread's 32 dS'' values (one key, 32 queries: one
        1x32 group of the dK MMA) in E4M3 with their own UE8M0 scale, minus the 2^8; scales tdS
        in place off sm_107."""
        x = cute.make_tensor(tdS.iterator, cute.make_layout(32))
        tdS8 = cute.make_rmem_tensor((32,), mxu.MX_DTYPE)
        sf, inv_scale = mxu.mx_scale(x)
        mxu.quantize_e4m3x32(x, sf, inv_scale, tdS8)
        cute.autovec_copy(tdS8, sdSt_kq[key, (None, group)])
        sf_byte = cutlass.Uint8(cutlass.max(sf - 8, 0))
        sSFdS_u8[sf_idx] = sf_byte
        sSFdS_u8[sf_idx + 8] = sf_byte

    @cute.jit
    def _dq_semaphore_lock_value(
        self,
        iter_idx: Int32,
        curr_q_cnt: Int32,
        curr_dq_write_order: Optional[cute.Tensor],
        curr_dq_write_order_full: Optional[cute.Tensor],
        blocksparse_tensors: Optional[BlockSparseTensors],
        block_info: BlockInfo,
        seqlen,
        m_block: Int32,
        work_n: Int32,
    ) -> Int32:
        """Semaphore value the dQ reduce of (m_block, work_n) waits for: the work tiles of a Q
        tile add in work_n order (reversed under spt), one slot per CTA rank."""
        lock_value = work_n
        if const_expr(self.spt):
            n_block_max_for_m_block = block_info.get_n_block_max_for_m_block(seqlen, m_block)
            lock_value = n_block_max_for_m_block - 1 - work_n
        if const_expr(self.use_block_sparsity):
            assert blocksparse_tensors is not None
            if const_expr(blocksparse_tensors.dq_write_order is not None):
                sparse_iter = iter_idx // self.q_subtile_factor
                if sparse_iter < curr_q_cnt:
                    assert curr_dq_write_order is not None
                    lock_value = curr_dq_write_order[sparse_iter]
                else:
                    assert curr_dq_write_order_full is not None
                    lock_value = curr_dq_write_order_full[sparse_iter - curr_q_cnt]
                if const_expr(self.kv_subtile_factor > self.cta_group_size):
                    groups_per_sparse_block = self.kv_subtile_factor // self.cta_group_size
                    local_group = work_n % groups_per_sparse_block
                    if const_expr(self.spt):
                        # [NOTE] KV_subtile determ + spt
                        # dq_write_order stores one rank per sparse block; each physical tile
                        # derives its slot as
                        # rank * groups_per_sparse_block + (work_n % groups_per_sparse_block).
                        # W/ kv_subtile the tail sparse column can have a physical tile that is
                        # never scheduled; e.g. kv_tile = 128, seqlen = 1023, KV_Block = 384 -> 3
                        # sparse blocks. The last block is covered in [768, 896), [896, 1024) and
                        # then [1024, 1152) which no CTA ever runs. Since the highest tile gets
                        # the lowest lock value under spt, we would hang!
                        # In this case we locally reverse, [N+2, N+1, N*] where N* is not scheduled
                        # -> [N+1, N, N+2*]. Ahh but won't the vacant N+2 slot stall the next sparse
                        # block's CTAs? It will, so the writer holding N+1 bumps the increment by 2
                        # instead of 1 (i.e. 1 + #unscheduled) :)
                        total_groups = cute.ceil_div(seqlen.seqlen_k, self.cluster_tile_n)
                        groups_in_own_block = cutlass.min(
                            groups_per_sparse_block,
                            total_groups
                            - (work_n // groups_per_sparse_block) * groups_per_sparse_block,
                        )
                        local_group = groups_in_own_block - 1 - local_group
                    lock_value = lock_value * groups_per_sparse_block + local_group
        return lock_value

    @cute.jit
    def dQacc_reduce(
        self,
        mdQaccum: cute.Tensor,
        sdQaccum: cute.Tensor,
        thr_mma_dQ: cute.ThrMma,
        tdQtdQ: cute.Tensor,
        pipeline_dQ: PipelineAsync,
        dQaccum_empty_mbar_ptr: Optional[cute.Pointer],
        block_info: BlockInfo,
        SeqlenInfoCls: Callable,
        TileSchedulerCls: Callable,
        mdQ_semaphore: Optional[cute.Tensor],
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
    ):
        num_reduce_threads = cute.arch.WARP_SIZE * len(self.reduce_warp_ids)
        tidx = cute.arch.thread_idx()[0] % num_reduce_threads
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx() % len(self.reduce_warp_ids))
        is_tma_warp = warp_idx == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        # TMEM -> RMEM
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.dQ_reduce_ncol_t2r)), Float32
        )
        thr_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tdQtdQ).get_slice(tidx)
        tdQtdQ_t2r = thr_copy_t2r.partition_S(tdQtdQ)
        tdQcdQ = thr_mma_dQ.partition_C(cute.make_identity_tensor(self.mma_tiler_dsk[:2]))
        tdQrdQ_t2r_shape = thr_copy_t2r.partition_D(tdQcdQ).shape
        # For 2-CTA: reduce_stage = dQaccum_reduce_stage_t2r / cta_group_size
        expected_reduce_stages_t2r = self.dQaccum_reduce_stage_t2r // self.cta_group_size
        assert cute.size(tdQrdQ_t2r_shape, mode=[1]) == expected_reduce_stages_t2r, (
            "dQaccum t2r reduce stage mismatch"
        )
        expected_reduce_stages = self.dQaccum_reduce_stage // self.cta_group_size
        # 2-CTA: CTA 0 -> (M/2, D) (stage 0, 1) & CTA 1 -> (M/2, D) (stage 2, 3)
        stage_offset = (
            expected_reduce_stages * cta_rank_in_cluster if const_expr(self.use_2cta_instrs) else 0
        )

        thr_copy_dQaccum_r2s = copy_utils.tiled_copy_1d(
            self.dqaccum_dtype, num_reduce_threads, num_copy_elems=128 // self.dqaccum_dtype.width
        ).get_slice(tidx)
        tdQsdQ = thr_copy_dQaccum_r2s.partition_D(sdQaccum)

        read_flag = const_expr(not self.deterministic)

        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        dQ_consumer_state = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, 1
        )
        dQ_tma_store_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.sdQaccum_stage
        )
        while work_tile.is_valid_tile:
            (
                work_n,
                kv_block,
                head_idx,
                _,
                batch_idx,
                seqlen,
                m_block_min,
                m_block_max,
                process_tile,
            ) = self._work_tile(work_tile, cta_rank_in_cluster, SeqlenInfoCls, block_info)
            n_block_sparse = kv_block // self.kv_subtile_factor

            dq_sem_release_inc = Int32(1)
            if const_expr(
                self.deterministic
                and self.use_block_sparsity
                and self.spt
                and self.kv_subtile_factor > self.cta_group_size
            ):
                # A truncated tail block's last writer releases the missing increments,
                # see: [NOTE] KV_subtile determ + spt
                groups_per_sparse_block = self.kv_subtile_factor // self.cta_group_size
                total_groups = cute.ceil_div(seqlen.seqlen_k, self.cluster_tile_n)
                tail_sparse_block_idx = (total_groups - 1) // groups_per_sparse_block
                groups_in_tail = total_groups - tail_sparse_block_idx * groups_per_sparse_block
                is_tail_bridge_group = (
                    work_n // groups_per_sparse_block == tail_sparse_block_idx
                    and work_n % groups_per_sparse_block == 0
                )
                if is_tail_bridge_group:
                    dq_sem_release_inc = Int32(1) + groups_per_sparse_block - groups_in_tail

            curr_q_cnt = Int32(0)
            curr_q_idx = None
            curr_full_cnt = Int32(0)
            curr_full_idx = None
            curr_dq_write_order = None
            curr_dq_write_order_full = None
            loop_count = m_block_max - m_block_min
            if const_expr(self.use_block_sparsity):
                assert blocksparse_tensors is not None
                (
                    curr_q_cnt,
                    curr_q_idx,
                    curr_full_cnt,
                    curr_full_idx,
                    loop_count,
                ) = get_block_sparse_iteration_info_bwd(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    n_block_sparse,
                    q_subtile_factor=self.q_subtile_factor,
                    m_block_max=m_block_max,
                )
                process_tile = loop_count > Int32(0)
            if const_expr(self.deterministic and self.use_block_sparsity):
                assert blocksparse_tensors is not None
                if const_expr(blocksparse_tensors.dq_write_order is not None):
                    assert blocksparse_tensors.dq_write_order is not None
                    curr_dq_write_order = blocksparse_tensors.dq_write_order[
                        batch_idx, head_idx, n_block_sparse, None
                    ]
                    if const_expr(blocksparse_tensors.dq_write_order_full is not None):
                        assert blocksparse_tensors.dq_write_order_full is not None
                        curr_dq_write_order_full = blocksparse_tensors.dq_write_order_full[
                            batch_idx, head_idx, n_block_sparse, None
                        ]

            # Overlapped release: m_block - 1 is released while m_block's adds are issued, unless
            # the tile order is block sparse or sdQaccum aliases the dS exchange buffer (M=128
            # serial), which is handed back to the peer at every m_block.
            delay_semaphore_release = not self.use_block_sparsity and not self.xchg_aliases_dQaccum
            if const_expr(self.deterministic and delay_semaphore_release):
                assert self.sdQaccum_stage <= 2, (
                    "Delayed dQ release requires at most two staging buffers"
                )
            # release_now: each m_block is released right after its own adds complete instead.
            # Short tiles (few m_blocks: short varlen sequences, local windows) do so too: the
            # sibling n_blocks of a chain run in lockstep there and the delayed hop stalls them,
            # up to a 2-4x deterministic slowdown of local attention at long sequences.
            release_now = cutlass.Boolean(self.deterministic and not delay_semaphore_release)
            if const_expr(self.deterministic and delay_semaphore_release):
                release_now = loop_count < self.delay_release_min_m_blocks

            # head_loop: the sub-groups of the KV head, in order, each with its own dQaccum /
            # semaphore slice (its scratch head)
            for g in cutlass.range_constexpr(self.groups_per_tile):
                head_q = bwd_scratch_head(
                    head_idx, g, kv_group=self.kv_group, head_loop=self.head_loop
                )
                if const_expr(not seqlen.has_cu_seqlens_q):
                    mdQaccum_cur = mdQaccum[None, head_q, batch_idx]
                else:
                    # dQaccum rows of this sequence (pack_gqa: per KV head, pack_factor per token)
                    row_offset = sequence_row_offset(
                        seqlen.offset_q, batch_idx, self.pack_factor, self.tile_m
                    )
                    mdQaccum_cur = cute.domain_offset(
                        (row_offset * self.tile_hdim,), mdQaccum[None, head_q]
                    )
                gdQaccum_ = cute.local_tile(mdQaccum_cur, (self.tile_m * self.tile_hdim,), (None,))
                # (M * K / STAGE, STAGE, _)
                gdQaccum = cute.flat_divide(
                    gdQaccum_, (self.tile_m * self.tile_hdim // self.dQaccum_reduce_stage,)
                )

                if const_expr(self.deterministic):
                    assert mdQ_semaphore is not None
                    mdQ_semaphore_cur = mdQ_semaphore[None, None, head_q, batch_idx]

                # dQacc_reduce mainloop
                # Block sparsity: iterate over sparse m_block count and derive actual m_block
                # from Q_IDX/FULL_Q_IDX tensors. Dense: iterate m_block_min..m_block_max directly.
                for iter_idx in cutlass.range(loop_count, unroll=1):
                    m_block = m_block_min + iter_idx
                    m_block_oob_upper = False
                    if const_expr(self.use_block_sparsity):
                        m_block, _ = get_m_block_from_iter_bwd(
                            iter_idx,
                            curr_q_cnt,
                            curr_q_idx,
                            curr_full_cnt,
                            curr_full_idx,
                            q_subtile_factor=self.q_subtile_factor,
                            m_block_max=m_block_max,
                        )
                        m_block_oob_upper = m_block >= m_block_max
                    # semaphore acquire, before waiting for the MMA's dQ tile. On main the acquire
                    # followed consumer_release, so the MMA warp could start the next dQ MMA during
                    # the poll; now the poll overlaps the current dQ MMA instead, which measured
                    # faster. This m_block's adds are only issued below, after the acquire.
                    if const_expr(self.deterministic):
                        if not m_block_oob_upper:
                            lock_value = self._dq_semaphore_lock_value(
                                iter_idx,
                                curr_q_cnt,
                                curr_dq_write_order,
                                curr_dq_write_order_full,
                                blocksparse_tensors,
                                block_info,
                                seqlen,
                                m_block,
                                work_n,
                            )
                            barrier.wait_eq(
                                mdQ_semaphore_cur[(m_block, None)].iterator,
                                tidx,
                                cta_rank_in_cluster,
                                lock_value,
                            )
                    pipeline_dQ.consumer_wait(dQ_consumer_state)
                    # TMEM -> RMEM
                    tdQrdQ_t2r = cute.make_rmem_tensor(tdQrdQ_t2r_shape, Float32)
                    cute.copy(thr_copy_t2r, tdQtdQ_t2r, tdQrdQ_t2r)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipeline_dQ.consumer_release(dQ_consumer_state)
                    dQ_consumer_state.advance()

                    if m_block_max > 0:
                        m_block = cutlass.min(m_block, m_block_max - 1)
                    gdQaccum_cur = gdQaccum[None, None, m_block]

                    tdQrdQ_shape = (
                        self.dQ_reduce_ncol,
                        self.tile_hdim // self.cta_group_size // self.dQ_reduce_ncol,
                    )
                    tdQrdQ = cute.make_tensor(tdQrdQ_t2r.iterator, tdQrdQ_shape)

                    for stage in cutlass.range_constexpr(cute.size(tdQrdQ, mode=[1])):
                        smem_idx = dQ_tma_store_producer_state.index
                        tdQsdQ_r2s = tdQsdQ[None, None, smem_idx]
                        tdQrdQ_r2s = cute.make_tensor(
                            tdQrdQ[None, stage].iterator, tdQsdQ_r2s.shape
                        )
                        cute.copy(thr_copy_dQaccum_r2s, tdQrdQ_r2s, tdQsdQ_r2s)
                        # Fence and barrier to make sure shared memory store is visible to TMA store
                        cute.arch.fence_view_async_shared()
                        self.reduce_sync_barrier.arrive_and_wait()
                        # Copy from shared memory to global memory
                        if is_tma_warp and not m_block_oob_upper:
                            with cute.arch.elect_one():
                                copy_utils.cpasync_reduce_bulk_add_f32(
                                    sdQaccum[None, smem_idx].iterator,
                                    gdQaccum_cur[None, stage + stage_offset].iterator,
                                    self.tma_copy_bytes["dQ"] // 1,
                                )
                            cute.arch.cp_async_bulk_commit_group()
                            cute.arch.cp_async_bulk_wait_group(
                                self.sdQaccum_stage - 1, read=read_flag
                            )
                        elif is_tma_warp:
                            # Drain pending TMA stores so SMEM buffers are safe to reuse
                            cute.arch.cp_async_bulk_wait_group(0, read=read_flag)
                        self.reduce_sync_barrier.arrive_and_wait()
                        dQ_tma_store_producer_state.advance()

                        if const_expr(
                            self.deterministic and stage == 0 and delay_semaphore_release
                        ):
                            if not release_now and m_block > m_block_min:
                                barrier.arrive_inc_async(
                                    mdQ_semaphore_cur[(m_block - 1, None)].iterator,
                                    tidx,
                                    cta_rank_in_cluster,
                                    1,
                                )

                    # With more than one staging stage the tile's newest bulk adds are still in
                    # flight here (each stage only waits for the older groups). Drain them once
                    # when something below needs them complete: the deterministic release of this
                    # m_block (the next CTA in order must find the adds performed, which the
                    # deterministic read_flag = False waits for) and the exchange-buffer alias
                    # handshake (the peer's dS exchange reuses sdQaccum once its reads are done).
                    if const_expr(
                        self.sdQaccum_stage > 1
                        and (self.deterministic or dQaccum_empty_mbar_ptr is not None)
                    ):
                        if const_expr(dQaccum_empty_mbar_ptr is not None) or release_now:
                            if is_tma_warp and not m_block_oob_upper:
                                cute.arch.cp_async_bulk_wait_group(0, read=read_flag)
                            self.reduce_sync_barrier.arrive_and_wait()
                    if const_expr(dQaccum_empty_mbar_ptr is not None):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(dQaccum_empty_mbar_ptr)

                    # semaphore release: red.async.release.gpu, every release of an m_block's adds
                    # in this role follows their wait_group + barrier, see barrier.arrive_inc_async.
                    if const_expr(self.deterministic):
                        if release_now and not m_block_oob_upper:
                            barrier.arrive_inc_async(
                                mdQ_semaphore_cur[m_block, None].iterator,
                                tidx,
                                cta_rank_in_cluster,
                                dq_sem_release_inc,
                            )

                if process_tile:
                    if is_tma_warp:
                        cute.arch.cp_async_bulk_wait_group(0, read=read_flag)
                    self.reduce_sync_barrier.arrive_and_wait()
                    # final semaphore release
                    if const_expr(self.deterministic and delay_semaphore_release):
                        if not release_now:
                            barrier.arrive_inc_async(
                                mdQ_semaphore_cur[(m_block_max - 1, None)].iterator,
                                tidx,
                                cta_rank_in_cluster,
                                1,
                            )

                if const_expr(
                    self.deterministic
                    and not self.spt
                    and not self.use_block_sparsity
                    and block_info.window_size_left is not None
                ):
                    m_block_global_max = cute.ceil_div(seqlen.seqlen_q, self.tile_m)
                    for m_block in cutlass.range(m_block_max, m_block_global_max, unroll=1):
                        barrier.arrive_inc(
                            mdQ_semaphore_cur[(m_block, None)].iterator,
                            tidx,
                            cta_rank_in_cluster,
                            1,
                        )

            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

        if const_expr(not self.deterministic):
            cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def epilogue_dKV(
        self,
        tidx: Int32,
        warp_idx: Int32,
        batch_idx: Int32,
        head_idx: Int32,
        work_n: Int32,
        kv_block: Int32,
        seqlen,
        thr_mma_dV: cute.ThrMma,
        thr_mma_dK: cute.ThrMma,
        tdVtdV: cute.Tensor,
        tdKtdK: cute.Tensor,
        mdV: cute.Tensor,
        mdK: cute.Tensor,
        pipeline_dKV: PipelineAsync,
        consumer_state_dKV: cutlass.pipeline.PipelineState,
        softmax_scale: Float32,
    ):
        wg_idx = (
            cute.arch.thread_idx()[0] % (cute.arch.WARP_SIZE * len(self.compute_warp_ids))
        ) // 128
        num_wg = cute.arch.WARP_SIZE * len(self.compute_warp_ids) // 128

        # On this path the scheduler head is the KV head.
        assert self.kv_group == 1 or self.head_loop, "direct dK/dV store: one tile per KV head"
        mdV_cur = seqlen.offset_batch_K(mdV, batch_idx, dim=3)[None, None, head_idx]
        mdK_cur = seqlen.offset_batch_K(mdK, batch_idx, dim=3)[None, None, head_idx]

        # The gmem store below has no head-dim OOB protection from TMA, so when head_dim is
        # not a multiple of the tile we predicate each 128-bit store vector (8 bf16 columns).
        # The store's predicate granularity is one tmem-load repetition, so shrink the
        # repetition to 8 columns for that case; otherwise the widest chunk (<= 16) that still
        # gives every warpgroup a whole number of chunks of the lane's columns (hdim, or hdim / 2
        # with the M=64 layout).
        lane_cols_div = 2 if const_expr(self.acc_m64) else 1
        rep_dV = (
            8
            if const_expr(self.check_hdim_v_oob)
            else math.gcd(16, self.tile_hdimv // lane_cols_div // num_wg)
        )
        rep_dK = (
            8
            if const_expr(self.check_hdim_oob)
            else math.gcd(16, self.tile_hdim // lane_cols_div // num_wg)
        )
        tmem_load_atom_dV = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(rep_dV)), Float32
        )
        tmem_load_atom_dK = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(rep_dK)), Float32
        )
        # dV
        pipeline_dKV.consumer_wait(consumer_state_dKV)

        tiled_tmem_ld_dV = tcgen05.make_tmem_copy(tmem_load_atom_dV, tdVtdV)
        thr_tmem_ld_dV = tiled_tmem_ld_dV.get_slice(tidx)

        tdVtdV_t2r_p = thr_tmem_ld_dV.partition_S(tdVtdV)
        tdVtdV_t2r = self.split_wg(tdVtdV_t2r_p, wg_idx, num_wg)

        cdV = cute.make_identity_tensor((self.mma_tiler_pdo[0], self.mma_tiler_pdo[1]))
        tdVcdV = thr_mma_dV.partition_C(cdV)
        tdVcdV_tensor = cute.make_tensor(tdVcdV.iterator, tdVcdV.layout)

        tdVcdV_t2r_p = thr_tmem_ld_dV.partition_D(tdVcdV_tensor)
        tdVcdV_t2r = self.split_wg(tdVcdV_t2r_p, wg_idx, num_wg)
        tdVrdV_t2r = cute.make_rmem_tensor(tdVcdV_t2r.shape, Float32)

        cute.copy(thr_tmem_ld_dV, tdVtdV_t2r, tdVrdV_t2r)
        cute.arch.fence_view_async_tmem_load()

        universal_copy_bits = 128
        atom_universal_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dv_dtype,
            num_bits_per_copy=universal_copy_bits,
        )
        tiled_gmem_store_dV = cute.make_tiled_copy(
            atom_universal_copy,
            layout_tv=tiled_tmem_ld_dV.layout_dst_tv_tiled,
            tiler_mn=tiled_tmem_ld_dV.tiler_mn,
        )

        tdVrdV_r2s = cute.make_rmem_tensor(tdVrdV_t2r.shape, self.dv_dtype)
        for i in cutlass.range_constexpr(cute.size(tdVrdV_t2r, mode=[1])):
            dV_vec = tdVrdV_t2r[(None, i, 0, 0)].load()
            tdVrdV_r2s[(None, i, 0, 0)].store(dV_vec.to(self.dv_dtype))

        gdV = cute.local_tile(mdV_cur, (self.mma_tiler_pdo[0], self.tile_hdimv), (None, 0))
        gdV_tile = gdV[None, None, work_n]  # partition_C selects this CTA's rows

        tdVgdV = thr_mma_dV.partition_C(gdV_tile)
        tdVgdV_r2g_p = thr_tmem_ld_dV.partition_D(tdVgdV)
        tdVgdV_r2g = self.split_wg(tdVgdV_r2g_p, wg_idx, num_wg)

        tdVpdV = None
        if const_expr(self.check_hdim_v_oob):
            tdVpdV = self.predicate_hdim(tdVcdV_t2r, self.head_dim_v)
        # The thread's row from its partition coordinates (per-CTA row = cluster row mod
        # tile_n); with the M=64 accumulator layout it is not the thread index.
        row_dV = tdVcdV_t2r[0][0] % self.tile_n
        if row_dV < seqlen.seqlen_k - self.tile_n * kv_block:
            cute.copy(tiled_gmem_store_dV, tdVrdV_r2s, tdVgdV_r2g, pred=tdVpdV)

        cute.arch.sync_warp()
        with cute.arch.elect_one():
            pipeline_dKV.consumer_release(consumer_state_dKV)
        consumer_state_dKV.advance()

        # dK
        pipeline_dKV.consumer_wait(consumer_state_dKV)

        tiled_tmem_ld_dK = tcgen05.make_tmem_copy(tmem_load_atom_dK, tdKtdK)
        thr_tmem_ld_dK = tiled_tmem_ld_dK.get_slice(tidx)

        tdKtdK_t2r_p = thr_tmem_ld_dK.partition_S(tdKtdK)
        tdKtdK_t2r = self.split_wg(tdKtdK_t2r_p, wg_idx, num_wg)

        cdK = cute.make_identity_tensor((self.mma_tiler_dsq[0], self.mma_tiler_dsq[1]))
        tdKcdK = thr_mma_dK.partition_C(cdK)
        tdKcdK_tensor = cute.make_tensor(tdKcdK.iterator, tdKcdK.layout)

        tdKcdK_t2r_p = thr_tmem_ld_dK.partition_D(tdKcdK_tensor)
        tdKcdK_t2r = self.split_wg(tdKcdK_t2r_p, wg_idx, num_wg)
        tdKrdK_t2r = cute.make_rmem_tensor(tdKcdK_t2r.shape, Float32)

        cute.copy(tiled_tmem_ld_dK, tdKtdK_t2r, tdKrdK_t2r)
        cute.arch.fence_view_async_tmem_load()

        universal_copy_bits = 128
        atom_universal_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dk_dtype,
            num_bits_per_copy=universal_copy_bits,
        )

        tiled_gmem_store_dK = cute.make_tiled_copy(
            atom_universal_copy,
            layout_tv=tiled_tmem_ld_dK.layout_dst_tv_tiled,
            tiler_mn=tiled_tmem_ld_dK.tiler_mn,
        )

        tdKrdK_r2s = cute.make_rmem_tensor(tdKrdK_t2r.shape, self.dk_dtype)

        for i in cutlass.range_constexpr(cute.size(tdKrdK_t2r, mode=[1])):
            dK_vec = tdKrdK_t2r[(None, i, 0, 0)].load() * softmax_scale
            tdKrdK_r2s[(None, i, 0, 0)].store(dK_vec.to(self.dk_dtype))

        gdK = cute.local_tile(mdK_cur, (self.mma_tiler_dsq[0], self.tile_hdim), (None, 0))
        gdK_tile = gdK[None, None, work_n]

        tdKgdK = thr_mma_dK.partition_C(gdK_tile)
        tdKgdK_r2g_p = thr_tmem_ld_dK.partition_D(tdKgdK)
        tdKgdK_r2g = self.split_wg(tdKgdK_r2g_p, wg_idx, num_wg)

        tdKpdK = None
        if const_expr(self.check_hdim_oob):
            tdKpdK = self.predicate_hdim(tdKcdK_t2r, self.head_dim)
        row_dK = tdKcdK_t2r[0][0] % self.tile_n
        if row_dK < seqlen.seqlen_k - self.tile_n * kv_block:
            cute.copy(tiled_gmem_store_dK, tdKrdK_r2s, tdKgdK_r2g, pred=tdKpdK)

        cute.arch.sync_warp()
        with cute.arch.elect_one():
            pipeline_dKV.consumer_release(consumer_state_dKV)
        return consumer_state_dKV

    @cute.jit
    def predicate_hdim(self, tcoord: cute.Tensor, limit: cutlass.Constexpr[int]) -> cute.Tensor:
        """Per-store-vector head-dim predicate for the non-TMA dK/dV epilogue store.

        ``tcoord`` is the (tile_n, hdim) identity tensor partitioned like the register data,
        shape ((rep, 1), chunks, 1, 1) with one contiguous ``rep``-wide column chunk per copy
        vector; the predicate drops the vector mode and marks each chunk whose first column
        is inside ``limit``. Valid because ``limit`` is a multiple of ``rep``.
        """
        tpred = cute.make_rmem_tensor(
            cute.make_layout((1, cute.size(tcoord, mode=[1]), 1, 1)), cutlass.Boolean
        )
        for i in cutlass.range_constexpr(cute.size(tcoord, mode=[1])):
            tpred[0, i, 0, 0] = tcoord[0, i, 0, 0][1] < limit
        return tpred

    @cute.jit
    def epilogue_dK_or_dV_tma_m64(
        self,
        tidx: Int32,
        batch_idx: Int32,
        head_idx: Int32,
        kv_head: Int32,
        kv_block: Int32,
        seqlen,
        thr_mma: cute.ThrMma,
        tdKVtdKV: cute.Tensor,
        mdKV: cute.Tensor,
        sdKV: cute.Tensor,
        tma_atom_dKV: cute.CopyAtom,
        pipeline_dKV: PipelineAsync,
        consumer_state_dKV: cutlass.pipeline.PipelineState,
        scale: Optional[Float32],
        mdKV_semaphore: Optional[cute.Tensor],
        K_or_V: cutlass.Constexpr[str],
    ) -> cutlass.pipeline.PipelineState:
        """dK / dV epilogue for NOTE [M=64 accumulator layout].

        Every thread owns (row, column-chunk) pieces of the (tile_n, hdim) accumulator and a
        warpgroup's columns are not contiguous, so the whole CTA stages the tile in SMEM through
        the layout-aware TMEM -> RMEM -> SMEM copies and one warp issues the TMA stores, one per
        (tile_n, epi) stage. The staging buffer's column and stage modes regroup into the
        (tile_n, hdim) tile view, keeping its strides and swizzle.
        """
        tile_hdim = self.tile_hdim if const_expr(K_or_V == "K") else self.tile_hdimv
        dtype = self.dk_dtype if const_expr(K_or_V == "K") else self.dv_dtype
        epi_tile = self.sdK_epi_tile if const_expr(K_or_V == "K") else self.sdV_epi_tile
        num_compute_threads = cute.arch.WARP_SIZE * len(self.compute_warp_ids)
        wg_idx = (cute.arch.thread_idx()[0] % num_compute_threads) // 128
        num_wg = num_compute_threads // 128
        leader_warp = (cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4) == 0
        deterministic_KV = self.deterministic and self.dKV_postprocess
        if const_expr(deterministic_KV):
            assert mdKV_semaphore is not None
            # One flag per KV tile (slot 0): the whole CTA accumulates as one unit here.
            mdKV_semaphore_cur = mdKV_semaphore[kv_block, None, kv_head, batch_idx]

        if const_expr(not self.dKV_postprocess):
            num_epi_stages = tile_hdim // epi_tile[1]
            assert cute.size(sdKV, mode=[2]) == num_epi_stages, "staging buffer must hold the tile"
            assert not seqlen.has_cu_seqlens_k, "varlen uses non tma store path"
            mdKV_cur = mdKV[None, None, kv_head, batch_idx]  # (seqlen, hdim)
            gdKV_p = cute.local_tile(mdKV_cur, (self.tile_n, tile_hdim), (kv_block, 0))
            gdKV_epi = cute.local_tile(gdKV_p, epi_tile, (0, None))  # (tile_n, 64, hdim / 64)
            tdKVsdKV, tdKVgdKV = cpasync.tma_partition(
                tma_atom_dKV,
                0,  # no multicast
                cute.make_layout(1),
                cute.group_modes(sdKV, 0, 2),
                cute.group_modes(gdKV_epi, 0, 2),
            )  # (TMA, EPI_STAGE) and (TMA, EPI_STAGE)
        else:
            # GQA: fp32 accumulate into the flat (tile_n * hdim) tile of the dK/dV accumulate
            # buffer in the order the postprocess reads it (self.dKVaccum_order). The fp32
            # staging buffer holds half the tile, so the tile goes out as its two row halves,
            # which the order has to store as one block each, laid out like a half-height tile
            rows_per_half = self.tile_n // 2
            half_elems = rows_per_half * tile_hdim
            half_bytes = half_elems * Float32.width // 8
            assert cute.size_in_bytes(dtype, sdKV) >= half_bytes, "fp32 staging too small"
            # (_check_accum_tile_orders holds the order to that.)
            tile_layout = accum_tile_layout(self.dKVaccum_order, self.tile_n, tile_hdim)
            half_layout = accum_tile_layout(self.dKVaccum_order, rows_per_half, tile_hdim)
            if const_expr(not seqlen.has_cu_seqlens_k):
                mdKV_cur = mdKV[None, kv_head, batch_idx]  # (seqlen * hdim)
            else:
                mdKV_cur = cute.domain_offset(
                    (seqlen.padded_offset_k * tile_hdim,), mdKV[None, kv_head]
                )
            gdKV_flat = cute.local_tile(mdKV_cur, (self.tile_n * tile_hdim,), (kv_block,))
            gdKV_tile = cute.make_tensor(gdKV_flat.iterator, tile_layout)  # (tile_n, hdim)
            sdKV_half = cute.make_tensor(
                cute.recast_ptr(sdKV.iterator, dtype=Float32), half_layout
            )  # (rows_per_half, hdim)

        pipeline_dKV.consumer_wait(consumer_state_dKV)

        # TMEM -> RMEM (NOTE [M=64 accumulator layout]): a lane holds hdim / 2 columns of the
        # gradient and the two warpgroups split them, so a thread loads the widest chunk
        # (<= 32 columns) that leaves every warpgroup a whole number of chunks: one 32-column
        # chunk for hdim 128, one 16-column chunk for hdim 64. Narrower chunks come out of the
        # TMEM partition as a nested chunk mode that does not split evenly, so hdim must be a
        # multiple of 64 here (the interface keeps other head dims on the 128-row tile).
        assert (tile_hdim // 2 // num_wg) % 16 == 0, (
            "the M=64 dK/dV epilogue needs a head dim that is a multiple of 64"
        )
        rep = math.gcd(32, tile_hdim // 2 // num_wg)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(rep)), Float32
        )
        thr_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tdKVtdKV).get_slice(tidx % 128)
        tdKVtdKV_t2r = self.split_wg(thr_copy_t2r.partition_S(tdKVtdKV), wg_idx, num_wg)
        cdKV = cute.make_identity_tensor((self.cluster_tile_n, tile_hdim))
        tdKVcdKV = thr_mma.partition_C(cdKV)
        tdKVcdKV_t2r = self.split_wg(thr_copy_t2r.partition_D(tdKVcdKV), wg_idx, num_wg)
        tdKVrdKV_t2r = cute.make_rmem_tensor(tdKVcdKV_t2r.shape, Float32)
        cute.copy(thr_copy_t2r, tdKVtdKV_t2r, tdKVrdKV_t2r)
        cute.arch.fence_view_async_tmem_load()

        if const_expr(scale is not None):
            for i in cutlass.range(cute.size(tdKVrdKV_t2r.shape) // 2, unroll_full=True):
                tdKVrdKV_t2r[2 * i], tdKVrdKV_t2r[2 * i + 1] = cute.arch.mul_packed_f32x2(
                    (tdKVrdKV_t2r[2 * i], tdKVrdKV_t2r[2 * i + 1]), (scale, scale)
                )
        tdKVrdKV = cute.make_rmem_tensor(tdKVrdKV_t2r.shape, dtype)
        tdKVrdKV.store(tdKVrdKV_t2r.load().to(dtype))

        if const_expr(not self.dKV_postprocess):
            # RMEM -> SMEM through the (tile_n, hdim) view of the staging buffer: stage s holds
            # columns [s * epi, (s + 1) * epi), so regrouping the column and stage modes of
            # sdKV gives the tile view with the buffer's own strides and swizzle. Rank 3 like
            # the TMEM fragment, so the layout-aware r2s tiled copy can partition it.
            copy_atom_r2s = sm100_utils_basic.get_smem_store_op(
                LayoutEnum.ROW_MAJOR, dtype, Float32, thr_copy_t2r
            )
            thr_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, thr_copy_t2r).get_slice(tidx % 128)
            sdKV_full = cute.make_tensor(
                sdKV.iterator,
                cute.make_layout(
                    ((sdKV.shape[0], (sdKV.shape[1], sdKV.shape[2])), 1, 1),
                    stride=((sdKV.stride[0], (sdKV.stride[1], sdKV.stride[2])), 0, 0),
                ),
            )
            tRS_sdKV = self.split_wg(thr_copy_r2s.partition_D(sdKV_full), wg_idx, num_wg)
            for chunk in cutlass.range_constexpr(cute.size(tRS_sdKV, mode=[1])):
                cute.autovec_copy(tdKVrdKV[None, chunk, 0, 0], tRS_sdKV[None, chunk, 0, 0])
            cute.arch.fence_view_async_shared()
            self.compute_sync_barrier.arrive_and_wait()

            # SMEM -> GMEM: one warp issues every epilogue stage, then waits for the reads
            if wg_idx == 0 and leader_warp:
                for epi_stage in cutlass.range_constexpr(num_epi_stages):
                    cute.copy(tma_atom_dKV, tdKVsdKV[None, epi_stage], tdKVgdKV[None, epi_stage])
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            # The staging buffer is reused by the next tile / the other gradient
            self.compute_sync_barrier.arrive_and_wait()
        else:
            # Each thread owns column chunks of one row: (row, col0) per chunk from the
            # partition coordinates.
            row = tdKVcdKV_t2r[0][0] % self.tile_n
            num_chunks = cute.size(tdKVcdKV_t2r, mode=[1])
            chunk_cols = cute.size(tdKVrdKV, mode=[0])
            # One thread of the whole CTA drives the semaphore (tidx is warpgroup-local).
            tidx_cta = cute.arch.thread_idx()[0] % num_compute_threads
            if const_expr(deterministic_KV):
                # Q heads of a KV head accumulate in order: wait for the previous head's adds.
                barrier.wait_eq(
                    mdKV_semaphore_cur.iterator,
                    tidx_cta,
                    0,
                    bwd_kv_group_pos(head_idx, kv_group=self.kv_group),
                )
                self.compute_sync_barrier.arrive_and_wait()
            for half in cutlass.range_constexpr(2):
                if row // rows_per_half == half:
                    for chunk in cutlass.range_constexpr(num_chunks):
                        col0 = tdKVcdKV_t2r[(0, chunk, 0, 0)][1]
                        # this thread's chunk of the staging half: the chunk_cols columns of
                        # row (row - half * rows_per_half) starting at col0
                        row_view = cute.domain_offset((row - half * rows_per_half, col0), sdKV_half)
                        dst = cute.local_tile(row_view[0, None], (chunk_cols,), (0,))
                        cute.autovec_copy(tdKVrdKV[None, chunk, 0, 0], dst)
                cute.arch.fence_view_async_shared()
                self.compute_sync_barrier.arrive_and_wait()
                if wg_idx == 0 and leader_warp:
                    gdKV_half = cute.local_tile(gdKV_tile, (rows_per_half, tile_hdim), (half, 0))
                    with cute.arch.elect_one():
                        copy_utils.cpasync_reduce_bulk_add_f32(
                            sdKV_half.iterator, gdKV_half.iterator, half_bytes
                        )
                    cute.arch.cp_async_bulk_commit_group()
                    # Deterministic: the adds must have landed before the next head is released.
                    cute.arch.cp_async_bulk_wait_group(0, read=not deterministic_KV)
                self.compute_sync_barrier.arrive_and_wait()
            if const_expr(deterministic_KV):
                barrier.arrive_inc(mdKV_semaphore_cur.iterator, tidx_cta, 0, 1)

        cute.arch.sync_warp()
        with cute.arch.elect_one():
            pipeline_dKV.consumer_release(consumer_state_dKV)
        consumer_state_dKV.advance()
        return consumer_state_dKV

    @cute.jit
    def epilogue_dK_or_dV_tma(
        self,
        tidx: Int32,
        batch_idx: Int32,
        head_idx: Int32,
        kv_head: Int32,
        kv_block: Int32,
        seqlen,
        thr_mma: cute.ThrMma,
        tdKVtdKV: cute.Tensor,
        mdKV: cute.Tensor,
        sdKV: cute.Tensor,
        tma_atom_dKV: cute.CopyAtom,
        thr_copy_r2s_dKV: cute.TiledCopy,
        pipeline_dKV: PipelineAsync,
        consumer_state_dKV: cutlass.pipeline.PipelineState,
        scale: Optional[Float32],
        barrier_id: Int32,
        mdKV_semaphore: Optional[cute.Tensor],
        K_or_V: cutlass.Constexpr[str],
    ) -> cutlass.pipeline.PipelineState:
        assert K_or_V in ("K", "V")
        if const_expr(self.acc_m64):
            return self.epilogue_dK_or_dV_tma_m64(
                tidx,
                batch_idx,
                head_idx,
                kv_head,
                kv_block,
                seqlen,
                thr_mma,
                tdKVtdKV,
                mdKV,
                sdKV,
                tma_atom_dKV,
                pipeline_dKV,
                consumer_state_dKV,
                scale,
                mdKV_semaphore,
                K_or_V,
            )
        tile_hdim = self.tile_hdim if const_expr(K_or_V == "K") else self.tile_hdimv
        dtype = self.dk_dtype if const_expr(K_or_V == "K") else self.dv_dtype
        epi_tile = self.sdK_epi_tile if const_expr(K_or_V == "K") else self.sdV_epi_tile
        flat_epi_tile = (
            self.sdK_flat_epi_tile if const_expr(K_or_V == "K") else self.sdV_flat_epi_tile
        )
        num_compute_threads = cute.arch.WARP_SIZE * len(self.compute_warp_ids)
        wg_idx = (cute.arch.thread_idx()[0] % num_compute_threads) // 128
        num_wg = num_compute_threads // 128
        leader_warp = (cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4) == 0

        if const_expr(not self.dKV_postprocess):
            sdKV = sdKV[None, None, wg_idx]  # (tile_n, 64) for bf16
        else:
            sdKV = sdKV[None, wg_idx]
            assert cute.size(sdKV) == flat_epi_tile, (
                "dK/dV accumulation must stage exactly one destination tile per warpgroup"
            )

        # (8, tile_n / 128, 64 / 8) = (8, 1, 8) or (4, tile_n * 32 / (128 * 4)) = (4, 8)
        tdKVsdKV_r2s = thr_copy_r2s_dKV.partition_D(sdKV)

        if const_expr(not self.dKV_postprocess):
            assert not seqlen.has_cu_seqlens_k, "varlen uses non tma store path"
            mdKV_cur = mdKV[None, None, kv_head, batch_idx]  # (seqlen, hdim)
            gdKV_p = cute.local_tile(
                mdKV_cur, (self.tile_n, tile_hdim), (kv_block, 0)
            )  # (tile_n, hdim) - per CTA
            gdKV = self.split_wg(gdKV_p, wg_idx, num_wg)  # (tile_n, hdim / 2)
            gdKV_epi = cute.local_tile(
                gdKV, epi_tile, (0, None)
            )  # (tile_n, 64, epi_stage = (hdim / 2) / 64)
        else:
            # n_block_group = kv_block // self.cta_group_size
            if const_expr(not seqlen.has_cu_seqlens_k):
                mdKV_cur = mdKV[None, kv_head, batch_idx]  # (seqlen * hdim)
            else:
                mdKV_cur = cute.domain_offset(
                    (seqlen.padded_offset_k * tile_hdim,), mdKV[None, kv_head]
                )
            gdKV_p = cute.local_tile(
                mdKV_cur, (self.tile_n * tile_hdim,), (kv_block,)
            )  # (tile_n * hdim)
            gdKV = cute.logical_divide(gdKV_p, (self.tile_n * tile_hdim // num_wg,))[
                ((None, wg_idx),)
            ]  # (tile_n * hdim / 2)
            gdKV_epi = cute.flat_divide(
                gdKV, (flat_epi_tile,)
            )  # (tile_n * hdim / 2 / epi_stage, epi_stage)

        deterministic_KV = self.deterministic and self.dKV_postprocess
        if const_expr(deterministic_KV):
            assert mdKV_semaphore is not None
            mdKV_semaphore_cur = mdKV_semaphore[kv_block, None, kv_head, batch_idx]

        if const_expr(not self.dKV_postprocess):
            tdKVsdKV, tdKVgdKV = cpasync.tma_partition(
                tma_atom_dKV,
                0,  # no multicast
                cute.make_layout(1),
                cute.group_modes(sdKV, 0, 2),
                cute.group_modes(gdKV_epi, 0, 2),
            )  # (TMA) and (TMA, EPI_STAGE)
            assert len(tdKVsdKV.shape) == 1, "Wrong rank for SMEM fragment tdKVsdKV"
            assert len(tdKVgdKV.shape) == 2, "Wrong rank for GMEM fragment tdKVgdKV"
            num_epi_stages = cute.size(tdKVgdKV.shape[1])
            if const_expr(K_or_V == "K"):
                assert num_epi_stages == self.num_epi_stages, "Epi stage calculation is wrong (K)"
            else:
                assert num_epi_stages == self.num_epi_stages_v, "Epi stage calculation is wrong (V)"
        else:
            num_epi_stages = (
                self.num_epi_stages if const_expr(K_or_V == "K") else self.num_epi_stages_v
            )

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self._dkv_stage_ncol(tile_hdim))),
            Float32,
        )

        read_flag = const_expr(not deterministic_KV)

        pipeline_dKV.consumer_wait(consumer_state_dKV)

        # semaphore acquire
        if const_expr(deterministic_KV):
            barrier.wait_eq(
                mdKV_semaphore_cur.iterator,
                tidx,
                wg_idx,
                bwd_kv_group_pos(head_idx, kv_group=self.kv_group),
            )
            cute.arch.barrier(barrier_id=barrier_id + wg_idx, number_of_threads=128)

        for epi_stage in cutlass.range_constexpr(num_epi_stages):
            # TMEM -> RMEM -- setup
            thr_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tdKVtdKV).get_slice(tidx)
            tdKVtdKV_t2r_p = thr_copy_t2r.partition_S(tdKVtdKV)
            tdKVtdKV_t2r = self.split_wg(tdKVtdKV_t2r_p, wg_idx, num_wg)[None, None, 0, 0]
            if const_expr(num_epi_stages > 1):
                tdKVtdKV_t2r = tdKVtdKV_t2r[None, epi_stage]

            cdKV = cute.make_identity_tensor((self.cluster_tile_n, tile_hdim))
            tdKVcdKV = thr_mma.partition_C(cdKV)
            tdKVcdKV_t2r_p = thr_copy_t2r.partition_D(tdKVcdKV)
            tdKVcdKV_t2r = self.split_wg(tdKVcdKV_t2r_p, wg_idx, num_wg)[None, None, 0, 0]
            if const_expr(num_epi_stages > 1):
                tdKVcdKV_t2r = tdKVcdKV_t2r[None, epi_stage]

            tdKVrdKV_t2r = cute.make_rmem_tensor(tdKVcdKV_t2r.shape, Float32)

            assert cute.size(tdKVrdKV_t2r) == cute.size(tdKVtdKV_t2r) // cute.arch.WARP_SIZE, (
                "RMEM<->TMEM fragment size mismatch"
            )

            # TMEM -> RMEM -- copy and fence
            cute.copy(thr_copy_t2r, tdKVtdKV_t2r, tdKVrdKV_t2r)
            cute.arch.fence_view_async_tmem_load()

            # RMEM -- scale and convert
            if const_expr(scale is not None):
                for i in cutlass.range(cute.size(tdKVrdKV_t2r.shape) // 2, unroll_full=True):
                    tdKVrdKV_t2r[2 * i], tdKVrdKV_t2r[2 * i + 1] = cute.arch.mul_packed_f32x2(
                        (tdKVrdKV_t2r[2 * i], tdKVrdKV_t2r[2 * i + 1]), (scale, scale)
                    )
            tdKVrdKV = cute.make_rmem_tensor(tdKVrdKV_t2r.shape, dtype)  # (32 columns)
            tdKVrdKV.store(tdKVrdKV_t2r.load().to(dtype))

            # RMEM -> SMEM -- copy, fence and barrier
            tdKVrdKV_r2s = cute.make_tensor(tdKVrdKV.iterator, tdKVsdKV_r2s.shape)
            cute.copy(thr_copy_r2s_dKV, tdKVrdKV_r2s, tdKVsdKV_r2s)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=barrier_id + wg_idx, number_of_threads=128)

            # SMEM -> GMEM
            if leader_warp:
                if const_expr(not self.dKV_postprocess):
                    cute.copy(tma_atom_dKV, tdKVsdKV, tdKVgdKV[None, epi_stage])
                else:
                    with cute.arch.elect_one():
                        copy_utils.cpasync_reduce_bulk_add_f32(
                            sdKV.iterator,
                            gdKV_epi[None, epi_stage].iterator,
                            flat_epi_tile * Float32.width // 8,
                        )
                if const_expr(epi_stage < num_epi_stages - 1):
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=read_flag)
                cute.arch.barrier_arrive(
                    barrier_id=barrier_id + wg_idx, number_of_threads=128 + cute.arch.WARP_SIZE
                )

            # Barrier since all warps need to wait for SMEM to be freed
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(
                barrier_id=barrier_id + wg_idx, number_of_threads=128 + cute.arch.WARP_SIZE
            )

        # semaphore release
        # NOTE: arrive_inc calls red_release which issues membar
        if const_expr(deterministic_KV):
            if leader_warp:
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=read_flag)
            cute.arch.barrier(barrier_id=barrier_id + wg_idx, number_of_threads=128)
            barrier.arrive_inc(mdKV_semaphore_cur.iterator, tidx, wg_idx, 1)

        cute.arch.sync_warp()
        with cute.arch.elect_one():
            pipeline_dKV.consumer_release(consumer_state_dKV)
        consumer_state_dKV.advance()
        return consumer_state_dKV
