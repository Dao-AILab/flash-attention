"""Deterministic partitioned-accumulator reduction for sparse MLA backward."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def _ld_global_fp32x4(
    gmem_ptr: cute.Pointer, *, loc=None, ip=None
) -> tuple[Float32, Float32, Float32, Float32]:
    ptr_i64 = gmem_ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([cutlass.cutlass_dsl.T.f32()] * 4),
        [ptr_i64],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return tuple(
        Float32(llvm.extractvalue(cutlass.cutlass_dsl.T.f32(), res, [i])) for i in range(4)
    )


@dsl_user_op
def _st_global_fp32x4(
    a: Float32, b: Float32, c: Float32, d: Float32, gmem_ptr: cute.Pointer, *, loc=None, ip=None
) -> None:
    ptr_i64 = gmem_ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [
            ptr_i64,
            Float32(a).ir_value(loc=loc, ip=ip),
            Float32(b).ir_value(loc=loc, ip=ip),
            Float32(c).ir_value(loc=loc, ip=ip),
            Float32(d).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class DeterministicAccumReduceKernel:
    """Sum ``part[0..C-1, :]`` in fixed worker order into ``out[:]`` using vectorized float4 loads.

    Both ``part`` (2D view ``(C, N)``) and ``out`` (1D view ``(N,)``) must be contiguous
    FP32 tensors with ``N % 4 == 0`` (satisfied by MLA ``hdim_v = 512`` and ``hdim = 64``).
    Uses 64-bit element offsets so ``C * N`` may exceed ``2**31``.
    """

    num_threads = 256

    def __init__(self, accumulate: bool = False):
        self.accumulate = accumulate

    @cute.jit
    def __call__(
        self,
        mPart: cute.Tensor,  # (C, N) contiguous fp32
        mOut: cute.Tensor,  # (N,) contiguous fp32
        stream: cuda.CUstream = None,
    ):
        num_vec4 = Int64(cute.size(mOut.shape[0])) // Int64(4)
        grid_x = Int32((num_vec4 + Int64(self.num_threads - 1)) // Int64(self.num_threads))
        if grid_x > Int32(0):
            self.kernel(mPart, mOut, num_vec4).launch(
                grid=[grid_x, 1, 1],
                block=[self.num_threads, 1, 1],
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        mPart: cute.Tensor,
        mOut: cute.Tensor,
        num_vec4: Int64,
    ):
        vec_idx = (
            Int64(cute.arch.block_idx()[0]) * Int64(self.num_threads)
            + Int64(cute.arch.thread_idx()[0])
        )
        if vec_idx < num_vec4:
            elem_off = vec_idx * Int64(4)
            slice_stride = Int64(mPart.stride[0])
            num_workers = mPart.shape[0]

            out_ptr = mOut.iterator + elem_off
            if const_expr(self.accumulate):
                a, b, c, d = _ld_global_fp32x4(out_ptr)
            else:
                a = Float32(0.0)
                b = Float32(0.0)
                c = Float32(0.0)
                d = Float32(0.0)

            base_ptr = mPart.iterator + elem_off
            for w in cutlass.range(num_workers, unroll=1):
                v0, v1, v2, v3 = _ld_global_fp32x4(base_ptr + Int64(w) * slice_stride)
                a = a + v0
                b = b + v1
                c = c + v2
                d = d + v3

            _st_global_fp32x4(a, b, c, d, out_ptr)


def choose_det_num_workers(
    num_tokens_per_batch: int,
    num_batches: int,
    bytes_per_slice: int,
    hw_workers: int,
    total_gpu_mem_bytes: int,
    max_workspace_bytes: int | None = None,
) -> int:
    """Deterministic worker count per batch bounded by hardware parallelism and memory cap.

    Depends strictly on static device properties and tensor shapes (never dynamic free memory)
    so the reduction tree and bit pattern are invariant across runs.
    """
    if num_tokens_per_batch <= 1 or hw_workers <= 1 or bytes_per_slice <= 0:
        return 1
    cap = (
        max_workspace_bytes
        if max_workspace_bytes is not None
        else min(16 * (1024**3), max(1024**3, total_gpu_mem_bytes // 8))
    )
    # Distribute hardware workers across batches so B > 1 doesn't multiply workspace memory.
    workers_for_hw = max(1, hw_workers // max(1, num_batches))
    workers_for_mem = max(1, cap // bytes_per_slice)
    return max(1, min(workers_for_hw, num_tokens_per_batch, workers_for_mem))


# Bit layout for packed per-key duplicate linked-list entries in SMEM:
# low 8 bits hold the canonical owner slot; bits [15:8] hold next_dup (sentinel == tile_keys).
DUP_OWNER_MASK = 255
DUP_NEXT_SHIFT = 8


@cute.jit
def build_smem_dup_chain(
    tidx: Int32,
    sIdx: cute.Tensor,
    sDupInfo: cute.Tensor,
    sHasDup: cute.Tensor,
    seqlen_k: Int32,
    barrier: pipeline.NamedBarrier,
    tile_keys: cutlass.Constexpr[int],
) -> Int32:
    """Build per-key duplicate linked list ``owner | (next_dup << DUP_NEXT_SHIFT)`` in SMEM.

    Requires ``tile_keys`` to be a positive multiple of 32 (< 255) and ``sHasDup`` to have
    ``tile_keys // 32`` Int32 slots so each participating warp writes its own slot
    with zero SMEM write-write races. Returns non-zero iff any valid key repeats.
    """
    assert const_expr(tile_keys > 0 and tile_keys % 32 == 0 and tile_keys < 255)
    num_flag_warps = tile_keys // 32
    if tidx < tile_keys:
        my_key = sIdx[tidx]
        owner = tidx
        next_dup = Int32(tile_keys)
        if (my_key >= Int32(0)) & (my_key < seqlen_k):
            for idx in cutlass.range(tile_keys, unroll=4):
                same = sIdx[idx] == my_key
                if same & (idx < tidx) & (owner == tidx):
                    owner = idx
                if same & (idx > tidx) & (next_dup == Int32(tile_keys)):
                    next_dup = idx
        sDupInfo[tidx] = owner | (next_dup << Int32(DUP_NEXT_SHIFT))
        dup_ballot = cute.arch.vote_ballot_sync(owner != tidx)
        if (tidx & Int32(31)) == Int32(0):
            sHasDup[tidx >> Int32(5)] = Int32(dup_ballot != Uint32(0))
    barrier.arrive_and_wait()
    cta_has_dup = Int32(0)
    for dw in cutlass.range_constexpr(num_flag_warps):
        cta_has_dup = cta_has_dup | sHasDup[dw]
    return cta_has_dup
