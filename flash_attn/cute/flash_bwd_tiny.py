"""Packed BF16 self-attention backward for documents of at most 32 tokens."""

import math
import operator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.nvgpu import warp

from flash_attn.cute import ampere_helpers, copy_utils, utils
from flash_attn.cute.compat import SmemAllocator


class FlashAttentionBackwardTiny:
    """One CTA per (document, head), including delta and all three gradient stores."""

    def __init__(self, causal: bool):
        self.causal = causal
        self.scale = 1.0 / math.sqrt(128)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        dout: cute.Tensor,
        lse: cute.Tensor,
        cu: cute.Tensor,
        dq: cute.Tensor,
        dk: cute.Tensor,
        dv: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(q, k, v, out, dout, lse, cu, dq, dk, dv).launch(
            grid=[q.shape[1], cu.shape[0] - 1, 1], block=[128, 1, 1], stream=stream
        )

    @cute.jit
    def _stage(self, src: cute.Tensor, dst: cute.Tensor, n: Int32, tid: Int32):
        # Zero-fill before MMA. Masking scores alone cannot isolate NaNs in adjacent docs.
        pred = cute.make_rmem_tensor(cute.make_layout(8, stride=0), cutlass.Boolean)
        for i in cutlass.range_constexpr(4):
            row = tid // 16 + i * 8
            pred[0] = row < n
            r = row if row < n else Int32(0)
            g = cute.tiled_divide(src[r, None], (8,))[None, tid % 16]
            s = cute.tiled_divide(dst[row, None], (8,))[None, tid % 16]
            copy_utils.copy(g, s, num_copy_elems=8, is_async=True, pred=pred)

    @cute.jit
    def _gemm(
        self,
        mma: cute.TiledMma,
        a: cute.Tensor,
        b: cute.Tensor,
        trans_a: cutlass.Constexpr[bool],
        trans_b: cutlass.Constexpr[bool],
    ):
        tid = cute.arch.thread_idx()[0]
        thr = mma.get_slice(tid)
        if const_expr(trans_a):
            a = cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 0]))
        if const_expr(trans_b):
            b = cute.make_tensor(b.iterator, cute.select(b.layout, mode=[1, 0]))
        atom_a = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=trans_a, num_matrices=4), BFloat16
        )
        atom_b = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=trans_b, num_matrices=4), BFloat16
        )
        ca = cute.make_tiled_copy_A(atom_a, mma).get_slice(tid)
        cb = cute.make_tiled_copy_B(atom_b, mma).get_slice(tid)
        shape = (a.shape[0], b.shape[0])
        acc = cute.make_rmem_tensor(thr.partition_shape_C(shape), Float32)
        acc.fill(0.0)
        ampere_helpers.gemm(
            mma,
            acc,
            utils.mma_make_fragment_A(a, thr),
            utils.mma_make_fragment_B(b, thr),
            ca.partition_S(a),
            cb.partition_S(b),
            ca,
            cb,
        )
        return acc, thr.partition_C(cute.make_identity_tensor(shape))

    @cute.jit
    def _project(
        self,
        mma: cute.TiledMma,
        a: cute.Tensor,
        b: cute.Tensor,
        dst: cute.Tensor,
        n: Int32,
        transpose: cutlass.Constexpr[bool],
        scale: cutlass.Constexpr[float],
    ):
        acc, coords = self._gemm(mma, a, b, transpose, True)
        for i in cutlass.range_constexpr(cute.size(acc)):
            row, col = coords[i]
            if row < n:
                dst[row, col] = BFloat16(acc[i] * scale)

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        dout: cute.Tensor,
        lse: cute.Tensor,
        cu: cute.Tensor,
        dq: cute.Tensor,
        dk: cute.Tensor,
        dv: cute.Tensor,
    ):
        head, doc, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        start = cu[doc]
        n = cu[doc + 1] - start
        if n > 0:
            # Eight padding elements keep ldmatrix accesses 16-byte aligned.
            smem = SmemAllocator()
            wide = cute.make_layout((32, 128), stride=(136, 1))
            square = cute.make_layout((32, 32), stride=(40, 1))
            sq, sk, sv, sdo = [
                smem.allocate_tensor(BFloat16, wide, byte_alignment=16) for _ in range(4)
            ]
            sp, ds = [smem.allocate_tensor(BFloat16, square, byte_alignment=16) for _ in range(2)]
            delta = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
            self._stage(cute.domain_offset((start, 0), q[None, head, None]), sq, n, tid)
            self._stage(cute.domain_offset((start, 0), k[None, head, None]), sk, n, tid)
            self._stage(cute.domain_offset((start, 0), v[None, head, None]), sv, n, tid)
            self._stage(cute.domain_offset((start, 0), dout[None, head, None]), sdo, n, tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Match the preprocessing kernel's order: 8 contiguous products per
            # lane followed by a 16-lane butterfly over the rounded output.
            for i in cutlass.range_constexpr(4):
                row = tid // 16 + 8 * i
                val = Float32(0.0)
                if row < n:
                    col = tid % 16 * 8
                    for j in cutlass.range_constexpr(8):
                        val += Float32(out[start + row, head, col + j]) * Float32(sdo[row, col + j])
                val = utils.warp_reduce(val, operator.add, width=16)
                if tid % 16 == 0:
                    delta[row] = val

            mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
                (2, 2, 1),
                permutation_mnk=(32, 32, 16),
            )
            scores, coords = self._gemm(mma, sq, sk, False, False)
            dp, _ = self._gemm(mma, sdo, sv, False, False)
            cute.arch.sync_threads()
            log2e = math.log2(math.e)
            for i in cutlass.range_constexpr(cute.size(scores)):
                row, col = coords[i]
                valid = (row < n) & (col < n)
                if const_expr(self.causal):
                    valid = valid & (row >= col)
                p = Float32(0.0)
                if valid:
                    x = scores[i] * (self.scale * log2e) - lse[head, start + row] * log2e
                    p = cute.math.exp2(x, fastmath=True)
                sp[row, col] = BFloat16(p)
                ds[row, col] = BFloat16(p * (dp[i] - delta[row]))
            cute.arch.sync_threads()
            self._project(
                mma,
                ds,
                sk,
                cute.domain_offset((start, 0), dq[None, head, None]),
                n,
                False,
                self.scale,
            )
            self._project(
                mma,
                ds,
                sq,
                cute.domain_offset((start, 0), dk[None, head, None]),
                n,
                True,
                self.scale,
            )
            self._project(
                mma, sp, sdo, cute.domain_offset((start, 0), dv[None, head, None]), n, True, 1.0
            )
