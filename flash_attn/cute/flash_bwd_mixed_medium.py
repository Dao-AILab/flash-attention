"""Fused deterministic BF16 MHA backward for mixed packs bounded by 384 rows."""

import math
import operator

import cuda.bindings.driver as cuda
import cutlass
from quack import copy_utils as quack_copy
from quack import layout_utils
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.nvgpu import warp, tcgen05
from cutlass._mlir.dialects import llvm
import cutlass.utils.blackwell_helpers as bw
from flash_attn.cute import blackwell_helpers as bh
from flash_attn.cute import ampere_helpers, copy_utils, utils
from flash_attn.cute.compat import SmemAllocator


class MixedMediumBackward:
    """One CTA per (head, document). Keep K/V and both partial gradients on chip."""

    rows = 64
    keys = 128
    scale = 1.0 / math.sqrt(128)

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
            grid=[k.shape[1], cu.shape[0] - 1, 1],
            block=[256, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def _stage(self, src: cute.Tensor, dst: cute.Tensor, n: Int32, tid: Int32):
        # Zero-fill before MMA. Masking scores alone cannot isolate NaNs in adjacent docs.
        pred = cute.make_rmem_tensor(cute.make_layout(8, stride=0), cutlass.Boolean)
        for i in cutlass.range_constexpr(4 * (dst.shape[0] // self.rows)):
            row = tid // 16 + i * (self.rows // 4)
            pred[0] = row < n
            r = row if row < n else Int32(0)
            g = cute.tiled_divide(src[r, None], (8,))[None, tid % 16]
            s = cute.tiled_divide(dst[row, None], (8,))[None, tid % 16]
            copy_utils.copy(g, s, num_copy_elems=8, is_async=True, pred=pred)

    @cute.jit
    def _gemm(self, mma: cute.TiledMma, a: cute.Tensor, b: cute.Tensor, tid: Int32):
        thr = mma.get_slice(tid)
        atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
        )
        ca = cute.make_tiled_copy_A(atom, mma).get_slice(tid)
        cb = cute.make_tiled_copy_B(atom, mma).get_slice(tid)
        acc = cute.make_rmem_tensor(thr.partition_shape_C((self.rows, self.keys)), Float32)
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
        return acc

    @cute.jit
    def _q_chunk(self, t: cute.Tensor, start: Int32, head: Int32):
        return cute.domain_offset((start, 0), t[None, head, None])

    @cute.jit
    def _mma(self):
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.rows // 16, 2, 1),
            permutation_mnk=(self.rows, min(32, self.rows), 16),
        )

    @cute.jit
    def _probabilities(
        self,
        q: cute.Tensor,
        out: cute.Tensor,
        dout: cute.Tensor,
        lse: cute.Tensor,
        head: Int32,
        start: Int32,
        n: Int32,
        tid: Int32,
        sq: cute.Tensor,
        sk: cute.Tensor,
        sv: cute.Tensor,
        sdo: cute.Tensor,
        sp: cute.Tensor,
        ds: cute.Tensor,
        delta: cute.Tensor,
        offset: Int32,
        key_offset: Int32,
    ):
        active = n - offset
        self._stage(self._q_chunk(q, start, head), sq, active, tid)
        cute.arch.cp_async_commit_group()
        self._stage(self._q_chunk(dout, start, head), sdo, active, tid)
        cute.arch.cp_async_commit_group()
        # The same lane consumes all eight BF16 values. Keep them in
        # registers instead of allocating another 17 KiB of shared memory.
        pref = cute.make_rmem_tensor((8, 4), BFloat16)
        for i in cutlass.range_constexpr(4):
            row = tid // 16 + (self.rows // 4) * i
            # Active CTAs have n > 0. Redirect inactive loads into this
            # document; the row < active predicate below discards the values.
            r = row if row < active else Int32(0)
            g = cute.tiled_divide(self._q_chunk(out, start, head)[r, None], (8,))[None, tid % 16]
            copy_utils.copy(g, pref[None, i], num_copy_elems=8)
        mma = self._mma()
        # K/V and Q must be ready for QK^T. dO can still be in flight.
        cute.arch.cp_async_wait_group(1)
        cute.arch.sync_threads()
        scores = self._gemm(mma, sq, sk, tid)
        # S and dP use the same warp MMA. Derive query rows from its
        # accumulator layout, not the thread index or a fixed fragment order.
        ids = cute.make_identity_tensor((self.rows, self.keys))
        xy = layout_utils.reshape_acc_to_mn(mma.get_slice(tid).partition_C(ids))
        lse_rows = cute.make_rmem_tensor((cute.size(xy, mode=[0]),), Float32)
        for r in cutlass.range_constexpr(cute.size(lse_rows)):
            qrow = xy[r, 0][0]
            # Active CTAs have n > 0. Never prefetch from the next document.
            safe = qrow if qrow < active else Int32(0)
            lse_rows[r] = lse[head, start + safe]
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # Match the preprocessing kernel's order: 8 contiguous products per
        # lane followed by a 16-lane butterfly over the rounded output.
        for i in cutlass.range_constexpr(4):
            row = tid // 16 + (self.rows // 4) * i
            val = Float32(0.0)
            if row < active:
                col = tid % 16 * 8
                for j in cutlass.range_constexpr(8):
                    val += Float32(pref[j, i]) * Float32(sdo[row, col + j])
            val = utils.warp_reduce(val, operator.add, width=16)
            if tid % 16 == 0:
                delta[row] = val

        dp = self._gemm(mma, sdo, sv, tid)
        cute.arch.sync_threads()
        log2e = math.log2(math.e)
        scores_mn = layout_utils.reshape_acc_to_mn(scores)
        dp_mn = layout_utils.reshape_acc_to_mn(dp)
        for r in cutlass.range_constexpr(cute.size(lse_rows)):
            for j in cutlass.range_constexpr(cute.size(xy, mode=[1])):
                row, col = xy[r, j]
                valid = (row < active) & (key_offset + col < n) & (offset + row >= key_offset + col)
                p = Float32(0.0)
                if valid:
                    x = scores_mn[r, j] * (self.scale * log2e) - lse_rows[r] * log2e
                    p = cute.math.exp2(x, fastmath=True)
                scores_mn[r, j] = p
                dp_mn[r, j] = p * (dp_mn[r, j] - delta[row])
        # Reuse the two FP32 accumulators. The tiled stores convert to BF16
        # and map the MMA fragments to padded or swizzled shared memory.
        store_p, _, _ = quack_copy.get_smem_store_C(mma, sp, tid)
        store_ds, _, _ = quack_copy.get_smem_store_C(mma, ds, tid)
        store_p(scores)
        store_ds(dp)

    @cute.jit
    def _projection_tiles(self, smem):
        """One shared allocation per operand, with views for warp and tcgen05 MMA."""
        mode = cute.nvgpu.OperandMajorMode.MN
        tc = bw.make_trivial_tiled_mma(
            BFloat16, BFloat16, mode, mode, Float32, tcgen05.CtaGroup.ONE, (128, self.keys)
        )
        thr_tc = tc.get_slice(0)
        # dV.T = dO.T @ P. Directly stage the existing dO and P tiles
        # in tcgen05-compatible memory; both views alias the same bytes.
        la = bw.make_smem_layout(mode, (128, 64), BFloat16, 1)
        lb = bw.make_smem_layout(mode, (self.keys, 64), BFloat16, 1)
        ta = smem.allocate_tensor(BFloat16, la.outer, byte_alignment=1024, swizzle=la.inner)[
            None, None, 0
        ]
        tb = smem.allocate_tensor(BFloat16, lb.outer, byte_alignment=1024, swizzle=lb.inner)[
            None, None, 0
        ]
        sdo = cute.make_tensor(ta.iterator, cute.select(ta.layout, mode=[1, 0]))
        sp = cute.make_tensor(tb.iterator, cute.select(tb.layout, mode=[1, 0]))
        lk = bw.make_smem_layout(mode, (128, self.keys), BFloat16, 1)
        tq = smem.allocate_tensor(BFloat16, la.outer, byte_alignment=1024, swizzle=la.inner)[
            None, None, 0
        ]
        tk = smem.allocate_tensor(BFloat16, lk.outer, byte_alignment=1024, swizzle=lk.inner)[
            None, None, 0
        ]
        sq = cute.make_tensor(tq.iterator, cute.select(tq.layout, mode=[1, 0]))
        sk = cute.make_tensor(tk.iterator, cute.select(tk.layout, mode=[1, 0]))
        tds = smem.allocate_tensor(BFloat16, lb.outer, byte_alignment=1024, swizzle=lb.inner)[
            None, None, 0
        ]
        ds = cute.make_tensor(tds.iterator, cute.select(tds.layout, mode=[1, 0]))
        # dQ.T = K.T @ dS.T needs B[i,j] = dS[i,j], K-major.
        tcq = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            mode,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (128, 64),
        )
        return tc, tcq, thr_tc, ta, tb, tq, tk, tds, sdo, sp, sq, sk, ds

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
        # Re-read the packed lengths on every replay. Dispatch limits every document to 384.
        if (n > 0) & (n <= 384):
            # Eight padding elements keep ldmatrix accesses 16-byte aligned.
            smem = SmemAllocator()
            wide = cute.make_layout((self.rows, 128), stride=(136, 1))
            v_layout = cute.make_layout((self.keys, 128), stride=(136, 1))
            sv = smem.allocate_tensor(BFloat16, v_layout, byte_alignment=16)
            tc, tcq, thr_tc, ta, tb, tq, tk, tds, sdo, sp, sq, sk, ds = self._projection_tiles(smem)
            mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(2), byte_alignment=8).iterator
            buf = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4).iterator
            if tid == 0:
                cute.arch.mbarrier_init(mb, 1)
                cute.arch.mbarrier_init(mb + 1, 1)
                cute.arch.mbarrier_init_fence()
            if cute.arch.warp_idx() == 0:
                cute.arch.alloc_tmem(4 * self.keys, buf, is_two_cta=False)
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            delta = smem.allocate_tensor(Float32, cute.make_layout(self.rows), byte_alignment=16)
            # V is live across chunks, so the epilogue needs separate scratch.
            scratch = smem.allocate_tensor(BFloat16, wide, byte_alignment=16)
            raw_tid = tid
            step = self.rows
            # Visit 128-key slabs in increasing order. Within a slab, visit
            # 64-query chunks in increasing order, skipping causal zeros.
            # This preserves dK/dV's query accumulation order.
            chunks = cute.ceil_div(n, step)
            third_start = chunks + cutlass.max(chunks - 2, 0)
            for it in cutlass.range(third_start + cutlass.max(chunks - 4, 0), unroll=1):
                second = it >= chunks
                chunk = it - chunks + 2 if second else it
                key_offset = Int32(128) if second else Int32(0)
                third = it >= third_start
                if third:
                    chunk = it - third_start + 4
                    key_offset = Int32(256)
                first = (it == 0) | (it == chunks) | (it == third_start)
                if first:
                    self._stage(
                        self._q_chunk(k, start + key_offset, head), sk, n - key_offset, raw_tid
                    )
                    self._stage(
                        self._q_chunk(v, start + key_offset, head), sv, n - key_offset, raw_tid
                    )
                    cute.arch.cp_async_commit_group()
                tid = raw_tid ^ ((it & 1) << 7)
                offset = chunk * step
                active = n - offset
                self._probabilities(
                    q,
                    out,
                    dout,
                    lse,
                    head,
                    start + offset,
                    n,
                    tid,
                    sq,
                    sk,
                    sv,
                    sdo,
                    sp,
                    ds,
                    delta,
                    offset,
                    key_offset,
                )
                cute.arch.fence_view_async_shared()
                cute.arch.sync_threads()
                ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, buf)
                # TMEM columns: dV and dK each need one column per key.
                # Retain dQ partials across key slabs.
                slot = cutlass.max(chunk - 2, 0)
                # dV and dK use columns [0,256). The remaining 256
                # columns retain four 64-row dQ partials until keys 128..255
                # are added. For queries 256..383, the mainline sums the first
                # 256 keys before adding the final slab's partial. Keep that
                # FP32 grouping before BF16 rounding in _drain.
                dq_ptr = ptr + (Int32(0) if third else slot * 64)
                shape = thr_tc.partition_shape_C((128, self.keys))
                acc = cute.make_tensor(ptr, thr_tc.make_fragment_C(shape).layout)
                if cute.arch.warp_idx() == 0:
                    bh.tcgen05_fence_after_thread_sync()
                    # Publish this chunk's dQ partial before dV and dK so the
                    # completed dQ epilogue may overlap their execution.
                    tq_thr = tcq.get_slice(0)
                    aq = tcq.make_fragment_A(tq_thr.partition_A(tk))
                    bq = tcq.make_fragment_B(tq_thr.partition_B(ds))
                    qshape = tq_thr.partition_shape_C((128, 64))
                    qacc = cute.make_tensor(
                        dq_ptr + 2 * self.keys, tq_thr.make_fragment_C(qshape).layout
                    )
                    bh.gemm(tcq, qacc, aq, bq, zero_init=(it < chunks) | third)
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + 1)
                    # Reset dV/dK at each key slab, accumulate its query chunks in FP32.
                    fa = tc.make_fragment_A(thr_tc.partition_A(ta))
                    fb = tc.make_fragment_B(thr_tc.partition_B(tb))
                    bh.gemm(tc, acc, fa, fb, zero_init=first)
                    # dK.T = Q.T @ dS, and dQ.T = K.T @ dS.T. The two
                    # views share one dS allocation. Use disjoint TMEM columns.
                    ak = tc.make_fragment_A(thr_tc.partition_A(tq))
                    bk = tc.make_fragment_B(thr_tc.partition_B(tds))
                    bh.gemm(
                        tc,
                        cute.make_tensor(ptr + self.keys, acc.layout),
                        ak,
                        bk,
                        zero_init=first,
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(mb)

                cute.arch.mbarrier_wait(mb + 1, phase=it & 1)
                bh.tcgen05_fence_after_thread_sync()
                if (chunk < 2) | (second & (chunk < 4)) | third:
                    self._drain(
                        dq_ptr,
                        scratch,
                        self._q_chunk(dq, start + offset, head),
                        active,
                        tid,
                        2,
                        third,
                        slot,
                    )
                # Wait before overwriting shared inputs, even on intermediate chunks.
                cute.arch.mbarrier_wait(mb, phase=it & 1)
                bh.tcgen05_fence_after_thread_sync()
                if active <= 64:
                    for half in cutlass.range_constexpr(self.keys // 64):
                        base = start + key_offset + 64 * half
                        for proj in cutlass.range_constexpr(2):
                            target = dk if const_expr(proj == 1) else dv
                            self._drain(
                                ptr + 64 * half,
                                scratch,
                                cute.domain_offset((base, 0), target[None, head, None]),
                                n - key_offset - 64 * half,
                                tid,
                                proj,
                            )
                llvm.inline_asm(
                    None,
                    [],
                    "tcgen05.fence::before_thread_sync;",
                    "",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                )
                cute.arch.sync_threads()
            if cute.arch.warp_idx() == 0:
                bh.tcgen05_fence_after_thread_sync()
                ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, buf)
                cute.arch.dealloc_tmem(ptr, 4 * self.keys, is_two_cta=False)

    @cute.jit
    def _drain(
        self,
        ptr: cute.Pointer,
        sv: cute.Tensor,
        dst: cute.Tensor,
        n: Int32,
        tid: Int32,
        proj: cutlass.Constexpr[int],
        add_partial: Int32 = 0,
        slot: Int32 = 0,
    ):
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        layout = cute.make_layout((128, 32), stride=(65536, 1))
        # Each warp owns a 32x32 rectangle. Pair adjacent tokens
        # within each feature to write one shared 32-bit word. Read
        # eight consecutive features back and deinterleave. This view
        # needs 31*264+256 BF16 values, fitting in the 63*136+128 scratch tile.
        spill = cute.make_tensor(sv.iterator, cute.make_layout((32, 256), stride=(264, 1)))
        part = cute.make_tensor(ptr + self.keys * proj + (tid // 128) * 32, layout)
        copy = tcgen05.make_tmem_copy(atom, part).get_slice(tid % 128)
        xy = copy.partition_D(cute.make_identity_tensor((128, 32)))
        vals = cute.make_rmem_tensor(xy.shape, Float32)
        cute.copy(copy, copy.partition_S(part), vals)
        cute.arch.fence_view_async_tmem_load()
        if const_expr(proj == 2):
            if add_partial:
                old = cute.make_tensor(
                    ptr + slot * 64 + self.keys * proj + (tid // 128) * 32, layout
                )
                partial = cute.make_rmem_tensor(xy.shape, Float32)
                cute.copy(copy, copy.partition_S(old), partial)
                cute.arch.fence_view_async_tmem_load()
                for t in cutlass.range_constexpr(32):
                    vals[t] += partial[t]
        pair = cute.make_rmem_tensor((2,), BFloat16)
        for i in cutlass.range_constexpr(16):
            col, token = xy[2 * i]
            for u in cutlass.range_constexpr(2):
                if const_expr(proj == 0):
                    pair[u] = BFloat16(vals[2 * i + u])
                else:
                    pair[u] = BFloat16(vals[2 * i + u] * self.scale)
            pair_row = (tid // 128) * 16 + token // 2
            target = cute.tiled_divide(spill[pair_row, None], (2,))[None, col]
            copy_utils.copy(pair, target, num_copy_elems=2)
        cute.arch.sync_warp()
        for j in cutlass.range_constexpr(2):
            idx = (tid // 128) * 16 + (tid % 32) // 4 + j * 8
            seg = (tid // 32 % 4) * 4 + tid % 4
            packed = cute.make_rmem_tensor((16,), BFloat16)
            for half in cutlass.range_constexpr(2):
                tile = cute.tiled_divide(spill[idx, None], (8,))[None, seg * 2 + half]
                tmp = cute.tiled_divide(packed, (8,))[None, half]
                copy_utils.copy(tile, tmp, num_copy_elems=8)
            for u in cutlass.range_constexpr(2):
                out_row = 2 * idx + u
                if out_row < n:
                    reg = cute.make_rmem_tensor((8,), BFloat16)
                    for t in cutlass.range_constexpr(8):
                        reg[t] = packed[2 * t + u]
                    row = dst[out_row, None]
                    g_out = cute.tiled_divide(row, (8,))[None, seg]
                    copy_utils.copy(reg, g_out, num_copy_elems=8)
        cute.arch.sync_warp()
