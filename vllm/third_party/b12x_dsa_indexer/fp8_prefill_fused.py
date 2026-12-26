# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Trimmed from Local Inference Lab flashinfer @ 84fa0d615efcf8432e3884a4983c3f2909bc15b6
# (https://github.com/local-inference-lab/flashinfer, PR #606),
# flashinfer/experimental/b12x/attention/dsa_indexer/fp8_prefill_fused.py, by way of
# Penny Royal 3.5.0 (https://github.com/jpezzulli/pennyroyal @ d596809).
# Kernel bodies are unchanged. Local changes: the helpers it used from sibling
# modules are inlined, and the stable-tie variant, route selection and launcher
# are removed (see vllm/model_executor/kernels/attention/dsa/paged_mqa_topk.py).
"""Fused multi-query planar-FP8 prefill DSA indexer kernel for SM120."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from b12x._lib.intrinsics import (
    atomic_add_shared_i32,
    cp_async4_shared_global_pred,
    f32_to_raw_bits,
    fmax_f32,
    fmin_f32,
    get_ptr_as_int64,
    ld_shared_i32,
    ldmatrix_m8n8x4_b16,
    mma_m16n8k32_f32_e4m3,
    red_add_shared_i32,
    shared_ptr_to_u32,
    st_shared_i32,
)
from cutlass import Float32, Int32, Int64, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_INDEX_HEAD_DIM = 128
_PAGE_SIZE = 64
_FP8_PREFILL_FUSED_Q_TILE = 16
_FP8_PREFILL_FUSED_THREADS = 512
_FP8_PREFILL_FUSED_WARPS = _FP8_PREFILL_FUSED_THREADS // 32
_FP8_PREFILL_FUSED_PAGES_PER_STEP = 4
_FP8_PREFILL_FUSED_STEP_TOKENS = _FP8_PREFILL_FUSED_PAGES_PER_STEP * _PAGE_SIZE
_FP8_PREFILL_FUSED_TOPK_MAX = 2048
_FP8_PREFILL_FUSED_MAX_HEADS = 14


@dsl_user_op
def _raw_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.bitcast(T.f32(), Uint32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


def _align_up(value: int, multiple: int) -> int:
    return ((int(value) + multiple - 1) // multiple) * multiple


@dsl_user_op
def cp_async4_shared_global_pred_l2_256b(
    smem_addr: Int32, gmem_addr: Int64, pred: Int32, *, loc=None, ip=None
):
    """Predicated 16-byte `cp.async.cg.shared.global.L2::256B` copy."""
    llvm.inline_asm(
        None,
        [
            Int32(pred).ir_value(loc=loc, ip=ip),
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.b32 p, $0, 0; @p cp.async.cg.shared.global.L2::256B [$1], [$2], 16; }",
        "r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _permuted_offset_128b(row_idx, vec_idx, row_stride_128b):
    return row_idx * row_stride_128b + (vec_idx ^ (row_idx % 8))


@cute.jit
def _smem_addr_from_b128_offset(base_addr: Int32, offset_128b):
    return base_addr + Int32(offset_128b * 16)


@dsl_user_op
def _float_as_uint32(val: Float32, *, loc=None, ip=None) -> Uint32:
    result = llvm.inline_asm(
        T.i32(),
        [Float32(val).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(result)


@cute.jit
def _convert_to_uint32(x: Float32) -> Uint32:
    bits = _float_as_uint32(x)
    sign = bits & Uint32(0x80000000)
    result = Uint32(0)
    if sign != Uint32(0):
        result = ~bits
    else:
        result = bits | Uint32(0x80000000)
    return result


@cute.jit
def _smem_ld(base: Int32, idx: Int32) -> Int32:
    return ld_shared_i32(base + idx * Int32(4))


@cute.jit
def _smem_st(base: Int32, idx: Int32, val: Int32):
    st_shared_i32(base + idx * Int32(4), val)


@cute.jit
def _smem_xadd(base: Int32, idx: Int32, val: Int32) -> Int32:
    return atomic_add_shared_i32(base + idx * Int32(4), val)


@cute.jit
def _smem_red_add(base: Int32, idx: Int32, val: Int32):
    red_add_shared_i32(base + idx * Int32(4), val)


@cute.jit
def _suffix_sum_1024(
    s_hist: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    tx: Int32,
    warp: Int32,
    lane: Int32,
):
    """Exact 1024-bin inclusive suffix sum across 512 threads (2 bins/thread, 2 barriers)."""
    b0 = tx * Int32(2)
    v0 = Int32(s_hist[b0])
    v1 = Int32(s_hist[b0 + Int32(1)])
    wsum = v0 + v1
    for delta in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_down(wsum, offset=1 << delta)
        if lane < Int32(32 - (1 << delta)):
            wsum = wsum + other
    if lane == Int32(0):
        s_warp_scratch[warp] = wsum
    cute.arch.sync_threads()

    ws = Int32(s_warp_scratch[lane]) if lane < Int32(16) else Int32(0)
    for delta in cutlass.range_constexpr(4):
        other = cute.arch.shuffle_sync_down(ws, offset=1 << delta)
        if lane < Int32(16 - (1 << delta)):
            ws = ws + other
    suffix_after_warp = Int32(0)
    if warp < Int32(15):
        suffix_after_warp = cute.arch.shuffle_sync(ws, warp + Int32(1))
    s_hist[b0] = wsum + suffix_after_warp
    s_hist[b0 + Int32(1)] = (wsum - v0) + suffix_after_warp
    cute.arch.sync_threads()


@cute.jit
def _suffix_sum_64(
    s_hist: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    tx: Int32,
    warp: Int32,
    lane: Int32,
):
    """Exact 64-bin inclusive suffix sum in 2 warps (2 barriers)."""
    val = Int32(0)
    if tx < Int32(64):
        val = Int32(s_hist[tx])
        for delta in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_down(val, offset=1 << delta)
            if lane < Int32(32 - (1 << delta)):
                val = val + other
        if lane == Int32(0):
            s_warp_scratch[warp] = val
    cute.arch.sync_threads()

    if tx < Int32(64):
        extra = Int32(s_warp_scratch[Int32(1)]) if warp == Int32(0) else Int32(0)
        s_hist[tx] = val + extra
    cute.arch.sync_threads()


@cute.jit
def _radix_select_carry_slots_smem(
    carry_pairs: cute.Tensor,
    carry_base: Int64,
    n_total: Int32,
    topk_static: cutlass.Constexpr[int],
    tx: Int32,
    warp: Int32,
    lane: Int32,
    s_pairs: cute.Tensor,
    s_hist0: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    s_out: cute.Tensor,
    s_cand_idx0: cute.Tensor,
    s_cand_idx1: cute.Tensor,
    h0_addr: Int32,
    s_ctrl_addr: Int32,
    threads: cutlass.Constexpr[int],
):
    """Exact block-wide 10+10+6+6 radix selection with SMEM-cached Uint64 pairs.

    Reads ``carry_pairs[0..n_total-1]`` once coalesced into ``s_pairs`` so
    subsequent radix rounds and caller compaction/epilogue read winners directly
    from shared memory without random global-memory gathers.
    """
    ctr_addr = s_ctrl_addr
    thr_addr = s_ctrl_addr + Int32(4)
    ni0_addr = s_ctrl_addr + Int32(8)
    ni1_addr = s_ctrl_addr + Int32(12)
    lr_addr = s_ctrl_addr + Int32(16)

    rem_k = Int32(topk_static)
    s_hist0[tx * Int32(2)] = Int32(0)
    s_hist0[tx * Int32(2) + Int32(1)] = Int32(0)
    if tx == Int32(0):
        s_hist0[Int32(1024)] = Int32(0)
    cute.arch.sync_threads()

    idx = tx
    while idx < n_total:
        pair = Uint64(carry_pairs[carry_base + Int64(idx)])
        s_pairs[idx] = pair
        key32 = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair)))
        b0 = Int32((key32 >> Uint32(22)) & Uint32(0x3FF))
        _smem_red_add(h0_addr, b0, Int32(1))
        idx += Int32(threads)
    cute.arch.sync_threads()

    _suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)

    for sub_b in cutlass.range_constexpr(2):
        b = tx * Int32(2) + Int32(sub_b)
        val_b = Int32(s_hist0[b])
        val_b1 = Int32(s_hist0[b + Int32(1)])
        if (val_b > rem_k) & (val_b1 <= rem_k):
            _smem_st(thr_addr, Int32(0), b)
            _smem_st(ni0_addr, Int32(0), Int32(0))
            _smem_st(ctr_addr, Int32(0), Int32(0))
    cute.arch.sync_threads()

    threshold_bin = _smem_ld(thr_addr, Int32(0))
    rem_k = rem_k - Int32(s_hist0[threshold_bin + Int32(1)])

    if rem_k == Int32(0):
        idx = tx
        while idx < n_total:
            key32 = _convert_to_uint32(_raw_bits_to_f32(Uint32(s_pairs[idx])))
            if Int32((key32 >> Uint32(22)) & Uint32(0x3FF)) > threshold_bin:
                pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                s_out[pos] = Uint16(idx)
            idx += Int32(threads)
    else:
        cute.arch.sync_threads()
        s_hist0[tx * Int32(2)] = Int32(0)
        s_hist0[tx * Int32(2) + Int32(1)] = Int32(0)
        if tx == Int32(0):
            s_hist0[Int32(1024)] = Int32(0)
        cute.arch.sync_threads()

        idx = tx
        while idx < n_total:
            key32 = _convert_to_uint32(_raw_bits_to_f32(Uint32(s_pairs[idx])))
            b0 = Int32((key32 >> Uint32(22)) & Uint32(0x3FF))
            if b0 > threshold_bin:
                pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                s_out[pos] = Uint16(idx)
            elif b0 == threshold_bin:
                cand_pos = _smem_xadd(ni0_addr, Int32(0), Int32(1))
                s_cand_idx0[cand_pos] = Uint16(idx)
                sub_bin = Int32((key32 >> Uint32(12)) & Uint32(0x3FF))
                _smem_red_add(h0_addr, sub_bin, Int32(1))
            idx += Int32(threads)
        cute.arch.sync_threads()

        if rem_k > Int32(0):
            num_input = _smem_ld(ni0_addr, Int32(0))
            _suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)
            for sub_b in cutlass.range_constexpr(2):
                b = tx * Int32(2) + Int32(sub_b)
                val_b = Int32(s_hist0[b])
                val_b1 = Int32(s_hist0[b + Int32(1)])
                if (val_b > rem_k) & (val_b1 <= rem_k):
                    _smem_st(thr_addr, Int32(0), b)
                    _smem_st(ni1_addr, Int32(0), Int32(0))
            cute.arch.sync_threads()
            sub_threshold = _smem_ld(thr_addr, Int32(0))
            rem_k = rem_k - Int32(s_hist0[sub_threshold + Int32(1)])

            if rem_k == Int32(0):
                i = tx
                while i < num_input:
                    c_idx = Uint16(s_cand_idx0[i])
                    key32 = _convert_to_uint32(
                        _raw_bits_to_f32(Uint32(s_pairs[Int32(c_idx)]))
                    )
                    if Int32((key32 >> Uint32(12)) & Uint32(0x3FF)) > sub_threshold:
                        pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                        s_out[pos] = c_idx
                    i += Int32(threads)
            else:
                cute.arch.sync_threads()
                if tx < Int32(65):
                    s_hist0[tx] = Int32(0)
                cute.arch.sync_threads()
                i = tx
                while i < num_input:
                    c_idx = Uint16(s_cand_idx0[i])
                    key32 = _convert_to_uint32(
                        _raw_bits_to_f32(Uint32(s_pairs[Int32(c_idx)]))
                    )
                    b = Int32((key32 >> Uint32(12)) & Uint32(0x3FF))
                    if b > sub_threshold:
                        pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                        s_out[pos] = c_idx
                    elif b == sub_threshold:
                        cand_pos = _smem_xadd(ni1_addr, Int32(0), Int32(1))
                        s_cand_idx1[cand_pos] = c_idx
                        sub_bin = Int32((key32 >> Uint32(6)) & Uint32(0x3F))
                        _smem_red_add(h0_addr, sub_bin, Int32(1))
                    i += Int32(threads)
                cute.arch.sync_threads()

        for tail_round in cutlass.range_constexpr(2):
            if rem_k > Int32(0):
                r_is_1 = tail_round == 0
                num_input = (
                    _smem_ld(ni1_addr, Int32(0))
                    if cutlass.const_expr(r_is_1)
                    else _smem_ld(ni0_addr, Int32(0))
                )
                _suffix_sum_64(s_hist0, s_warp_scratch, tx, warp, lane)
                if tx < Int32(64):
                    val_tx = Int32(s_hist0[tx])
                    val_tx1 = Int32(s_hist0[tx + Int32(1)])
                    if (val_tx > rem_k) & (val_tx1 <= rem_k):
                        _smem_st(thr_addr, Int32(0), tx)
                        if cutlass.const_expr(r_is_1):
                            _smem_st(ni0_addr, Int32(0), Int32(0))
                        _smem_st(lr_addr, Int32(0), rem_k - val_tx1)
                cute.arch.sync_threads()

                sub_threshold = _smem_ld(thr_addr, Int32(0))
                rem_k = rem_k - Int32(s_hist0[sub_threshold + Int32(1)])
                shift_bits = Uint32(6 if tail_round == 0 else 0)

                if rem_k == Int32(0):
                    i = tx
                    while i < num_input:
                        c_idx = (
                            Uint16(s_cand_idx1[i])
                            if cutlass.const_expr(r_is_1)
                            else Uint16(s_cand_idx0[i])
                        )
                        key32 = _convert_to_uint32(
                            _raw_bits_to_f32(Uint32(s_pairs[Int32(c_idx)]))
                        )
                        if Int32((key32 >> shift_bits) & Uint32(0x3F)) > sub_threshold:
                            pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                            s_out[pos] = c_idx
                        i += Int32(threads)
                else:
                    if cutlass.const_expr(r_is_1):
                        cute.arch.sync_threads()
                        if tx < Int32(65):
                            s_hist0[tx] = Int32(0)
                        cute.arch.sync_threads()
                    i = tx
                    while i < num_input:
                        c_idx = (
                            Uint16(s_cand_idx1[i])
                            if cutlass.const_expr(r_is_1)
                            else Uint16(s_cand_idx0[i])
                        )
                        key32 = _convert_to_uint32(
                            _raw_bits_to_f32(Uint32(s_pairs[Int32(c_idx)]))
                        )
                        b = Int32((key32 >> shift_bits) & Uint32(0x3F))
                        if b > sub_threshold:
                            pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                            s_out[pos] = c_idx
                        elif b == sub_threshold:
                            if cutlass.const_expr(r_is_1):
                                cand_pos = _smem_xadd(ni0_addr, Int32(0), Int32(1))
                                s_cand_idx0[cand_pos] = c_idx
                                sub_bin = Int32(key32 & Uint32(0x3F))
                                _smem_red_add(h0_addr, sub_bin, Int32(1))
                            else:
                                old_rem = _smem_xadd(lr_addr, Int32(0), Int32(-1))
                                if old_rem > Int32(0):
                                    s_out[Int32(topk_static) - old_rem] = c_idx
                        i += Int32(threads)
                    if cutlass.const_expr(r_is_1):
                        cute.arch.sync_threads()
    cute.arch.sync_threads()


@cute.jit
def _admit_quad_4(
    q_local: Int32,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    k0: Int32,
    k1: Int32,
    k2: Int32,
    k3: Int32,
    q_sl: Int32,
    q_cut: Float32,
    group_id: Int32,
    tid: Int32,
    s_count_addr: Int32,
    need_trim_addr: Int32,
    trim_trigger: Int32,
    carry_pairs: cute.Tensor,
    cta_carry_base: Int64,
    carry_cap: cutlass.Constexpr[int],
):
    """Coalesced 4-lane-per-query admission for 16 K tokens (4 tokens per lane)."""
    p0 = (k0 < q_sl) & (s0 > q_cut)
    p1 = (k1 < q_sl) & (s1 > q_cut)
    p2 = (k2 < q_sl) & (s2 > q_cut)
    p3 = (k3 < q_sl) & (s3 > q_cut)
    any_lane = p0 | p1 | p2 | p3
    ballot = cute.arch.vote_ballot_sync(any_lane)
    if ballot != Uint32(0):
        my_cnt = Int32(0)
        if p0:
            my_cnt = my_cnt + Int32(1)
        if p1:
            my_cnt = my_cnt + Int32(1)
        if p2:
            my_cnt = my_cnt + Int32(1)
        if p3:
            my_cnt = my_cnt + Int32(1)
        pref = my_cnt
        c1 = cute.arch.shuffle_sync_up(pref, offset=1)
        if tid >= Int32(1):
            pref = pref + c1
        c2 = cute.arch.shuffle_sync_up(pref, offset=2)
        if tid >= Int32(2):
            pref = pref + c2
        lane_off = pref - my_cnt
        base = Int32(0)
        if (tid == Int32(3)) & (pref > Int32(0)):
            base = _smem_xadd(s_count_addr, q_local, pref)
            if base + pref > trim_trigger:
                _smem_st(need_trim_addr, Int32(0), Int32(1))
        base = cute.arch.shuffle_sync(base, group_id * Int32(4) + Int32(3))
        if any_lane:
            slot = base + lane_off
            q_cbase = cta_carry_base + Int64(q_local * carry_cap)
            if p0:
                carry_pairs[q_cbase + Int64(slot)] = (
                    Uint64(Uint32(k0)) << Uint64(32)
                ) | Uint64(f32_to_raw_bits(s0))
                slot = slot + Int32(1)
            if p1:
                carry_pairs[q_cbase + Int64(slot)] = (
                    Uint64(Uint32(k1)) << Uint64(32)
                ) | Uint64(f32_to_raw_bits(s1))
                slot = slot + Int32(1)
            if p2:
                carry_pairs[q_cbase + Int64(slot)] = (
                    Uint64(Uint32(k2)) << Uint64(32)
                ) | Uint64(f32_to_raw_bits(s2))
                slot = slot + Int32(1)
            if p3:
                carry_pairs[q_cbase + Int64(slot)] = (
                    Uint64(Uint32(k3)) << Uint64(32)
                ) | Uint64(f32_to_raw_bits(s3))


@cute.jit
def _issue_4page_step(
    stage_idx: Int32,
    p_base: Int32,
    cp_page_slot: Int32,
    tx_in_page: Int32,
    page_table_row0: cute.Tensor,
    index_k_cache: cute.Tensor,
    num_cache_pages: Int32,
    k_cache_row_stride: Int64,
    s_k_stage_base: Int32,
    s_ks_stage_base: Int32,
    k_cp_dst_off0: Int32,
    k_cp_dst_off1: Int32,
    k_cp_dst_off2: Int32,
    k_cp_dst_off3: Int32,
    k_cp_src_off0: Int64,
    ks_cp_active,
    ks_cp_dst_off: Int32,
    ks_cp_src_off: Int64,
    s_ctrl: cute.Tensor,
):
    """Issue 4 pages (256 tokens = 32 KB + 1 KB scales) asynchronously into one stage."""
    p_my = p_base - cp_page_slot
    pid_my = Int32(page_table_row0[p_my]) if p_my >= Int32(0) else Int32(-1)
    v_my = Int32(1) if ((pid_my >= Int32(0)) & (pid_my < num_cache_pages)) else Int32(0)
    if tx_in_page == Int32(0):
        s_ctrl[Int32(6) + stage_idx * Int32(4) + cp_page_slot] = v_my
    if v_my != Int32(0):
        poff = Int64(pid_my) * k_cache_row_stride + k_cp_src_off0
        cp_async4_shared_global_pred_l2_256b(
            s_k_stage_base + k_cp_dst_off0,
            get_ptr_as_int64(index_k_cache, poff),
            Int32(1),
        )
        cp_async4_shared_global_pred_l2_256b(
            s_k_stage_base + k_cp_dst_off1,
            get_ptr_as_int64(index_k_cache, poff + Int64(16 * _INDEX_HEAD_DIM)),
            Int32(1),
        )
        cp_async4_shared_global_pred_l2_256b(
            s_k_stage_base + k_cp_dst_off2,
            get_ptr_as_int64(index_k_cache, poff + Int64(32 * _INDEX_HEAD_DIM)),
            Int32(1),
        )
        cp_async4_shared_global_pred_l2_256b(
            s_k_stage_base + k_cp_dst_off3,
            get_ptr_as_int64(index_k_cache, poff + Int64(48 * _INDEX_HEAD_DIM)),
            Int32(1),
        )
        if ks_cp_active:
            cp_async4_shared_global_pred_l2_256b(
                s_ks_stage_base + ks_cp_dst_off,
                get_ptr_as_int64(
                    index_k_cache, Int64(pid_my) * k_cache_row_stride + ks_cp_src_off
                ),
                Int32(1),
            )
    cute.arch.cp_async_commit_group()


class MultiQueryFusedFP8Kernel:
    """Persistent multi-query fused planar-FP8 prefill indexer kernel.

    Processes 16 queries per CTA tile using 512 threads (16 warps, 1 CTA/SM)
    and 4-page (256-token) K super-tiles double-buffered in shared memory
    aliased with the SMEM-cached 10+10+6+6 radix selection workspace.
    """

    def __init__(
        self,
        *,
        num_heads: int,
        topk: int,
        q_tile: int,
        carry_cap: int,
        output_physical_slots: bool,
        write_scores: bool,
        weights_bf16: bool,
    ):
        self.num_heads = int(num_heads)
        self.topk = int(topk)
        self.q_tile = int(q_tile)
        self.carry_cap = int(carry_cap)
        self.output_physical_slots = bool(output_physical_slots)
        self.write_scores = bool(write_scores)
        self.weights_bf16 = bool(weights_bf16)
        self.threads = _FP8_PREFILL_FUSED_THREADS
        if self.q_tile != _FP8_PREFILL_FUSED_Q_TILE:
            raise ValueError(
                f"q_tile must be {_FP8_PREFILL_FUSED_Q_TILE}, got {self.q_tile}"
            )
        if self.carry_cap <= self.topk + _FP8_PREFILL_FUSED_STEP_TOKENS:
            raise ValueError(
                f"carry_cap ({self.carry_cap}) must exceed topk + {_FP8_PREFILL_FUSED_STEP_TOKENS}"
            )
        if self.num_heads <= 0 or self.num_heads > _FP8_PREFILL_FUSED_MAX_HEADS:
            raise ValueError(
                f"num_heads must be in 1..{_FP8_PREFILL_FUSED_MAX_HEADS}, got {self.num_heads}"
            )
        if self.q_tile * self.num_heads * _INDEX_HEAD_DIM > 28672:
            raise ValueError(
                f"q_tile={self.q_tile} with num_heads={self.num_heads} exceeds shared memory budget"
            )

    @cute.jit
    def __call__(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        index_k_cache: cute.Tensor,
        page_table_row0: cute.Tensor,
        seqlens: cute.Tensor,
        active_width: cute.Tensor,
        carry_pairs: cute.Tensor,
        out_indices: cute.Tensor,
        out_scores: cute.Tensor,
        q_rows: Int32,
        page_table_width: Int32,
        num_cache_pages: Int32,
        k_cache_row_stride: Int64,
        has_active_width: Int32,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_bytes,
            weights,
            index_k_cache,
            page_table_row0,
            seqlens,
            active_width,
            carry_pairs,
            out_indices,
            out_scores,
            q_rows,
            page_table_width,
            num_cache_pages,
            k_cache_row_stride,
            has_active_width,
        ).launch(
            grid=(Int32(num_ctas), Int32(1), Int32(1)),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        index_k_cache: cute.Tensor,
        page_table_row0: cute.Tensor,
        seqlens: cute.Tensor,
        active_width: cute.Tensor,
        carry_pairs: cute.Tensor,
        out_indices: cute.Tensor,
        out_scores: cute.Tensor,
        q_rows: Int32,
        page_table_width: Int32,
        num_cache_pages: Int32,
        k_cache_row_stride: Int64,
        has_active_width: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        gx_u, _, _ = cute.arch.grid_dim()
        tx = Int32(tx_u)
        block_id = Int32(bx_u)
        grid_dim = Int32(gx_u)
        warp = tx >> Int32(5)
        lane = tx & Int32(31)
        group_id = lane >> Int32(2)
        tid = lane & Int32(3)

        num_heads = self.num_heads
        q_tile = self.q_tile
        topk_static = self.topk
        carry_cap = self.carry_cap
        threads = self.threads
        step_tokens = _FP8_PREFILL_FUSED_STEP_TOKENS
        trim_trigger = carry_cap - step_tokens

        k_stage_bytes = step_tokens * _INDEX_HEAD_DIM  # 32768 B
        ks_offset = 2 * k_stage_bytes  # 65536 B
        k_union_bytes = ks_offset + 2 * step_tokens * 4  # 67584 B

        hist0_off = 0
        out_off = _align_up(1025 * 4, 16)
        cand_idx0_off = _align_up(out_off + topk_static * 2, 16)
        cand_idx1_off = _align_up(cand_idx0_off + carry_cap * 2, 16)
        pairs_off = _align_up(cand_idx1_off + carry_cap * 2, 16)
        radix_union_bytes = _align_up(pairs_off + carry_cap * 8, 16)
        union_bytes = max(k_union_bytes, radix_union_bytes)

        smem = cutlass.utils.SmemAllocator()
        s_q = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((q_tile * num_heads * _INDEX_HEAD_DIM,)),
            byte_alignment=128,
        )
        s_union = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((union_bytes,)),
            byte_alignment=128,
        )
        s_w = smem.allocate_tensor(
            Float32, cute.make_layout((q_tile * num_heads,)), byte_alignment=16
        )
        s_seqlen = smem.allocate_tensor(
            Int32, cute.make_layout((q_tile,)), byte_alignment=16
        )
        s_count = smem.allocate_tensor(
            Int32, cute.make_layout((q_tile,)), byte_alignment=16
        )
        s_cutoff = smem.allocate_tensor(
            Float32, cute.make_layout((q_tile,)), byte_alignment=16
        )
        s_warp_scratch = smem.allocate_tensor(
            Int32, cute.make_layout((_FP8_PREFILL_FUSED_WARPS,)), byte_alignment=16
        )
        s_warp_min = smem.allocate_tensor(
            Float32, cute.make_layout((_FP8_PREFILL_FUSED_WARPS,)), byte_alignment=16
        )
        # Scalar control words:
        #   0: ctr, 1: thr, 2: ni0, 3: ni1, 4: lr, 5: need_trim,
        #   6..9: valid_s0[0..3], 10..13: valid_s1[0..3], 14: tile_max_len
        s_ctrl = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)

        s_ks = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(ks_offset), dtype=Float32),
            cute.make_layout((2 * step_tokens,)),
        )
        s_hist0 = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(hist0_off), dtype=Int32),
            cute.make_layout((1025,)),
        )
        s_out = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(out_off), dtype=Uint16),
            cute.make_layout((topk_static,)),
        )
        s_cand_idx0 = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(cand_idx0_off), dtype=Uint16),
            cute.make_layout((carry_cap,)),
        )
        s_cand_idx1 = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(cand_idx1_off), dtype=Uint16),
            cute.make_layout((carry_cap,)),
        )
        s_pairs = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(pairs_off), dtype=Uint64),
            cute.make_layout((carry_cap,)),
        )

        s_q_base = shared_ptr_to_u32(s_q.iterator)
        s_k_base0 = shared_ptr_to_u32(s_union.iterator)
        s_k_base1 = s_k_base0 + Int32(k_stage_bytes)
        s_ks_base0 = s_k_base0 + Int32(ks_offset)
        s_ks_base1 = s_ks_base0 + Int32(step_tokens * 4)
        s_count_addr = shared_ptr_to_u32(s_count.iterator)
        s_ctrl_addr = shared_ptr_to_u32(s_ctrl.iterator)
        need_trim_addr = s_ctrl_addr + Int32(20)

        max_width_tokens = page_table_width * Int32(_PAGE_SIZE)
        active_bound = max_width_tokens
        if has_active_width != Int32(0):
            aw = Int32(active_width[Int32(0)])
            if aw < Int32(0):
                aw = Int32(0)
            if aw < active_bound:
                active_bound = aw

        cp_page_slot = tx >> Int32(7)  # 0..3
        tx_in_page = tx & Int32(127)
        cp_tok0 = tx_in_page >> Int32(3)  # 0..15
        cp_vec = tx_in_page & Int32(7)
        cp_page_byte_off = cp_page_slot * Int32(_PAGE_SIZE * _INDEX_HEAD_DIM)
        k_cp_dst_off0 = cp_page_byte_off + _permuted_offset_128b(
            cp_tok0, cp_vec, Int32(8)
        ) * Int32(16)
        k_cp_dst_off1 = cp_page_byte_off + _permuted_offset_128b(
            cp_tok0 + Int32(16), cp_vec, Int32(8)
        ) * Int32(16)
        k_cp_dst_off2 = cp_page_byte_off + _permuted_offset_128b(
            cp_tok0 + Int32(32), cp_vec, Int32(8)
        ) * Int32(16)
        k_cp_dst_off3 = cp_page_byte_off + _permuted_offset_128b(
            cp_tok0 + Int32(48), cp_vec, Int32(8)
        ) * Int32(16)
        k_cp_src_off0 = Int64(cp_tok0 * Int32(_INDEX_HEAD_DIM) + cp_vec * Int32(16))
        ks_cp_active = tx_in_page < Int32(16)
        ks_cp_dst_off = cp_page_slot * Int32(_PAGE_SIZE * 4) + tx_in_page * Int32(16)
        ks_cp_src_off = Int64(_PAGE_SIZE * _INDEX_HEAD_DIM + tx_in_page * Int32(16))

        my_page_slot = warp >> Int32(2)
        k_tok_base_in_page = (warp & Int32(3)) * Int32(16)

        q_lo_local = group_id
        q_hi_local = group_id + Int32(8)

        q_row_ldm = lane & Int32(15)
        q_half_ldm = lane >> Int32(4)
        k_tok_off_base = my_page_slot * Int32(_PAGE_SIZE) + k_tok_base_in_page
        k_row_ldm_base = (
            k_tok_off_base + ((lane >> Int32(4)) * Int32(8)) + (lane & Int32(7))
        )
        k_half_ldm = (lane >> Int32(3)) & Int32(1)

        cta_carry_base = Int64(block_id * Int32(q_tile * carry_cap))
        num_q_tiles = (q_rows + Int32(q_tile - 1)) // Int32(q_tile)
        total_q_vecs = q_tile * num_heads * 8

        tile_idx = block_id
        while tile_idx < num_q_tiles:
            q_base = tile_idx * Int32(q_tile)

            if tx < Int32(q_tile):
                qg = q_base + tx
                sl = Int32(0)
                if qg < q_rows:
                    sl = Int32(seqlens[qg])
                    if sl < Int32(0):
                        sl = Int32(0)
                    if sl > active_bound:
                        sl = active_bound
                s_seqlen[tx] = sl
                s_count[tx] = Int32(0)
                s_cutoff[tx] = Float32(float("-inf"))
            if tx == Int32(0):
                _smem_st(need_trim_addr, Int32(0), Int32(0))

            v = tx
            while v < Int32(q_tile * num_heads):
                ql = v // Int32(num_heads)
                h = v - ql * Int32(num_heads)
                qg = q_base + ql
                wv = Float32(0.0)
                if qg < q_rows:
                    wv = Float32(weights[Int64(qg * Int32(num_heads) + h)])
                s_w[v] = wv
                v += Int32(threads)

            v = tx
            while v < Int32(total_q_vecs):
                col = v & Int32(7)
                row_vh = v >> Int32(3)
                ql = row_vh // Int32(num_heads)
                h = row_vh - ql * Int32(num_heads)
                qg = q_base + ql
                dst_addr = (
                    s_q_base
                    + h * Int32(16 * _INDEX_HEAD_DIM)
                    + _permuted_offset_128b(ql, col, Int32(8)) * Int32(16)
                )
                src_off = Int64(
                    (qg * Int32(num_heads) + h) * Int32(_INDEX_HEAD_DIM)
                    + col * Int32(16)
                )
                cp_async4_shared_global_pred(
                    dst_addr,
                    get_ptr_as_int64(q_bytes, src_off),
                    Int32(1) if qg < q_rows else Int32(0),
                )
                v += Int32(threads)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if warp == Int32(0):
                ml = Int32(s_seqlen[lane]) if lane < Int32(q_tile) else Int32(0)
                for delta in cutlass.range_constexpr(4):
                    oml = cute.arch.shuffle_sync_bfly(ml, offset=1 << delta)
                    if oml > ml:
                        ml = oml
                if lane == Int32(0):
                    s_ctrl[Int32(14)] = ml
            cute.arch.sync_threads()
            tile_max_len = Int32(s_ctrl[Int32(14)])
            tile_num_pages = (tile_max_len + Int32(_PAGE_SIZE - 1)) // Int32(_PAGE_SIZE)
            num_steps = (tile_num_pages + Int32(3)) // Int32(4)

            if num_steps > Int32(0):
                q_sl_lo = Int32(s_seqlen[q_lo_local])
                q_sl_hi = Int32(s_seqlen[q_hi_local])
                # Stable trims retain the highest logical positions.  Later
                # pages are older, so strict cutoff admission is sufficient.
                q_cut_lo = Float32(float("-inf"))
                q_cut_hi = Float32(float("-inf"))

                if cutlass.const_expr(num_heads <= 4):
                    w_lo_reg = cute.make_rmem_tensor(
                        cute.make_layout((num_heads,)), Float32
                    )
                    w_hi_reg = cute.make_rmem_tensor(
                        cute.make_layout((num_heads,)), Float32
                    )
                    for h in cutlass.range_constexpr(num_heads):
                        w_lo_reg[h] = Float32(
                            s_w[q_lo_local * Int32(num_heads) + Int32(h)]
                        )
                        w_hi_reg[h] = Float32(
                            s_w[q_hi_local * Int32(num_heads) + Int32(h)]
                        )

                _issue_4page_step(
                    Int32(0),
                    tile_num_pages - Int32(1),
                    cp_page_slot,
                    tx_in_page,
                    page_table_row0,
                    index_k_cache,
                    num_cache_pages,
                    k_cache_row_stride,
                    s_k_base0,
                    s_ks_base0,
                    k_cp_dst_off0,
                    k_cp_dst_off1,
                    k_cp_dst_off2,
                    k_cp_dst_off3,
                    k_cp_src_off0,
                    ks_cp_active,
                    ks_cp_dst_off,
                    ks_cp_src_off,
                    s_ctrl,
                )

                step = Int32(0)
                while step < num_steps:
                    cur_stage = step & Int32(1)
                    nxt_stage = Int32(1) - cur_stage
                    has_next = (step + Int32(1)) < num_steps

                    if has_next:
                        nxt_k_base = s_k_base0 if nxt_stage == Int32(0) else s_k_base1
                        nxt_ks_base = (
                            s_ks_base0 if nxt_stage == Int32(0) else s_ks_base1
                        )
                        _issue_4page_step(
                            nxt_stage,
                            tile_num_pages - Int32(1) - Int32(4) * (step + Int32(1)),
                            cp_page_slot,
                            tx_in_page,
                            page_table_row0,
                            index_k_cache,
                            num_cache_pages,
                            k_cache_row_stride,
                            nxt_k_base,
                            nxt_ks_base,
                            k_cp_dst_off0,
                            k_cp_dst_off1,
                            k_cp_dst_off2,
                            k_cp_dst_off3,
                            k_cp_src_off0,
                            ks_cp_active,
                            ks_cp_dst_off,
                            ks_cp_src_off,
                            s_ctrl,
                        )
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    my_valid = Int32(
                        s_ctrl[Int32(6) + cur_stage * Int32(4) + my_page_slot]
                    )
                    if my_valid != Int32(0):
                        cur_k_base = s_k_base0 if cur_stage == Int32(0) else s_k_base1
                        cur_p_my = (
                            tile_num_pages - Int32(1) - Int32(4) * step - my_page_slot
                        )
                        ks_stage_base = (
                            cur_stage * Int32(step_tokens)
                            + k_tok_off_base
                            + Int32(2) * tid
                        )
                        k_global_base = (
                            cur_p_my * Int32(_PAGE_SIZE)
                            + k_tok_base_in_page
                            + Int32(2) * tid
                        )

                        sum_lo0 = Float32(0.0)
                        sum_lo1 = Float32(0.0)
                        sum_lo2 = Float32(0.0)
                        sum_lo3 = Float32(0.0)
                        sum_hi0 = Float32(0.0)
                        sum_hi1 = Float32(0.0)
                        sum_hi2 = Float32(0.0)
                        sum_hi3 = Float32(0.0)

                        for h in cutlass.range_constexpr(num_heads):
                            a00 = Float32(0.0)
                            a01 = Float32(0.0)
                            a02 = Float32(0.0)
                            a03 = Float32(0.0)
                            a10 = Float32(0.0)
                            a11 = Float32(0.0)
                            a12 = Float32(0.0)
                            a13 = Float32(0.0)

                            q_head_base = s_q_base + Int32(h * 16 * _INDEX_HEAD_DIM)
                            for k_step in cutlass.range_constexpr(4):
                                qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(
                                    _smem_addr_from_b128_offset(
                                        q_head_base,
                                        _permuted_offset_128b(
                                            q_row_ldm,
                                            Int32(2 * k_step) + q_half_ldm,
                                            Int32(8),
                                        ),
                                    )
                                )
                                b00, b01, b10, b11 = ldmatrix_m8n8x4_b16(
                                    _smem_addr_from_b128_offset(
                                        cur_k_base,
                                        _permuted_offset_128b(
                                            k_row_ldm_base,
                                            Int32(2 * k_step) + k_half_ldm,
                                            Int32(8),
                                        ),
                                    )
                                )
                                a00, a01, a02, a03 = mma_m16n8k32_f32_e4m3(
                                    a00, a01, a02, a03, qa0, qa1, qa2, qa3, b00, b01
                                )
                                a10, a11, a12, a13 = mma_m16n8k32_f32_e4m3(
                                    a10, a11, a12, a13, qa0, qa1, qa2, qa3, b10, b11
                                )

                            if cutlass.const_expr(num_heads <= 4):
                                wl = w_lo_reg[h]
                                wh = w_hi_reg[h]
                            else:
                                wl = Float32(
                                    s_w[q_lo_local * Int32(num_heads) + Int32(h)]
                                )
                                wh = Float32(
                                    s_w[q_hi_local * Int32(num_heads) + Int32(h)]
                                )
                            sum_lo0 = sum_lo0 + fmax_f32(a00, Float32(0.0)) * wl
                            sum_lo1 = sum_lo1 + fmax_f32(a01, Float32(0.0)) * wl
                            sum_hi0 = sum_hi0 + fmax_f32(a02, Float32(0.0)) * wh
                            sum_hi1 = sum_hi1 + fmax_f32(a03, Float32(0.0)) * wh
                            sum_lo2 = sum_lo2 + fmax_f32(a10, Float32(0.0)) * wl
                            sum_lo3 = sum_lo3 + fmax_f32(a11, Float32(0.0)) * wl
                            sum_hi2 = sum_hi2 + fmax_f32(a12, Float32(0.0)) * wh
                            sum_hi3 = sum_hi3 + fmax_f32(a13, Float32(0.0)) * wh

                        ks0 = Float32(s_ks[ks_stage_base])
                        ks1 = Float32(s_ks[ks_stage_base + Int32(1)])
                        ks2 = Float32(s_ks[ks_stage_base + Int32(8)])
                        ks3 = Float32(s_ks[ks_stage_base + Int32(9)])
                        kg = k_global_base

                        _admit_quad_4(
                            q_lo_local,
                            sum_lo0 * ks0,
                            sum_lo1 * ks1,
                            sum_lo2 * ks2,
                            sum_lo3 * ks3,
                            kg,
                            kg + Int32(1),
                            kg + Int32(8),
                            kg + Int32(9),
                            q_sl_lo,
                            q_cut_lo,
                            group_id,
                            tid,
                            s_count_addr,
                            need_trim_addr,
                            Int32(trim_trigger),
                            carry_pairs,
                            cta_carry_base,
                            carry_cap,
                        )
                        _admit_quad_4(
                            q_hi_local,
                            sum_hi0 * ks0,
                            sum_hi1 * ks1,
                            sum_hi2 * ks2,
                            sum_hi3 * ks3,
                            kg,
                            kg + Int32(1),
                            kg + Int32(8),
                            kg + Int32(9),
                            q_sl_hi,
                            q_cut_hi,
                            group_id,
                            tid,
                            s_count_addr,
                            need_trim_addr,
                            Int32(trim_trigger),
                            carry_pairs,
                            cta_carry_base,
                            carry_cap,
                        )

                    cute.arch.sync_threads()

                    need_trim = _smem_ld(need_trim_addr, Int32(0))
                    if need_trim != Int32(0):
                        if has_next:
                            cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                        if tx == Int32(0):
                            _smem_st(need_trim_addr, Int32(0), Int32(0))
                        cute.arch.sync_threads()
                        for q_l in range(q_tile):
                            cnt = Int32(s_count[q_l])
                            if cnt > Int32(topk_static):
                                q_cbase = cta_carry_base + Int64(q_l * carry_cap)
                                _radix_select_carry_slots_smem(
                                    carry_pairs,
                                    q_cbase,
                                    cnt,
                                    topk_static,
                                    tx,
                                    warp,
                                    lane,
                                    s_pairs,
                                    s_hist0,
                                    s_warp_scratch,
                                    s_out,
                                    s_cand_idx0,
                                    s_cand_idx1,
                                    s_k_base0,
                                    s_ctrl_addr,
                                    threads,
                                )
                                min_val = Float32(float("inf"))
                                out_pos = tx
                                while out_pos < Int32(topk_static):
                                    sel = Int32(s_out[out_pos])
                                    sp = Uint64(s_pairs[sel])
                                    carry_pairs[q_cbase + Int64(out_pos)] = sp
                                    sv = _raw_bits_to_f32(Uint32(sp))
                                    min_val = fmin_f32(min_val, sv)
                                    out_pos += Int32(threads)
                                for delta in cutlass.range_constexpr(5):
                                    ov = cute.arch.shuffle_sync_bfly(
                                        min_val, offset=1 << delta
                                    )
                                    min_val = fmin_f32(min_val, ov)
                                if lane == Int32(0):
                                    s_warp_min[warp] = min_val
                                cute.arch.sync_threads()
                                if warp == Int32(0):
                                    wm = (
                                        Float32(s_warp_min[lane])
                                        if lane < Int32(_FP8_PREFILL_FUSED_WARPS)
                                        else Float32(float("inf"))
                                    )
                                    for delta in cutlass.range_constexpr(4):
                                        ow = cute.arch.shuffle_sync_bfly(
                                            wm, offset=1 << delta
                                        )
                                        wm = fmin_f32(wm, ow)
                                    if lane == Int32(0):
                                        s_cutoff[q_l] = wm
                                        s_count[q_l] = Int32(topk_static)
                                cute.arch.sync_threads()
                        q_cut_lo = Float32(s_cutoff[q_lo_local])
                        q_cut_hi = Float32(s_cutoff[q_hi_local])
                        if has_next:
                            nxt_k_base2 = (
                                s_k_base0 if nxt_stage == Int32(0) else s_k_base1
                            )
                            nxt_ks_base2 = (
                                s_ks_base0 if nxt_stage == Int32(0) else s_ks_base1
                            )
                            _issue_4page_step(
                                nxt_stage,
                                tile_num_pages
                                - Int32(1)
                                - Int32(4) * (step + Int32(1)),
                                cp_page_slot,
                                tx_in_page,
                                page_table_row0,
                                index_k_cache,
                                num_cache_pages,
                                k_cache_row_stride,
                                nxt_k_base2,
                                nxt_ks_base2,
                                k_cp_dst_off0,
                                k_cp_dst_off1,
                                k_cp_dst_off2,
                                k_cp_dst_off3,
                                k_cp_src_off0,
                                ks_cp_active,
                                ks_cp_dst_off,
                                ks_cp_src_off,
                                s_ctrl,
                            )

                    step += Int32(1)

            # Tile epilogue: s_union is quiescent and available for final radix selects.
            for q_l in range(q_tile):
                qg = q_base + Int32(q_l)
                if qg < q_rows:
                    cnt = Int32(s_count[q_l])
                    q_cbase = cta_carry_base + Int64(q_l * carry_cap)
                    out_base = Int64(qg) * Int64(topk_static)
                    if cnt > Int32(topk_static):
                        _radix_select_carry_slots_smem(
                            carry_pairs,
                            q_cbase,
                            cnt,
                            topk_static,
                            tx,
                            warp,
                            lane,
                            s_pairs,
                            s_hist0,
                            s_warp_scratch,
                            s_out,
                            s_cand_idx0,
                            s_cand_idx1,
                            s_k_base0,
                            s_ctrl_addr,
                            threads,
                        )
                        out_pos = tx
                        while out_pos < Int32(topk_static):
                            sel = Int32(s_out[out_pos])
                            sp = Uint64(s_pairs[sel])
                            k_tok = Int32(Uint32(sp >> Uint64(32)))
                            if cutlass.const_expr(self.output_physical_slots):
                                p_idx = k_tok >> Int32(6)
                                off_in_p = k_tok & Int32(63)
                                phys_p = Int32(page_table_row0[p_idx])
                                out_indices[out_base + Int64(out_pos)] = (
                                    phys_p * Int32(_PAGE_SIZE) + off_in_p
                                )
                            else:
                                out_indices[out_base + Int64(out_pos)] = k_tok
                            if cutlass.const_expr(self.write_scores):
                                out_scores[out_base + Int64(out_pos)] = (
                                    _raw_bits_to_f32(Uint32(sp))
                                )
                            out_pos += Int32(threads)
                        cute.arch.sync_threads()
                    else:
                        out_pos = tx
                        while out_pos < Int32(topk_static):
                            if out_pos < cnt:
                                sp = Uint64(carry_pairs[q_cbase + Int64(out_pos)])
                                k_tok = Int32(Uint32(sp >> Uint64(32)))
                                if cutlass.const_expr(self.output_physical_slots):
                                    p_idx = k_tok >> Int32(6)
                                    off_in_p = k_tok & Int32(63)
                                    phys_p = Int32(page_table_row0[p_idx])
                                    out_indices[out_base + Int64(out_pos)] = (
                                        phys_p * Int32(_PAGE_SIZE) + off_in_p
                                    )
                                else:
                                    out_indices[out_base + Int64(out_pos)] = k_tok
                                if cutlass.const_expr(self.write_scores):
                                    out_scores[out_base + Int64(out_pos)] = (
                                        _raw_bits_to_f32(Uint32(sp))
                                    )
                            else:
                                out_indices[out_base + Int64(out_pos)] = Int32(-1)
                                if cutlass.const_expr(self.write_scores):
                                    out_scores[out_base + Int64(out_pos)] = Float32(
                                        float("-inf")
                                    )
                            out_pos += Int32(threads)
                        cute.arch.sync_threads()

            tile_idx += grid_dim
