# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 FlashAttention-2 M-split 4Q FP8 QSA sparse GQA kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64, Uint32, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    program_keys,
    record_program,
)
from b12x._lib.intrinsics.atomics import st_shared_u32
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    fp8_e4m3_to_f32,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cs_v4_u32,
    ld_global_nc_v4_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m16n16x1_trans_b8,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.packed import (
    bfloat2_to_float2_scaled,
    pack_f32x2_to_bfloat2,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_UNION_CACHE: dict[tuple[object, ...], object] = {}
_ATTN_CACHE: dict[tuple[object, ...], object] = {}
register_program_cache(_UNION_CACHE)
register_program_cache(_ATTN_CACHE)

_MAX_BITMAP_WORDS = 8192  # 8192 uint32s * 8 nibbles = 65536 groups (262144 tokens)
_MAX_BITMAP_GROUPS = _MAX_BITMAP_WORDS * 8


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_0(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 0;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_1(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 1;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async4_zero_or_load(
    smem_addr: Int32, gmem_ptr: Int64, pred: Int32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_ptr).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_or_shared_u32(
    smem_addr: Int32, mask: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(mask).ir_value(loc=loc, ip=ip),
        ],
        "red.shared.or.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_u32(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u8(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u8 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _exp2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_u32(val: Uint32, mask: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(mask).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_f32x2_to_e4m3x2_u16(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, $2, $1; cvt.u32.u16 $0, h; }",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Int32(mask).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_u32(val: Uint32, src: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(src).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_up_i32(val: Int32, delta: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(val).ir_value(loc=loc, ip=ip),
                Int32(delta).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.up.b32 $0, $1, $2, 0x0, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _sigmoid_bf16_f32(x: Float32) -> Float32:
    s = Float32(1.0) / (Float32(1.0) + cute.math.exp(-x, fastmath=True))
    lo, _ = bfloat2_to_float2_scaled(pack_f32x2_to_bfloat2(s, s), Float32(1.0))
    return lo


class QsaGroupUnion4Q:
    """Build sorted 4-query compressed-group unions using a 4-bit-per-group smem bitmap.

    Each block processes 4 consecutive query rows and emits packed ``(group_id << 4) | mask4``
    uint32 entries in ascending group order plus a block mode:
      0: fallback to per-row kernel (mixed requests or context > 262144 tokens)
      1: dense prefix (all valid rows have ``q_pos < dense_prefix_limit``)
      2: sparse 4-query group union stored in ``union_packed``
      3: all 4 rows inactive (``req_id < 0``)
    """

    def __init__(
        self,
        *,
        group_budget: int = 512,
        max_union_groups: int = 2056,
        req_is_i64: bool = True,
    ) -> None:
        self.group_budget = int(group_budget)
        self.max_union_groups = int(max_union_groups)
        self.req_is_i64 = bool(req_is_i64)
        self.threads = 128

    @cute.jit
    def __call__(
        self,
        topk_group_ids: cute.Pointer,
        query_positions: cute.Pointer,
        request_ids: cute.Pointer,
        union_packed: cute.Pointer,
        union_counts: cute.Pointer,
        block_mode: cute.Pointer,
        block_req: cute.Pointer,
        n_blks: Int32,
        topk_stride: Int64,
        dense_prefix_limit: Int32,
        max_batch: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            topk_group_ids,
            query_positions,
            request_ids,
            union_packed,
            union_counts,
            block_mode,
            block_req,
            topk_stride,
            dense_prefix_limit,
            max_batch,
        ).launch(grid=(n_blks, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        topk_group_ids: cute.Pointer,
        query_positions: cute.Pointer,
        request_ids: cute.Pointer,
        union_packed: cute.Pointer,
        union_counts: cute.Pointer,
        block_mode: cute.Pointer,
        block_req: cute.Pointer,
        topk_stride: Int64,
        dense_prefix_limit: Int32,
        max_batch: Int32,
    ) -> None:
        blk_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        blk = Int64(blk_u)
        tid = Int32(tid_u)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        row0 = blk * Int64(4)

        allocator = cutlass.utils.SmemAllocator()
        smem_map = allocator.allocate_tensor(
            element_type=Uint32,
            layout=cute.make_layout((_MAX_BITMAP_WORDS,)),
            byte_alignment=128,
        )
        smem_wsum = allocator.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((4,)), byte_alignment=16
        )
        smem_meta = allocator.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((4,)), byte_alignment=16
        )  # [0]=mode, [1]=max_g, [2]=total_out, [3]=shared_req
        smem_req = allocator.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((4,)), byte_alignment=16
        )
        smem_qpos = allocator.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((4,)), byte_alignment=16
        )
        map_addr = shared_ptr_to_u32(smem_map.iterator)

        if tid < Int32(4):
            r_raw = Int32(request_ids[row0 + Int64(tid)])
            qp_raw = Int32(query_positions[row0 + Int64(tid)])
            valid_r = r_raw >= Int32(0) and r_raw < max_batch and qp_raw >= Int32(0)
            smem_req[tid] = r_raw if valid_r else Int32(-1)
            smem_qpos[tid] = qp_raw if valid_r else Int32(-1)
        cute.arch.barrier()

        if tid == Int32(0):
            shared_r = Int32(-1)
            mixed = Int32(0)
            max_qp = Int32(-1)
            for w in cutlass.range_constexpr(4):
                rw = smem_req[w]
                if rw >= Int32(0):
                    if shared_r < Int32(0):
                        shared_r = rw
                    elif rw != shared_r:
                        mixed = Int32(1)
                    qpw = smem_qpos[w]
                    if qpw > max_qp:
                        max_qp = qpw
            if shared_r < Int32(0):
                smem_meta[0] = Int32(3)
                smem_meta[1] = Int32(0)
                smem_meta[3] = Int32(-1)
                block_mode[blk] = Int32(3)
                union_counts[blk] = Int32(0)
                block_req[blk] = Int32(-1)
            elif mixed != Int32(0):
                smem_meta[0] = Int32(0)
                smem_meta[1] = Int32(0)
                smem_meta[3] = Int32(-1)
                block_mode[blk] = Int32(0)
                union_counts[blk] = Int32(0)
                block_req[blk] = Int32(-1)
            elif dense_prefix_limit > Int32(0) and max_qp < dense_prefix_limit:
                smem_meta[0] = Int32(1)
                smem_meta[1] = max_qp >> Int32(2)
                smem_meta[3] = shared_r
                block_mode[blk] = Int32(1)
                union_counts[blk] = (max_qp >> Int32(2)) + Int32(1)
                block_req[blk] = shared_r
            else:
                mg = max_qp >> Int32(2)
                if mg >= Int32(_MAX_BITMAP_GROUPS):
                    smem_meta[0] = Int32(0)
                    smem_meta[1] = Int32(0)
                    smem_meta[3] = Int32(-1)
                    block_mode[blk] = Int32(0)
                    union_counts[blk] = Int32(0)
                    block_req[blk] = Int32(-1)
                else:
                    smem_meta[0] = Int32(2)
                    smem_meta[1] = mg
                    smem_meta[2] = Int32(0)
                    smem_meta[3] = shared_r
                    block_req[blk] = shared_r
        cute.arch.barrier()

        mode = smem_meta[0]
        if mode == Int32(2):
            max_g = smem_meta[1]
            num_words = (max_g >> Int32(3)) + Int32(1)
            wi = tid
            while wi < num_words:
                st_shared_u32(map_addr + wi * Int32(4), Uint32(0))
                wi += Int32(128)
            cute.arch.barrier()

            my_req = smem_req[warp]
            my_qp = smem_qpos[warp]
            if my_req >= Int32(0):
                my_row = row0 + Int64(warp)
                my_topk_base = my_row * topk_stride
                idx = lane
                while idx < Int32(self.group_budget):
                    g = Int32(topk_group_ids[my_topk_base + Int64(idx)])
                    if g >= Int32(0) and g <= max_g:
                        w_off = (g >> Int32(3)) * Int32(4)
                        bit = Uint32(1) << Uint32(((g & Int32(7)) << Int32(2)) + warp)
                        _atomic_or_shared_u32(map_addr + w_off, bit)
                    idx += Int32(32)
                if lane == Int32(0):
                    tail_start = ((my_qp + Int32(1)) >> Int32(2)) << Int32(2)
                    if my_qp + Int32(1) > tail_start:
                        tg = tail_start >> Int32(2)
                        if tg <= max_g:
                            w_off = (tg >> Int32(3)) * Int32(4)
                            bit = Uint32(1) << Uint32(
                                ((tg & Int32(7)) << Int32(2)) + warp
                            )
                            _atomic_or_shared_u32(map_addr + w_off, bit)
            cute.arch.barrier()

            out_base = blk * Int64(self.max_union_groups)
            w_base = Int32(0)
            while w_base < num_words:
                w_idx = w_base + tid
                word = (
                    _ld_shared_u32(map_addr + w_idx * Int32(4))
                    if w_idx < num_words
                    else Uint32(0)
                )
                cnt = Int32(0)
                if word != Uint32(0):
                    for nib in cutlass.range_constexpr(8):
                        if ((word >> Uint32(nib * 4)) & Uint32(0xF)) != Uint32(0):
                            cnt += Int32(1)
                inc = cnt
                for sh in cutlass.range_constexpr(5):
                    d = Int32(1 << sh)
                    up = _shfl_up_i32(inc, d)
                    if lane >= d:
                        inc += up
                if lane == Int32(31):
                    smem_wsum[warp] = inc
                cute.arch.barrier()
                prev_warps = Int32(0)
                for ww in cutlass.range_constexpr(4):
                    if Int32(ww) < warp:
                        prev_warps += smem_wsum[ww]
                cur_total = smem_meta[2]
                out_pos = cur_total + prev_warps + inc - cnt
                if cnt > Int32(0):
                    g_base = w_idx << Int32(3)
                    for nib in cutlass.range_constexpr(8):
                        m4 = (word >> Uint32(nib * 4)) & Uint32(0xF)
                        if m4 != Uint32(0):
                            if out_pos < Int32(self.max_union_groups):
                                union_packed[out_base + Int64(out_pos)] = (
                                    Uint32(g_base + Int32(nib)) << Uint32(4)
                                ) | m4
                                out_pos += Int32(1)
                cute.arch.barrier()
                if tid == Int32(0):
                    smem_meta[2] = (
                        cur_total
                        + smem_wsum[0]
                        + smem_wsum[1]
                        + smem_wsum[2]
                        + smem_wsum[3]
                    )
                cute.arch.barrier()
                w_base += Int32(128)

            if tid == Int32(0):
                final_cnt = smem_meta[2]
                if final_cnt <= Int32(self.max_union_groups):
                    union_counts[blk] = final_cnt
                    block_mode[blk] = Int32(2)
                else:
                    union_counts[blk] = Int32(0)
                    block_mode[blk] = Int32(0)


class QsaFA2Cute4Q:
    """Single-stage 16 KB FA2 M-split 4Q FP8 QSA kernel with group-level KV streaming.

    Supports dense prefix (``mode == 1``), 4-query compressed-group union (``mode == 2``),
    all-padding blocks (``mode == 3``), and optional fused output gating + NVFP4 epilogue.
    """

    def __init__(
        self,
        *,
        heads_per_kv: int = 12,
        kv_heads: int = 2,
        head_dim: int = 256,
        page_shift: int = 6,
        req_is_i64: bool = True,
        has_descale: bool = True,
        epilogue_mode: str = "bf16",  # "bf16" | "gate_bf16" | "gate_nvfp4"
    ) -> None:
        self.heads_per_kv = int(heads_per_kv)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.page_shift = int(page_shift)
        self.group_page_shift = self.page_shift - 2
        self.group_page_mask = (1 << self.group_page_shift) - 1
        self.req_is_i64 = bool(req_is_i64)
        self.has_descale = bool(has_descale)
        self.epilogue_mode = str(epilogue_mode)
        self.threads = 128
        self.total_nvfp4_k_tiles = (self.kv_heads * self.heads_per_kv * self.head_dim) // 64

    @cute.jit
    def __call__(
        self,
        Q: cute.Pointer,
        K: cute.Pointer,
        V: cute.Pointer,
        K_descale: cute.Pointer,
        V_descale: cute.Pointer,
        BlockTable: cute.Pointer,
        ReqIds: cute.Pointer,
        QueryPos: cute.Pointer,
        UnionPacked: cute.Pointer,
        UnionCount: cute.Pointer,
        BlockMode: cute.Pointer,
        BlockReq: cute.Pointer,
        Out: cute.Pointer,
        Gate: cute.Pointer,
        OutNvfp4Val: cute.Pointer,
        OutNvfp4Scale: cute.Pointer,
        OutNvfp4Gscale: cute.Pointer,
        softmax_scale: Float32,
        n_blks: Int32,
        max_pages: Int32,
        bt_width: Int32,
        stride_u_blk: Int64,
        stride_q_row: Int64,
        stride_q_h: Int64,
        stride_k_p: Int64,
        stride_k_t: Int64,
        stride_k_h: Int64,
        stride_bt_b: Int64,
        stride_out_row: Int64,
        stride_out_h: Int64,
        stride_gate_row: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            Q,
            K,
            V,
            K_descale,
            V_descale,
            BlockTable,
            ReqIds,
            QueryPos,
            UnionPacked,
            UnionCount,
            BlockMode,
            BlockReq,
            Out,
            Gate,
            OutNvfp4Val,
            OutNvfp4Scale,
            OutNvfp4Gscale,
            softmax_scale,
            max_pages,
            bt_width,
            stride_u_blk,
            stride_q_row,
            stride_q_h,
            stride_k_p,
            stride_k_t,
            stride_k_h,
            stride_bt_b,
            stride_out_row,
            stride_out_h,
            stride_gate_row,
        ).launch(
            grid=(n_blks, self.kv_heads, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        Q: cute.Pointer,
        K: cute.Pointer,
        V: cute.Pointer,
        K_descale: cute.Pointer,
        V_descale: cute.Pointer,
        BlockTable: cute.Pointer,
        ReqIds: cute.Pointer,
        QueryPos: cute.Pointer,
        UnionPacked: cute.Pointer,
        UnionCount: cute.Pointer,
        BlockMode: cute.Pointer,
        BlockReq: cute.Pointer,
        Out: cute.Pointer,
        Gate: cute.Pointer,
        OutNvfp4Val: cute.Pointer,
        OutNvfp4Scale: cute.Pointer,
        OutNvfp4Gscale: cute.Pointer,
        softmax_scale: Float32,
        max_pages: Int32,
        bt_width: Int32,
        stride_u_blk: Int64,
        stride_q_row: Int64,
        stride_q_h: Int64,
        stride_k_p: Int64,
        stride_k_t: Int64,
        stride_k_h: Int64,
        stride_bt_b: Int64,
        stride_out_row: Int64,
        stride_out_h: Int64,
        stride_gate_row: Int64,
    ) -> None:
        blk_u, kvh_u, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        blk = Int64(blk_u)
        kv_h = Int64(kvh_u)
        tid = Int32(tid_u)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        row0 = blk * Int64(4)
        my_row = row0 + Int64(warp)

        mode = Int32(BlockMode[blk])
        if mode == Int32(3):
            if cutlass.const_expr(self.epilogue_mode == "gate_nvfp4"):
                row_i32 = Int32(my_row)
                row_tile = row_i32 >> Int32(7)
                row_in = row_i32 & Int32(127)
                row_sub = row_in & Int32(31)
                row_chunk = row_in >> Int32(5)
                val_row_bytes = Int64(self.kv_heads * self.heads_per_kv * 128)
                val_base = Int64(OutNvfp4Val.toint()) + my_row * val_row_bytes + kv_h * Int64(self.heads_per_kv * 128)
                sf_base = Int64(OutNvfp4Scale.toint())
                for h_l in cutlass.range_constexpr(self.heads_per_kv):
                    st_global_u32(val_base + Int64(h_l * 128 + lane * Int32(4)), Uint32(0))
                    if (lane & Int32(7)) == Int32(0):
                        k_tile = (
                            Int32(kv_h) * Int32(self.heads_per_kv * 4)
                            + Int32(h_l * 4)
                            + (lane >> Int32(3))
                        )
                        sf_off = (
                            (Int64(row_tile) * Int64(self.total_nvfp4_k_tiles) + Int64(k_tile)) * Int64(512)
                            + Int64(row_sub * Int32(16) + row_chunk * Int32(4))
                        )
                        st_global_u32(sf_base + sf_off, Uint32(0))
            else:
                out_base = Int64(Out.toint()) + (my_row * stride_out_row + kv_h * Int64(self.heads_per_kv) * stride_out_h) * Int64(2)
                for h_l in cutlass.range_constexpr(self.heads_per_kv):
                    st_global_v4_u32(
                        out_base + (Int64(h_l) * stride_out_h + Int64(lane * Int32(8))) * Int64(2),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
        elif mode != Int32(0):
            self._run_active(
                blk, kv_h, tid, warp, lane, my_row, mode,
                Q, K, V, K_descale, V_descale, BlockTable, ReqIds, QueryPos,
                UnionPacked, UnionCount, BlockReq, Out, Gate,
                OutNvfp4Val, OutNvfp4Scale, OutNvfp4Gscale,
                softmax_scale, max_pages, bt_width, stride_u_blk,
                stride_q_row, stride_q_h, stride_k_p, stride_k_t, stride_k_h,
                stride_bt_b, stride_out_row, stride_out_h, stride_gate_row,
            )

    @cute.jit
    def _run_active(
        self,
        blk: Int64, kv_h: Int64, tid: Int32, warp: Int32, lane: Int32, my_row: Int64, mode: Int32,
        Q: cute.Pointer, K: cute.Pointer, V: cute.Pointer,
        K_descale: cute.Pointer, V_descale: cute.Pointer,
        BlockTable: cute.Pointer, ReqIds: cute.Pointer, QueryPos: cute.Pointer,
        UnionPacked: cute.Pointer, UnionCount: cute.Pointer, BlockReq: cute.Pointer,
        Out: cute.Pointer, Gate: cute.Pointer,
        OutNvfp4Val: cute.Pointer, OutNvfp4Scale: cute.Pointer, OutNvfp4Gscale: cute.Pointer,
        softmax_scale: Float32, max_pages: Int32, bt_width: Int32, stride_u_blk: Int64,
        stride_q_row: Int64, stride_q_h: Int64, stride_k_p: Int64, stride_k_t: Int64, stride_k_h: Int64,
        stride_bt_b: Int64, stride_out_row: Int64, stride_out_h: Int64, stride_gate_row: Int64,
    ) -> None:

        gid = lane >> Int32(2)
        t4 = lane & Int32(3)
        my_qbit = Int32(1) << warp

        allocator = cutlass.utils.SmemAllocator()
        smem_k = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((32 * 256,)), byte_alignment=128
        )
        smem_v = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((32 * 256,)), byte_alignment=128
        )
        smem_off = allocator.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((64,)), byte_alignment=16
        )
        smem_msk = allocator.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((64,)), byte_alignment=16
        )
        smem_pos = allocator.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((64,)), byte_alignment=16
        )
        smem_qs = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((4 * 16,)), byte_alignment=16
        )

        k_addr_base = shared_ptr_to_u32(smem_k.iterator)
        v_addr_base = shared_ptr_to_u32(smem_v.iterator)
        q_warp_smem = (
            (k_addr_base + warp * Int32(4096))
            if warp < Int32(2)
            else (v_addr_base + (warp - Int32(2)) * Int32(4096))
        )

        req = Int64(BlockReq[blk])
        my_req = Int32(ReqIds[my_row])
        my_qpos = Int32(QueryPos[my_row]) if my_req >= Int32(0) else Int32(-1)
        k_scale = Float32(K_descale[Int32(0)]) if cutlass.const_expr(self.has_descale) else Float32(1.0)
        v_scale = Float32(V_descale[Int32(0)]) if cutlass.const_expr(self.has_descale) else Float32(1.0)
        base_scale = softmax_scale * k_scale * Float32(1.4426950408889634)

        for h_local in cutlass.range_constexpr(16):
            if cutlass.const_expr(h_local < self.heads_per_kv):
                if my_req >= Int32(0):
                    q_g_off = (
                        Int64(Q.toint())
                        + (
                            my_row * stride_q_row
                            + (kv_h * Int64(self.heads_per_kv) + Int64(h_local)) * stride_q_h
                            + Int64(lane * Int32(8))
                        )
                        * Int64(2)
                    )
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(q_g_off)
                    qf = cute.make_rmem_tensor((8,), Float32)
                    amax = Float32(0.0)
                    f0, f1 = bfloat2_to_float2_scaled(w0, Float32(1.0))
                    qf[0] = f0; qf[1] = f1; amax = fmax_f32(amax, fmax_f32(fabs_f32(f0), fabs_f32(f1)))
                    f2, f3 = bfloat2_to_float2_scaled(w1, Float32(1.0))
                    qf[2] = f2; qf[3] = f3; amax = fmax_f32(amax, fmax_f32(fabs_f32(f2), fabs_f32(f3)))
                    f4, f5 = bfloat2_to_float2_scaled(w2, Float32(1.0))
                    qf[4] = f4; qf[5] = f5; amax = fmax_f32(amax, fmax_f32(fabs_f32(f4), fabs_f32(f5)))
                    f6, f7 = bfloat2_to_float2_scaled(w3, Float32(1.0))
                    qf[6] = f6; qf[7] = f7; amax = fmax_f32(amax, fmax_f32(fabs_f32(f6), fabs_f32(f7)))
                    for sh in cutlass.range_constexpr(5):
                        amax = fmax_f32(amax, _shfl_xor_f32(amax, Int32(16 >> sh)))
                    qs = fmax_f32(amax, Float32(1.0e-6)) * Float32(1.0 / 256.0)
                    inv_qs = Float32(1.0) / qs
                    q01 = _cvt_f32x2_to_e4m3x2_u16(qf[0] * inv_qs, qf[1] * inv_qs)
                    q23 = _cvt_f32x2_to_e4m3x2_u16(qf[2] * inv_qs, qf[3] * inv_qs)
                    q45 = _cvt_f32x2_to_e4m3x2_u16(qf[4] * inv_qs, qf[5] * inv_qs)
                    q67 = _cvt_f32x2_to_e4m3x2_u16(qf[6] * inv_qs, qf[7] * inv_qs)
                    st_shared_u32(q_warp_smem + Int32(h_local * 256) + lane * Int32(8), q01 | (q23 << Uint32(16)))
                    st_shared_u32(q_warp_smem + Int32(h_local * 256) + lane * Int32(8) + Int32(4), q45 | (q67 << Uint32(16)))
                    if lane == Int32(0):
                        smem_qs[warp * Int32(16) + Int32(h_local)] = qs * base_scale
                else:
                    st_shared_u32(q_warp_smem + Int32(h_local * 256) + lane * Int32(8), Uint32(0))
                    st_shared_u32(q_warp_smem + Int32(h_local * 256) + lane * Int32(8) + Int32(4), Uint32(0))
                    if lane == Int32(0):
                        smem_qs[warp * Int32(16) + Int32(h_local)] = Float32(0.0)
            else:
                st_shared_u32(q_warp_smem + Int32(h_local * 256) + lane * Int32(8), Uint32(0))
                st_shared_u32(q_warp_smem + Int32(h_local * 256) + lane * Int32(8) + Int32(4), Uint32(0))
                if lane == Int32(0):
                    smem_qs[warp * Int32(16) + Int32(h_local)] = Float32(0.0)

        cute.arch.barrier()
        qks0 = smem_qs[warp * Int32(16) + gid]
        qks1 = smem_qs[warp * Int32(16) + gid + Int32(8)]

        q_frags = cute.make_rmem_tensor((8, 4), Uint32)
        qa_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        qa_col = (lane >> Int32(4)) * Int32(16)
        for ks in cutlass.range_constexpr(8):
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                q_warp_smem + qa_row * Int32(256) + Int32(ks * 32) + qa_col
            )
            q_frags[ks, 0] = a0
            q_frags[ks, 1] = a1
            q_frags[ks, 2] = a2
            q_frags[ks, 3] = a3
        cute.arch.barrier()

        acc = cute.make_rmem_tensor((32, 4), Float32)
        for j in cutlass.range_constexpr(32):
            acc[j, 0] = Float32(0.0)
            acc[j, 1] = Float32(0.0)
            acc[j, 2] = Float32(0.0)
            acc[j, 3] = Float32(0.0)
        m_r0 = Float32(-1.0e20)
        m_r1 = Float32(-1.0e20)
        l_r0 = Float32(0.0)
        l_r1 = Float32(0.0)

        kb_row = lane & Int32(7)
        kb_col16 = (lane >> Int32(3)) & Int32(1)
        lane16 = lane & Int32(15)
        v_swiz = lane16 & Int32(7)
        k_base_ptr = Int64(K.toint()) + kv_h * stride_k_h
        v_base_ptr = Int64(V.toint()) + kv_h * stride_k_h
        u_base = blk * stride_u_blk
        u_groups = Int32(UnionCount[blk])
        cp_c16 = tid & Int32(15)
        cp_col = cp_c16 * Int32(16)
        cp_r0 = tid >> Int32(4)
        stride_p_256 = Int32(stride_k_p >> Int64(8))
        stride_t_256 = Int32(stride_k_t >> Int64(8))
        bt_row_base = req * stride_bt_b

        num_tiles = (u_groups + Int32(7)) >> Int32(3)

        # Preload tile 0 group metadata into ping-pong slot 0 (only 8 threads!)
        if tid < Int32(8) and num_tiles > Int32(0):
            base_off256 = Int32(-1)
            m4 = Int32(0)
            base_pos = Int32(0x7FFFFFFF)
            if tid < u_groups:
                g = Int32(0)
                if mode == Int32(1):
                    g = tid
                    m4 = Int32(15)
                else:
                    pk = Uint32(UnionPacked[u_base + Int64(tid)])
                    g = Int32(pk >> Uint32(4))
                    m4 = Int32(pk & Uint32(15))
                pg = g >> Int32(self.group_page_shift)
                if pg >= Int32(0) and pg < bt_width:
                    phys = Int32(BlockTable[bt_row_base + Int64(pg)])
                    if phys >= Int32(0) and phys < max_pages:
                        tok0_in = (g & Int32(self.group_page_mask)) << Int32(2)
                        base_off256 = phys * stride_p_256 + tok0_in * stride_t_256
                        base_pos = g << Int32(2)
                    else:
                        m4 = Int32(0)
                else:
                    m4 = Int32(0)
            for sub in cutlass.range_constexpr(4):
                smem_off[tid * Int32(4) + Int32(sub)] = (
                    (base_off256 + Int32(sub) * stride_t_256)
                    if base_off256 >= Int32(0)
                    else Int32(-1)
                )
                smem_msk[tid * Int32(4) + Int32(sub)] = m4
                smem_pos[tid * Int32(4) + Int32(sub)] = (
                    (base_pos + Int32(sub)) if base_off256 >= Int32(0) else Int32(0x7FFFFFFF)
                )
        cute.arch.barrier()

        if num_tiles > Int32(0):
            for r_step in cutlass.range_constexpr(4):
                r_idx = cp_r0 + Int32(r_step * 8)
                off256 = smem_off[r_idx]
                swiz_c16 = cp_c16 ^ (r_idx & Int32(7))
                valid_b = Int32(16) if off256 >= Int32(0) else Int32(0)
                safe_off = Int64(off256 if off256 >= Int32(0) else Int32(0)) * Int64(256) + Int64(cp_col)
                _cp_async4_zero_or_load(
                    k_addr_base + r_idx * Int32(256) + swiz_c16 * Int32(16),
                    k_base_ptr + safe_off,
                    valid_b,
                )
            _cp_async_commit()

        tile = Int32(0)
        while tile < num_tiles:
            cur_slot = (tile & Int32(1)) * Int32(32)
            nxt_slot = ((tile + Int32(1)) & Int32(1)) * Int32(32)

            _cp_async_wait_0()
            cute.arch.barrier()

            for r_step in cutlass.range_constexpr(4):
                r_idx = cp_r0 + Int32(r_step * 8)
                off256 = smem_off[cur_slot + r_idx]
                swiz_c16 = cp_c16 ^ (r_idx & Int32(7))
                valid_b = Int32(16) if off256 >= Int32(0) else Int32(0)
                safe_off = Int64(off256 if off256 >= Int32(0) else Int32(0)) * Int64(256) + Int64(cp_col)
                _cp_async4_zero_or_load(
                    v_addr_base + r_idx * Int32(256) + swiz_c16 * Int32(16),
                    v_base_ptr + safe_off,
                    valid_b,
                )
            _cp_async_commit()

            nxt_tile = tile + Int32(1)
            if tid < Int32(8) and nxt_tile < num_tiles:
                g_idx = (nxt_tile << Int32(3)) + tid
                base_off256 = Int32(-1)
                m4 = Int32(0)
                base_pos = Int32(0x7FFFFFFF)
                if g_idx < u_groups:
                    g = Int32(0)
                    if mode == Int32(1):
                        g = g_idx
                        m4 = Int32(15)
                    else:
                        pk = Uint32(UnionPacked[u_base + Int64(g_idx)])
                        g = Int32(pk >> Uint32(4))
                        m4 = Int32(pk & Uint32(15))
                    pg = g >> Int32(self.group_page_shift)
                    if pg >= Int32(0) and pg < bt_width:
                        phys = Int32(BlockTable[bt_row_base + Int64(pg)])
                        if phys >= Int32(0) and phys < max_pages:
                            tok0_in = (g & Int32(self.group_page_mask)) << Int32(2)
                            base_off256 = phys * stride_p_256 + tok0_in * stride_t_256
                            base_pos = g << Int32(2)
                        else:
                            m4 = Int32(0)
                    else:
                        m4 = Int32(0)
                for sub in cutlass.range_constexpr(4):
                    smem_off[nxt_slot + tid * Int32(4) + Int32(sub)] = (
                        (base_off256 + Int32(sub) * stride_t_256)
                        if base_off256 >= Int32(0)
                        else Int32(-1)
                    )
                    smem_msk[nxt_slot + tid * Int32(4) + Int32(sub)] = m4
                    smem_pos[nxt_slot + tid * Int32(4) + Int32(sub)] = (
                        (base_pos + Int32(sub)) if base_off256 >= Int32(0) else Int32(0x7FFFFFFF)
                    )

            # Warp-uniform check: does this query attend to any of the 8 groups in this tile?
            has_any = Int32(0)
            for g_i in cutlass.range_constexpr(8):
                g_off_s = cur_slot + Int32(g_i * 4)
                if ((smem_msk[g_off_s] & my_qbit) != Int32(0)) and (smem_pos[g_off_s] <= my_qpos):
                    has_any = Int32(1)

            pa0 = Uint32(0)
            pa1 = Uint32(0)
            pa2 = Uint32(0)
            pa3 = Uint32(0)
            if has_any != Int32(0):
                s = cute.make_rmem_tensor((4, 4), Float32)
                for nt in cutlass.range_constexpr(4):
                    s[nt, 0] = Float32(0.0)
                    s[nt, 1] = Float32(0.0)
                    s[nt, 2] = Float32(0.0)
                    s[nt, 3] = Float32(0.0)
                for ks in cutlass.range_constexpr(8):
                    c16_swiz = (Int32(ks * 2) + kb_col16) ^ kb_row
                    a0, a1, a2, a3 = q_frags[ks, 0], q_frags[ks, 1], q_frags[ks, 2], q_frags[ks, 3]
                    for nt in cutlass.range_constexpr(4):
                        b0, b1 = ldmatrix_m8n8x2_b16(
                            k_addr_base + (Int32(nt * 8) + kb_row) * Int32(256) + c16_swiz * Int32(16)
                        )
                        s[nt, 0], s[nt, 1], s[nt, 2], s[nt, 3] = mma_m16n8k32_f32_e4m3(
                            s[nt, 0], s[nt, 1], s[nt, 2], s[nt, 3], a0, a1, a2, a3, b0, b1
                        )

                mx0 = m_r0
                mx1 = m_r1
                v_flags = cute.make_rmem_tensor((4, 2), Int32)
                for nt in cutlass.range_constexpr(4):
                    k_idx0 = cur_slot + Int32(nt * 8) + t4 * Int32(2)
                    v0 = Int32(1) if (((smem_msk[k_idx0] & my_qbit) != Int32(0)) and (smem_pos[k_idx0] <= my_qpos)) else Int32(0)
                    v1 = Int32(1) if (((smem_msk[k_idx0 + Int32(1)] & my_qbit) != Int32(0)) and (smem_pos[k_idx0 + Int32(1)] <= my_qpos)) else Int32(0)
                    v_flags[nt, 0] = v0
                    v_flags[nt, 1] = v1
                    s[nt, 0] = s[nt, 0] * qks0 if v0 != Int32(0) else Float32(-1.0e20)
                    s[nt, 1] = s[nt, 1] * qks0 if v1 != Int32(0) else Float32(-1.0e20)
                    s[nt, 2] = s[nt, 2] * qks1 if v0 != Int32(0) else Float32(-1.0e20)
                    s[nt, 3] = s[nt, 3] * qks1 if v1 != Int32(0) else Float32(-1.0e20)
                    mx0 = fmax_f32(mx0, fmax_f32(s[nt, 0], s[nt, 1]))
                    mx1 = fmax_f32(mx1, fmax_f32(s[nt, 2], s[nt, 3]))
                mx0 = fmax_f32(mx0, _shfl_xor_f32(mx0, Int32(1)))
                mx0 = fmax_f32(mx0, _shfl_xor_f32(mx0, Int32(2)))
                mx1 = fmax_f32(mx1, _shfl_xor_f32(mx1, Int32(1)))
                mx1 = fmax_f32(mx1, _shfl_xor_f32(mx1, Int32(2)))

                if mx0 > m_r0:
                    alpha0 = _exp2_approx(m_r0 - mx0)
                    for j in cutlass.range_constexpr(32):
                        acc[j, 0] *= alpha0
                        acc[j, 1] *= alpha0
                    l_r0 *= alpha0
                    m_r0 = mx0
                if mx1 > m_r1:
                    alpha1 = _exp2_approx(m_r1 - mx1)
                    for j in cutlass.range_constexpr(32):
                        acc[j, 2] *= alpha1
                        acc[j, 3] *= alpha1
                    l_r1 *= alpha1
                    m_r1 = mx1

                ls0 = Float32(0.0)
                ls1 = Float32(0.0)
                p0_u16 = cute.make_rmem_tensor((4,), Uint32)
                p1_u16 = cute.make_rmem_tensor((4,), Uint32)
                for nt in cutlass.range_constexpr(4):
                    v0 = v_flags[nt, 0]
                    v1 = v_flags[nt, 1]
                    e0 = _exp2_approx(s[nt, 0] - mx0) if v0 != Int32(0) else Float32(0.0)
                    e1 = _exp2_approx(s[nt, 1] - mx0) if v1 != Int32(0) else Float32(0.0)
                    e2 = _exp2_approx(s[nt, 2] - mx1) if v0 != Int32(0) else Float32(0.0)
                    e3 = _exp2_approx(s[nt, 3] - mx1) if v1 != Int32(0) else Float32(0.0)
                    ls0 += e0 + e1
                    ls1 += e2 + e3
                    p0_u16[nt] = _cvt_f32x2_to_e4m3x2_u16(e0 * Float32(256.0), e1 * Float32(256.0))
                    p1_u16[nt] = _cvt_f32x2_to_e4m3x2_u16(e2 * Float32(256.0), e3 * Float32(256.0))
                ls0 += _shfl_xor_f32(ls0, Int32(1))
                ls0 += _shfl_xor_f32(ls0, Int32(2))
                ls1 += _shfl_xor_f32(ls1, Int32(1))
                ls1 += _shfl_xor_f32(ls1, Int32(2))
                l_r0 += ls0
                l_r1 += ls1

                g_base = gid * Int32(4)
                src_lo = g_base + (t4 & Int32(1)) * Int32(2)
                src_hi = src_lo + Int32(1)
                lo0_a = _shfl_idx_u32(p0_u16[0], src_lo)
                hi0_a = _shfl_idx_u32(p0_u16[0], src_hi)
                lo0_b = _shfl_idx_u32(p0_u16[1], src_lo)
                hi0_b = _shfl_idx_u32(p0_u16[1], src_hi)
                pa0 = (lo0_a | (hi0_a << Uint32(16))) if t4 < Int32(2) else (lo0_b | (hi0_b << Uint32(16)))

                lo1_a = _shfl_idx_u32(p1_u16[0], src_lo)
                hi1_a = _shfl_idx_u32(p1_u16[0], src_hi)
                lo1_b = _shfl_idx_u32(p1_u16[1], src_lo)
                hi1_b = _shfl_idx_u32(p1_u16[1], src_hi)
                pa1 = (lo1_a | (hi1_a << Uint32(16))) if t4 < Int32(2) else (lo1_b | (hi1_b << Uint32(16)))

                lo2_a = _shfl_idx_u32(p0_u16[2], src_lo)
                hi2_a = _shfl_idx_u32(p0_u16[2], src_hi)
                lo2_b = _shfl_idx_u32(p0_u16[3], src_lo)
                hi2_b = _shfl_idx_u32(p0_u16[3], src_hi)
                pa2 = (lo2_a | (hi2_a << Uint32(16))) if t4 < Int32(2) else (lo2_b | (hi2_b << Uint32(16)))

                lo3_a = _shfl_idx_u32(p1_u16[2], src_lo)
                hi3_a = _shfl_idx_u32(p1_u16[2], src_hi)
                lo3_b = _shfl_idx_u32(p1_u16[3], src_lo)
                hi3_b = _shfl_idx_u32(p1_u16[3], src_hi)
                pa3 = (lo3_a | (hi3_a << Uint32(16))) if t4 < Int32(2) else (lo3_b | (hi3_b << Uint32(16)))

            _cp_async_wait_0()
            cute.arch.barrier()

            if nxt_tile < num_tiles:
                for r_step in cutlass.range_constexpr(4):
                    r_idx = cp_r0 + Int32(r_step * 8)
                    off256 = smem_off[nxt_slot + r_idx]
                    swiz_c16 = cp_c16 ^ (r_idx & Int32(7))
                    valid_b = Int32(16) if off256 >= Int32(0) else Int32(0)
                    safe_off = Int64(off256 if off256 >= Int32(0) else Int32(0)) * Int64(256) + Int64(cp_col)
                    _cp_async4_zero_or_load(
                        k_addr_base + r_idx * Int32(256) + swiz_c16 * Int32(16),
                        k_base_ptr + safe_off,
                        valid_b,
                    )
                _cp_async_commit()

            if has_any != Int32(0):
                for g16 in cutlass.range_constexpr(16):
                    c16_sw = Int32(g16) ^ v_swiz
                    f0_lo, f1_lo = ldmatrix_m16n16x1_trans_b8(
                        v_addr_base + lane16 * Int32(256) + c16_sw * Int32(16)
                    )
                    f0_hi, f1_hi = ldmatrix_m16n16x1_trans_b8(
                        v_addr_base + (Int32(16) + lane16) * Int32(256) + c16_sw * Int32(16)
                    )
                    j0 = g16 * 2
                    j1 = g16 * 2 + 1
                    acc[j0, 0], acc[j0, 1], acc[j0, 2], acc[j0, 3] = mma_m16n8k32_f32_e4m3(
                        acc[j0, 0], acc[j0, 1], acc[j0, 2], acc[j0, 3], pa0, pa1, pa2, pa3, f0_lo, f0_hi
                    )
                    acc[j1, 0], acc[j1, 1], acc[j1, 2], acc[j1, 3] = mma_m16n8k32_f32_e4m3(
                        acc[j1, 0], acc[j1, 1], acc[j1, 2], acc[j1, 3], pa0, pa1, pa2, pa3, f1_lo, f1_hi
                    )
            tile += Int32(1)
        cute.arch.barrier()

        inv0 = (
            (v_scale * Float32(1.0 / 256.0)) / fmax_f32(l_r0, Float32(1.0e-20))
            if (l_r0 > Float32(0.0) and my_req >= Int32(0))
            else Float32(0.0)
        )
        inv1 = (
            (v_scale * Float32(1.0 / 256.0)) / fmax_f32(l_r1, Float32(1.0e-20))
            if (l_r1 > Float32(0.0) and my_req >= Int32(0))
            else Float32(0.0)
        )

        nv_gscale = Float32(0.0)
        nv_inv_g = Float32(0.0)
        if cutlass.const_expr(self.epilogue_mode == "gate_nvfp4"):
            nv_gscale = Float32(OutNvfp4Gscale[Int32(0)])
            nv_inv_g = Float32(1.0) / nv_gscale

        for pass_w in cutlass.range_constexpr(2):
            if (warp >> Int32(1)) == Int32(pass_w):
                dst_s = k_addr_base if (warp & Int32(1)) == Int32(0) else v_addr_base
                for j in cutlass.range_constexpr(32):
                    c_col = Int32(j * 8) + t4 * Int32(2)
                    st_shared_u32(
                        dst_s + (gid * Int32(256) + c_col) * Int32(2),
                        pack_f32x2_to_bfloat2(acc[j, 0] * inv0, acc[j, 1] * inv0),
                    )
                    st_shared_u32(
                        dst_s + ((gid + Int32(8)) * Int32(256) + c_col) * Int32(2),
                        pack_f32x2_to_bfloat2(acc[j, 2] * inv1, acc[j, 3] * inv1),
                    )
                if cutlass.const_expr(self.epilogue_mode == "gate_nvfp4"):
                    row_i32 = Int32(my_row)
                    row_tile = row_i32 >> Int32(7)
                    row_in = row_i32 & Int32(127)
                    row_sub = row_in & Int32(31)
                    row_chunk = row_in >> Int32(5)
                    val_row_bytes = Int64(self.kv_heads * self.heads_per_kv * 128)
                    val_base = (
                        Int64(OutNvfp4Val.toint())
                        + my_row * val_row_bytes
                        + kv_h * Int64(self.heads_per_kv * 128)
                    )
                    sf_base = Int64(OutNvfp4Scale.toint())
                    gate_base = (
                        Int64(Gate.toint())
                        + (my_row * stride_gate_row + kv_h * Int64(self.heads_per_kv * 256))
                        * Int64(2)
                    )
                    for h_l in cutlass.range_constexpr(self.heads_per_kv):
                        w0, w1, w2, w3 = ld_shared_v4_u32(
                            dst_s + (Int32(h_l * 256) + lane * Int32(8)) * Int32(2)
                        )
                        gv = cute.make_rmem_tensor((8,), Float32)
                        amax = Float32(0.0)
                        if my_req >= Int32(0):
                            g0, g1, g2, g3 = ld_global_cs_v4_u32(
                                gate_base + Int64(h_l * 256 + lane * Int32(8)) * Int64(2)
                            )
                            aw = (w0, w1, w2, w3)
                            gw = (g0, g1, g2, g3)
                            for p_i in cutlass.range_constexpr(4):
                                a_lo, a_hi = bfloat2_to_float2_scaled(aw[p_i], Float32(1.0))
                                g_lo, g_hi = bfloat2_to_float2_scaled(gw[p_i], Float32(1.0))
                                gl = a_lo * _sigmoid_bf16_f32(g_lo)
                                gh = a_hi * _sigmoid_bf16_f32(g_hi)
                                gv[p_i * 2] = gl
                                gv[p_i * 2 + 1] = gh
                                amax = fmax_f32(amax, fmax_f32(fabs_f32(gl), fabs_f32(gh)))
                        else:
                            for idx_z in cutlass.range_constexpr(8):
                                gv[idx_z] = Float32(0.0)
                        grp_amax = fmax_f32(amax, _shfl_xor_f32(amax, Int32(1)))
                        sf_u8 = cvt_f32_to_e4m3(grp_amax * Float32(1.0 / 6.0) * nv_gscale)
                        sf_f = fp8_e4m3_to_f32(sf_u8)
                        inv_s = (
                            nv_gscale * _rcp_approx_ftz(sf_f)
                            if sf_f > Float32(0.0)
                            else Float32(0.0)
                        )
                        packed = cvt_e2m1x8_f32(
                            gv[0] * inv_s,
                            gv[1] * inv_s,
                            gv[2] * inv_s,
                            gv[3] * inv_s,
                            gv[4] * inv_s,
                            gv[5] * inv_s,
                            gv[6] * inv_s,
                            gv[7] * inv_s,
                        )
                        st_global_u32(val_base + Int64(h_l * 128 + lane * Int32(4)), packed)
                        s0 = sf_u8 & Uint32(0xFF)
                        s1 = _shfl_xor_u32(s0, Int32(2))
                        s01 = s0 | (s1 << Uint32(8))
                        s23 = _shfl_xor_u32(s01, Int32(4))
                        sf_u32 = s01 | (s23 << Uint32(16))
                        if (lane & Int32(7)) == Int32(0):
                            k_tile = (
                                Int32(kv_h) * Int32(self.heads_per_kv * 4)
                                + Int32(h_l * 4)
                                + (lane >> Int32(3))
                            )
                            sf_off = (
                                (
                                    Int64(row_tile) * Int64(self.total_nvfp4_k_tiles)
                                    + Int64(k_tile)
                                )
                                * Int64(512)
                                + Int64(row_sub * Int32(16) + row_chunk * Int32(4))
                            )
                            st_global_u32(sf_base + sf_off, sf_u32)
                elif cutlass.const_expr(self.epilogue_mode == "gate_bf16"):
                    out_base = (
                        Int64(Out.toint())
                        + (my_row * stride_out_row + kv_h * Int64(self.heads_per_kv) * stride_out_h)
                        * Int64(2)
                    )
                    for h_l in cutlass.range_constexpr(self.heads_per_kv):
                        w0, w1, w2, w3 = ld_shared_v4_u32(
                            dst_s + (Int32(h_l * 256) + lane * Int32(8)) * Int32(2)
                        )
                        g_logit = Float32(
                            Gate[my_row * stride_gate_row + kv_h * Int64(self.heads_per_kv) + Int64(h_l)]
                        )
                        gs = _sigmoid_bf16_f32(g_logit)
                        a0, a1 = bfloat2_to_float2_scaled(w0, gs)
                        a2, a3 = bfloat2_to_float2_scaled(w1, gs)
                        a4, a5 = bfloat2_to_float2_scaled(w2, gs)
                        a6, a7 = bfloat2_to_float2_scaled(w3, gs)
                        st_global_v4_u32(
                            out_base + (Int64(h_l) * stride_out_h + Int64(lane * Int32(8))) * Int64(2),
                            pack_f32x2_to_bfloat2(a0, a1),
                            pack_f32x2_to_bfloat2(a2, a3),
                            pack_f32x2_to_bfloat2(a4, a5),
                            pack_f32x2_to_bfloat2(a6, a7),
                        )
                else:
                    out_base = (
                        Int64(Out.toint())
                        + (my_row * stride_out_row + kv_h * Int64(self.heads_per_kv) * stride_out_h)
                        * Int64(2)
                    )
                    for h_l in cutlass.range_constexpr(self.heads_per_kv):
                        w0, w1, w2, w3 = ld_shared_v4_u32(
                            dst_s + (Int32(h_l * 256) + lane * Int32(8)) * Int32(2)
                        )
                        st_global_v4_u32(
                            out_base + (Int64(h_l) * stride_out_h + Int64(lane * Int32(8))) * Int64(2),
                            w0,
                            w1,
                            w2,
                            w3,
                        )
            cute.arch.barrier()


def _get_union_kernel(
    *,
    device_ordinal: int,
    group_budget: int,
    max_union_groups: int,
    req_is_i64: bool,
):
    compile_key = (int(group_budget), int(max_union_groups), bool(req_is_i64))
    key = (int(device_ordinal), compile_key)
    raw = _UNION_CACHE.get(key)
    if raw is None:
        kernel = QsaGroupUnion4Q(
            group_budget=group_budget,
            max_union_groups=max_union_groups,
            req_is_i64=req_is_i64,
        )
        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
        req_ty = Int64 if req_is_i64 else Int32
        raw = b12x_compile(
            kernel,
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(req_ty, 16, cute.AddressSpace.gmem, assumed_align=req_ty.width // 8),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int64(group_budget),
            Int32(0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.qsa.group_union_4q", 1, compile_key
            ),
        )
        _UNION_CACHE[key] = raw
    return raw


def _get_attn_kernel(
    *,
    device_ordinal: int,
    heads_per_kv: int,
    kv_heads: int,
    head_dim: int,
    page_shift: int,
    req_is_i64: bool,
    has_descale: bool,
    epilogue_mode: str,
):
    compile_key = (
        int(heads_per_kv),
        int(kv_heads),
        int(head_dim),
        int(page_shift),
        bool(req_is_i64),
        bool(has_descale),
        str(epilogue_mode),
    )
    key = (int(device_ordinal), compile_key)
    raw = _ATTN_CACHE.get(key)
    if raw is None:
        kernel = QsaFA2Cute4Q(
            heads_per_kv=heads_per_kv,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_shift=page_shift,
            req_is_i64=req_is_i64,
            has_descale=has_descale,
            epilogue_mode=epilogue_mode,
        )
        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
        req_ty = Int64 if req_is_i64 else Int32
        raw = b12x_compile(
            kernel,
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(req_ty, 16, cute.AddressSpace.gmem, assumed_align=req_ty.width // 8),
            make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Float32(0.0625),
            Int32(1),
            Int32(1),
            Int32(1),
            Int64(2056),
            Int64(24 * 256),
            Int64(256),
            Int64(64 * 2 * 256),
            Int64(2 * 256),
            Int64(256),
            Int64(1),
            Int64(24 * 256),
            Int64(256),
            Int64(24 * 256),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.qsa.fa2_fp8_4q", 3, compile_key
            ),
        )
        _ATTN_CACHE[key] = raw
    return raw


def union_workspace_bytes(n_blks: int, max_union_groups: int) -> int:
    packed_bytes = int(n_blks) * int(max_union_groups) * 4
    meta_bytes = int(n_blks) * 4
    return ((packed_bytes + 255) // 256) * 256 + 3 * (((meta_bytes + 255) // 256) * 256)


def compile_fp8_cute_4q(
    *,
    device_ordinal: int,
    heads_per_kv: int,
    kv_heads: int,
    head_dim: int,
    page_shift: int,
    group_budget: int,
    req_is_i64: bool,
    has_descale: bool,
    epilogue_mode: str = "bf16",
) -> tuple[object, object]:
    max_union_groups = int(group_budget) * 4 + 8
    with torch.cuda.device(int(device_ordinal)):
        union_raw = _get_union_kernel(
            device_ordinal=int(device_ordinal),
            group_budget=int(group_budget),
            max_union_groups=max_union_groups,
            req_is_i64=bool(req_is_i64),
        )
        attn_raw = _get_attn_kernel(
            device_ordinal=int(device_ordinal),
            heads_per_kv=int(heads_per_kv),
            kv_heads=int(kv_heads),
            head_dim=int(head_dim),
            page_shift=int(page_shift),
            req_is_i64=bool(req_is_i64),
            has_descale=bool(has_descale),
            epilogue_mode=str(epilogue_mode),
        )
    return union_raw, attn_raw


def launch_fp8_cute_4q(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    topk_group_ids: torch.Tensor,
    union_workspace: torch.Tensor,
    output: torch.Tensor,
    softmax_scale: float,
    rows: int,
    dense_prefix_limit: int = 0,
    output_gate: torch.Tensor | None = None,
    out_nvfp4_val: torch.Tensor | None = None,
    out_nvfp4_scale: torch.Tensor | None = None,
    out_nvfp4_gscale: torch.Tensor | None = None,
    prepared_union: object | None = None,
    prepared_attn: object | None = None,
) -> torch.Tensor:
    """Run 4-query group union + single-stage 16 KB FA2 FP8 QSA and return ``block_mode``."""
    n_blks = int(rows) // 4
    kv_heads = int(key_cache.shape[2])
    heads_per_kv = int(query.shape[1]) // kv_heads
    page_size = int(key_cache.shape[1])
    page_shift = page_size.bit_length() - 1
    group_budget = int(topk_group_ids.shape[1])
    max_union_groups = group_budget * 4 + 8
    req_is_i64 = request_ids.dtype == torch.int64
    has_descale = k_descale is not None and v_descale is not None
    if out_nvfp4_val is not None:
        epilogue_mode = "gate_nvfp4"
    elif output_gate is not None:
        epilogue_mode = "gate_bf16"
    else:
        epilogue_mode = "bf16"

    ws_u8 = union_workspace.view(torch.uint8).reshape(-1)
    packed_bytes = ((n_blks * max_union_groups * 4 + 255) // 256) * 256
    meta_stride = ((n_blks * 4 + 255) // 256) * 256
    union_packed = ws_u8[: n_blks * max_union_groups * 4].view(torch.uint32)
    off = packed_bytes
    union_counts = ws_u8[off : off + n_blks * 4].view(torch.int32)
    off += meta_stride
    block_mode = ws_u8[off : off + n_blks * 4].view(torch.int32)
    off += meta_stride
    block_req = ws_u8[off : off + n_blks * 4].view(torch.int32)

    device_idx = query.device.index
    if device_idx is None:
        device_idx = torch.cuda.current_device()
    with torch.cuda.device(device_idx):
        union_raw = (
            prepared_union
            if prepared_union is not None
            else _get_union_kernel(
                device_ordinal=device_idx,
                group_budget=group_budget,
                max_union_groups=max_union_groups,
                req_is_i64=req_is_i64,
            )
        )
        attn_raw = (
            prepared_attn
            if prepared_attn is not None
            else _get_attn_kernel(
                device_ordinal=device_idx,
                heads_per_kv=heads_per_kv,
                kv_heads=kv_heads,
                head_dim=int(query.shape[2]),
                page_shift=page_shift,
                req_is_i64=req_is_i64,
                has_descale=has_descale,
                epilogue_mode=epilogue_mode,
            )
        )
        if compile_only_launches_enabled():
            for raw in (union_raw, attn_raw):
                for key in program_keys(raw):
                    record_program(key)
            return block_mode

        stream = current_cuda_stream()
        req_ty = Int64 if req_is_i64 else Int32
        union_raw(
            make_ptr(Int32, topk_group_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int64, query_positions.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(req_ty, request_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=req_ty.width // 8),
            make_ptr(Uint32, union_packed.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, union_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, block_mode.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, block_req.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            Int32(n_blks),
            Int64(topk_group_ids.stride(0)),
            Int32(dense_prefix_limit),
            Int32(block_table.shape[0]),
            stream,
        )

        k_desc = k_descale if has_descale else query
        v_desc = v_descale if has_descale else query
        gate_t = output_gate if output_gate is not None else query
        nv_val_t = out_nvfp4_val if out_nvfp4_val is not None else output
        nv_sc_t = out_nvfp4_scale if out_nvfp4_scale is not None else output
        nv_gs_t = out_nvfp4_gscale if out_nvfp4_gscale is not None else k_desc
        gate_stride = int(output_gate.stride(0)) if output_gate is not None else 0

        attn_raw(
            make_ptr(BFloat16, query.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float8E4M3FN, key_cache.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float8E4M3FN, value_cache.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, k_desc.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, v_desc.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, block_table.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(req_ty, request_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=req_ty.width // 8),
            make_ptr(Int64, query_positions.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(Uint32, union_packed.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, union_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, block_mode.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, block_req.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(BFloat16, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, gate_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, nv_val_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, nv_sc_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, nv_gs_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            Float32(softmax_scale),
            Int32(n_blks),
            Int32(key_cache.shape[0]),
            Int32(block_table.shape[1]),
            Int64(max_union_groups),
            Int64(query.stride(0)),
            Int64(query.stride(1)),
            Int64(key_cache.stride(0)),
            Int64(key_cache.stride(1)),
            Int64(key_cache.stride(2)),
            Int64(block_table.stride(0)),
            Int64(output.stride(0)),
            Int64(output.stride(1)),
            Int64(gate_stride),
            stream,
        )
        return block_mode
