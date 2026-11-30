# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 fused short-conv + warp-partitioned GDN prefill + gated RMSNorm NVFP4 kernel."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32, Uint64, Uint8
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
from b12x._lib.intrinsics.conversion import cvt_f32_to_e4m3, fp8_e4m3_to_f32
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import (
    bfloat2_to_float2_scaled,
    pack_f32x2_to_bfloat2,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_CACHE: dict[tuple[object, ...], object] = {}
register_program_cache(_CACHE)


@dsl_user_op
def _st_shared_v2_u32(
    smem_addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_u16(smem_addr: Int32, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u16 t; cvt.u16.u32 t, $1; st.shared.u16 [$0], t; }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_u16(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 t; ld.shared.u16 t, [$1]; cvt.u32.u16 $0, t; }",
            "=r,r",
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
def _shfl_up_f32(val: Float32, delta: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Int32(delta).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.up.b32 $0, $1, $2, 0x0, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_f32(val: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Int32(src).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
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
def _st_global_u16(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u16 t; cvt.u16.u32 t, $1; st.global.u16 [$0], t; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cvt_e2m1x4_u16(
    a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
                Float32(d).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b8 b0, b1; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; mov.b32 $0, {b0, b1, b0, b1}; }",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_cs_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.u32 [$0], $1;",
        "l,r",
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
def _cp_async4_zero_or_load_l2hint(
    smem_addr: Int32,
    gmem_ptr: Int64,
    pred: Int32,
    cache_policy: Uint64,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_ptr).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2, $3;",
        "r,l,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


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


@cute.jit
def _silu_f32(x: Float32) -> Float32:
    return x / (Float32(1.0) + cute.math.exp(-x, fastmath=True))


@cute.jit
def _sigmoid_f32(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-x, fastmath=True))


@cute.jit
def _bf16_round(x: Float32) -> Float32:
    lo, _ = bfloat2_to_float2_scaled(pack_f32x2_to_bfloat2(x, x), Float32(1.0))
    return lo


class FusedConvGdnNormCute:
    """Warp-partitioned 8-warp (256T) fused ShortConv1D + Chunked GDN (BC=32) + GatedRMSNorm-NVFP4.

    Each CTA owns one V-head of one sequence; each of the 8 warps keeps a BV=16 slice of the
    transposed FP32 recurrent state ``H_T[16, 128]`` resident in 64 registers with zero spilling.
    """

    def __init__(
        self,
        *,
        key_heads: int = 16,
        value_heads: int = 48,
        a_log_is_f32: bool = True,
        dt_bias_is_f32: bool = False,
        norm_w_is_f32: bool = False,
        norm_w_per_head: bool = False,
        state_idx_is_i64: bool = False,
        silu_gate: bool = True,
        has_gate_scale: bool = False,
        has_null: bool = False,
        null_slot: int = 0,
        qk_l2norm: bool = True,
        round_before_silu: bool = True,
    ) -> None:
        self.key_heads = int(key_heads)
        self.value_heads = int(value_heads)
        self.head_ratio = self.value_heads // self.key_heads
        self.a_log_is_f32 = bool(a_log_is_f32)
        self.dt_bias_is_f32 = bool(dt_bias_is_f32)
        self.norm_w_is_f32 = bool(norm_w_is_f32)
        self.norm_w_per_head = bool(norm_w_per_head)
        self.state_idx_is_i64 = bool(state_idx_is_i64)
        self.silu_gate = bool(silu_gate)
        self.has_gate_scale = bool(has_gate_scale)
        self.has_null = bool(has_null)
        self.null_slot = int(null_slot)
        self.qk_l2norm = bool(qk_l2norm)
        self.round_before_silu = bool(round_before_silu)
        self.threads = 256
        self.total_nvfp4_k_tiles = (self.value_heads * 128) // 64

    @cute.jit
    def __call__(
        self,
        Projected: cute.Pointer,
        ConvW: cute.Pointer,
        ConvState: cute.Pointer,
        A: cute.Pointer,
        B: cute.Pointer,
        Z: cute.Pointer,
        A_log: cute.Pointer,
        Dt_bias: cute.Pointer,
        NormW: cute.Pointer,
        GateScale: cute.Pointer,
        RecState: cute.Pointer,
        QueryStartLoc: cute.Pointer,
        ConvSlots: cute.Pointer,
        Fresh: cute.Pointer,
        InitIdx: cute.Pointer,
        FinalIdx: cute.Pointer,
        NumSeqs: cute.Pointer,
        NumTokens: cute.Pointer,
        OutVal: cute.Pointer,
        OutScale: cute.Pointer,
        ActGscale: cute.Pointer,
        token_capacity: Int32,
        seq_capacity: Int32,
        scale: Float32,
        qk_eps: Float32,
        norm_eps: Float32,
        stride_proj_t: Int64,
        stride_z_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        stride_cs_slot: Int64,
        stride_cs_chan: Int64,
        stride_cs_pos: Int64,
        stride_rs_slot: Int64,
        stride_rs_h: Int64,
        stride_rs_v: Int64,
        stride_final_s: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            Projected,
            ConvW,
            ConvState,
            A,
            B,
            Z,
            A_log,
            Dt_bias,
            NormW,
            GateScale,
            RecState,
            QueryStartLoc,
            ConvSlots,
            Fresh,
            InitIdx,
            FinalIdx,
            NumSeqs,
            NumTokens,
            OutVal,
            OutScale,
            ActGscale,
            token_capacity,
            seq_capacity,
            scale,
            qk_eps,
            norm_eps,
            stride_proj_t,
            stride_z_t,
            stride_a_t,
            stride_b_t,
            stride_cs_slot,
            stride_cs_chan,
            stride_cs_pos,
            stride_rs_slot,
            stride_rs_h,
            stride_rs_v,
            stride_final_s,
        ).launch(
            grid=(self.value_heads, seq_capacity, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        Projected: cute.Pointer,
        ConvW: cute.Pointer,
        ConvState: cute.Pointer,
        A: cute.Pointer,
        B: cute.Pointer,
        Z: cute.Pointer,
        A_log: cute.Pointer,
        Dt_bias: cute.Pointer,
        NormW: cute.Pointer,
        GateScale: cute.Pointer,
        RecState: cute.Pointer,
        QueryStartLoc: cute.Pointer,
        ConvSlots: cute.Pointer,
        Fresh: cute.Pointer,
        InitIdx: cute.Pointer,
        FinalIdx: cute.Pointer,
        NumSeqs: cute.Pointer,
        NumTokens: cute.Pointer,
        OutVal: cute.Pointer,
        OutScale: cute.Pointer,
        ActGscale: cute.Pointer,
        token_capacity: Int32,
        seq_capacity: Int32,
        scale: Float32,
        qk_eps: Float32,
        norm_eps: Float32,
        stride_proj_t: Int64,
        stride_z_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        stride_cs_slot: Int64,
        stride_cs_chan: Int64,
        stride_cs_pos: Int64,
        stride_rs_slot: Int64,
        stride_rs_h: Int64,
        stride_rs_v: Int64,
        stride_final_s: Int64,
    ) -> None:
        vh_u, seq_u, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        vh = Int32(vh_u)
        seq_id = Int32(seq_u)
        tid = Int32(tid_u)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        # Zero padded tail rows [live_tokens, token_capacity) from seq_id == 0
        if seq_id == Int32(0):
            raw_live = Int32(NumTokens[Int32(0)])
            live_tok = raw_live if raw_live > Int32(0) else Int32(0)
            if live_tok > token_capacity:
                live_tok = token_capacity
            if live_tok < token_capacity:
                t_tail = live_tok + warp
                val_row_b = Int64(self.value_heads * 64)
                while t_tail < token_capacity:
                    if (lane & Int32(1)) == Int32(0):
                        val_off = Int64(t_tail) * val_row_b + Int64(
                            vh * Int32(64) + lane * Int32(2)
                        )
                        st_global_u32(Int64(OutVal.toint()) + val_off, Uint32(0))
                    if (lane & Int32(3)) == Int32(0):
                        grp = vh * Int32(8) + (lane >> Int32(2))
                        k_tile = grp >> Int32(2)
                        k_in = grp & Int32(3)
                        r_tile = t_tail >> Int32(7)
                        r_in = t_tail & Int32(127)
                        sf_off = (
                            (
                                Int64(r_tile) * Int64(self.total_nvfp4_k_tiles)
                                + Int64(k_tile)
                            )
                            * Int64(512)
                            + Int64(
                                (r_in & Int32(31)) * Int32(16)
                                + (r_in >> Int32(5)) * Int32(4)
                                + k_in
                            )
                        )
                        _st_global_u8(Int64(OutScale.toint()) + sf_off, Uint32(0))
                    t_tail += Int32(8)

        raw_seqs = Int32(NumSeqs[Int32(0)])
        live_seqs = raw_seqs if raw_seqs > Int32(0) else Int32(0)
        if live_seqs > seq_capacity:
            live_seqs = seq_capacity
        if seq_id < live_seqs:
            self._run_seq(
                vh,
                seq_id,
                tid,
                warp,
                lane,
                Projected,
                ConvW,
                ConvState,
                A,
                B,
                Z,
                A_log,
                Dt_bias,
                NormW,
                GateScale,
                RecState,
                QueryStartLoc,
                ConvSlots,
                Fresh,
                InitIdx,
                FinalIdx,
                OutVal,
                OutScale,
                ActGscale,
                scale,
                qk_eps,
                norm_eps,
                stride_proj_t,
                stride_z_t,
                stride_a_t,
                stride_b_t,
                stride_cs_slot,
                stride_cs_chan,
                stride_cs_pos,
                stride_rs_slot,
                stride_rs_h,
                stride_rs_v,
                stride_final_s,
            )

    @cute.jit
    def _run_seq(
        self,
        vh: Int32,
        seq_id: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        Projected: cute.Pointer,
        ConvW: cute.Pointer,
        ConvState: cute.Pointer,
        A: cute.Pointer,
        B: cute.Pointer,
        Z: cute.Pointer,
        A_log: cute.Pointer,
        Dt_bias: cute.Pointer,
        NormW: cute.Pointer,
        GateScale: cute.Pointer,
        RecState: cute.Pointer,
        QueryStartLoc: cute.Pointer,
        ConvSlots: cute.Pointer,
        Fresh: cute.Pointer,
        InitIdx: cute.Pointer,
        FinalIdx: cute.Pointer,
        OutVal: cute.Pointer,
        OutScale: cute.Pointer,
        ActGscale: cute.Pointer,
        scale: Float32,
        qk_eps: Float32,
        norm_eps: Float32,
        stride_proj_t: Int64,
        stride_z_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        stride_cs_slot: Int64,
        stride_cs_chan: Int64,
        stride_cs_pos: Int64,
        stride_rs_slot: Int64,
        stride_rs_h: Int64,
        stride_rs_v: Int64,
        stride_final_s: Int64,
    ) -> None:
        kh = vh // Int32(self.head_ratio)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        allocator = cutlass.utils.SmemAllocator()
        smem_q = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((32 * 256,)), byte_alignment=128
        )
        smem_k = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((32 * 256,)), byte_alignment=128
        )
        smem_v = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((32 * 256,)), byte_alignment=128
        )
        smem_w = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((32 * 256,)), byte_alignment=128
        )
        smem_rq = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((35 * 256,)), byte_alignment=128
        )
        smem_rk = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((35 * 256,)), byte_alignment=128
        )
        smem_rv = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((35 * 256,)), byte_alignment=128
        )
        smem_L = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((32 * 32,)), byte_alignment=128
        )
        smem_invf = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((32 * 32,)), byte_alignment=128
        )
        smem_P = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((32 * 32,)), byte_alignment=128
        )
        smem_qk = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((32 * 64,)), byte_alignment=128
        )
        smem_inv = allocator.allocate_tensor(
            element_type=Uint8, layout=cute.make_layout((32 * 64,)), byte_alignment=128
        )
        smem_cw = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((3 * 4 * 128,)),
            byte_alignment=128,
        )
        smem_gc = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((32,)), byte_alignment=16
        )
        smem_beta = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((32,)), byte_alignment=16
        )
        smem_expgc = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((32,)), byte_alignment=16
        )
        smem_expsuf = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((32,)), byte_alignment=16
        )
        smem_decay = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((1,)), byte_alignment=16
        )

        q_base = shared_ptr_to_u32(smem_q.iterator)
        k_base = shared_ptr_to_u32(smem_k.iterator)
        v_base = shared_ptr_to_u32(smem_v.iterator)
        w_base = shared_ptr_to_u32(smem_w.iterator)
        rq_base = shared_ptr_to_u32(smem_rq.iterator)
        rk_base = shared_ptr_to_u32(smem_rk.iterator)
        rv_base = shared_ptr_to_u32(smem_rv.iterator)
        qk_base = shared_ptr_to_u32(smem_qk.iterator)
        inv_base = shared_ptr_to_u32(smem_inv.iterator)

        seq_start = Int32(QueryStartLoc[seq_id])
        seq_end = Int32(QueryStartLoc[seq_id + Int32(1)])
        conv_slot = Int64(ConvSlots[seq_id])
        is_fresh = Boolean(Fresh[seq_id])
        init_slot = Int64(InitIdx[seq_id])
        final_slot = Int64(FinalIdx[Int64(seq_id) * stride_final_s])
        init_is_null = (init_slot < Int64(0)) or (
            cutlass.const_expr(self.has_null) and init_slot == Int64(self.null_slot)
        )
        final_is_null = (final_slot < Int64(0)) or (
            cutlass.const_expr(self.has_null) and final_slot == Int64(self.null_slot)
        )

        # Load initial recurrent state H_T[BV=16, DK=128]
        H = cute.make_rmem_tensor((16, 4), Float32)
        v0_s = warp * Int32(16) + gid
        v1_s = v0_s + Int32(8)
        if not init_is_null:
            s_base = init_slot * stride_rs_slot + Int64(vh) * stride_rs_h
            for nk in cutlass.range_constexpr(16):
                k0 = Int32(nk * 8) + t4 * Int32(2)
                H[nk, 0] = Float32(RecState[s_base + Int64(v0_s) * stride_rs_v + Int64(k0)])
                H[nk, 1] = Float32(
                    RecState[s_base + Int64(v0_s) * stride_rs_v + Int64(k0 + Int32(1))]
                )
                H[nk, 2] = Float32(RecState[s_base + Int64(v1_s) * stride_rs_v + Int64(k0)])
                H[nk, 3] = Float32(
                    RecState[s_base + Int64(v1_s) * stride_rs_v + Int64(k0 + Int32(1))]
                )
        else:
            for nk in cutlass.range_constexpr(16):
                H[nk, 0] = Float32(0.0)
                H[nk, 1] = Float32(0.0)
                H[nk, 2] = Float32(0.0)
                H[nk, 3] = Float32(0.0)

        q_chan_base = kh * Int32(128)
        k_chan_base = Int32(self.key_heads * 128) + kh * Int32(128)
        v_chan_base = Int32(self.key_heads * 256) + vh * Int32(128)

        # Load conv weights [3, 4, 128] and initial 3-tap conv history into smem_rq/rk/rv[0..2, :]
        if tid < Int32(128):
            for tap in cutlass.range_constexpr(4):
                smem_cw[Int32(0 * 512 + tap * 128) + tid] = Float32(
                    ConvW[Int64(q_chan_base + tid) * Int64(4) + Int64(tap)]
                )
                smem_cw[Int32(1 * 512 + tap * 128) + tid] = Float32(
                    ConvW[Int64(k_chan_base + tid) * Int64(4) + Int64(tap)]
                )
                smem_cw[Int32(2 * 512 + tap * 128) + tid] = Float32(
                    ConvW[Int64(v_chan_base + tid) * Int64(4) + Int64(tap)]
                )
            if (not is_fresh) and (conv_slot >= Int64(0)):
                cs_slot_off = conv_slot * stride_cs_slot
                for tap in cutlass.range_constexpr(3):
                    p_off = Int64(tap) * stride_cs_pos
                    vq = Float32(
                        ConvState[
                            cs_slot_off + Int64(q_chan_base + tid) * stride_cs_chan + p_off
                        ]
                    )
                    vk = Float32(
                        ConvState[
                            cs_slot_off + Int64(k_chan_base + tid) * stride_cs_chan + p_off
                        ]
                    )
                    vv = Float32(
                        ConvState[
                            cs_slot_off + Int64(v_chan_base + tid) * stride_cs_chan + p_off
                        ]
                    )
                    s_off_b = Int32(tap * 256) + tid * Int32(2)
                    _st_shared_u16(rq_base + s_off_b, pack_f32x2_to_bfloat2(vq, vq))
                    _st_shared_u16(rk_base + s_off_b, pack_f32x2_to_bfloat2(vk, vk))
                    _st_shared_u16(rv_base + s_off_b, pack_f32x2_to_bfloat2(vv, vv))
            else:
                for tap in cutlass.range_constexpr(3):
                    s_off_b = Int32(tap * 256) + tid * Int32(2)
                    _st_shared_u16(rq_base + s_off_b, Uint32(0))
                    _st_shared_u16(rk_base + s_off_b, Uint32(0))
                    _st_shared_u16(rv_base + s_off_b, Uint32(0))

        if seq_end > seq_start:
            cp_r0 = tid >> Int32(4)
            cp_c16 = tid & Int32(15)
            cp_col_b = Int64(cp_c16 * Int32(16))
            proj_ptr = Int64(Projected.toint())
            q_gbase = proj_ptr + Int64(q_chan_base) * Int64(2)
            k_gbase = proj_ptr + Int64(k_chan_base) * Int64(2)
            v_gbase = proj_ptr + Int64(v_chan_base) * Int64(2)
            z_gbase = Int64(Z.toint()) + Int64(vh * Int32(128)) * Int64(2)
            stride_proj_b = stride_proj_t * Int64(2)
            stride_z_b = stride_z_t * Int64(2)

            # Prefetch first chunk Projected!
            for rs in cutlass.range_constexpr(2):
                r = cp_r0 + Int32(rs * 16)
                t_r = seq_start + r
                valid_b = Int32(16) if t_r < seq_end else Int32(0)
                safe_t = Int64(t_r if t_r < seq_end else seq_start)
                g_off = safe_t * stride_proj_b + cp_col_b
                s_off = (r + Int32(3)) * Int32(256) + cp_c16 * Int32(16)
                _cp_async4_zero_or_load(rq_base + s_off, q_gbase + g_off, valid_b)
                _cp_async4_zero_or_load(rk_base + s_off, k_gbase + g_off, valid_b)
                _cp_async4_zero_or_load(rv_base + s_off, v_gbase + g_off, valid_b)
            _cp_async_commit()

            nw_off = (vh * Int32(128) if cutlass.const_expr(self.norm_w_per_head) else Int32(0)) + lane * Int32(4)
            nw0 = Float32(NormW[nw_off + Int32(0)])
            nw1 = Float32(NormW[nw_off + Int32(1)])
            nw2 = Float32(NormW[nw_off + Int32(2)])
            nw3 = Float32(NormW[nw_off + Int32(3)])
            g_scale = Float32(GateScale[Int32(0)]) if cutlass.const_expr(self.has_gate_scale) else Float32(1.0)

            a_log_h = Float32(A_log[vh])
            neg_exp_a_log2 = -cute.math.exp(a_log_h, fastmath=True) * Float32(1.4426950408889634)
            dt_bias_h = Float32(Dt_bias[vh])
            nv_gscale = Float32(ActGscale[Int32(0)])
            nv_inv_g = Float32(1.0) / nv_gscale

            la_row = lane & Int32(15)
            la_c8 = lane >> Int32(4)
            lb_row = lane & Int32(7)
            lb_c8 = (lane >> Int32(3)) & Int32(1)
            lt_r = lane & Int32(15)
            lt_c8 = lane >> Int32(4)
            c8_lane = lane >> Int32(1)
            sub8_b = (lane & Int32(1)) * Int32(8)

            blk_half = warp >> Int32(2)
            blk_off = blk_half * Int32(16)
            w_in_h = warp & Int32(3)
            n_r_sub = lane >> Int32(4)
            n_c = lane & Int32(15)

            t0 = seq_start
            while t0 < seq_end:
                step_len = seq_end - t0
                if step_len > Int32(32):
                    step_len = Int32(32)

                if tid < Int32(32):
                    t_s = t0 + tid
                    g2 = Float32(0.0)
                    bv = Float32(0.0)
                    if t_s < seq_end:
                        av = Float32(A[Int64(t_s) * stride_a_t + Int64(vh)])
                        bv_raw = Float32(B[Int64(t_s) * stride_b_t + Int64(vh)])
                        x_sp = av + dt_bias_h
                        sp = (
                            x_sp
                            if x_sp > Float32(20.0)
                            else cute.math.log(
                                Float32(1.0) + _exp2_approx(x_sp * Float32(1.4426950408889634)),
                                fastmath=True,
                            )
                        )
                        g2 = neg_exp_a_log2 * sp
                        bv = _bf16_round(_sigmoid_f32(bv_raw))
                    gc = g2
                    for sh in cutlass.range_constexpr(5):
                        d = Int32(1 << sh)
                        up = _shfl_up_f32(gc, d)
                        if lane >= d:
                            gc += up
                    g_last = _shfl_idx_f32(gc, Int32(31))
                    smem_gc[tid] = gc
                    smem_beta[tid] = bv
                    smem_expgc[tid] = _exp2_approx(gc)
                    smem_expsuf[tid] = _exp2_approx(g_last - gc) if t_s < seq_end else Float32(0.0)
                    if tid == Int32(31):
                        smem_decay[Int32(0)] = _exp2_approx(g_last)

                _cp_async_wait_0()
                cute.arch.barrier()

                # Conv1D + SiLU + L2Norm + V*beta + K_beta_gc + XOR-swizzle
                d0 = lane * Int32(4)
                for rl in cutlass.range_constexpr(4):
                    c = warp * Int32(4) + Int32(rl)
                    t_c = t0 + c
                    bv_c = smem_beta[c]
                    eg_c = smem_expgc[c]
                    swiz_off = c * Int32(256) + ((c8_lane ^ (c & Int32(7))) * Int32(16)) + sub8_b
                    qf0 = Float32(0.0); qf1 = Float32(0.0); qf2 = Float32(0.0); qf3 = Float32(0.0)
                    kf0 = Float32(0.0); kf1 = Float32(0.0); kf2 = Float32(0.0); kf3 = Float32(0.0)
                    vf0 = Float32(0.0); vf1 = Float32(0.0); vf2 = Float32(0.0); vf3 = Float32(0.0)
                    if t_c < seq_end:
                        for tap in cutlass.range_constexpr(4):
                            ro = (c + Int32(tap)) * Int32(256) + lane * Int32(8)
                            tw0, tw1 = ld_shared_v2_u32(rq_base + ro)
                            a0, a1 = bfloat2_to_float2_scaled(tw0, Float32(1.0))
                            a2, a3 = bfloat2_to_float2_scaled(tw1, Float32(1.0))
                            qf0 += a0 * smem_cw[Int32(0 * 512 + tap * 128) + d0 + Int32(0)]
                            qf1 += a1 * smem_cw[Int32(0 * 512 + tap * 128) + d0 + Int32(1)]
                            qf2 += a2 * smem_cw[Int32(0 * 512 + tap * 128) + d0 + Int32(2)]
                            qf3 += a3 * smem_cw[Int32(0 * 512 + tap * 128) + d0 + Int32(3)]
                            tw0, tw1 = ld_shared_v2_u32(rk_base + ro)
                            a0, a1 = bfloat2_to_float2_scaled(tw0, Float32(1.0))
                            a2, a3 = bfloat2_to_float2_scaled(tw1, Float32(1.0))
                            kf0 += a0 * smem_cw[Int32(1 * 512 + tap * 128) + d0 + Int32(0)]
                            kf1 += a1 * smem_cw[Int32(1 * 512 + tap * 128) + d0 + Int32(1)]
                            kf2 += a2 * smem_cw[Int32(1 * 512 + tap * 128) + d0 + Int32(2)]
                            kf3 += a3 * smem_cw[Int32(1 * 512 + tap * 128) + d0 + Int32(3)]
                            tw0, tw1 = ld_shared_v2_u32(rv_base + ro)
                            a0, a1 = bfloat2_to_float2_scaled(tw0, Float32(1.0))
                            a2, a3 = bfloat2_to_float2_scaled(tw1, Float32(1.0))
                            vf0 += a0 * smem_cw[Int32(2 * 512 + tap * 128) + d0 + Int32(0)]
                            vf1 += a1 * smem_cw[Int32(2 * 512 + tap * 128) + d0 + Int32(1)]
                            vf2 += a2 * smem_cw[Int32(2 * 512 + tap * 128) + d0 + Int32(2)]
                            vf3 += a3 * smem_cw[Int32(2 * 512 + tap * 128) + d0 + Int32(3)]
                        if cutlass.const_expr(self.round_before_silu):
                            qf0 = _bf16_round(qf0); qf1 = _bf16_round(qf1)
                            qf2 = _bf16_round(qf2); qf3 = _bf16_round(qf3)
                            kf0 = _bf16_round(kf0); kf1 = _bf16_round(kf1)
                            kf2 = _bf16_round(kf2); kf3 = _bf16_round(kf3)
                            vf0 = _bf16_round(vf0); vf1 = _bf16_round(vf1)
                            vf2 = _bf16_round(vf2); vf3 = _bf16_round(vf3)
                        qf0 = _bf16_round(_silu_f32(qf0)); qf1 = _bf16_round(_silu_f32(qf1))
                        qf2 = _bf16_round(_silu_f32(qf2)); qf3 = _bf16_round(_silu_f32(qf3))
                        kf0 = _bf16_round(_silu_f32(kf0)); kf1 = _bf16_round(_silu_f32(kf1))
                        kf2 = _bf16_round(_silu_f32(kf2)); kf3 = _bf16_round(_silu_f32(kf3))
                        vf0 = _bf16_round(_silu_f32(vf0)); vf1 = _bf16_round(_silu_f32(vf1))
                        vf2 = _bf16_round(_silu_f32(vf2)); vf3 = _bf16_round(_silu_f32(vf3))
                    qinv = Float32(1.0) if t_c < seq_end else Float32(0.0)
                    kinv = Float32(1.0) if t_c < seq_end else Float32(0.0)
                    if cutlass.const_expr(self.qk_l2norm):
                        qsq = qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3
                        ksq = kf0 * kf0 + kf1 * kf1 + kf2 * kf2 + kf3 * kf3
                        for sh in cutlass.range_constexpr(5):
                            qsq += _shfl_xor_f32(qsq, Int32(16 >> sh))
                            ksq += _shfl_xor_f32(ksq, Int32(16 >> sh))
                        qinv = cute.math.rsqrt(qsq + qk_eps, fastmath=True) if t_c < seq_end else Float32(0.0)
                        kinv = cute.math.rsqrt(ksq + qk_eps, fastmath=True) if t_c < seq_end else Float32(0.0)
                    ks_bg = kinv * bv_c * eg_c
                    _st_shared_v2_u32(
                        q_base + swiz_off,
                        pack_f32x2_to_bfloat2(qf0 * qinv, qf1 * qinv),
                        pack_f32x2_to_bfloat2(qf2 * qinv, qf3 * qinv),
                    )
                    _st_shared_v2_u32(
                        k_base + swiz_off,
                        pack_f32x2_to_bfloat2(kf0 * kinv, kf1 * kinv),
                        pack_f32x2_to_bfloat2(kf2 * kinv, kf3 * kinv),
                    )
                    _st_shared_v2_u32(
                        v_base + swiz_off,
                        pack_f32x2_to_bfloat2(vf0 * bv_c, vf1 * bv_c),
                        pack_f32x2_to_bfloat2(vf2 * bv_c, vf3 * bv_c),
                    )
                    _st_shared_v2_u32(
                        w_base + swiz_off,
                        pack_f32x2_to_bfloat2(kf0 * ks_bg, kf1 * ks_bg),
                        pack_f32x2_to_bfloat2(kf2 * ks_bg, kf3 * ks_bg),
                    )
                cute.arch.barrier()

                # Shift last 3 raw rows [step_len..step_len+2] -> [0..2] (handles ANY step_len 1..32!)
                if step_len >= Int32(3):
                    if tid < Int32(48):
                        hr = tid >> Int32(4)
                        hc = tid & Int32(15)
                        src_o = (hr + step_len) * Int32(256) + hc * Int32(16)
                        dst_o = hr * Int32(256) + hc * Int32(16)
                        qa0, qa1, qa2, qa3 = ld_shared_v4_u32(rq_base + src_o)
                        ka0, ka1, ka2, ka3 = ld_shared_v4_u32(rk_base + src_o)
                        va0, va1, va2, va3 = ld_shared_v4_u32(rv_base + src_o)
                        st_shared_v4_u32(rq_base + dst_o, qa0, qa1, qa2, qa3)
                        st_shared_v4_u32(rk_base + dst_o, ka0, ka1, ka2, ka3)
                        st_shared_v4_u32(rv_base + dst_o, va0, va1, va2, va3)
                    cute.arch.barrier()
                else:
                    qa0 = Uint32(0); qa1 = Uint32(0); qa2 = Uint32(0); qa3 = Uint32(0)
                    ka0 = Uint32(0); ka1 = Uint32(0); ka2 = Uint32(0); ka3 = Uint32(0)
                    va0 = Uint32(0); va1 = Uint32(0); va2 = Uint32(0); va3 = Uint32(0)
                    if tid < Int32(48):
                        hr = tid >> Int32(4)
                        hc = tid & Int32(15)
                        src_o = (hr + step_len) * Int32(256) + hc * Int32(16)
                        qa0, qa1, qa2, qa3 = ld_shared_v4_u32(rq_base + src_o)
                        ka0, ka1, ka2, ka3 = ld_shared_v4_u32(rk_base + src_o)
                        va0, va1, va2, va3 = ld_shared_v4_u32(rv_base + src_o)
                    cute.arch.barrier()
                    if tid < Int32(48):
                        hr = tid >> Int32(4)
                        hc = tid & Int32(15)
                        dst_o = hr * Int32(256) + hc * Int32(16)
                        st_shared_v4_u32(rq_base + dst_o, qa0, qa1, qa2, qa3)
                        st_shared_v4_u32(rk_base + dst_o, ka0, ka1, ka2, ka3)
                        st_shared_v4_u32(rv_base + dst_o, va0, va1, va2, va3)
                    cute.arch.barrier()

                nxt_t0 = t0 + Int32(32)
                if nxt_t0 < seq_end:
                    for rs in cutlass.range_constexpr(2):
                        r = cp_r0 + Int32(rs * 16)
                        t_r = nxt_t0 + r
                        valid_b = Int32(16) if t_r < seq_end else Int32(0)
                        safe_t = Int64(t_r if t_r < seq_end else seq_start)
                        g_off = safe_t * stride_proj_b + cp_col_b
                        s_off = (r + Int32(3)) * Int32(256) + cp_c16 * Int32(16)
                        _cp_async4_zero_or_load(rq_base + s_off, q_gbase + g_off, valid_b)
                        _cp_async4_zero_or_load(rk_base + s_off, k_gbase + g_off, valid_b)
                        _cp_async4_zero_or_load(rv_base + s_off, v_gbase + g_off, valid_b)
                _cp_async_commit()

                # K@K^T & Q@K^T
                w_mt = warp >> Int32(2)
                w_nt = warp & Int32(3)
                kk0 = Float32(0.0); kk1 = Float32(0.0); kk2 = Float32(0.0); kk3 = Float32(0.0)
                qk0 = Float32(0.0); qk1 = Float32(0.0); qk2 = Float32(0.0); qk3 = Float32(0.0)
                row_a = w_mt * Int32(16) + la_row
                row_b = w_nt * Int32(8) + lb_row
                for ks in cutlass.range_constexpr(8):
                    ca_sw = (Int32(ks * 2) + la_c8) ^ (row_a & Int32(7))
                    cb_sw = (Int32(ks * 2) + lb_c8) ^ (row_b & Int32(7))
                    ak0, ak1, ak2, ak3 = ldmatrix_m8n8x4_b16(k_base + row_a * Int32(256) + ca_sw * Int32(16))
                    aq0, aq1, aq2, aq3 = ldmatrix_m8n8x4_b16(q_base + row_a * Int32(256) + ca_sw * Int32(16))
                    bk0, bk1 = ldmatrix_m8n8x2_b16(k_base + row_b * Int32(256) + cb_sw * Int32(16))
                    kk0, kk1, kk2, kk3 = bf16_mma_m16n8k16_f32(kk0, kk1, kk2, kk3, ak0, ak1, ak2, ak3, bk0, bk1)
                    qk0, qk1, qk2, qk3 = bf16_mma_m16n8k16_f32(qk0, qk1, qk2, qk3, aq0, aq1, aq2, aq3, bk0, bk1)

                r0 = w_mt * Int32(16) + gid
                r1 = r0 + Int32(8)
                c0 = w_nt * Int32(8) + t4 * Int32(2)
                gc_r0 = smem_gc[r0]; gc_r1 = smem_gc[r1]
                bt_r0 = smem_beta[r0]; bt_r1 = smem_beta[r1]
                gc_c0 = smem_gc[c0]; gc_c1 = smem_gc[c0 + Int32(1)]
                l00 = kk0 * bt_r0 * _exp2_approx(gc_r0 - gc_c0) if r0 > c0 else Float32(0.0)
                l01 = kk1 * bt_r0 * _exp2_approx(gc_r0 - gc_c1) if r0 > (c0 + Int32(1)) else Float32(0.0)
                l10 = kk2 * bt_r1 * _exp2_approx(gc_r1 - gc_c0) if r1 > c0 else Float32(0.0)
                l11 = kk3 * bt_r1 * _exp2_approx(gc_r1 - gc_c1) if r1 > (c0 + Int32(1)) else Float32(0.0)
                smem_L[r0 * Int32(32) + c0] = -l00
                smem_L[r0 * Int32(32) + c0 + Int32(1)] = -l01
                smem_L[r1 * Int32(32) + c0] = -l10
                smem_L[r1 * Int32(32) + c0 + Int32(1)] = -l11
                smem_invf[r0 * Int32(32) + c0] = Float32(1.0) if r0 == c0 else -l00
                smem_invf[r0 * Int32(32) + c0 + Int32(1)] = Float32(1.0) if r0 == (c0 + Int32(1)) else -l01
                smem_invf[r1 * Int32(32) + c0] = Float32(1.0) if r1 == c0 else -l10
                smem_invf[r1 * Int32(32) + c0 + Int32(1)] = Float32(1.0) if r1 == (c0 + Int32(1)) else -l11

                p00 = qk0 * _exp2_approx(gc_r0 - gc_c0) if r0 >= c0 else Float32(0.0)
                p01 = qk1 * _exp2_approx(gc_r0 - gc_c1) if r0 >= (c0 + Int32(1)) else Float32(0.0)
                p10 = qk2 * _exp2_approx(gc_r1 - gc_c0) if r1 >= c0 else Float32(0.0)
                p11 = qk3 * _exp2_approx(gc_r1 - gc_c1) if r1 >= (c0 + Int32(1)) else Float32(0.0)
                st_shared_u32(qk_base + (r0 * Int32(32) + c0) * Int32(2), pack_f32x2_to_bfloat2(p00, p01))
                st_shared_u32(qk_base + (r1 * Int32(32) + c0) * Int32(2), pack_f32x2_to_bfloat2(p10, p11))
                cute.arch.barrier()

                # Exact FP32 8-warp parallel Block-16 Neumann inversion
                for it in cutlass.range_constexpr(2):
                    ri = blk_off + w_in_h * Int32(4) + Int32(it * 2) + n_r_sub
                    ci = blk_off + n_c
                    acc_p = Float32(0.0)
                    if ri > ci + Int32(1):
                        for k in cutlass.range_constexpr(16):
                            ki = blk_off + Int32(k)
                            acc_p += smem_L[ri * Int32(32) + ki] * smem_L[ki * Int32(32) + ci]
                    smem_P[ri * Int32(32) + ci] = acc_p
                cute.arch.barrier()
                for it in cutlass.range_constexpr(2):
                    ri = blk_off + w_in_h * Int32(4) + Int32(it * 2) + n_r_sub
                    ci = blk_off + n_c
                    acc_i = smem_invf[ri * Int32(32) + ci]
                    if ri > ci + Int32(1):
                        for k in cutlass.range_constexpr(16):
                            ki = blk_off + Int32(k)
                            acc_i += smem_invf[ri * Int32(32) + ki] * smem_P[ki * Int32(32) + ci]
                    smem_L[ri * Int32(32) + ci] = acc_i
                cute.arch.barrier()
                for it in cutlass.range_constexpr(2):
                    ri = blk_off + w_in_h * Int32(4) + Int32(it * 2) + n_r_sub
                    ci = blk_off + n_c
                    acc_p = Float32(0.0)
                    if ri > ci + Int32(3):
                        for k in cutlass.range_constexpr(16):
                            ki = blk_off + Int32(k)
                            acc_p += smem_P[ri * Int32(32) + ki] * smem_P[ki * Int32(32) + ci]
                    smem_invf[ri * Int32(32) + ci] = acc_p
                cute.arch.barrier()
                for it in cutlass.range_constexpr(2):
                    ri = blk_off + w_in_h * Int32(4) + Int32(it * 2) + n_r_sub
                    ci = blk_off + n_c
                    acc_i = smem_L[ri * Int32(32) + ci]
                    if ri > ci + Int32(3):
                        for k in cutlass.range_constexpr(16):
                            ki = blk_off + Int32(k)
                            acc_i += smem_L[ri * Int32(32) + ki] * smem_invf[ki * Int32(32) + ci]
                    smem_P[ri * Int32(32) + ci] = acc_i
                cute.arch.barrier()
                for it in cutlass.range_constexpr(2):
                    ri = blk_off + w_in_h * Int32(4) + Int32(it * 2) + n_r_sub
                    ci = blk_off + n_c
                    acc_p = Float32(0.0)
                    if ri > ci + Int32(7):
                        for k in cutlass.range_constexpr(16):
                            ki = blk_off + Int32(k)
                            acc_p += smem_invf[ri * Int32(32) + ki] * smem_invf[ki * Int32(32) + ci]
                    smem_L[ri * Int32(32) + ci] = acc_p
                cute.arch.barrier()
                for it in cutlass.range_constexpr(2):
                    ri = blk_off + w_in_h * Int32(4) + Int32(it * 2) + n_r_sub
                    ci = blk_off + n_c
                    acc_i = smem_P[ri * Int32(32) + ci]
                    if ri > ci + Int32(7):
                        for k in cutlass.range_constexpr(16):
                            ki = blk_off + Int32(k)
                            acc_i += smem_P[ri * Int32(32) + ki] * smem_L[ki * Int32(32) + ci]
                    smem_invf[ri * Int32(32) + ci] = acc_i
                cute.arch.barrier()
                ri_c = Int32(16) + warp * Int32(2) + n_r_sub
                acc_t = Float32(0.0)
                for k in cutlass.range_constexpr(16):
                    acc_t += smem_L[ri_c * Int32(32) + Int32(k)] * smem_invf[Int32(k * 32) + n_c]
                smem_P[ri_c * Int32(32) + n_c] = acc_t
                cute.arch.barrier()
                acc_c = Float32(0.0)
                for k in cutlass.range_constexpr(16):
                    acc_c += smem_invf[ri_c * Int32(32) + Int32(16 + k)] * smem_P[Int32((16 + k) * 32) + n_c]
                smem_invf[ri_c * Int32(32) + n_c] = acc_c
                cute.arch.barrier()

                for p_i in cutlass.range_constexpr(2):
                    pair_idx = tid + Int32(p_i * 256)
                    r_p = pair_idx >> Int32(4)
                    c_p = (pair_idx & Int32(15)) * Int32(2)
                    st_shared_u32(
                        inv_base + (r_p * Int32(32) + c_p) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            smem_invf[r_p * Int32(32) + c_p],
                            smem_invf[r_p * Int32(32) + c_p + Int32(1)],
                        ),
                    )
                cute.arch.barrier()

                # W = inv @ K_beta_gc & U = inv @ V_beta
                W_reg = cute.make_rmem_tensor((2, 2, 4), Float32)
                U_reg = cute.make_rmem_tensor((2, 2, 4), Float32)
                for mt in cutlass.range_constexpr(2):
                    for nt in cutlass.range_constexpr(2):
                        W_reg[mt, nt, 0] = Float32(0.0); W_reg[mt, nt, 1] = Float32(0.0)
                        W_reg[mt, nt, 2] = Float32(0.0); W_reg[mt, nt, 3] = Float32(0.0)
                        U_reg[mt, nt, 0] = Float32(0.0); U_reg[mt, nt, 1] = Float32(0.0)
                        U_reg[mt, nt, 2] = Float32(0.0); U_reg[mt, nt, 3] = Float32(0.0)
                for ks in cutlass.range_constexpr(2):
                    ia0_0, ia0_1, ia0_2, ia0_3 = ldmatrix_m8n8x4_b16(
                        inv_base + la_row * Int32(64) + Int32(ks * 32) + la_c8 * Int32(16)
                    )
                    ia1_0, ia1_1, ia1_2, ia1_3 = ldmatrix_m8n8x4_b16(
                        inv_base + (Int32(16) + la_row) * Int32(64) + Int32(ks * 32) + la_c8 * Int32(16)
                    )
                    r_b = Int32(ks * 16) + lt_r
                    c8_b = (warp * Int32(2) + lt_c8) ^ (r_b & Int32(7))
                    bw0, bw1, bw2, bw3 = ldmatrix_m8n8x4_trans_b16(w_base + r_b * Int32(256) + c8_b * Int32(16))
                    bv0, bv1, bv2, bv3 = ldmatrix_m8n8x4_trans_b16(v_base + r_b * Int32(256) + c8_b * Int32(16))
                    W_reg[0, 0, 0], W_reg[0, 0, 1], W_reg[0, 0, 2], W_reg[0, 0, 3] = bf16_mma_m16n8k16_f32(W_reg[0, 0, 0], W_reg[0, 0, 1], W_reg[0, 0, 2], W_reg[0, 0, 3], ia0_0, ia0_1, ia0_2, ia0_3, bw0, bw1)
                    W_reg[0, 1, 0], W_reg[0, 1, 1], W_reg[0, 1, 2], W_reg[0, 1, 3] = bf16_mma_m16n8k16_f32(W_reg[0, 1, 0], W_reg[0, 1, 1], W_reg[0, 1, 2], W_reg[0, 1, 3], ia0_0, ia0_1, ia0_2, ia0_3, bw2, bw3)
                    W_reg[1, 0, 0], W_reg[1, 0, 1], W_reg[1, 0, 2], W_reg[1, 0, 3] = bf16_mma_m16n8k16_f32(W_reg[1, 0, 0], W_reg[1, 0, 1], W_reg[1, 0, 2], W_reg[1, 0, 3], ia1_0, ia1_1, ia1_2, ia1_3, bw0, bw1)
                    W_reg[1, 1, 0], W_reg[1, 1, 1], W_reg[1, 1, 2], W_reg[1, 1, 3] = bf16_mma_m16n8k16_f32(W_reg[1, 1, 0], W_reg[1, 1, 1], W_reg[1, 1, 2], W_reg[1, 1, 3], ia1_0, ia1_1, ia1_2, ia1_3, bw2, bw3)
                    U_reg[0, 0, 0], U_reg[0, 0, 1], U_reg[0, 0, 2], U_reg[0, 0, 3] = bf16_mma_m16n8k16_f32(U_reg[0, 0, 0], U_reg[0, 0, 1], U_reg[0, 0, 2], U_reg[0, 0, 3], ia0_0, ia0_1, ia0_2, ia0_3, bv0, bv1)
                    U_reg[0, 1, 0], U_reg[0, 1, 1], U_reg[0, 1, 2], U_reg[0, 1, 3] = bf16_mma_m16n8k16_f32(U_reg[0, 1, 0], U_reg[0, 1, 1], U_reg[0, 1, 2], U_reg[0, 1, 3], ia0_0, ia0_1, ia0_2, ia0_3, bv2, bv3)
                    U_reg[1, 0, 0], U_reg[1, 0, 1], U_reg[1, 0, 2], U_reg[1, 0, 3] = bf16_mma_m16n8k16_f32(U_reg[1, 0, 0], U_reg[1, 0, 1], U_reg[1, 0, 2], U_reg[1, 0, 3], ia1_0, ia1_1, ia1_2, ia1_3, bv0, bv1)
                    U_reg[1, 1, 0], U_reg[1, 1, 1], U_reg[1, 1, 2], U_reg[1, 1, 3] = bf16_mma_m16n8k16_f32(U_reg[1, 1, 0], U_reg[1, 1, 1], U_reg[1, 1, 2], U_reg[1, 1, 3], ia1_0, ia1_1, ia1_2, ia1_3, bv2, bv3)
                cute.arch.barrier()
                for mt in cutlass.range_constexpr(2):
                    r_lo = Int32(mt * 16) + gid
                    r_hi = r_lo + Int32(8)
                    for nt in cutlass.range_constexpr(2):
                        c8_idx = warp * Int32(2) + Int32(nt)
                        st_shared_u32(
                            w_base + r_lo * Int32(256) + ((c8_idx ^ (r_lo & Int32(7))) * Int32(16) + t4 * Int32(4)),
                            pack_f32x2_to_bfloat2(W_reg[mt, nt, 0], W_reg[mt, nt, 1]),
                        )
                        st_shared_u32(
                            w_base + r_hi * Int32(256) + ((c8_idx ^ (r_hi & Int32(7))) * Int32(16) + t4 * Int32(4)),
                            pack_f32x2_to_bfloat2(W_reg[mt, nt, 2], W_reg[mt, nt, 3]),
                        )
                cute.arch.barrier()

                # V_new = U - W @ H and O_inter = Q @ H
                WH = cute.make_rmem_tensor((2, 2, 4), Float32)
                OH = cute.make_rmem_tensor((2, 2, 4), Float32)
                for mt in cutlass.range_constexpr(2):
                    for nt in cutlass.range_constexpr(2):
                        WH[mt, nt, 0] = Float32(0.0); WH[mt, nt, 1] = Float32(0.0)
                        WH[mt, nt, 2] = Float32(0.0); WH[mt, nt, 3] = Float32(0.0)
                        OH[mt, nt, 0] = Float32(0.0); OH[mt, nt, 1] = Float32(0.0)
                        OH[mt, nt, 2] = Float32(0.0); OH[mt, nt, 3] = Float32(0.0)
                for ks in cutlass.range_constexpr(8):
                    nk0 = ks * 2
                    nk1 = ks * 2 + 1
                    ca0 = (Int32(ks * 2) + la_c8) ^ (la_row & Int32(7))
                    aw0_0, aw0_1, aw0_2, aw0_3 = ldmatrix_m8n8x4_b16(w_base + la_row * Int32(256) + ca0 * Int32(16))
                    aw1_0, aw1_1, aw1_2, aw1_3 = ldmatrix_m8n8x4_b16(w_base + (Int32(16) + la_row) * Int32(256) + ca0 * Int32(16))
                    aq0_0, aq0_1, aq0_2, aq0_3 = ldmatrix_m8n8x4_b16(q_base + la_row * Int32(256) + ca0 * Int32(16))
                    aq1_0, aq1_1, aq1_2, aq1_3 = ldmatrix_m8n8x4_b16(q_base + (Int32(16) + la_row) * Int32(256) + ca0 * Int32(16))
                    bh0_0 = pack_f32x2_to_bfloat2(H[nk0, 0], H[nk0, 1])
                    bh0_1 = pack_f32x2_to_bfloat2(H[nk1, 0], H[nk1, 1])
                    bh1_0 = pack_f32x2_to_bfloat2(H[nk0, 2], H[nk0, 3])
                    bh1_1 = pack_f32x2_to_bfloat2(H[nk1, 2], H[nk1, 3])
                    WH[0, 0, 0], WH[0, 0, 1], WH[0, 0, 2], WH[0, 0, 3] = bf16_mma_m16n8k16_f32(WH[0, 0, 0], WH[0, 0, 1], WH[0, 0, 2], WH[0, 0, 3], aw0_0, aw0_1, aw0_2, aw0_3, bh0_0, bh0_1)
                    WH[0, 1, 0], WH[0, 1, 1], WH[0, 1, 2], WH[0, 1, 3] = bf16_mma_m16n8k16_f32(WH[0, 1, 0], WH[0, 1, 1], WH[0, 1, 2], WH[0, 1, 3], aw0_0, aw0_1, aw0_2, aw0_3, bh1_0, bh1_1)
                    WH[1, 0, 0], WH[1, 0, 1], WH[1, 0, 2], WH[1, 0, 3] = bf16_mma_m16n8k16_f32(WH[1, 0, 0], WH[1, 0, 1], WH[1, 0, 2], WH[1, 0, 3], aw1_0, aw1_1, aw1_2, aw1_3, bh0_0, bh0_1)
                    WH[1, 1, 0], WH[1, 1, 1], WH[1, 1, 2], WH[1, 1, 3] = bf16_mma_m16n8k16_f32(WH[1, 1, 0], WH[1, 1, 1], WH[1, 1, 2], WH[1, 1, 3], aw1_0, aw1_1, aw1_2, aw1_3, bh1_0, bh1_1)
                    OH[0, 0, 0], OH[0, 0, 1], OH[0, 0, 2], OH[0, 0, 3] = bf16_mma_m16n8k16_f32(OH[0, 0, 0], OH[0, 0, 1], OH[0, 0, 2], OH[0, 0, 3], aq0_0, aq0_1, aq0_2, aq0_3, bh0_0, bh0_1)
                    OH[0, 1, 0], OH[0, 1, 1], OH[0, 1, 2], OH[0, 1, 3] = bf16_mma_m16n8k16_f32(OH[0, 1, 0], OH[0, 1, 1], OH[0, 1, 2], OH[0, 1, 3], aq0_0, aq0_1, aq0_2, aq0_3, bh1_0, bh1_1)
                    OH[1, 0, 0], OH[1, 0, 1], OH[1, 0, 2], OH[1, 0, 3] = bf16_mma_m16n8k16_f32(OH[1, 0, 0], OH[1, 0, 1], OH[1, 0, 2], OH[1, 0, 3], aq1_0, aq1_1, aq1_2, aq1_3, bh0_0, bh0_1)
                    OH[1, 1, 0], OH[1, 1, 1], OH[1, 1, 2], OH[1, 1, 3] = bf16_mma_m16n8k16_f32(OH[1, 1, 0], OH[1, 1, 1], OH[1, 1, 2], OH[1, 1, 3], aq1_0, aq1_1, aq1_2, aq1_3, bh1_0, bh1_1)

                cute.arch.barrier()
                # Async load Z[t0..t0+31] into dead smem_q!
                for rs in cutlass.range_constexpr(2):
                    r = cp_r0 + Int32(rs * 16)
                    t_r = t0 + r
                    valid_b = Int32(16) if t_r < seq_end else Int32(0)
                    safe_t = Int64(t_r if t_r < seq_end else seq_start)
                    _cp_async4_zero_or_load(
                        q_base + r * Int32(256) + cp_c16 * Int32(16),
                        z_gbase + safe_t * stride_z_b + cp_col_b,
                        valid_b,
                    )
                _cp_async_commit()

                for mt in cutlass.range_constexpr(2):
                    r_lo = Int32(mt * 16) + gid
                    r_hi = r_lo + Int32(8)
                    eg_lo = smem_expgc[r_lo]
                    eg_hi = smem_expgc[r_hi]
                    for nt in cutlass.range_constexpr(2):
                        c8_idx = warp * Int32(2) + Int32(nt)
                        st_shared_u32(
                            v_base + r_lo * Int32(256) + ((c8_idx ^ (r_lo & Int32(7))) * Int32(16) + t4 * Int32(4)),
                            pack_f32x2_to_bfloat2(U_reg[mt, nt, 0] - WH[mt, nt, 0], U_reg[mt, nt, 1] - WH[mt, nt, 1]),
                        )
                        st_shared_u32(
                            v_base + r_hi * Int32(256) + ((c8_idx ^ (r_hi & Int32(7))) * Int32(16) + t4 * Int32(4)),
                            pack_f32x2_to_bfloat2(U_reg[mt, nt, 2] - WH[mt, nt, 2], U_reg[mt, nt, 3] - WH[mt, nt, 3]),
                        )
                        OH[mt, nt, 0] *= eg_lo; OH[mt, nt, 1] *= eg_lo
                        OH[mt, nt, 2] *= eg_hi; OH[mt, nt, 3] *= eg_hi
                cute.arch.barrier()

                # O = (OH + A_qk @ V_new) * scale -> smem_w unswizzled
                for ks in cutlass.range_constexpr(2):
                    qa0_0, qa0_1, qa0_2, qa0_3 = ldmatrix_m8n8x4_b16(
                        qk_base + la_row * Int32(64) + Int32(ks * 32) + la_c8 * Int32(16)
                    )
                    qa1_0, qa1_1, qa1_2, qa1_3 = ldmatrix_m8n8x4_b16(
                        qk_base + (Int32(16) + la_row) * Int32(64) + Int32(ks * 32) + la_c8 * Int32(16)
                    )
                    r_b = Int32(ks * 16) + lt_r
                    c8_b = (warp * Int32(2) + lt_c8) ^ (r_b & Int32(7))
                    bv0, bv1, bv2, bv3 = ldmatrix_m8n8x4_trans_b16(v_base + r_b * Int32(256) + c8_b * Int32(16))
                    OH[0, 0, 0], OH[0, 0, 1], OH[0, 0, 2], OH[0, 0, 3] = bf16_mma_m16n8k16_f32(OH[0, 0, 0], OH[0, 0, 1], OH[0, 0, 2], OH[0, 0, 3], qa0_0, qa0_1, qa0_2, qa0_3, bv0, bv1)
                    OH[0, 1, 0], OH[0, 1, 1], OH[0, 1, 2], OH[0, 1, 3] = bf16_mma_m16n8k16_f32(OH[0, 1, 0], OH[0, 1, 1], OH[0, 1, 2], OH[0, 1, 3], qa0_0, qa0_1, qa0_2, qa0_3, bv2, bv3)
                    OH[1, 0, 0], OH[1, 0, 1], OH[1, 0, 2], OH[1, 0, 3] = bf16_mma_m16n8k16_f32(OH[1, 0, 0], OH[1, 0, 1], OH[1, 0, 2], OH[1, 0, 3], qa1_0, qa1_1, qa1_2, qa1_3, bv0, bv1)
                    OH[1, 1, 0], OH[1, 1, 1], OH[1, 1, 2], OH[1, 1, 3] = bf16_mma_m16n8k16_f32(OH[1, 1, 0], OH[1, 1, 1], OH[1, 1, 2], OH[1, 1, 3], qa1_0, qa1_1, qa1_2, qa1_3, bv2, bv3)

                for mt in cutlass.range_constexpr(2):
                    r_lo = Int32(mt * 16) + gid
                    r_hi = r_lo + Int32(8)
                    for nt in cutlass.range_constexpr(2):
                        c_col = warp * Int32(16) + Int32(nt * 8) + t4 * Int32(2)
                        st_shared_u32(
                            w_base + (r_lo * Int32(128) + c_col) * Int32(2),
                            pack_f32x2_to_bfloat2(OH[mt, nt, 0] * scale, OH[mt, nt, 1] * scale),
                        )
                        st_shared_u32(
                            w_base + (r_hi * Int32(128) + c_col) * Int32(2),
                            pack_f32x2_to_bfloat2(OH[mt, nt, 2] * scale, OH[mt, nt, 3] * scale),
                        )

                for rl in cutlass.range_constexpr(4):
                    c = warp * Int32(4) + Int32(rl)
                    es_c = smem_expsuf[c]
                    swiz_off = c * Int32(256) + ((c8_lane ^ (c & Int32(7))) * Int32(16)) + sub8_b
                    kw0, kw1 = ld_shared_v2_u32(k_base + swiz_off)
                    kf0, kf1 = bfloat2_to_float2_scaled(kw0, es_c)
                    kf2, kf3 = bfloat2_to_float2_scaled(kw1, es_c)
                    _st_shared_v2_u32(
                        k_base + swiz_off,
                        pack_f32x2_to_bfloat2(kf0, kf1),
                        pack_f32x2_to_bfloat2(kf2, kf3),
                    )
                _cp_async_wait_0()
                cute.arch.barrier()

                # Fused GatedRMSNorm + NVFP4 with coalesced 32-bit st_global_u32 writes!
                for rl in cutlass.range_constexpr(4):
                    c = warp * Int32(4) + Int32(rl)
                    t_c = t0 + c
                    if t_c < seq_end:
                        ow0, ow1 = ld_shared_v2_u32(w_base + c * Int32(256) + lane * Int32(8))
                        of0, of1 = bfloat2_to_float2_scaled(ow0, Float32(1.0))
                        of2, of3 = bfloat2_to_float2_scaled(ow1, Float32(1.0))
                        osq = of0 * of0 + of1 * of1 + of2 * of2 + of3 * of3
                        for sh in cutlass.range_constexpr(5):
                            osq += _shfl_xor_f32(osq, Int32(16 >> sh))
                        oinv = cute.math.rsqrt(osq * Float32(1.0 / 128.0) + norm_eps, fastmath=True)
                        zw0, zw1 = ld_shared_v2_u32(q_base + c * Int32(256) + lane * Int32(8))
                        zf0, zf1 = bfloat2_to_float2_scaled(zw0, g_scale)
                        zf2, zf3 = bfloat2_to_float2_scaled(zw1, g_scale)
                        if cutlass.const_expr(self.silu_gate):
                            zf0 = _silu_f32(zf0); zf1 = _silu_f32(zf1)
                            zf2 = _silu_f32(zf2); zf3 = _silu_f32(zf3)
                        else:
                            zf0 = _sigmoid_f32(zf0); zf1 = _sigmoid_f32(zf1)
                            zf2 = _sigmoid_f32(zf2); zf3 = _sigmoid_f32(zf3)
                        g0 = (of0 * oinv * nw0) * zf0
                        g1 = (of1 * oinv * nw1) * zf1
                        g2 = (of2 * oinv * nw2) * zf2
                        g3 = (of3 * oinv * nw3) * zf3
                        amax = fmax_f32(
                            fmax_f32(fabs_f32(g0), fabs_f32(g1)),
                            fmax_f32(fabs_f32(g2), fabs_f32(g3)),
                        )
                        amax = fmax_f32(amax, _shfl_xor_f32(amax, Int32(1)))
                        amax = fmax_f32(amax, _shfl_xor_f32(amax, Int32(2)))
                        sf_u8 = cvt_f32_to_e4m3(amax * Float32(1.0 / 6.0) * nv_gscale)
                        sf_f = fp8_e4m3_to_f32(sf_u8)
                        inv_s = (
                            nv_gscale * _rcp_approx_ftz(sf_f)
                            if sf_f > Float32(0.0)
                            else Float32(0.0)
                        )
                        pk16 = _cvt_e2m1x4_u16(g0 * inv_s, g1 * inv_s, g2 * inv_s, g3 * inv_s)
                        pk16_hi = _shfl_xor_u32(pk16, Int32(1))
                        if (lane & Int32(1)) == Int32(0):
                            pk32 = (pk16 & Uint32(0xFFFF)) | ((pk16_hi & Uint32(0xFFFF)) << Uint32(16))
                            val_off = Int64(t_c) * Int64(self.value_heads * 64) + Int64(
                                vh * Int32(64) + lane * Int32(2)
                            )
                            st_global_u32(Int64(OutVal.toint()) + val_off, pk32)
                        s0 = sf_u8 & Uint32(0xFF)
                        s1 = _shfl_xor_u32(s0, Int32(4))
                        s01 = s0 | (s1 << Uint32(8))
                        s23 = _shfl_xor_u32(s01, Int32(8))
                        sf_u32 = s01 | (s23 << Uint32(16))
                        if (lane & Int32(15)) == Int32(0):
                            k_tile = vh * Int32(2) + (lane >> Int32(4))
                            r_tile = t_c >> Int32(7)
                            r_in = t_c & Int32(127)
                            sf_off = (
                                (
                                    Int64(r_tile) * Int64(self.total_nvfp4_k_tiles)
                                    + Int64(k_tile)
                                )
                                * Int64(512)
                                + Int64(
                                    (r_in & Int32(31)) * Int32(16)
                                    + (r_in >> Int32(5)) * Int32(4)
                                )
                            )
                            st_global_u32(Int64(OutScale.toint()) + sf_off, sf_u32)

                # State Update: H_T = H_T * dec + V_new^T @ K_suffix
                dec = smem_decay[Int32(0)]
                for nk in cutlass.range_constexpr(16):
                    H[nk, 0] *= dec; H[nk, 1] *= dec; H[nk, 2] *= dec; H[nk, 3] *= dec
                for ks in cutlass.range_constexpr(2):
                    r_k = Int32(ks * 16) + lt_r
                    c8_v = (warp * Int32(2) + lt_c8) ^ (r_k & Int32(7))
                    va0, va2, va1, va3 = ldmatrix_m8n8x4_trans_b16(
                        v_base + r_k * Int32(256) + c8_v * Int32(16)
                    )
                    for kp in cutlass.range_constexpr(8):
                        c8_k = (Int32(kp * 2) + lt_c8) ^ (r_k & Int32(7))
                        bk0, bk1, bk2, bk3 = ldmatrix_m8n8x4_trans_b16(
                            k_base + r_k * Int32(256) + c8_k * Int32(16)
                        )
                        n0 = kp * 2
                        n1 = kp * 2 + 1
                        H[n0, 0], H[n0, 1], H[n0, 2], H[n0, 3] = bf16_mma_m16n8k16_f32(
                            H[n0, 0], H[n0, 1], H[n0, 2], H[n0, 3], va0, va1, va2, va3, bk0, bk1
                        )
                        H[n1, 0], H[n1, 1], H[n1, 2], H[n1, 3] = bf16_mma_m16n8k16_f32(
                            H[n1, 0], H[n1, 1], H[n1, 2], H[n1, 3], va0, va1, va2, va3, bk2, bk3
                        )
                cute.arch.barrier()
                t0 += Int32(32)

        # Write final 3-tap conv history back to ConvState[conv_slot, chan, 0..2]
        if (conv_slot >= Int64(0)) and (tid < Int32(128)):
            cs_slot_off = conv_slot * stride_cs_slot
            write_qk = (vh - kh * Int32(self.head_ratio)) == Int32(0)
            for tap in cutlass.range_constexpr(3):
                s_off_b = Int32(tap * 256) + tid * Int32(2)
                p_off = Int64(tap) * stride_cs_pos
                if write_qk:
                    vq_u = _ld_shared_u16(rq_base + s_off_b)
                    vk_u = _ld_shared_u16(rk_base + s_off_b)
                    _st_global_u16(
                        Int64(ConvState.toint())
                        + (cs_slot_off + Int64(q_chan_base + tid) * stride_cs_chan + p_off)
                        * Int64(2),
                        vq_u,
                    )
                    _st_global_u16(
                        Int64(ConvState.toint())
                        + (cs_slot_off + Int64(k_chan_base + tid) * stride_cs_chan + p_off)
                        * Int64(2),
                        vk_u,
                    )
                vv_u = _ld_shared_u16(rv_base + s_off_b)
                _st_global_u16(
                    Int64(ConvState.toint())
                    + (cs_slot_off + Int64(v_chan_base + tid) * stride_cs_chan + p_off)
                    * Int64(2),
                    vv_u,
                )

        # Write final recurrent state H_T to RecState[final_slot, vh, v_dim, k_dim]
        if not final_is_null:
            f_base = final_slot * stride_rs_slot + Int64(vh) * stride_rs_h
            for nk in cutlass.range_constexpr(16):
                k0 = Int32(nk * 8) + t4 * Int32(2)
                RecState[f_base + Int64(v0_s) * stride_rs_v + Int64(k0)] = H[nk, 0]
                RecState[f_base + Int64(v0_s) * stride_rs_v + Int64(k0 + Int32(1))] = H[nk, 1]
                RecState[f_base + Int64(v1_s) * stride_rs_v + Int64(k0)] = H[nk, 2]
                RecState[f_base + Int64(v1_s) * stride_rs_v + Int64(k0 + Int32(1))] = H[nk, 3]


def _get_fused_kernel(
    *,
    device_ordinal: int,
    key_heads: int,
    value_heads: int,
    a_log_is_f32: bool,
    dt_bias_is_f32: bool,
    norm_w_is_f32: bool,
    norm_w_per_head: bool,
    state_idx_is_i64: bool,
    silu_gate: bool,
    has_gate_scale: bool,
    has_null: bool,
    null_slot: int,
    qk_l2norm: bool,
    round_before_silu: bool,
):
    compile_key = (
        int(key_heads),
        int(value_heads),
        bool(a_log_is_f32),
        bool(dt_bias_is_f32),
        bool(norm_w_is_f32),
        bool(norm_w_per_head),
        bool(state_idx_is_i64),
        bool(silu_gate),
        bool(has_gate_scale),
        bool(has_null),
        int(null_slot) if has_null else 0,
        bool(qk_l2norm),
        bool(round_before_silu),
    )
    key = (int(device_ordinal), compile_key)
    raw = _CACHE.get(key)
    if raw is None:
        kernel = FusedConvGdnNormCute(
            key_heads=key_heads,
            value_heads=value_heads,
            a_log_is_f32=a_log_is_f32,
            dt_bias_is_f32=dt_bias_is_f32,
            norm_w_is_f32=norm_w_is_f32,
            norm_w_per_head=norm_w_per_head,
            state_idx_is_i64=state_idx_is_i64,
            silu_gate=silu_gate,
            has_gate_scale=has_gate_scale,
            has_null=has_null,
            null_slot=null_slot,
            qk_l2norm=qk_l2norm,
            round_before_silu=round_before_silu,
        )
        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
        a_ty = Float32 if a_log_is_f32 else BFloat16
        dt_ty = Float32 if dt_bias_is_f32 else BFloat16
        nw_ty = Float32 if norm_w_is_f32 else BFloat16
        si_ty = Int64 if state_idx_is_i64 else Int32
        raw = b12x_compile(
            kernel,
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(a_ty, 16, cute.AddressSpace.gmem, assumed_align=a_ty.width // 8),
            make_ptr(dt_ty, 16, cute.AddressSpace.gmem, assumed_align=dt_ty.width // 8),
            make_ptr(nw_ty, 16, cute.AddressSpace.gmem, assumed_align=nw_ty.width // 8),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(Boolean, 16, cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(si_ty, 16, cute.AddressSpace.gmem, assumed_align=si_ty.width // 8),
            make_ptr(si_ty, 16, cute.AddressSpace.gmem, assumed_align=si_ty.width // 8),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            Float32(0.08838834764831845),
            Float32(1e-6),
            Float32(1e-6),
            Int64((2 * key_heads + value_heads) * 128),
            Int64(value_heads * 128),
            Int64(value_heads),
            Int64(value_heads),
            Int64((2 * key_heads + value_heads) * 128 * 3),
            Int64(3),
            Int64(1),
            Int64(value_heads * 128 * 128),
            Int64(128 * 128),
            Int64(128),
            Int64(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdn_prefill.fused_conv_gdn_norm_nvfp4", 5, compile_key
            ),
        )
        _CACHE[key] = raw
    return raw


def compile_fused_conv_gdn_norm_nvfp4(
    *,
    device: torch.device,
    key_heads: int,
    value_heads: int,
    a_log_dtype: torch.dtype,
    dt_bias_dtype: torch.dtype,
    norm_weight: torch.Tensor,
    state_indices_dtype: torch.dtype,
    silu_gate: bool,
    has_gate_scale: bool,
    null_state_index: int | None,
    qk_l2norm: bool = True,
    round_before_silu: bool = True,
):
    dev_idx = device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    with torch.cuda.device(dev_idx):
        return _get_fused_kernel(
            device_ordinal=dev_idx,
            key_heads=key_heads,
            value_heads=value_heads,
            a_log_is_f32=a_log_dtype == torch.float32,
            dt_bias_is_f32=dt_bias_dtype == torch.float32,
            norm_w_is_f32=norm_weight.dtype == torch.float32,
            norm_w_per_head=norm_weight.ndim == 2,
            state_idx_is_i64=state_indices_dtype == torch.int64,
            silu_gate=silu_gate,
            has_gate_scale=has_gate_scale,
            has_null=null_state_index is not None,
            null_slot=0 if null_state_index is None else int(null_state_index),
            qk_l2norm=qk_l2norm,
            round_before_silu=round_before_silu,
        )


def launch_fused_conv_gdn_norm_nvfp4(
    *,
    projected: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    z: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_scale: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    out_val: torch.Tensor,
    out_scale: torch.Tensor,
    act_global_scale: torch.Tensor,
    key_heads: int,
    value_heads: int,
    scale: float,
    qk_eps: float,
    norm_eps: float,
    silu_gate: bool = True,
    null_state_index: int | None = None,
    qk_l2norm: bool = True,
    round_before_silu: bool = True,
    prepared: object | None = None,
) -> None:
    dev_idx = projected.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    a_log_is_f32 = a_log.dtype == torch.float32
    dt_bias_is_f32 = dt_bias.dtype == torch.float32
    norm_w_is_f32 = norm_weight.dtype == torch.float32
    state_idx_is_i64 = initial_state_indices.dtype == torch.int64
    has_gate_scale = gate_scale is not None
    with torch.cuda.device(dev_idx):
        raw = (
            prepared
            if prepared is not None
            else _get_fused_kernel(
                device_ordinal=dev_idx,
                key_heads=key_heads,
                value_heads=value_heads,
                a_log_is_f32=a_log_is_f32,
                dt_bias_is_f32=dt_bias_is_f32,
                norm_w_is_f32=norm_w_is_f32,
                norm_w_per_head=norm_weight.ndim == 2,
                state_idx_is_i64=state_idx_is_i64,
                silu_gate=silu_gate,
                has_gate_scale=has_gate_scale,
                has_null=null_state_index is not None,
                null_slot=0 if null_state_index is None else int(null_state_index),
                qk_l2norm=qk_l2norm,
                round_before_silu=round_before_silu,
            )
        )
        if compile_only_launches_enabled():
            for key in program_keys(raw):
                record_program(key)
            return

        a_ty = Float32 if a_log_is_f32 else BFloat16
        dt_ty = Float32 if dt_bias_is_f32 else BFloat16
        nw_ty = Float32 if norm_w_is_f32 else BFloat16
        si_ty = Int64 if state_idx_is_i64 else Int32
        gs_t = gate_scale if has_gate_scale else act_global_scale
        raw(
            make_ptr(BFloat16, projected.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, conv_weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(BFloat16, conv_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(BFloat16, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(BFloat16, b.data_ptr(), cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(BFloat16, z.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(a_ty, a_log.data_ptr(), cute.AddressSpace.gmem, assumed_align=a_ty.width // 8),
            make_ptr(dt_ty, dt_bias.data_ptr(), cute.AddressSpace.gmem, assumed_align=dt_ty.width // 8),
            make_ptr(nw_ty, norm_weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=nw_ty.width // 8),
            make_ptr(Float32, gs_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, recurrent_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, query_start_loc.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int64, conv_slots.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(Boolean, fresh.data_ptr(), cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(si_ty, initial_state_indices.data_ptr(), cute.AddressSpace.gmem, assumed_align=si_ty.width // 8),
            make_ptr(si_ty, final_state_indices.data_ptr(), cute.AddressSpace.gmem, assumed_align=si_ty.width // 8),
            make_ptr(Int32, num_seqs.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, num_tokens.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, out_val.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, out_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, act_global_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            Int32(projected.shape[0]),
            Int32(query_start_loc.numel() - 1),
            Float32(scale),
            Float32(qk_eps),
            Float32(norm_eps),
            Int64(projected.stride(0)),
            Int64(z.stride(0)),
            Int64(a.stride(0)),
            Int64(b.stride(0)),
            Int64(conv_state.stride(0)),
            Int64(conv_state.stride(1)),
            Int64(conv_state.stride(2)),
            Int64(recurrent_state.stride(0)),
            Int64(recurrent_state.stride(1)),
            Int64(recurrent_state.stride(2)),
            Int64(final_state_indices.stride(0)),
            current_cuda_stream(),
        )
