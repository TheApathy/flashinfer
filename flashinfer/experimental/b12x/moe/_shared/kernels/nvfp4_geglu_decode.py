# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120a/SM121a direct-route NVFP4 GeGLU MoE decode kernels (M <= 16).

Eliminates route-binning overhead and TILE_M=16 padding waste on small-batch
NVFP4 GeGLU MoE layers (e.g., Gemma 4 26B-A4B with split gate/up global scales):

- Stage 1 (``Nvfp4GegluStage1DecodeKernel``): one warp per output row per
  ``(token, route)`` pair streams packed E2M1 ``gate`` and ``up`` weights with
  ``ld.global.cs.v4.u32`` + L1-cached E4M3 block scales (``ld.global.nc.u16``),
  accumulates exact FP32 dot products, applies ``gelu_tanh(bf16(gate*g_gate)) *
  bf16(up*g_up)``, and writes BF16 ``intermediate[pair, n]``.
- Stage 2 (``Nvfp4GegluStage2DecodeKernel``): one warp per hidden row per token
  loops over ``0..top_k`` in fixed deterministic order, streams packed E2M1
  ``down`` weights with ``ld.global.cs.v4.u32``, applies ``g_down`` and route
  weights, and writes ``output[token, h]`` directly with zero float atomics and
  exact batch invariance across ``M = 1..16``.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.memory import get_ptr_as_int64, ld_global_nc_v4_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import cuda_stream_from_int_or_current, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

NVFP4_GEGLU_DECODE_MAX_TOKENS = 4
_LANES = 32
_WARPS_PER_CTA = 4


@dsl_user_op
def _ld_global_cs_v4_u32(addr: Int64, *, loc=None, ip=None):
    """Load 128 bits (32 packed E2M1 weights) with streaming evict-first hint."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_e4m3x2_to_f32x2_sm120(addr: Int64, *, loc=None, ip=None):
    """Load 2 E4M3 block scales via L1/L2 read-only cache and convert exactly to 2x FP32."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 s16;
            .reg .b32 sbf, t0, t1;
            ld.global.nc.u16 s16, [$2];
            cvt.rn.bf16x2.e4m3x2 sbf, s16;
            shl.b32 t0, sbf, 16;
            and.b32 t1, sbf, 0xFFFF0000;
            mov.b32 $0, t0;
            mov.b32 $1, t1;
        }""",
        "=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _e2m1x8_dot_bf16x8_f32_sm120(
    packed8: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Exact FP32 dot product of 8 packed E2M1 nibbles against 8 BF16 activations."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(packed8).ir_value(loc=loc, ip=ip),
                Uint32(x0).ir_value(loc=loc, ip=ip),
                Uint32(x1).ir_value(loc=loc, ip=ip),
                Uint32(x2).ir_value(loc=loc, ip=ip),
                Uint32(x3).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b8 b0, b1, b2, b3;
                .reg .b32 v0, v1, v2, v3;
                .reg .b32 wl, wh, xl, xh;
                .reg .f32 fwl, fwh, fxl, fxh, acc;
                mov.b32 {b0, b1, b2, b3}, $1;
                cvt.rn.bf16x2.e2m1x2 v0, b0;
                cvt.rn.bf16x2.e2m1x2 v1, b1;
                cvt.rn.bf16x2.e2m1x2 v2, b2;
                cvt.rn.bf16x2.e2m1x2 v3, b3;

                shl.b32 wl, v0, 16;   and.b32 wh, v0, 0xFFFF0000;
                shl.b32 xl, $2, 16;   and.b32 xh, $2, 0xFFFF0000;
                mov.b32 fwl, wl;      mov.b32 fwh, wh;
                mov.b32 fxl, xl;      mov.b32 fxh, xh;
                mul.f32 acc, fwl, fxl;
                fma.rn.f32 acc, fwh, fxh, acc;

                shl.b32 wl, v1, 16;   and.b32 wh, v1, 0xFFFF0000;
                shl.b32 xl, $3, 16;   and.b32 xh, $3, 0xFFFF0000;
                mov.b32 fwl, wl;      mov.b32 fwh, wh;
                mov.b32 fxl, xl;      mov.b32 fxh, xh;
                fma.rn.f32 acc, fwl, fxl, acc;
                fma.rn.f32 acc, fwh, fxh, acc;

                shl.b32 wl, v2, 16;   and.b32 wh, v2, 0xFFFF0000;
                shl.b32 xl, $4, 16;   and.b32 xh, $4, 0xFFFF0000;
                mov.b32 fwl, wl;      mov.b32 fwh, wh;
                mov.b32 fxl, xl;      mov.b32 fxh, xh;
                fma.rn.f32 acc, fwl, fxl, acc;
                fma.rn.f32 acc, fwh, fxh, acc;

                shl.b32 wl, v3, 16;   and.b32 wh, v3, 0xFFFF0000;
                shl.b32 xl, $5, 16;   and.b32 xh, $5, 0xFFFF0000;
                mov.b32 fwl, wl;      mov.b32 fwh, wh;
                mov.b32 fxl, xl;      mov.b32 fxh, xh;
                fma.rn.f32 acc, fwl, fxl, acc;
                fma.rn.f32 $0, fwh, fxh, acc;
            }""",
            "=f,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _tanh_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _warp_sum_f32(val: Float32) -> Float32:
    val = val + cute.arch.shuffle_sync_bfly(val, offset=16)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=8)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=4)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=2)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=1)
    return val


class Nvfp4GegluStage1DecodeKernel:
    """Direct-route SM120a/SM121a NVFP4 GeGLU Stage-1 (gate+up+gelu_tanh) decode kernel."""

    def __init__(self, hidden: int, inter: int, top_k: int, tokens: int):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.top_k = int(top_k)
        self.tokens = int(tokens)
        if self.hidden <= 0 or self.hidden % 32 != 0:
            raise ValueError(f"NVFP4 GeGLU decode requires 32-aligned hidden, got {self.hidden}")
        if self.inter <= 0 or self.inter % 4 != 0:
            raise ValueError(f"NVFP4 GeGLU decode requires 4-aligned inter, got {self.inter}")
        self.packed_h = self.hidden // 2
        self.scale_h = self.hidden // 16
        self.k_chunks32 = self.hidden // 32
        self.k_iters = (self.k_chunks32 + _LANES - 1) // _LANES

    @cute.jit
    def __call__(
        self,
        source: cute.Pointer,
        gate_up_weight: cute.Pointer,
        gate_up_scale: cute.Pointer,
        gate_up_scale_2: cute.Pointer,
        top_k_index: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        intermediate: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            source,
            gate_up_weight,
            gate_up_scale,
            cute.make_tensor(gate_up_scale_2, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(top_k_index, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(num_valid_tokens, cute.make_layout((1,))),
            cute.make_tensor(intermediate, cute.make_layout((Int64(1) << Int64(40),))),
        ).launch(
            grid=(
                (self.inter + _WARPS_PER_CTA - 1) // _WARPS_PER_CTA,
                self.top_k,
                self.tokens,
            ),
            block=(_WARPS_PER_CTA * _LANES, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Pointer,
        gate_up_weight: cute.Pointer,
        gate_up_scale: cute.Pointer,
        gate_up_scale_2: cute.Tensor,
        top_k_index: cute.Tensor,
        num_valid_tokens: cute.Tensor,
        intermediate: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_block, route_idx, token_idx = cute.arch.block_idx()
        valid_tokens = Int32(num_valid_tokens[Int32(0)])
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        row = Int32(n_block) * _WARPS_PER_CTA + warp
        if Int32(token_idx) < valid_tokens and row < Int32(self.inter):
            pair = Int32(token_idx) * Int32(self.top_k) + Int32(route_idx)
            expert = Int64(top_k_index[pair])

            x_row = Int64(source.toint()) + Int64(token_idx) * Int64(self.hidden * 2)
            w_exp = Int64(gate_up_weight.toint()) + expert * Int64(2 * self.inter * self.packed_h)
            s_exp = Int64(gate_up_scale.toint()) + expert * Int64(2 * self.inter * self.scale_h)

            w_gate_row = w_exp + Int64(row) * Int64(self.packed_h)
            w_up_row = w_exp + Int64(self.inter + row) * Int64(self.packed_h)
            s_gate_row = s_exp + Int64(row) * Int64(self.scale_h)
            s_up_row = s_exp + Int64(self.inter + row) * Int64(self.scale_h)

            gate_acc = Float32(0.0)
            up_acc = Float32(0.0)
            # 2-stage register pipelining: prefetch it+1 streaming weight & scale
            # loads while computing exact FP32 dots for iteration it.
            c0_valid = lane < Int32(self.k_chunks32)
            wg0 = wg1 = wg2 = wg3 = Uint32(0)
            wu0 = wu1 = wu2 = wu3 = Uint32(0)
            sg0 = sg1 = su0 = su1 = Float32(0.0)
            if c0_valid:
                w_off0 = Int64(lane) * Int64(16)
                s_off0 = Int64(lane) * Int64(2)
                wg0, wg1, wg2, wg3 = _ld_global_cs_v4_u32(w_gate_row + w_off0)
                wu0, wu1, wu2, wu3 = _ld_global_cs_v4_u32(w_up_row + w_off0)
                sg0, sg1 = _ld_global_nc_e4m3x2_to_f32x2_sm120(s_gate_row + s_off0)
                su0, su1 = _ld_global_nc_e4m3x2_to_f32x2_sm120(s_up_row + s_off0)

            for it in cutlass.range_constexpr(self.k_iters):
                chunk = Int32(it * _LANES) + lane
                nwg0 = nwg1 = nwg2 = nwg3 = Uint32(0)
                nwu0 = nwu1 = nwu2 = nwu3 = Uint32(0)
                nsg0 = nsg1 = nsu0 = nsu1 = Float32(0.0)
                if cutlass.const_expr(it + 1 < self.k_iters):
                    next_chunk = Int32((it + 1) * _LANES) + lane
                    if next_chunk < Int32(self.k_chunks32):
                        nw_off = Int64(next_chunk) * Int64(16)
                        ns_off = Int64(next_chunk) * Int64(2)
                        nwg0, nwg1, nwg2, nwg3 = _ld_global_cs_v4_u32(w_gate_row + nw_off)
                        nwu0, nwu1, nwu2, nwu3 = _ld_global_cs_v4_u32(w_up_row + nw_off)
                        nsg0, nsg1 = _ld_global_nc_e4m3x2_to_f32x2_sm120(s_gate_row + ns_off)
                        nsu0, nsu1 = _ld_global_nc_e4m3x2_to_f32x2_sm120(s_up_row + ns_off)

                if chunk < Int32(self.k_chunks32):
                    x_off = Int64(chunk) * Int64(64)
                    xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row + x_off)
                    xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(x_row + x_off + Int64(16))
                    xc0, xc1, xc2, xc3 = ld_global_nc_v4_u32(x_row + x_off + Int64(32))
                    xd0, xd1, xd2, xd3 = ld_global_nc_v4_u32(x_row + x_off + Int64(48))

                    dg0 = _e2m1x8_dot_bf16x8_f32_sm120(wg0, xa0, xa1, xa2, xa3) + _e2m1x8_dot_bf16x8_f32_sm120(wg1, xb0, xb1, xb2, xb3)
                    dg1 = _e2m1x8_dot_bf16x8_f32_sm120(wg2, xc0, xc1, xc2, xc3) + _e2m1x8_dot_bf16x8_f32_sm120(wg3, xd0, xd1, xd2, xd3)
                    du0 = _e2m1x8_dot_bf16x8_f32_sm120(wu0, xa0, xa1, xa2, xa3) + _e2m1x8_dot_bf16x8_f32_sm120(wu1, xb0, xb1, xb2, xb3)
                    du1 = _e2m1x8_dot_bf16x8_f32_sm120(wu2, xc0, xc1, xc2, xc3) + _e2m1x8_dot_bf16x8_f32_sm120(wu3, xd0, xd1, xd2, xd3)

                    gate_acc = gate_acc + dg0 * sg0 + dg1 * sg1
                    up_acc = up_acc + du0 * su0 + du1 * su1

                if cutlass.const_expr(it + 1 < self.k_iters):
                    wg0, wg1, wg2, wg3 = nwg0, nwg1, nwg2, nwg3
                    wu0, wu1, wu2, wu3 = nwu0, nwu1, nwu2, nwu3
                    sg0, sg1, su0, su1 = nsg0, nsg1, nsu0, nsu1

            gate_sum = _warp_sum_f32(gate_acc)
            up_sum = _warp_sum_f32(up_acc)
            if lane == Int32(0):
                g_gate = Float32(gate_up_scale_2[expert * Int64(2)])
                g_up = Float32(gate_up_scale_2[expert * Int64(2) + Int64(1)])
                gv = Float32((gate_sum * g_gate).to(BFloat16))
                uv = Float32((up_sum * g_up).to(BFloat16))
                inner = Float32(0.7978845608028654) * (gv + Float32(0.044715) * gv * gv * gv)
                gelu = Float32((Float32(0.5) * gv * (Float32(1.0) + _tanh_f32(inner))).to(BFloat16))
                intermediate[Int64(pair) * Int64(self.inter) + Int64(row)] = (gelu * uv).to(BFloat16)


class Nvfp4GegluStage2DecodeKernel:
    """Direct-route SM120a/SM121a NVFP4 Stage-2 with fused deterministic top-k sum."""

    def __init__(self, hidden: int, inter: int, top_k: int, tokens: int):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.top_k = int(top_k)
        self.tokens = int(tokens)
        if self.inter <= 0 or self.inter % 32 != 0:
            raise ValueError(f"NVFP4 GeGLU stage2 decode requires 32-aligned inter, got {self.inter}")
        if self.hidden <= 0 or self.hidden % 4 != 0:
            raise ValueError(f"NVFP4 GeGLU stage2 decode requires 4-aligned hidden, got {self.hidden}")
        self.packed_i = self.inter // 2
        self.scale_i = self.inter // 16
        self.k_chunks32 = self.inter // 32
        self.k_iters = (self.k_chunks32 + _LANES - 1) // _LANES

    @cute.jit
    def __call__(
        self,
        intermediate: cute.Pointer,
        down_weight: cute.Pointer,
        down_scale: cute.Pointer,
        down_scale_2: cute.Pointer,
        top_k_index: cute.Pointer,
        top_k_weights: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        output: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            intermediate,
            down_weight,
            down_scale,
            cute.make_tensor(down_scale_2, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(top_k_index, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(top_k_weights, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(num_valid_tokens, cute.make_layout((1,))),
            cute.make_tensor(output, cute.make_layout((Int64(1) << Int64(40),))),
        ).launch(
            grid=(
                (self.hidden + _WARPS_PER_CTA - 1) // _WARPS_PER_CTA,
                self.tokens,
                1,
            ),
            block=(_WARPS_PER_CTA * _LANES, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        intermediate: cute.Pointer,
        down_weight: cute.Pointer,
        down_scale: cute.Pointer,
        down_scale_2: cute.Tensor,
        top_k_index: cute.Tensor,
        top_k_weights: cute.Tensor,
        num_valid_tokens: cute.Tensor,
        output: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        h_block, token_idx, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        row = Int32(h_block) * _WARPS_PER_CTA + warp
        if row < Int32(self.hidden):
            valid_tokens = Int32(num_valid_tokens[Int32(0)])
            if Int32(token_idx) >= valid_tokens:
                if lane == Int32(0):
                    output[Int64(token_idx) * Int64(self.hidden) + Int64(row)] = BFloat16(0.0)
            else:
                w_base = Int64(down_weight.toint())
                s_base = Int64(down_scale.toint())
                x_base = Int64(intermediate.toint())
                exp_w_stride = Int64(self.hidden * self.packed_i)
                exp_s_stride = Int64(self.hidden * self.scale_i)
                row_w_off = Int64(row) * Int64(self.packed_i)
                row_s_off = Int64(row) * Int64(self.scale_i)

                total = Float32(0.0)
                # Fixed 0..top_k order ensures bit-exact determinism with zero float atomics.
                # When k_iters == 1 (e.g. inter <= 1024 like Gemma 4 704), 2-stage pipeline
                # across experts r and r+1 to overlap streaming weight loads with FP32 dots.
                if cutlass.const_expr(self.k_iters == 1):
                    lane_active = lane < Int32(self.k_chunks32)
                    w_off_l = Int64(lane) * Int64(16)
                    s_off_l = Int64(lane) * Int64(2)
                    x_off_l = Int64(lane) * Int64(64)

                    pair0 = Int32(token_idx) * Int32(self.top_k)
                    exp_cur = Int64(top_k_index[pair0])
                    wd0 = wd1 = wd2 = wd3 = Uint32(0)
                    sd0 = sd1 = Float32(0.0)
                    if lane_active:
                        wd0, wd1, wd2, wd3 = _ld_global_cs_v4_u32(
                            w_base + exp_cur * exp_w_stride + row_w_off + w_off_l
                        )
                        sd0, sd1 = _ld_global_nc_e4m3x2_to_f32x2_sm120(
                            s_base + exp_cur * exp_s_stride + row_s_off + s_off_l
                        )

                    for r in cutlass.range_constexpr(self.top_k):
                        pair = Int32(token_idx) * Int32(self.top_k) + Int32(r)
                        exp_next = Int64(0)
                        nwd0 = nwd1 = nwd2 = nwd3 = Uint32(0)
                        nsd0 = nsd1 = Float32(0.0)
                        if cutlass.const_expr(r + 1 < self.top_k):
                            exp_next = Int64(top_k_index[pair + Int32(1)])
                            if lane_active:
                                nwd0, nwd1, nwd2, nwd3 = _ld_global_cs_v4_u32(
                                    w_base + exp_next * exp_w_stride + row_w_off + w_off_l
                                )
                                nsd0, nsd1 = _ld_global_nc_e4m3x2_to_f32x2_sm120(
                                    s_base + exp_next * exp_s_stride + row_s_off + s_off_l
                                )

                        acc = Float32(0.0)
                        if lane_active:
                            x_row = x_base + Int64(pair) * Int64(self.inter * 2) + x_off_l
                            xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row)
                            xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(x_row + Int64(16))
                            xc0, xc1, xc2, xc3 = ld_global_nc_v4_u32(x_row + Int64(32))
                            xd0, xd1, xd2, xd3 = ld_global_nc_v4_u32(x_row + Int64(48))
                            d0 = _e2m1x8_dot_bf16x8_f32_sm120(wd0, xa0, xa1, xa2, xa3) + _e2m1x8_dot_bf16x8_f32_sm120(wd1, xb0, xb1, xb2, xb3)
                            d1 = _e2m1x8_dot_bf16x8_f32_sm120(wd2, xc0, xc1, xc2, xc3) + _e2m1x8_dot_bf16x8_f32_sm120(wd3, xd0, xd1, xd2, xd3)
                            acc = d0 * sd0 + d1 * sd1

                        dot_sum = _warp_sum_f32(acc)
                        if lane == Int32(0):
                            g_down = Float32(down_scale_2[exp_cur])
                            route_w = Float32(top_k_weights[pair])
                            contrib = (Float32((dot_sum * g_down).to(BFloat16)) * route_w).to(BFloat16)
                            total = total + Float32(contrib)

                        if cutlass.const_expr(r + 1 < self.top_k):
                            exp_cur = exp_next
                            wd0, wd1, wd2, wd3 = nwd0, nwd1, nwd2, nwd3
                            sd0, sd1 = nsd0, nsd1
                else:
                    for r in cutlass.range_constexpr(self.top_k):
                        pair = Int32(token_idx) * Int32(self.top_k) + Int32(r)
                        expert = Int64(top_k_index[pair])
                        w_row = w_base + expert * exp_w_stride + row_w_off
                        s_row = s_base + expert * exp_s_stride + row_s_off
                        x_row = x_base + Int64(pair) * Int64(self.inter * 2)

                        acc = Float32(0.0)
                        for it in cutlass.range_constexpr(self.k_iters):
                            chunk = Int32(it * _LANES) + lane
                            if chunk < Int32(self.k_chunks32):
                                w_off = Int64(chunk) * Int64(16)
                                s_off = Int64(chunk) * Int64(2)
                                x_off = Int64(chunk) * Int64(64)

                                wd0, wd1, wd2, wd3 = _ld_global_cs_v4_u32(w_row + w_off)
                                sd0, sd1 = _ld_global_nc_e4m3x2_to_f32x2_sm120(s_row + s_off)
                                xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row + x_off)
                                xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(x_row + x_off + Int64(16))
                                xc0, xc1, xc2, xc3 = ld_global_nc_v4_u32(x_row + x_off + Int64(32))
                                xd0, xd1, xd2, xd3 = ld_global_nc_v4_u32(x_row + x_off + Int64(48))

                                d0 = _e2m1x8_dot_bf16x8_f32_sm120(wd0, xa0, xa1, xa2, xa3) + _e2m1x8_dot_bf16x8_f32_sm120(wd1, xb0, xb1, xb2, xb3)
                                d1 = _e2m1x8_dot_bf16x8_f32_sm120(wd2, xc0, xc1, xc2, xc3) + _e2m1x8_dot_bf16x8_f32_sm120(wd3, xd0, xd1, xd2, xd3)
                                acc = acc + d0 * sd0 + d1 * sd1

                        dot_sum = _warp_sum_f32(acc)
                        if lane == Int32(0):
                            g_down = Float32(down_scale_2[expert])
                            route_w = Float32(top_k_weights[pair])
                            contrib = (Float32((dot_sum * g_down).to(BFloat16)) * route_w).to(BFloat16)
                            total = total + Float32(contrib)

                if lane == Int32(0):
                    output[Int64(token_idx) * Int64(self.hidden) + Int64(row)] = total.to(BFloat16)


@program_cache
def compile_nvfp4_geglu_decode(
    ordinal: int,
    hidden: int,
    inter: int,
    top_k: int,
    tokens: int,
):
    """Compile and cache Stage-1 and Stage-2 SM120a/SM121a NVFP4 GeGLU decode kernels."""
    s1 = Nvfp4GegluStage1DecodeKernel(hidden, inter, top_k, tokens)
    s2 = Nvfp4GegluStage2DecodeKernel(hidden, inter, top_k, tokens)
    key = (int(hidden), int(inter), int(top_k), int(tokens))
    fake_s1 = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    fake_s2 = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    with torch.cuda.device(ordinal):
        raw_s1 = b12x_compile(
            s1,
            *fake_s1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.nvfp4_geglu_decode.stage1", 2, key),
        )
        raw_s2 = b12x_compile(
            s2,
            *fake_s2,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.nvfp4_geglu_decode.stage2", 2, key),
        )

    def run(
        source: torch.Tensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        gate_up_scale_2: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_scale_2: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        intermediate: torch.Tensor,
        output: torch.Tensor,
        stream=None,
    ) -> None:
        stream_int = stream.cuda_stream if isinstance(stream, torch.cuda.Stream) else stream
        cu_stream = cuda_stream_from_int_or_current(stream_int)
        run_compiled(
            raw_s1,
            (
                make_ptr(BFloat16, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, gate_up_weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, gate_up_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Float32, gate_up_scale_2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, top_k_index.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, num_valid_tokens.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(BFloat16, intermediate.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                cu_stream,
            ),
        )
        run_compiled(
            raw_s2,
            (
                make_ptr(BFloat16, intermediate.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, down_weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, down_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Float32, down_scale_2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, top_k_index.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Float32, top_k_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, num_valid_tokens.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(BFloat16, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                cu_stream,
            ),
        )

    return attach_programs(run, raw_s1, raw_s2)
