# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120a/SM121a INT8 block-32 A16 Tensor-Core GEMV for up to 64 BF16 rows.

Streams row-major signed INT8 weights ``[N, K]`` + per-32 BF16 block scales
``[N, K // 32]`` (8.50 bpw, 1.88x smaller than BF16) with ``ld.global.cs``
(L2 evict-first) hints, converts each signed INT8 value losslessly into BF16
(exact for all integers in ``[-128, 127]``) multiplied by its BF16 block scale,
and contracts against up to ``8 * 8 = 64`` BF16 activation rows via
``bf16_mma_m16n8k16_f32`` with FP32 accumulation.

When ``split_k > 1``, partials are written to caller-provided workspace scratch
with coalesced 128-bit L2-coherent vector stores/loads and reduced inside the
same launch in deterministic ``0..split_k`` order by the last arriving CTA per
N-tile (zero cross-CTA float atomics).
"""

from __future__ import annotations

from dataclasses import dataclass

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
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import cuda_stream_from_int_or_current, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

INT8_TC_GEMV_MAX_ROWS = 64
INT8_BLOCK_SIZE = 32
_LANES = 32

_FLAGS_CACHE: dict[tuple[int, int, int, int, int], torch.Tensor] = {}


@dataclass(frozen=True)
class Int8Block32LinearWeight:
    """Row-major signed INT8 weights ``[N, K]`` and per-32 BF16 scales ``[N, K // 32]``."""

    values: torch.Tensor
    scales: torch.Tensor
    in_features: int
    out_features: int

    @property
    def padded_in_features(self) -> int:
        return int(self.values.shape[1])


@torch.no_grad()
def quantize_int8_block32(
    weight: torch.Tensor,
    *,
    rows_per_chunk: int = 8192,
    allocate=None,
) -> Int8Block32LinearWeight:
    """Quantize a contiguous BF16 ``[N, K]`` matrix into 8.50 bpw INT8 + per-32 BF16 scales.

    Each 32-element block computes ``scale = bf16(absmax(block) / 127.0)`` and
    stores ``q = clamp(round(block / float(scale)), -127, 127).to(int8)``.
    All-zero blocks store ``scale = 0.0`` and ``q = 0`` without NaN or Inf.
    """
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("INT8 block-32 quantization requires a contiguous 2D BF16 tensor")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if rows <= 0 or cols <= 0 or cols % 64 != 0:
        raise ValueError(
            f"INT8 block-32 quantization requires positive rows and 64-aligned columns, got {(rows, cols)}"
        )
    if rows_per_chunk < 1:
        raise ValueError("rows_per_chunk must be positive")
    alloc = torch.empty if allocate is None else allocate
    values = alloc((rows, cols), dtype=torch.int8, device=weight.device)
    scales = alloc((rows, cols // INT8_BLOCK_SIZE), dtype=torch.bfloat16, device=weight.device)
    groups = cols // INT8_BLOCK_SIZE
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        blk = weight[start:end].float().view(-1, groups, INT8_BLOCK_SIZE)
        sc_bf16 = (blk.abs().amax(dim=-1) / 127.0).clamp_min(0.0).to(torch.bfloat16)
        sc_f32 = sc_bf16.float()
        safe_sc = torch.where(sc_f32 > 0.0, sc_f32, torch.ones_like(sc_f32))
        q = torch.round(blk / safe_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        q = torch.where(sc_f32.unsqueeze(-1) > 0.0, q, torch.zeros_like(q))
        values[start:end].copy_(q.view(-1, cols))
        scales[start:end].copy_(sc_bf16)
    return Int8Block32LinearWeight(values=values, scales=scales, in_features=cols, out_features=rows)


@torch.no_grad()
def dequantize_int8_block32(weight: Int8Block32LinearWeight) -> torch.Tensor:
    """Reconstruct the exact BF16 weight matrix seen by ``Int8Block32MultiRowTCGemvKernel``."""
    rows, cols = weight.out_features, weight.in_features
    groups = cols // INT8_BLOCK_SIZE
    q_bf16 = weight.values.view(rows, groups, INT8_BLOCK_SIZE).to(torch.bfloat16)
    return (q_bf16 * weight.scales.unsqueeze(-1)).to(torch.bfloat16).view(rows, cols)


def int8_tc_gemv_workspace_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if split_k <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    n_tiles = n_per_cta // 16
    n_blocks = (int(out_features) + n_per_cta - 1) // n_per_cta
    m_tiles = (int(num_tokens) + 7) // 8
    return n_blocks * int(split_k) * n_tiles * m_tiles * 128 * 4


def int8_tc_gemv_flags_bytes(
    out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if split_k <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    return ((int(out_features) + n_per_cta - 1) // n_per_cta) * 4


def cached_int8_tc_gemv_flags(
    device: torch.device,
    out_features: int,
    padded_k: int,
    split_k: int,
    n_per_cta: int = 16,
) -> torch.Tensor:
    n_per_cta = int(n_per_cta)
    key = (
        int(device.index or 0),
        int(out_features),
        int(padded_k),
        int(split_k),
        n_per_cta,
    )
    cached = _FLAGS_CACHE.get(key)
    if cached is not None:
        return cached
    flags = torch.zeros(
        ((int(out_features) + n_per_cta - 1) // n_per_cta,),
        dtype=torch.uint32,
        device=device,
    )
    _FLAGS_CACHE[key] = flags
    return flags


def effective_int8_tc_gemv_warps(padded_k: int, split_k: int, mma_warps: int) -> int:
    chunks_per_split = (int(padded_k) // 64) // int(split_k)
    w = min(int(mma_warps), chunks_per_split)
    while chunks_per_split % w != 0:
        w -= 1
    return w


@dsl_user_op
def _ld_global_cs_v4_u32(addr: Int64, *, loc=None, ip=None):
    """Load 128 bits (16 signed INT8 weights) with streaming evict-first hint."""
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
def _ld_global_nc_bf16_broadcast_x2(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load one BF16 block scale via L1/L2 read-only cache and pack to bf16x2.

    Scales are tiny (~160 B/row for K=2560) and reused across adjacent quads
    and striped warps, so read-only caching avoids the L1 bypass and sector
    amplification of streaming loads while weights remain on ld.global.cs.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 s;
                ld.global.nc.u16 s, [$1];
                mov.b32 $0, {s, s};
            }""",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _s8x4_scaled_to_bf16x2x2_sm120(
    packed4: Uint32, scale_bf16x2: Uint32, *, loc=None, ip=None
):
    """Unpack 4 signed INT8 weights to BF16 without CVT ops and scale by bf16x2.

    For any signed 8-bit integer b in [-128, 127]:
      (0x4300 | (b & 0x7F)) in BF16 == 128.0 + (b & 0x7F)
      (0x4300 | (b & 0x80)) in BF16 == 128.0 if b >= 0 else 256.0
    Their BF16 difference equals float(b) bit-for-bit across all 256 values,
    avoiding slow XU/CVT int-to-float pipelines.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(packed4).ir_value(loc=loc, ip=ip),
            Uint32(scale_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b32 p01, p23, v01, c01, v23, c23, q01, q23;
            prmt.b32 p01, $2, 0x43004300, 0x5150;
            prmt.b32 p23, $2, 0x43004300, 0x5352;
            and.b32 v01, p01, 0xFF7FFF7F;
            and.b32 c01, p01, 0xFF80FF80;
            and.b32 v23, p23, 0xFF7FFF7F;
            and.b32 c23, p23, 0xFF80FF80;
            sub.bf16x2 q01, v01, c01;
            sub.bf16x2 q23, v23, c23;
            mul.bf16x2 $0, q01, $3;
            mul.bf16x2 $1, q23, $3;
        }""",
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_wb_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _atomic_add_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_release_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.release.gpu.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Int8Block32MultiRowTCGemvKernel:
    """Single-launch SM120a/SM121a INT8 block-32 A16 Tensor-Core GEMV (M <= 64)."""

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        n_per_cta: int = 16,
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        self.max_m_tiles = int(max_m_tiles)
        if not 1 <= self.max_m_tiles <= (INT8_TC_GEMV_MAX_ROWS // 8):
            raise ValueError(
                f"INT8 TC-GEMV supports 1..{INT8_TC_GEMV_MAX_ROWS // 8} m_tiles, got {self.max_m_tiles}"
            )
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        if self.n_per_cta not in (16, 32):
            raise ValueError(
                f"INT8 TC-GEMV requires n_per_cta in (16, 32), got {self.n_per_cta}"
            )
        if self.n_per_cta == 32 and self.max_m_tiles > 4:
            raise ValueError("INT8 TC-GEMV with n_per_cta=32 supports up to 32 rows (max_m_tiles <= 4)")
        self.n_tiles = self.n_per_cta // 16
        self.k_groups = self.k // INT8_BLOCK_SIZE
        if self.k % (64 * self.split_k) != 0:
            raise ValueError(
                f"INT8 TC-GEMV requires padded_k={self.k} divisible by 64*split_k"
            )
        if self.in_features % 16 != 0 or self.in_features > self.k:
            raise ValueError(
                "INT8 TC-GEMV requires 16-aligned in_features <= padded_k"
            )
        self.chunks_per_split = (self.k // 64) // self.split_k
        self.warps = effective_int8_tc_gemv_warps(self.k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles * self.n_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_i8: cute.Pointer,
        s_bf16: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_i8,
            s_bf16,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
        ).launch(
            grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w_i8: cute.Pointer,
        s_bf16: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4
        first_n = Int32(n_tile) * self.n_per_cta
        w_base = Int64(w_i8.toint())
        s_base = Int64(s_bf16.toint())
        x_base = get_ptr_as_int64(x, Int64(0))

        acc = cute.make_rmem_tensor((self.n_tiles, self.max_m_tiles, 4), Float32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[nt, mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        s_row_bytes = Int64(self.k_groups) * Int64(2)
        if cutlass.const_expr(self.n_tiles == 1):
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            w_row_a = w_base + Int64(row_a) * Int64(self.k)
            w_row_b = w_base + Int64(row_b) * Int64(self.k)
            s_row_a = s_base + Int64(row_a) * s_row_bytes
            s_row_b = s_base + Int64(row_b) * s_row_bytes

            # Warp-striped K traversal + 2-stage register pipelining matching
            # MXFP8MultiRowTCGemvKernel's GB10 roofline layout.
            chunk0 = split_chunk_base + warp
            k_col0 = chunk0 * Int32(64) + quad * Int32(16)
            g0 = chunk0 * Int32(2) + (quad >> Int32(1))
            pa0, pa1, pa2, pa3 = _ld_global_cs_v4_u32(w_row_a + Int64(k_col0))
            pb0, pb1, pb2, pb3 = _ld_global_cs_v4_u32(w_row_b + Int64(k_col0))
            sa = _ld_global_nc_bf16_broadcast_x2(s_row_a + Int64(g0) * Int64(2))
            sb = _ld_global_nc_bf16_broadcast_x2(s_row_b + Int64(g0) * Int64(2))
            for step in cutlass.range_constexpr(self.chunks_per_warp):
                chunk = split_chunk_base + Int32(step * self.warps) + warp
                k_col = chunk * Int32(64) + quad * Int32(16)
                x_off = Int64(k_col) * Int64(2)
                if cutlass.const_expr(step + 1 < self.chunks_per_warp):
                    next_chunk = (
                        split_chunk_base + Int32((step + 1) * self.warps) + warp
                    )
                    next_k_col = next_chunk * Int32(64) + quad * Int32(16)
                    next_g = next_chunk * Int32(2) + (quad >> Int32(1))
                    npa0, npa1, npa2, npa3 = _ld_global_cs_v4_u32(
                        w_row_a + Int64(next_k_col)
                    )
                    npb0, npb1, npb2, npb3 = _ld_global_cs_v4_u32(
                        w_row_b + Int64(next_k_col)
                    )
                    nsa = _ld_global_nc_bf16_broadcast_x2(
                        s_row_a + Int64(next_g) * Int64(2)
                    )
                    nsb = _ld_global_nc_bf16_broadcast_x2(
                        s_row_b + Int64(next_g) * Int64(2)
                    )
                for half in cutlass.range_constexpr(2):
                    wa0, wa1 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pa0 if cutlass.const_expr(half == 0) else pa2, sa
                    )
                    wa2, wa3 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pa1 if cutlass.const_expr(half == 0) else pa3, sa
                    )
                    wb0, wb1 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pb0 if cutlass.const_expr(half == 0) else pb2, sb
                    )
                    wb2, wb3 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pb1 if cutlass.const_expr(half == 0) else pb3, sb
                    )
                    h_off = x_off + Int64(half * 16)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                        px = x_base + Int64(token) * (x_stride_elems * Int64(2)) + h_off
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.k
                        ) or k_col < Int32(self.in_features):
                            x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[0, mt, 0],
                            acc[0, mt, 1],
                            acc[0, mt, 2],
                            acc[0, mt, 3],
                            wa0,
                            wb0,
                            wa1,
                            wb1,
                            x0,
                            x1,
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa2,
                            wb2,
                            wa3,
                            wb3,
                            x2,
                            x3,
                        )
                        acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )
                if cutlass.const_expr(step + 1 < self.chunks_per_warp):
                    pa0, pa1, pa2, pa3 = npa0, npa1, npa2, npa3
                    pb0, pb1, pb2, pb3 = npb0, npb1, npb2, npb3
                    sa, sb = nsa, nsb
        else:
            row_a0 = cutlass.min(first_n + group, Int32(self.n - 1))
            w_row_a0 = w_base + Int64(row_a0) * Int64(self.k)
            s_row_a0 = s_base + Int64(row_a0) * s_row_bytes
            if cutlass.const_expr(self.n % 32 == 0):
                w_off_b0 = Int64(8 * self.k)
                w_off_a1 = Int64(16 * self.k)
                w_off_b1 = Int64(24 * self.k)
                s_off_b0 = Int64(8) * s_row_bytes
                s_off_a1 = Int64(16) * s_row_bytes
                s_off_b1 = Int64(24) * s_row_bytes
                w_row_b0 = w_row_a0
                w_row_a1 = w_row_a0
                w_row_b1 = w_row_a0
                s_row_b0 = s_row_a0
                s_row_a1 = s_row_a0
                s_row_b1 = s_row_a0
            else:
                row_b0 = cutlass.min(first_n + group + 8, Int32(self.n - 1))
                row_a1 = cutlass.min(first_n + 16 + group, Int32(self.n - 1))
                row_b1 = cutlass.min(first_n + 16 + group + 8, Int32(self.n - 1))
                w_row_b0 = w_base + Int64(row_b0) * Int64(self.k)
                w_row_a1 = w_base + Int64(row_a1) * Int64(self.k)
                w_row_b1 = w_base + Int64(row_b1) * Int64(self.k)
                s_row_b0 = s_base + Int64(row_b0) * s_row_bytes
                s_row_a1 = s_base + Int64(row_a1) * s_row_bytes
                s_row_b1 = s_base + Int64(row_b1) * s_row_bytes
                w_off_b0 = Int64(0)
                w_off_a1 = Int64(0)
                w_off_b1 = Int64(0)
                s_off_b0 = Int64(0)
                s_off_a1 = Int64(0)
                s_off_b1 = Int64(0)
            # Zero-extra-register ping-pong 2-stage software pipelining:
            # preload both N-tiles for step 0, then reload N-tile 0 immediately
            # after its MMAs so its LDG.E.EF.128 overlaps N-tile 1's compute,
            # and reload N-tile 1 immediately after its MMAs so its loads
            # overlap the next step's N-tile 0 compute.
            chunk0 = split_chunk_base + warp
            k_col0 = chunk0 * Int32(64) + quad * Int32(16)
            g0 = chunk0 * Int32(2) + (quad >> Int32(1))
            w_off0 = Int64(k_col0)
            s_off0 = Int64(g0) * Int64(2)
            pa0, pa1, pa2, pa3 = _ld_global_cs_v4_u32(w_row_a0 + w_off0)
            pb0, pb1, pb2, pb3 = _ld_global_cs_v4_u32(
                (w_row_a0 + w_off0 + w_off_b0)
                if cutlass.const_expr(self.n % 32 == 0)
                else (w_row_b0 + w_off0)
            )
            pc0, pc1, pc2, pc3 = _ld_global_cs_v4_u32(
                (w_row_a0 + w_off0 + w_off_a1)
                if cutlass.const_expr(self.n % 32 == 0)
                else (w_row_a1 + w_off0)
            )
            pd0, pd1, pd2, pd3 = _ld_global_cs_v4_u32(
                (w_row_a0 + w_off0 + w_off_b1)
                if cutlass.const_expr(self.n % 32 == 0)
                else (w_row_b1 + w_off0)
            )
            sa0 = _ld_global_nc_bf16_broadcast_x2(s_row_a0 + s_off0)
            sb0 = _ld_global_nc_bf16_broadcast_x2(
                (s_row_a0 + s_off0 + s_off_b0)
                if cutlass.const_expr(self.n % 32 == 0)
                else (s_row_b0 + s_off0)
            )
            sa1 = _ld_global_nc_bf16_broadcast_x2(
                (s_row_a0 + s_off0 + s_off_a1)
                if cutlass.const_expr(self.n % 32 == 0)
                else (s_row_a1 + s_off0)
            )
            sb1 = _ld_global_nc_bf16_broadcast_x2(
                (s_row_a0 + s_off0 + s_off_b1)
                if cutlass.const_expr(self.n % 32 == 0)
                else (s_row_b1 + s_off0)
            )
            for step in range(self.chunks_per_warp):
                chunk = split_chunk_base + Int32(step * self.warps) + warp
                k_col = chunk * Int32(64) + quad * Int32(16)
                x_off = Int64(k_col) * Int64(2)
                has_next = step + Int32(1) < Int32(self.chunks_per_warp)
                next_w_off = Int64(k_col + Int32(self.warps * 64))
                next_s_off = Int64(
                    (chunk + Int32(self.warps)) * Int32(2) + (quad >> Int32(1))
                ) * Int64(2)
                # Phase A: N-tile 0 (both K halves), reading L1-resident x, then prefetch next step's N-tile 0.
                for half in cutlass.range_constexpr(2):
                    wa0, wa1 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pa0 if cutlass.const_expr(half == 0) else pa2, sa0
                    )
                    wa2, wa3 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pa1 if cutlass.const_expr(half == 0) else pa3, sa0
                    )
                    wb0, wb1 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pb0 if cutlass.const_expr(half == 0) else pb2, sb0
                    )
                    wb2, wb3 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pb1 if cutlass.const_expr(half == 0) else pb3, sb0
                    )
                    h_off = x_off + Int64(half * 16)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                        px = (
                            x_base
                            + Int64(token) * (x_stride_elems * Int64(2))
                            + h_off
                        )
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.k
                        ) or k_col < Int32(self.in_features):
                            x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[0, mt, 0],
                            acc[0, mt, 1],
                            acc[0, mt, 2],
                            acc[0, mt, 3],
                            wa0,
                            wb0,
                            wa1,
                            wb1,
                            x0,
                            x1,
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                        )
                        (
                            acc[0, mt, 0],
                            acc[0, mt, 1],
                            acc[0, mt, 2],
                            acc[0, mt, 3],
                        ) = (a0, a1, a2, a3)
                if has_next:
                    pa0, pa1, pa2, pa3 = _ld_global_cs_v4_u32(w_row_a0 + next_w_off)
                    pb0, pb1, pb2, pb3 = _ld_global_cs_v4_u32(
                        (w_row_a0 + next_w_off + w_off_b0)
                        if cutlass.const_expr(self.n % 32 == 0)
                        else (w_row_b0 + next_w_off)
                    )
                    sa0 = _ld_global_nc_bf16_broadcast_x2(s_row_a0 + next_s_off)
                    sb0 = _ld_global_nc_bf16_broadcast_x2(
                        (s_row_a0 + next_s_off + s_off_b0)
                        if cutlass.const_expr(self.n % 32 == 0)
                        else (s_row_b0 + next_s_off)
                    )
                # Phase B: N-tile 1 (both K halves), overlapping N-tile 0's loads, then prefetch next step's N-tile 1.
                for half in cutlass.range_constexpr(2):
                    wc0, wc1 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pc0 if cutlass.const_expr(half == 0) else pc2, sa1
                    )
                    wc2, wc3 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pc1 if cutlass.const_expr(half == 0) else pc3, sa1
                    )
                    wd0, wd1 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pd0 if cutlass.const_expr(half == 0) else pd2, sb1
                    )
                    wd2, wd3 = _s8x4_scaled_to_bf16x2x2_sm120(
                        pd1 if cutlass.const_expr(half == 0) else pd3, sb1
                    )
                    h_off = x_off + Int64(half * 16)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                        px = (
                            x_base
                            + Int64(token) * (x_stride_elems * Int64(2))
                            + h_off
                        )
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.k
                        ) or k_col < Int32(self.in_features):
                            x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[1, mt, 0],
                            acc[1, mt, 1],
                            acc[1, mt, 2],
                            acc[1, mt, 3],
                            wc0,
                            wd0,
                            wc1,
                            wd1,
                            x0,
                            x1,
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wc2, wd2, wc3, wd3, x2, x3
                        )
                        (
                            acc[1, mt, 0],
                            acc[1, mt, 1],
                            acc[1, mt, 2],
                            acc[1, mt, 3],
                        ) = (a0, a1, a2, a3)
                if has_next:
                    pc0, pc1, pc2, pc3 = _ld_global_cs_v4_u32(
                        (w_row_a0 + next_w_off + w_off_a1)
                        if cutlass.const_expr(self.n % 32 == 0)
                        else (w_row_a1 + next_w_off)
                    )
                    pd0, pd1, pd2, pd3 = _ld_global_cs_v4_u32(
                        (w_row_a0 + next_w_off + w_off_b1)
                        if cutlass.const_expr(self.n % 32 == 0)
                        else (w_row_b1 + next_w_off)
                    )
                    sa1 = _ld_global_nc_bf16_broadcast_x2(
                        (s_row_a0 + next_s_off + s_off_a1)
                        if cutlass.const_expr(self.n % 32 == 0)
                        else (s_row_a1 + next_s_off)
                    )
                    sb1 = _ld_global_nc_bf16_broadcast_x2(
                        (s_row_a0 + next_s_off + s_off_b1)
                        if cutlass.const_expr(self.n % 32 == 0)
                        else (s_row_b1 + next_s_off)
                    )

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout(
                (self.warps * _LANES * 4 * self.max_m_tiles * self.n_tiles,)
            )
        )
        if cutlass.const_expr(self.warps > 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    base = ((slot_idx * self.warps + warp) * _LANES + lane) * 4
                    for e in cutlass.range_constexpr(4):
                        partials[base + e] = acc[nt, mt, e]
            cute.arch.sync_threads()

        if cutlass.const_expr(self.split_k == 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        for e in cutlass.range_constexpr(4):
                            total = (
                                acc[nt, mt, e]
                                if cutlass.const_expr(self.warps == 1)
                                else Float32(0.0)
                            )
                            if cutlass.const_expr(self.warps > 1):
                                for w_i in cutlass.range_constexpr(self.warps):
                                    total = (
                                        total
                                        + partials[
                                            (
                                                (slot_idx * self.warps + w_i) * _LANES
                                                + lane
                                            )
                                            * 4
                                            + e
                                        ]
                                    )
                            feature = first_n + nt * 16 + group + (8 if e >= 2 else 0)
                            row = Int32(mt * 8) + quad * 2 + (e % 2)
                            if feature < self.n and row < rows:
                                out[Int64(row) * Int64(self.n) + Int64(feature)] = (
                                    total.to(BFloat16)
                                )
        else:
            tile_elems = self.n_tiles * self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = acc[nt, mt, 0] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t1 = acc[nt, mt, 1] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t2 = acc[nt, mt, 2] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t3 = acc[nt, mt, 3] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        vaddr = scratch_base + (
                            sbase + Int64((slot_idx * _LANES + lane) * 4)
                        ) * Int64(4)
                        _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                for nt in cutlass.range_constexpr(self.n_tiles):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            lane_off = Int64((slot_idx * _LANES + lane) * 4)
                            for sp in cutlass.range_constexpr(self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            f_lo = first_n + nt * 16 + group
                            f_hi = first_n + nt * 16 + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            if f_lo < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = s0.to(BFloat16)
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = s1.to(BFloat16)
                            if f_hi < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = s2.to(BFloat16)
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = s3.to(BFloat16)
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


@program_cache
def compile_int8_tc_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int = 1,
    warps: int = 8,
    n_per_cta: int = 16,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    eff_warps = effective_int8_tc_gemv_warps(padded_k, split_k, warps)
    n_per_cta = int(n_per_cta)
    kernel = Int8Block32MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        eff_warps,
        n_per_cta,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.int8_tc_gemv", 3, key
            ),
        )

    def run(source, values, scales, output, scratch=None, flags=None, stream=None):
        if split_k > 1 and (scratch is None or flags is None):
            raise ValueError("split_k > 1 requires scratch and flags buffers")
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        stream_int = stream.cuda_stream if isinstance(stream, torch.cuda.Stream) else stream
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8, values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint16, scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )

    return attach_programs(run, raw)
