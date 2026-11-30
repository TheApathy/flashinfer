"""CuTeDSL multi-stream normalization and residual-injection kernels."""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Float8E4M3FN, Int32, Int64, Uint32, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as compile_cute
from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    cvt_f32x4_to_e4m3x4,
    fp8_e4m3_to_f32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import block_reduce, warp_reduce
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cs_v4_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    st_global_cs_v4_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.program_cache import register_program_cache

_THREADS = 256
_WARPS = _THREADS // 32
_LOCK = RLock()
_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_CACHE, mirrors=(_WARMED,), lock=_LOCK)
_POINTER_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.float8_e4m3fn: Float8E4M3FN,
    torch.uint8: Uint8,
    torch.bool: Boolean,
}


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


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@cute.jit
def _sigmoid(value: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-value, fastmath=True))


@cute.jit
def _block_sum(value: Float32, reduction: cute.Tensor) -> Float32:
    return block_reduce(
        warp_reduce(value, _add),
        _add,
        reduction,
        Float32(0.0),
    )


@dsl_user_op
def _float_bits(value: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.bitcast(T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


class _GroupedRmsNorm:
    _PACK_ELEMENTS = 8

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        zero_centered: bool = True,
        fp32_weight: bool = False,
    ) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.fp32_weight = bool(fp32_weight)
        self.vectorized = (self.hidden_size % self._PACK_ELEMENTS) == 0
        self.packs = self.hidden_size // self._PACK_ELEMENTS
        if self.vectorized:
            self.threads = (
                64 if self.packs <= 64 else 128 if self.packs <= 160 else _THREADS
            )
            self.warps = self.threads // 32
            self.pack_items = (self.packs + self.threads - 1) // self.threads
            self.items = (self.hidden_size + self.threads - 1) // self.threads
        else:
            self.threads = _THREADS
            self.warps = _WARPS
            self.pack_items = 0
            self.items = (self.hidden_size + _THREADS - 1) // _THREADS
        self.zero_centered = bool(zero_centered)

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        rows: Int32,
        state_row_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(state, weight, output, eps, state_row_stride).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        state_row_stride: Int64,
    ) -> None:
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        row_i = Int64(row)
        thread_i = Int32(thread)
        base = row_i * Int64(self.hidden_size)
        weight_base = Int64(Int32(row) % Int32(self.streams)) * Int64(self.hidden_size)
        source_base = (row_i // Int64(self.streams)) * state_row_stride + weight_base

        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, self.warps)),
            byte_alignment=16,
        )

        if cutlass.const_expr(self.vectorized):
            state_addr = Int64(state.toint())
            weight_addr = Int64(weight.toint())
            output_addr = Int64(output.toint())
            aligned = (
                ((state_addr | weight_addr | output_addr) & Int64(15)) == Int64(0)
            ) and ((state_row_stride & Int64(7)) == Int64(0))
            if aligned:
                src_row_bytes = state_addr + source_base * Int64(2)
                wt_elem_bytes = 4 if self.fp32_weight else 2
                wt_row_bytes = weight_addr + weight_base * Int64(wt_elem_bytes)
                out_row_bytes = output_addr + base * Int64(2)
                v_vals = cute.make_rmem_tensor(
                    (self.pack_items, self._PACK_ELEMENTS), Float32
                )
                square_sum = Float32(0.0)
                for item in cutlass.range_constexpr(self.pack_items):
                    pack = thread_i + Int32(item * self.threads)
                    if pack < Int32(self.packs):
                        words = ld_global_v4_u32(
                            src_row_bytes + pack.to(Int64) * Int64(16)
                        )
                        for word in cutlass.range_constexpr(4):
                            lo, hi = bfloat2_to_float2_scaled(words[word], Float32(1.0))
                            v_vals[item, word * 2] = lo
                            v_vals[item, word * 2 + 1] = hi
                            square_sum += lo * lo + hi * hi
                total = _block_sum(square_sum, reduction)
                scale = cute.math.rsqrt(
                    total / Float32(self.hidden_size) + eps,
                    fastmath=True,
                )
                for item in cutlass.range_constexpr(self.pack_items):
                    pack = thread_i + Int32(item * self.threads)
                    if pack < Int32(self.packs):
                        byte_off = pack.to(Int64) * Int64(16)
                        out_words = cute.make_rmem_tensor((4,), Uint32)
                        if cutlass.const_expr(self.fp32_weight):
                            w_off = pack.to(Int64) * Int64(32)
                            w_lo = ld_global_v4_u32(wt_row_bytes + w_off)
                            w_hi = ld_global_v4_u32(wt_row_bytes + w_off + Int64(16))
                            ws = (
                                u32_as_f32(w_lo[0]),
                                u32_as_f32(w_lo[1]),
                                u32_as_f32(w_lo[2]),
                                u32_as_f32(w_lo[3]),
                                u32_as_f32(w_hi[0]),
                                u32_as_f32(w_hi[1]),
                                u32_as_f32(w_hi[2]),
                                u32_as_f32(w_hi[3]),
                            )
                            for word in cutlass.range_constexpr(4):
                                gain_lo = ws[word * 2]
                                gain_hi = ws[word * 2 + 1]
                                if cutlass.const_expr(self.zero_centered):
                                    gain_lo += Float32(1.0)
                                    gain_hi += Float32(1.0)
                                out_words[word] = pack_f32x2_to_bfloat2(
                                    v_vals[item, word * 2] * scale * gain_lo,
                                    v_vals[item, word * 2 + 1] * scale * gain_hi,
                                )
                        else:
                            w_words = ld_global_v4_u32(wt_row_bytes + byte_off)
                            for word in cutlass.range_constexpr(4):
                                w_lo, w_hi = bfloat2_to_float2_scaled(
                                    w_words[word], Float32(1.0)
                                )
                                if cutlass.const_expr(self.zero_centered):
                                    w_lo += Float32(1.0)
                                    w_hi += Float32(1.0)
                                out_words[word] = pack_f32x2_to_bfloat2(
                                    v_vals[item, word * 2] * scale * w_lo,
                                    v_vals[item, word * 2 + 1] * scale * w_hi,
                                )
                        st_global_v4_u32(
                            out_row_bytes + byte_off,
                            out_words[0],
                            out_words[1],
                            out_words[2],
                            out_words[3],
                        )
            else:
                values = cute.make_rmem_tensor((self.items,), Float32)
                square_sum = Float32(0.0)
                for item in cutlass.range_constexpr(self.items):
                    column = thread_i + Int32(item * self.threads)
                    value = Float32(0.0)
                    if column < Int32(self.hidden_size):
                        value = Float32(state[source_base + column.to(Int64)])
                    values[item] = value
                    square_sum += value * value

                total = _block_sum(square_sum, reduction)
                scale = cute.math.rsqrt(
                    total / Float32(self.hidden_size) + eps,
                    fastmath=True,
                )
                for item in cutlass.range_constexpr(self.items):
                    column = thread_i + Int32(item * self.threads)
                    if column < Int32(self.hidden_size):
                        learned = Float32(weight[weight_base + column.to(Int64)])
                        output[base + column.to(Int64)] = BFloat16(
                            values[item]
                            * scale
                            * (Float32(1.0 if self.zero_centered else 0.0) + learned)
                        )
        else:
            values = cute.make_rmem_tensor((self.items,), Float32)
            square_sum = Float32(0.0)
            for item in cutlass.range_constexpr(self.items):
                column = thread_i + Int32(item * self.threads)
                value = Float32(0.0)
                if column < Int32(self.hidden_size):
                    value = Float32(state[source_base + column.to(Int64)])
                values[item] = value
                square_sum += value * value

            total = _block_sum(square_sum, reduction)
            scale = cute.math.rsqrt(
                total / Float32(self.hidden_size) + eps,
                fastmath=True,
            )
            for item in cutlass.range_constexpr(self.items):
                column = thread_i + Int32(item * self.threads)
                if column < Int32(self.hidden_size):
                    learned = Float32(weight[weight_base + column.to(Int64)])
                    output[base + column.to(Int64)] = BFloat16(
                        values[item]
                        * scale
                        * (Float32(1.0 if self.zero_centered else 0.0) + learned)
                    )


class _EngramMix:
    """Per-stream normalized-dot gate over the existing multi-stream residual."""

    def __init__(self, streams: int, hidden_size: int, has_mask: bool) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.has_mask = bool(has_mask)
        self.items = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        projected_kv: cute.Pointer,
        norm_weights: cute.Pointer,
        token_mask: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(state, projected_kv, norm_weights, token_mask, output, eps).launch(
            grid=(rows * Int32(self.streams), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        projected_kv: cute.Pointer,
        norm_weights: cute.Pointer,
        token_mask: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
    ) -> None:
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        token = Int64(row) // Int64(self.streams)
        stream_id = Int64(row) % Int64(self.streams)
        base = Int64(row) * Int64(self.hidden_size)
        key_base = token * Int64(
            (self.streams + 1) * self.hidden_size
        ) + stream_id * Int64(self.hidden_size)
        value_base = token * Int64((self.streams + 1) * self.hidden_size) + Int64(
            self.streams * self.hidden_size
        )
        weight_base = stream_id * Int64(self.hidden_size)
        values = cute.make_rmem_tensor((self.items,), Float32)
        h_square = Float32(0.0)
        k_square = Float32(0.0)
        product = Float32(0.0)
        for item in cutlass.range_constexpr(self.items):
            column = Int32(thread) + Int32(item * _THREADS)
            h = Float32(0.0)
            k = Float32(0.0)
            w = Float32(0.0)
            if column < Int32(self.hidden_size):
                offset = column.to(Int64)
                h = Float32(state[base + offset])
                k = Float32(projected_kv[key_base + offset])
                w = Float32(norm_weights[weight_base + offset])
            values[item] = h
            h_square += h * h
            k_square += k * k
            product += (h * w) * k

        allocator = cutlass.utils.SmemAllocator()
        h_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        k_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        dot_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        gate_storage = allocator.allocate_tensor(
            Float32, cute.make_layout((1,)), byte_alignment=4
        )
        h_total = _block_sum(h_square, h_reduction)
        k_total = _block_sum(k_square, k_reduction)
        dot_total = _block_sum(product, dot_reduction)
        if Int32(thread) == Int32(0):
            rstd = cute.math.rsqrt(
                h_total / Float32(self.hidden_size) + eps, fastmath=True
            ) * cute.math.rsqrt(
                k_total / Float32(self.hidden_size) + eps, fastmath=True
            )
            dot = dot_total * rstd * Float32(self.hidden_size**-0.5)
            magnitude = cute.math.sqrt(
                fmax_f32(fabs_f32(dot), Float32(1.0e-6)), fastmath=True
            )
            # copysign, not sign(dot): +0 must yield sigmoid(+sqrt(1e-6)).
            signed = u32_as_f32(
                (_float_bits(magnitude) & Uint32(0x7FFFFFFF))
                | (_float_bits(dot) & Uint32(0x80000000))
            )
            gate = _sigmoid(signed)
            if cutlass.const_expr(self.has_mask):
                if not token_mask[token]:
                    gate = Float32(0.0)
            gate_storage[0] = gate
        cute.arch.sync_threads()
        gate = Float32(gate_storage[0])
        for item in cutlass.range_constexpr(self.items):
            column = Int32(thread) + Int32(item * _THREADS)
            if column < Int32(self.hidden_size):
                offset = column.to(Int64)
                value = Float32(projected_kv[value_base + offset])
                output[base + offset] = BFloat16(values[item] + gate * value)


class _ScaledSilu:
    def __init__(self, streams: int, lowrank: int) -> None:
        self.streams = int(streams)
        self.lowrank = int(lowrank)

    @cute.jit
    def __call__(
        self,
        projected: cute.Pointer,
        output: cute.Pointer,
        elements: Int32,
        projected_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(projected, output, elements, projected_stride).launch(
            grid=((elements + Int32(_THREADS - 1)) // Int32(_THREADS), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        projected: cute.Pointer,
        output: cute.Pointer,
        elements: Int32,
        projected_stride: Int64,
    ) -> None:
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        offset = Int64(block) * Int64(_THREADS) + Int64(thread)
        if offset < elements.to(Int64):
            source = (offset // Int64(self.lowrank)) * projected_stride + (
                offset % Int64(self.lowrank)
            )
            scaled_bf16 = BFloat16(Float32(projected[source]) / Float32(self.streams))
            scaled = Float32(scaled_bf16)
            output[offset] = BFloat16(scaled * _sigmoid(scaled))


class _Pointwise:
    """Unscaled activation/residual tails with one final destination cast."""

    def __init__(
        self,
        operation: str,
        output_dtype: type,
        width: int = 1,
        limit: float = float("inf"),
        round_silu: bool = False,
        clamp_after_silu: bool = False,
        heads: int = 1,
        gate_stride: int = 0,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
    ) -> None:
        self.operation = operation
        self.output_dtype = output_dtype
        self.width = int(width)
        self.limit = float(limit)
        self.round_silu = bool(round_silu)
        self.clamp_after_silu = bool(clamp_after_silu)
        self.heads, self.gate_stride = int(heads), int(gate_stride)
        self.swiglu_alpha, self.swiglu_beta = float(swiglu_alpha), float(swiglu_beta)

    @cute.jit
    def __call__(
        self,
        left: cute.Pointer,
        right: cute.Pointer,
        output: cute.Pointer,
        elements: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(left, right, output, elements).launch(
            grid=((elements + Int64(_THREADS - 1)) // Int64(_THREADS), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        left: cute.Pointer,
        right: cute.Pointer,
        output: cute.Pointer,
        elements: Int64,
    ) -> None:
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        offset = Int64(block) * Int64(_THREADS) + Int64(thread)
        if offset < elements:
            if cutlass.const_expr(self.operation == "swiglu"):
                source = (offset // Int64(self.width)) * Int64(2 * self.width)
                source += offset % Int64(self.width)
                gate = Float32(left[source])
                up = Float32(left[source + Int64(self.width)])
                if cutlass.const_expr(not self.clamp_after_silu):
                    if gate > Float32(self.limit):
                        gate = Float32(self.limit)
                if up > Float32(self.limit):
                    up = Float32(self.limit)
                if up < Float32(-self.limit):
                    up = Float32(-self.limit)
                activated = gate * _sigmoid(Float32(self.swiglu_alpha) * gate)
                if cutlass.const_expr(self.clamp_after_silu):
                    if activated > Float32(self.limit):
                        activated = Float32(self.limit)
                if cutlass.const_expr(self.round_silu):
                    activated = Float32(BFloat16(activated))
                value = activated * (up + Float32(self.swiglu_beta))
            elif cutlass.const_expr(self.operation == "add"):
                value = Float32(left[offset]) + Float32(right[offset])
            elif cutlass.const_expr(self.operation == "relu2"):
                activated = Float32(left[offset])
                if activated < Float32(0):
                    activated = Float32(0)
                value = activated * activated
            elif cutlass.const_expr(self.operation == "head_gate"):
                row = offset // Int64(self.width * self.heads)
                head = (offset // Int64(self.width)) % Int64(self.heads)
                gate = BFloat16(
                    _sigmoid(Float32(right[row * Int64(self.gate_stride) + head]))
                )
                value = Float32(left[offset]) * Float32(gate)
            else:
                value = _sigmoid(Float32(left[offset]))
            output[offset] = value.to(self.output_dtype)


class _GateMean:
    def __init__(self, streams: int, hidden_size: int) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.column_blocks = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        normalized: cute.Pointer,
        logits: cute.Pointer,
        output: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(normalized, logits, output).launch(
            grid=(tokens, self.column_blocks, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        normalized: cute.Pointer,
        logits: cute.Pointer,
        output: cute.Pointer,
    ) -> None:
        token, column_block, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        column = Int32(column_block) * Int32(_THREADS) + Int32(thread)
        if column < Int32(self.hidden_size):
            base = Int64(token) * Int64(self.streams * self.hidden_size)
            total = Float32(0.0)
            for residual_stream in cutlass.range_constexpr(self.streams):
                offset = (
                    base + Int64(residual_stream * self.hidden_size) + column.to(Int64)
                )
                value = BFloat16(normalized[offset])
                gate = BFloat16(_sigmoid(Float32(logits[offset])))
                total += Float32(BFloat16(Float32(value) * Float32(gate)))
            output[Int64(token) * Int64(self.hidden_size) + column.to(Int64)] = (
                BFloat16(total / Float32(self.streams))
            )


class _Combine:
    def __init__(self, streams: int, hidden_size: int) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.column_blocks = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        combined: cute.Pointer,
        tokens: Int32,
        logit_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(state, block_output, logits, combined, logit_stride).launch(
            grid=(tokens * Int32(self.streams), self.column_blocks, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        combined: cute.Pointer,
        logit_stride: Int64,
    ) -> None:
        row, column_block, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        row_i = Int64(row)
        token = row_i // Int64(self.streams)
        residual_stream = row_i % Int64(self.streams)
        column = Int32(column_block) * Int32(_THREADS) + Int32(thread)
        if column < Int32(self.hidden_size):
            state_offset = row_i * Int64(self.hidden_size) + column.to(Int64)
            output_offset = token * Int64(self.hidden_size) + column.to(Int64)
            logit_offset = token * logit_stride + residual_stream
            scaled_logit = Float32(logits[logit_offset]) / Float32(self.streams)
            scale = Float32(2.0) * cute.math.rcp(
                Float32(1.0) + cute.math.exp(-scaled_logit, fastmath=True),
                approx=True,
                ftz=True,
            )
            combined[state_offset] = BFloat16(
                cute.math.fma(
                    scale,
                    Float32(block_output[output_offset]),
                    Float32(state[state_offset]),
                )
            )


class _CombineNorm:
    def __init__(
        self,
        streams: int,
        hidden_size: int,
        zero_centered: bool = True,
        fp32_weight: bool = False,
    ) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.zero_centered = bool(zero_centered)
        self.fp32_weight = bool(fp32_weight)
        self.items = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        tokens: Int32,
        logit_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized,
            eps,
            logit_stride,
        ).launch(
            grid=(tokens * Int32(self.streams), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        logit_stride: Int64,
    ) -> None:
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        row_i = Int64(row)
        token = row_i // Int64(self.streams)
        residual_stream = row_i % Int64(self.streams)
        thread_i = Int32(thread)
        state_base = row_i * Int64(self.hidden_size)
        output_base = token * Int64(self.hidden_size)
        weight_base = residual_stream * Int64(self.hidden_size)
        logit_offset = token * logit_stride + residual_stream
        scale = Float32(2.0) * _sigmoid(
            Float32(logits[logit_offset]) / Float32(self.streams)
        )

        rounded = cute.make_rmem_tensor((self.items,), Float32)
        square_sum = Float32(0.0)
        for item in cutlass.range_constexpr(self.items):
            column = thread_i + Int32(item * _THREADS)
            value = BFloat16(0.0)
            if column < Int32(self.hidden_size):
                offset = state_base + column.to(Int64)
                value = BFloat16(
                    Float32(state[offset])
                    + scale * Float32(block_output[output_base + column.to(Int64)])
                )
                combined[offset] = value
            rounded[item] = Float32(value)
            square_sum += Float32(value) * Float32(value)

        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, _WARPS)),
            byte_alignment=16,
        )
        inverse = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1,)),
            byte_alignment=4,
        )
        total = _block_sum(square_sum, reduction)
        if thread_i == Int32(0):
            inverse[0] = cute.math.rsqrt(
                total / Float32(self.hidden_size) + eps,
                fastmath=True,
            )
        cute.arch.sync_threads()
        inv_rms = Float32(inverse[0])
        for item in cutlass.range_constexpr(self.items):
            column = thread_i + Int32(item * _THREADS)
            if column < Int32(self.hidden_size):
                gain = Float32(weight[weight_base + column.to(Int64)])
                if cutlass.const_expr(self.zero_centered):
                    gain += Float32(1.0)
                normalized[state_base + column.to(Int64)] = BFloat16(
                    rounded[item] * inv_rms * gain
                )


class _PackedCombineNorm:
    _PACK_ELEMENTS = 8
    _THREADS = 256
    _WARPS = _THREADS // 32

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        zero_centered: bool = True,
        fp32_weight: bool = False,
        threads: int = 256,
        stream_residual: bool = False,
    ) -> None:
        self._THREADS = int(threads)
        self._WARPS = self._THREADS // 32
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.zero_centered = bool(zero_centered)
        self.fp32_weight = bool(fp32_weight)
        self.stream_residual = bool(stream_residual)
        self.packs = self.hidden_size // self._PACK_ELEMENTS
        self.items = (self.packs + self._THREADS - 1) // self._THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        tokens: Int32,
        logit_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized,
            eps,
            logit_stride,
        ).launch(
            grid=(tokens * Int32(self.streams), 1, 1),
            block=(self._THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        logit_stride: Int64,
    ) -> None:
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        row_i = Int64(row)
        token = row_i // Int64(self.streams)
        residual_stream = row_i % Int64(self.streams)
        thread_i = Int32(thread)
        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, self._WARPS)),
            byte_alignment=16,
        )

        lane = thread_i % Int32(32)
        scale = Float32(0.0)
        if lane == Int32(0):
            logit_offset = token * logit_stride + residual_stream
            scale = Float32(2.0) * _sigmoid(
                Float32(logits[logit_offset]) / Float32(self.streams)
            )
        scale = Float32(cute.arch.shuffle_sync(scale, Int32(0)))

        row_bytes = row_i * Int64(self.hidden_size * 2)
        state_base = Int64(state.toint()) + row_bytes
        output_base = Int64(block_output.toint()) + token * Int64(
            self.hidden_size * 2
        )
        weight_base = Int64(weight.toint()) + residual_stream * Int64(
            self.hidden_size * (4 if self.fp32_weight else 2)
        )
        combined_base = Int64(combined.toint()) + row_bytes
        normalized_base = Int64(normalized.toint()) + row_bytes

        rounded = cute.make_rmem_tensor((self.items, self._PACK_ELEMENTS), Float32)
        square_sum = Float32(0.0)
        for item in cutlass.range_constexpr(self.items):
            for element in cutlass.range_constexpr(self._PACK_ELEMENTS):
                rounded[item, element] = Float32(0.0)
            pack = thread_i + Int32(item * self._THREADS)
            if pack < Int32(self.packs):
                byte_offset = pack.to(Int64) * Int64(16)
                if cutlass.const_expr(self.stream_residual):
                    state_words = ld_global_cs_v4_u32(state_base + byte_offset)
                else:
                    state_words = ld_global_v4_u32(state_base + byte_offset)
                output_words = ld_global_nc_v4_u32(output_base + byte_offset)
                combined_words = cute.make_rmem_tensor((4,), Uint32)
                for word in cutlass.range_constexpr(4):
                    state_lo, state_hi = bfloat2_to_float2_scaled(
                        state_words[word], Float32(1.0)
                    )
                    output_lo, output_hi = bfloat2_to_float2_scaled(
                        output_words[word], Float32(1.0)
                    )
                    combined_words[word] = pack_f32x2_to_bfloat2(
                        state_lo + scale * output_lo,
                        state_hi + scale * output_hi,
                    )
                    value_lo, value_hi = bfloat2_to_float2_scaled(
                        combined_words[word], Float32(1.0)
                    )
                    element = word * 2
                    rounded[item, element] = value_lo
                    rounded[item, element + 1] = value_hi
                if cutlass.const_expr(self.stream_residual):
                    st_global_cs_v4_u32(
                        combined_base + byte_offset,
                        combined_words[0],
                        combined_words[1],
                        combined_words[2],
                        combined_words[3],
                    )
                else:
                    st_global_v4_u32(
                        combined_base + byte_offset,
                        combined_words[0],
                        combined_words[1],
                        combined_words[2],
                        combined_words[3],
                    )
            for element in cutlass.range_constexpr(self._PACK_ELEMENTS):
                value = rounded[item, element]
                square_sum += value * value

        total = _block_sum(square_sum, reduction)
        inv_rms = cute.math.rsqrt(
            total / Float32(self.hidden_size) + eps,
            fastmath=True,
        )

        for item in cutlass.range_constexpr(self.items):
            pack = thread_i + Int32(item * self._THREADS)
            if pack < Int32(self.packs):
                byte_offset = pack.to(Int64) * Int64(16)
                gains = cute.make_rmem_tensor((self._PACK_ELEMENTS,), Float32)
                if cutlass.const_expr(self.fp32_weight):
                    for half in cutlass.range_constexpr(2):
                        words = ld_global_nc_v4_u32(
                            weight_base + byte_offset * Int64(2) + Int64(half * 16)
                        )
                        for word in cutlass.range_constexpr(4):
                            gains[half * 4 + word] = u32_as_f32(words[word])
                else:
                    weight_words = ld_global_nc_v4_u32(weight_base + byte_offset)
                    for word in cutlass.range_constexpr(4):
                        lo, hi = bfloat2_to_float2_scaled(
                            weight_words[word], Float32(1.0)
                        )
                        gains[word * 2], gains[word * 2 + 1] = lo, hi
                normalized_words = cute.make_rmem_tensor((4,), Uint32)
                for word in cutlass.range_constexpr(4):
                    element = word * 2
                    weight_lo, weight_hi = gains[element], gains[element + 1]
                    if cutlass.const_expr(self.zero_centered):
                        weight_lo += Float32(1.0)
                        weight_hi += Float32(1.0)
                    normalized_words[word] = pack_f32x2_to_bfloat2(
                        rounded[item, element] * inv_rms * weight_lo,
                        rounded[item, element + 1] * inv_rms * weight_hi,
                    )
                st_global_v4_u32(
                    normalized_base + byte_offset,
                    normalized_words[0],
                    normalized_words[1],
                    normalized_words[2],
                    normalized_words[3],
                )


class _PackedCombineNormFP8:
    """Fused residual combine + per-stream RMSNorm + per-token dynamic FP8 E4M3 quant."""

    _PACK_ELEMENTS = 8

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        zero_centered: bool = False,
        fp32_weight: bool = True,
        threads: int = 320,
    ) -> None:
        self._THREADS = int(threads)
        self._WARPS = self._THREADS // 32
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.zero_centered = bool(zero_centered)
        self.fp32_weight = bool(fp32_weight)
        self.packs = self.hidden_size // self._PACK_ELEMENTS
        if self.packs != self._THREADS:
            raise ValueError(
                "_PackedCombineNormFP8 requires hidden_size == threads * 8"
            )

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized_fp8: cute.Pointer,
        norm_scale: cute.Pointer,
        eps: Float32,
        tokens: Int32,
        logit_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized_fp8,
            norm_scale,
            eps,
            logit_stride,
        ).launch(
            grid=(tokens, 1, 1),
            block=(self._THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized_fp8: cute.Pointer,
        norm_scale: cute.Pointer,
        eps: Float32,
        logit_stride: Int64,
    ) -> None:
        tok, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tok_i = Int64(tok)
        tid_i = Int32(tid)
        lane = tid_i & Int32(31)
        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, self._WARPS)),
            byte_alignment=16,
        )

        byte_off = tid_i.to(Int64) * Int64(16)
        out_base = Int64(block_output.toint()) + tok_i * Int64(self.hidden_size * 2)
        out_words = ld_global_cs_v4_u32(out_base + byte_off)
        out_f = cute.make_rmem_tensor((8,), Float32)
        for word in cutlass.range_constexpr(4):
            lo, hi = bfloat2_to_float2_scaled(out_words[word], Float32(1.0))
            out_f[word * 2] = lo
            out_f[word * 2 + 1] = hi

        norm_vals = cute.make_rmem_tensor((self.streams, 8), Float32)
        row_max = Float32(0.0)
        tok_state_bytes = tok_i * Int64(self.streams * self.hidden_size * 2)

        for s in cutlass.range_constexpr(self.streams):
            scale = Float32(0.0)
            if lane == Int32(0):
                scale = Float32(2.0) * _sigmoid(
                    Float32(logits[tok_i * logit_stride + Int64(s)])
                    / Float32(self.streams)
                )
            scale = Float32(cute.arch.shuffle_sync(scale, Int32(0)))

            stream_bytes = tok_state_bytes + Int64(s * self.hidden_size * 2)
            st_words = ld_global_cs_v4_u32(
                Int64(state.toint()) + stream_bytes + byte_off
            )
            comb_words = cute.make_rmem_tensor((4,), Uint32)
            rounded = cute.make_rmem_tensor((8,), Float32)
            sq = Float32(0.0)
            for word in cutlass.range_constexpr(4):
                slo, shi = bfloat2_to_float2_scaled(st_words[word], Float32(1.0))
                cw = pack_f32x2_to_bfloat2(
                    slo + scale * out_f[word * 2],
                    shi + scale * out_f[word * 2 + 1],
                )
                comb_words[word] = cw
                vlo, vhi = bfloat2_to_float2_scaled(cw, Float32(1.0))
                rounded[word * 2] = vlo
                rounded[word * 2 + 1] = vhi
                sq += vlo * vlo + vhi * vhi
            st_global_cs_v4_u32(
                Int64(combined.toint()) + stream_bytes + byte_off,
                comb_words[0],
                comb_words[1],
                comb_words[2],
                comb_words[3],
            )
            total_sq = _block_sum(sq, reduction)
            inv_rms = cute.math.rsqrt(
                total_sq / Float32(self.hidden_size) + eps, fastmath=True
            )

            gains = cute.make_rmem_tensor((8,), Float32)
            if cutlass.const_expr(self.fp32_weight):
                w_base = (
                    Int64(weight.toint())
                    + Int64(s * self.hidden_size * 4)
                    + byte_off * Int64(2)
                )
                g0 = ld_global_nc_v4_u32(w_base)
                g1 = ld_global_nc_v4_u32(w_base + Int64(16))
                for idx in cutlass.range_constexpr(4):
                    gains[idx] = u32_as_f32(g0[idx])
                    gains[idx + 4] = u32_as_f32(g1[idx])
            else:
                w_base = (
                    Int64(weight.toint())
                    + Int64(s * self.hidden_size * 2)
                    + byte_off
                )
                w_words = ld_global_nc_v4_u32(w_base)
                for word in cutlass.range_constexpr(4):
                    glo, ghi = bfloat2_to_float2_scaled(w_words[word], Float32(1.0))
                    gains[word * 2] = glo
                    gains[word * 2 + 1] = ghi

            for idx in cutlass.range_constexpr(8):
                g_val = gains[idx]
                if cutlass.const_expr(self.zero_centered):
                    g_val += Float32(1.0)
                v = rounded[idx] * inv_rms * g_val
                norm_vals[s, idx] = v
                row_max = fmax_f32(row_max, fabs_f32(v))

        row_max = block_reduce(
            warp_reduce(row_max, fmax_f32), fmax_f32, reduction, Float32(0.0)
        )
        r_scale = fmax_f32(row_max, Float32(1e-6)) * Float32(1.0 / 448.0)
        inv_scale = Float32(1.0) / r_scale
        if tid_i == Int32(0):
            st_global_f32(Int64(norm_scale.toint()) + tok_i * Int64(4), r_scale)

        fp8_byte_off = tid_i.to(Int64) * Int64(8)
        tok_fp8_bytes = tok_i * Int64(self.streams * self.hidden_size)
        for s in cutlass.range_constexpr(self.streams):
            q0 = cvt_f32x4_to_e4m3x4(
                norm_vals[s, 0] * inv_scale,
                norm_vals[s, 1] * inv_scale,
                norm_vals[s, 2] * inv_scale,
                norm_vals[s, 3] * inv_scale,
            )
            q1 = cvt_f32x4_to_e4m3x4(
                norm_vals[s, 4] * inv_scale,
                norm_vals[s, 5] * inv_scale,
                norm_vals[s, 6] * inv_scale,
                norm_vals[s, 7] * inv_scale,
            )
            st_global_v2_u32(
                Int64(normalized_fp8.toint())
                + tok_fp8_bytes
                + Int64(s * self.hidden_size)
                + fp8_byte_off,
                q0,
                q1,
            )


class _PackedCombineNormNVFP4:
    """Fuse multi-stream residual combine, per-stream RMSNorm, and swizzled NVFP4 quantization.

    Each thread owns 8 elements per stream (matching 320 threads for hidden=2560),
    exchanging 8-element amax with its adjacent lane via warp butterfly shuffle to
    quantize 16-element NVFP4 blocks with zero extra register pressure.
    """

    _PACK_ELEMENTS = 8

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        *,
        zero_centered: bool = False,
        fp32_weight: bool = True,
        threads: int = 320,
        global_scale: float = 2.0,
        do_combine: bool = True,
    ) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.zero_centered = bool(zero_centered)
        self.fp32_weight = bool(fp32_weight)
        self.threads = int(threads)
        self.warps = self.threads // 32
        self.global_scale = float(global_scale)
        self.do_combine = bool(do_combine)
        if self.hidden_size != self.threads * self._PACK_ELEMENTS:
            raise ValueError(
                "packed NVFP4 combine_norm requires hidden_size == threads * 8"
            )
        if (self.hidden_size % 16) != 0 or ((self.streams * self.hidden_size // 16) % 4) != 0:
            raise ValueError(
                "packed NVFP4 combine_norm requires 16-element groups and k_groups % 4 == 0"
            )

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized_nvfp4: cute.Pointer,
        norm_scales: cute.Pointer,
        eps: Float32,
        rows: Int32,
        logits_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized_nvfp4,
            norm_scales,
            eps,
            logits_stride,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized_nvfp4: cute.Pointer,
        norm_scales: cute.Pointer,
        eps: Float32,
        logits_stride: Int64,
    ) -> None:
        tok, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tok_i = Int64(tok)
        tid_i = Int32(tid)
        byte_off = tid_i.to(Int64) * Int64(16)

        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, self.warps)),
            byte_alignment=16,
        )

        out_f = cute.make_rmem_tensor((8,), Float32)
        if cutlass.const_expr(self.do_combine):
            blk_words = ld_global_cs_v4_u32(
                Int64(block_output.toint())
                + tok_i * Int64(self.hidden_size * 2)
                + byte_off
            )
            for word in cutlass.range_constexpr(4):
                lo, hi = bfloat2_to_float2_scaled(blk_words[word], Float32(1.0))
                out_f[word * 2] = lo
                out_f[word * 2 + 1] = hi

        tok_bytes = tok_i * Int64(self.streams * self.hidden_size * 2)
        tok_fp4_bytes = tok_i * Int64(self.streams * self.hidden_size // 2)
        fp4_off = tid_i.to(Int64) * Int64(4)
        gscale = Float32(self.global_scale)
        inv_g = Float32(1.0 / self.global_scale)
        row_tile = Int32(tok) >> Int32(7)
        row_in_tile = Int32(tok) & Int32(127)
        row_sub = row_in_tile & Int32(31)
        row_chunk = row_in_tile >> Int32(5)
        k_tiles = Int32((self.streams * self.hidden_size // 16) // 4)

        for s in cutlass.range_constexpr(self.streams):
            stream_bytes = tok_bytes + Int64(s * self.hidden_size * 2)
            st_words = ld_global_cs_v4_u32(
                Int64(state.toint()) + stream_bytes + byte_off
            )
            rounded = cute.make_rmem_tensor((8,), Float32)
            sq = Float32(0.0)
            if cutlass.const_expr(self.do_combine):
                logit = Float32(logits[tok_i * logits_stride + Int64(s)]) / Float32(
                    self.streams
                )
                scale = Float32(2.0) * _sigmoid(logit)
                comb_words = cute.make_rmem_tensor((4,), Uint32)
                for word in cutlass.range_constexpr(4):
                    slo, shi = bfloat2_to_float2_scaled(st_words[word], Float32(1.0))
                    cw = pack_f32x2_to_bfloat2(
                        slo + scale * out_f[word * 2],
                        shi + scale * out_f[word * 2 + 1],
                    )
                    comb_words[word] = cw
                    vlo, vhi = bfloat2_to_float2_scaled(cw, Float32(1.0))
                    rounded[word * 2] = vlo
                    rounded[word * 2 + 1] = vhi
                    sq += vlo * vlo + vhi * vhi
                st_global_cs_v4_u32(
                    Int64(combined.toint()) + stream_bytes + byte_off,
                    comb_words[0],
                    comb_words[1],
                    comb_words[2],
                    comb_words[3],
                )
            else:
                for word in cutlass.range_constexpr(4):
                    vlo, vhi = bfloat2_to_float2_scaled(st_words[word], Float32(1.0))
                    rounded[word * 2] = vlo
                    rounded[word * 2 + 1] = vhi
                    sq += vlo * vlo + vhi * vhi
            total_sq = _block_sum(sq, reduction)
            inv_rms = cute.math.rsqrt(
                total_sq / Float32(self.hidden_size) + eps, fastmath=True
            )

            gains = cute.make_rmem_tensor((8,), Float32)
            if cutlass.const_expr(self.fp32_weight):
                w_base = (
                    Int64(weight.toint())
                    + Int64(s * self.hidden_size * 4)
                    + byte_off * Int64(2)
                )
                g0 = ld_global_nc_v4_u32(w_base)
                g1 = ld_global_nc_v4_u32(w_base + Int64(16))
                for idx in cutlass.range_constexpr(4):
                    gains[idx] = u32_as_f32(g0[idx])
                    gains[idx + 4] = u32_as_f32(g1[idx])
            else:
                w_base = (
                    Int64(weight.toint())
                    + Int64(s * self.hidden_size * 2)
                    + byte_off
                )
                w_words = ld_global_nc_v4_u32(w_base)
                for word in cutlass.range_constexpr(4):
                    glo, ghi = bfloat2_to_float2_scaled(w_words[word], Float32(1.0))
                    gains[word * 2] = glo
                    gains[word * 2 + 1] = ghi

            nv = cute.make_rmem_tensor((8,), Float32)
            local_amax = Float32(0.0)
            for idx in cutlass.range_constexpr(8):
                g_val = gains[idx]
                if cutlass.const_expr(self.zero_centered):
                    g_val += Float32(1.0)
                v = rounded[idx] * inv_rms * g_val
                nv[idx] = v
                local_amax = fmax_f32(local_amax, fabs_f32(v))

            other_amax = _shfl_xor_f32(local_amax, Int32(1))
            grp_amax = fmax_f32(local_amax, other_amax)
            sf_u8 = cvt_f32_to_e4m3(grp_amax * Float32(1.0 / 6.0) * gscale)
            eff = fp8_e4m3_to_f32(sf_u8) * inv_g
            inv_s = Float32(0.0)
            if eff > Float32(0.0):
                inv_s = Float32(1.0) / eff
            packed = cvt_e2m1x8_f32(
                nv[0] * inv_s,
                nv[1] * inv_s,
                nv[2] * inv_s,
                nv[3] * inv_s,
                nv[4] * inv_s,
                nv[5] * inv_s,
                nv[6] * inv_s,
                nv[7] * inv_s,
            )
            st_global_u32(
                Int64(normalized_nvfp4.toint())
                + tok_fp4_bytes
                + Int64(s * self.hidden_size // 2)
                + fp4_off,
                packed,
            )
            if (tid_i & Int32(1)) == Int32(0):
                grp = Int32(s * (self.hidden_size // 16)) + (tid_i >> Int32(1))
                k_tile = grp >> Int32(2)
                k_in = grp & Int32(3)
                sf_off = (
                    (Int64(row_tile) * Int64(k_tiles) + Int64(k_tile)) * Int64(512)
                    + Int64(row_sub * Int32(16) + row_chunk * Int32(4) + k_in)
                )
                _st_global_u8(Int64(norm_scales.toint()) + sf_off, sf_u8)


def _pointer(tensor: torch.Tensor) -> cute.Pointer:
    return make_ptr(
        _POINTER_DTYPES[tensor.dtype],
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=tensor.element_size(),
    )


def _fake_pointer(dtype: torch.dtype = torch.bfloat16) -> cute.Pointer:
    return make_ptr(
        _POINTER_DTYPES[dtype],
        16,
        cute.AddressSpace.gmem,
        assumed_align=1
        if dtype in (torch.bool, torch.uint8, torch.float8_e4m3fn)
        else 4
        if dtype == torch.float32
        else 2,
    )


def _compile(
    key: tuple[object, ...],
    entry: object,
    argument_count: int,
    device: torch.device,
    *,
    has_eps: bool = False,
    runtime_ints: int = 0,
    runtime_int64s: int = 0,
    pointer_dtypes: tuple[torch.dtype, ...] = (),
) -> Callable[..., None]:
    cache_key = (device, key)
    with _LOCK:
        cached = _CACHE.get(cache_key)
        if cached is not None:
            return cached
        with torch.cuda.device(device):
            raise_if_kernel_resolution_frozen(
                "cute.compile",
                target=entry,
                cache_key=key,
            )
            args: list[object] = [
                _fake_pointer(dtype)
                for dtype in (pointer_dtypes or (torch.bfloat16,) * argument_count)
            ]
            if has_eps:
                args.append(Float32(1.0e-6))
            args.extend(Int32(1) for _ in range(runtime_ints))
            args.extend(Int64(1) for _ in range(runtime_int64s))
            args.append(current_cuda_stream())
            compiled = compile_cute(
                entry,
                *args,
                compile_spec=KernelCompileSpec.from_key(
                    "norm.hyperconnection.cute",
                    12,
                    key,
                ),
            )
        _CACHE[cache_key] = compiled
        return compiled


def _run(
    key: tuple[object, ...],
    entry: object,
    tensors: tuple[torch.Tensor, ...],
    *,
    eps: float | None = None,
    runtime_ints: tuple[int, ...] = (),
    runtime_int64s: tuple[int, ...] = (),
) -> None:
    device = tensors[0].device
    cache_key = (device, key)
    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            compiled = _CACHE.get(cache_key)
            warmed = compiled is not None and _WARMED.get(cache_key) is compiled
        if capturing and not warmed:
            raise RuntimeError(
                "HyperConnection CuTe kernels must be compiled and warm-run "
                "before CUDA graph capture"
            )
        if compiled is None:
            compiled = _compile(
                key,
                entry,
                len(tensors),
                device,
                has_eps=eps is not None,
                runtime_ints=len(runtime_ints),
                runtime_int64s=len(runtime_int64s),
                pointer_dtypes=tuple(tensor.dtype for tensor in tensors),
            )
        args: list[object] = [_pointer(tensor) for tensor in tensors]
        if eps is not None:
            args.append(float(eps))
        args.extend(int(value) for value in runtime_ints)
        args.extend(int(value) for value in runtime_int64s)
        args.append(current_cuda_stream())
        run_compiled(compiled, tuple(args))
    if not capturing:
        with _LOCK:
            if _CACHE.get(cache_key) is compiled:
                _WARMED[cache_key] = compiled


def grouped_rmsnorm(
    state: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
    zero_centered: bool = True,
) -> None:
    rows = int(state.shape[0]) * int(streams)
    fp32_weight = weight.dtype == torch.float32
    key = (
        "norm" if zero_centered else "rmsnorm",
        int(streams),
        int(hidden_size),
        str(weight.dtype),
    )
    _run(
        key,
        _GroupedRmsNorm(streams, hidden_size, zero_centered, fp32_weight=fp32_weight),
        (state, weight, output),
        eps=eps,
        runtime_ints=(rows,),
        runtime_int64s=(int(state.stride(0)),),
    )


def scaled_silu(
    projected: torch.Tensor,
    output: torch.Tensor,
    *,
    streams: int,
) -> None:
    elements = int(projected.numel())
    lowrank = int(projected.shape[1])
    key = ("silu", int(streams), lowrank)
    _run(
        key,
        _ScaledSilu(streams, lowrank),
        (projected, output),
        runtime_ints=(elements,),
        runtime_int64s=(int(projected.stride(0)),),
    )


def gate_mean(
    normalized: torch.Tensor,
    logits: torch.Tensor,
    output: torch.Tensor,
    *,
    streams: int,
    hidden_size: int,
) -> None:
    tokens = int(normalized.shape[0])
    key = ("gate", int(streams), int(hidden_size))
    _run(
        key,
        _GateMean(streams, hidden_size),
        (normalized, logits, output),
        runtime_ints=(tokens,),
    )


def combine(
    state: torch.Tensor,
    block_output: torch.Tensor,
    logits: torch.Tensor,
    combined: torch.Tensor,
    *,
    streams: int,
    hidden_size: int,
) -> None:
    tokens = int(state.shape[0])
    key = ("combine", int(streams), int(hidden_size))
    _run(
        key,
        _Combine(streams, hidden_size),
        (state, block_output, logits, combined),
        runtime_ints=(tokens,),
        runtime_int64s=(int(logits.stride(0)),),
    )


def _stream_combine_norm_residual(
    tokens: int,
    streams: int,
    hidden_size: int,
    l2_cache_bytes: int,
) -> bool:
    """Use streaming L2 hints on the residual state/combined buffer once the
    residual exceeds half of L2 so normalized output stays L2-warm for down/gate."""
    return (
        l2_cache_bytes > 0
        and int(tokens) * int(streams) * int(hidden_size) * 2
        > int(l2_cache_bytes) // 2
    )


def _device_l2_bytes(device: torch.device | int) -> int:
    try:
        props = torch.cuda.get_device_properties(device)
    except (RuntimeError, ValueError):
        return 0
    return int(getattr(props, "L2_cache_size", 0) or 0)


def combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    logits: torch.Tensor,
    weight: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
    zero_centered: bool = True,
    reduction_num_warps: int | None = None,
) -> None:
    tokens = int(state.shape[0])
    packed = int(hidden_size) % _PackedCombineNorm._PACK_ELEMENTS == 0
    if reduction_num_warps is None:
        warps = (
            10
            if packed and int(hidden_size) // _PackedCombineNorm._PACK_ELEMENTS == 320
            else 8
        )
    else:
        warps = int(reduction_num_warps)
        if not packed and warps != 8:
            raise ValueError("non-packed combine_norm requires reduction_num_warps=8")
        if packed and warps not in (8, 10, 16):
            raise ValueError(
                "packed combine_norm reduction_num_warps must be one of (8, 10, 16), "
                f"got {warps}"
            )
    stream_residual = packed and _stream_combine_norm_residual(
        tokens, streams, hidden_size, _device_l2_bytes(state.device)
    )
    key = (
        "combine_norm_packed" if packed else "combine_norm",
        int(streams),
        int(hidden_size),
        str(weight.dtype),
        bool(zero_centered),
        warps,
        *(("stream_residual",) if stream_residual else ()),
    )
    _run(
        key,
        (
            _PackedCombineNorm(
                streams,
                hidden_size,
                zero_centered,
                weight.dtype == torch.float32,
                threads=warps * 32,
                stream_residual=stream_residual,
            )
            if packed
            else _CombineNorm(
                streams, hidden_size, zero_centered, weight.dtype == torch.float32
            )
        ),
        (state, block_output, logits, weight, combined, normalized),
        eps=eps,
        runtime_ints=(tokens,),
        runtime_int64s=(int(logits.stride(0)),),
    )


def combine_norm_fp8(
    state: torch.Tensor,
    block_output: torch.Tensor,
    logits: torch.Tensor,
    weight: torch.Tensor,
    combined: torch.Tensor,
    normalized_fp8: torch.Tensor,
    norm_scale: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
    zero_centered: bool = False,
) -> None:
    tokens = int(state.shape[0])
    threads = int(hidden_size) // _PackedCombineNormFP8._PACK_ELEMENTS
    key = (
        "combine_norm_packed_fp8",
        int(streams),
        int(hidden_size),
        str(weight.dtype),
        bool(zero_centered),
        threads,
    )
    _run(
        key,
        _PackedCombineNormFP8(
            streams,
            hidden_size,
            zero_centered=zero_centered,
            fp32_weight=weight.dtype == torch.float32,
            threads=threads,
        ),
        (
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized_fp8,
            norm_scale,
        ),
        eps=eps,
        runtime_ints=(tokens,),
        runtime_int64s=(int(logits.stride(0)),),
    )


def combine_norm_nvfp4(
    state: torch.Tensor,
    block_output: torch.Tensor,
    logits: torch.Tensor,
    weight: torch.Tensor,
    combined: torch.Tensor,
    normalized_nvfp4: torch.Tensor,
    norm_scales: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
    zero_centered: bool = False,
    global_scale: float = 2.0,
) -> None:
    tokens = int(state.shape[0])
    threads = int(hidden_size) // _PackedCombineNormNVFP4._PACK_ELEMENTS
    key = (
        "combine_norm_packed_nvfp4",
        int(streams),
        int(hidden_size),
        str(weight.dtype),
        bool(zero_centered),
        threads,
        float(global_scale),
    )
    _run(
        key,
        _PackedCombineNormNVFP4(
            streams,
            hidden_size,
            zero_centered=zero_centered,
            fp32_weight=weight.dtype == torch.float32,
            threads=threads,
            global_scale=global_scale,
        ),
        (
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized_nvfp4,
            norm_scales,
        ),
        eps=eps,
        runtime_ints=(tokens,),
        runtime_int64s=(int(logits.stride(0)),),
    )


def grouped_rmsnorm_nvfp4(
    state: torch.Tensor,
    weight: torch.Tensor,
    normalized_nvfp4: torch.Tensor,
    norm_scales: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
    zero_centered: bool = False,
    global_scale: float = 2.0,
) -> None:
    tokens = int(state.shape[0])
    threads = int(hidden_size) // _PackedCombineNormNVFP4._PACK_ELEMENTS
    key = (
        "grouped_rmsnorm_packed_nvfp4",
        int(streams),
        int(hidden_size),
        str(weight.dtype),
        bool(zero_centered),
        threads,
        float(global_scale),
    )
    _run(
        key,
        _PackedCombineNormNVFP4(
            streams,
            hidden_size,
            zero_centered=zero_centered,
            fp32_weight=weight.dtype == torch.float32,
            threads=threads,
            global_scale=global_scale,
            do_combine=False,
        ),
        (
            state,
            state,
            state,
            weight,
            state,
            normalized_nvfp4,
            norm_scales,
        ),
        eps=eps,
        runtime_ints=(tokens,),
        runtime_int64s=(0,),
    )


def engram_mix(
    state: torch.Tensor,
    projected_kv: torch.Tensor,
    norm_weights: torch.Tensor,
    token_mask: torch.Tensor | None,
    output: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
) -> None:
    key = (
        "engram_mix",
        int(streams),
        int(hidden_size),
        token_mask is not None,
    )
    _run(
        key,
        _EngramMix(streams, hidden_size, token_mask is not None),
        (
            state,
            projected_kv,
            norm_weights,
            state if token_mask is None else token_mask,
            output,
        ),
        eps=eps,
        runtime_ints=(int(state.shape[0]),),
    )


def pointwise(
    operation: str,
    left: torch.Tensor,
    right: torch.Tensor,
    output: torch.Tensor,
    *,
    width: int = 1,
    limit: float = float("inf"),
    round_silu: bool = False,
) -> None:
    key = (
        operation,
        str(left.dtype),
        str(right.dtype),
        str(output.dtype),
        int(width),
        None if limit == float("inf") else float(limit),
        bool(round_silu),
    )
    _run(
        key,
        _Pointwise(operation, _POINTER_DTYPES[output.dtype], width, limit, round_silu),
        (left, right, output),
        runtime_int64s=(int(output.numel()),),
    )


def clear_caches() -> None:
    with _LOCK:
        _CACHE.clear()
        _WARMED.clear()


__all__ = [
    "clear_caches",
    "combine",
    "combine_norm",
    "combine_norm_fp8",
    "combine_norm_nvfp4",
    "engram_mix",
    "gate_mean",
    "grouped_rmsnorm",
    "grouped_rmsnorm_nvfp4",
    "scaled_silu",
]
