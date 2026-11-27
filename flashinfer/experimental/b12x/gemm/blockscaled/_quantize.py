"""Supporting activation packing into the dense GEMM block-scaled layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen


@triton.jit
def _scale_offset(row, group, GROUPS: tl.constexpr):
    return (
        (row // 128 * triton.cdiv(GROUPS, 4) + group // 4) * 512
        + row % 32 * 16
        + row // 32 % 4 * 4
        + group % 4
    )


@triton.jit
def _unpack_bf16x2(packed_u32):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.f32.bf16 $0, lo;
            cvt.f32.bf16 $1, hi;
        }
        """,
        constraints="=f,=f,r",
        args=[packed_u32],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _pack_e2m1x2(lo, hi):
    """Convert 4 FP32 pairs to 4 packed E2M1x2 bytes via Blackwell PTX.

    PTX ``cvt.rn.satfinite.e2m1x2.f32 d, a, b`` encodes ``b`` in bits 3:0 and
    ``a`` in bits 7:4 with round-to-nearest-even and saturation to +/-6.0.
    Negative zero (0x8) is canonicalized to positive zero (0x0) so output
    matches the software and Torch reference bit-for-bit: for every 4-bit
    magnitude m in 0..7, m + 7 <= 14 never carries across nibbles and sets
    bit 3 iff m != 0.
    """
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 p, mag, nz;
            cvt.rn.satfinite.e2m1x2.f32 b0, $5, $1;
            cvt.rn.satfinite.e2m1x2.f32 b1, $6, $2;
            cvt.rn.satfinite.e2m1x2.f32 b2, $7, $3;
            cvt.rn.satfinite.e2m1x2.f32 b3, $8, $4;
            mov.b32 p, {b0, b1, b2, b3};
            and.b32 mag, p, 0x77777777;
            add.u32 nz, mag, 0x77777777;
            or.b32 nz, nz, 0x77777777;
            and.b32 $0, p, nz;
        }
        """,
        constraints="=r,f,f,f,f,f,f,f,f",
        args=[lo, hi],
        dtype=tl.uint8,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _rcp_approx_ftz(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


def quantize_launch_config(
    num_tokens: int,
    expected_m: int | None,
    k: int,
    *,
    fp4: bool,
    group: int,
    sm_count: int | None,
    capability: tuple[int, int] | None,
) -> tuple[int, int, bool]:
    """Select ``(chunks, num_warps, use_ptx_fp4)`` for ``_quantize``.

    On Blackwell (SM10x/SM12x), FP4 quantization uses hardware
    ``cvt.rn.satfinite.e2m1x2.f32`` with a 1-thread-per-group layout
    (``chunks == 32 * num_warps``) whenever the grid saturates the device,
    avoiding shared-memory staging, barriers, and warp shuffles. For small-M
    decode/verify shapes, ``chunks`` scales down so active CTAs fill the SMs.
    """
    use_ptx_fp4 = bool(fp4 and capability is not None and capability[0] >= 10)
    if not use_ptx_fp4:
        return 16, 4, False
    groups = k // group
    rows = max(1, num_tokens if expected_m is None else expected_m)
    sms = max(1, 48 if sm_count is None else int(sm_count))
    target_ctas = sms * 2
    if group == 16:
        if (
            groups >= 128
            and (groups % 128 == 0 or groups >= 1024 or rows <= 128)
            and rows * triton.cdiv(groups, 128) >= target_ctas * 2
        ):
            return 128, 4, True
        if groups >= 64 and rows * triton.cdiv(groups, 64) >= target_ctas:
            return 64, 2, True
        if groups >= 32 and rows * triton.cdiv(groups, 32) >= target_ctas:
            return 32, 1, True
        if groups >= 16:
            return 16, 1, True
        return (8, 1, True) if groups >= 8 else (16, 1, True)
    if groups >= 64 and rows * triton.cdiv(groups, 64) >= target_ctas:
        return 64, 2, True
    if groups >= 32 and rows * triton.cdiv(groups, 32) >= target_ctas:
        return 32, 1, True
    return 16, 1, True


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _quantize(
    X,
    Q,
    S,
    AG,
    WG,
    ALPHA,
    M,
    INPUT_K: tl.constexpr,
    K: tl.constexpr,
    FP4: tl.constexpr,
    RECIPROCAL: tl.constexpr,
    GROUP: tl.constexpr,
    CHUNKS: tl.constexpr,
    SWIGLU: tl.constexpr = False,
    PAD_SCALE_ROWS: tl.constexpr = True,
    USE_PTX_FP4: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1)
    group = pid1 * CHUNKS + tl.arange(0, CHUNKS)
    if (
        FP4
        and USE_PTX_FP4
        and (X.dtype.element_ty == tl.bfloat16)
        and (INPUT_K % 2 == 0)
    ):
        PAIR_GROUP: tl.constexpr = GROUP // 2
        BLOCK_PAIRS: tl.constexpr = CHUNKS * PAIR_GROUP
        INPUT_PAIRS: tl.constexpr = INPUT_K // 2
        K_PAIRS: tl.constexpr = K // 2
        X_u32 = X.to(tl.pointer_type(tl.uint32))
        pair = pid1 * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS)
        pair = tl.max_contiguous(tl.multiple_of(pair, BLOCK_PAIRS), BLOCK_PAIRS)
        in_mask = (row < M) & (pair < INPUT_PAIRS)
        if SWIGLU:
            g_raw = tl.load(X_u32 + row * (2 * INPUT_PAIRS) + pair, in_mask, 0)
            u_raw = tl.load(
                X_u32 + row * (2 * INPUT_PAIRS) + INPUT_PAIRS + pair, in_mask, 0
            )
            g_lo, g_hi = _unpack_bf16x2(g_raw)
            u_lo, u_hi = _unpack_bf16x2(u_raw)
            a_lo = (
                (g_lo * _rcp_approx_ftz(1.0 + tl.exp(-g_lo)))
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            a_hi = (
                (g_hi * _rcp_approx_ftz(1.0 + tl.exp(-g_hi)))
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            x_lo = (a_lo * u_lo).to(tl.bfloat16).to(tl.float32)
            x_hi = (a_hi * u_hi).to(tl.bfloat16).to(tl.float32)
        else:
            raw = tl.load(X_u32 + row * INPUT_PAIRS + pair, in_mask, 0)
            x_lo, x_hi = _unpack_bf16x2(raw)
        pair_max = tl.maximum(tl.abs(x_lo), tl.abs(x_hi))
        amax = tl.max(tl.reshape(pair_max, (CHUNKS, PAIR_GROUP)), 1)
        if GROUP == 32:
            ratio = tl.where(amax > 0, amax / 6.0, 1.0)
            exponent = tl.minimum(tl.maximum(tl.ceil(tl.log2(ratio)), -127.0), 127.0)
            effective_scale = tl.exp2(exponent)
            sf_byte = (exponent + 127).to(tl.uint8)
        else:
            g = tl.load(AG)
            sf = (amax * (1.0 / 6.0) * g).to(tl.float8e4nv)
            scale = sf.to(tl.float32)
            effective_scale = scale * tl.div_rn(1.0, g)
            sf_byte = sf.to(tl.uint8, bitcast=True)
        inverse = tl.div_rn(1.0, effective_scale)
        inverse = tl.where(effective_scale == 0, 0.0, inverse)
        inv_flat = tl.reshape(
            tl.broadcast_to(inverse[:, None], (CHUNKS, PAIR_GROUP)), (BLOCK_PAIRS,)
        )
        packed = _pack_e2m1x2(x_lo * inv_flat, x_hi * inv_flat)
        tl.store(Q + row * K_PAIRS + pair, packed, (row < M) & (pair < K_PAIRS))
        if (row == 0) & (pid1 == 0):
            if GROUP == 32:
                tl.store(ALPHA, 1.0)
            else:
                weight_scale = tl.load(WG)
                if RECIPROCAL:
                    weight_scale = tl.div_rn(1.0, weight_scale)
                tl.store(ALPHA, tl.div_rn(weight_scale, g))
    else:
        k = group[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
        if SWIGLU:
            gate = tl.load(
                X + row * (2 * INPUT_K) + k, (row < M) & (k < INPUT_K), 0
            ).to(tl.float32)
            up = tl.load(
                X + row * (2 * INPUT_K) + INPUT_K + k, (row < M) & (k < INPUT_K), 0
            ).to(tl.float32)
            activated = (
                (gate * tl.div_rn(1.0, 1.0 + tl.exp(-gate)))
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            x = (activated * up).to(tl.bfloat16).to(tl.float32)
        else:
            x = tl.load(X + row * INPUT_K + k, (row < M) & (k < INPUT_K), 0).to(
                tl.float32
            )
        amax = tl.max(tl.abs(x), 1)
        if FP4:
            if GROUP == 32:
                ratio = tl.where(amax > 0, amax / 6.0, 1.0)
                exponent = tl.minimum(
                    tl.maximum(tl.ceil(tl.log2(ratio)), -127.0), 127.0
                )
                effective_scale = tl.exp2(exponent)
                sf_byte = (exponent + 127).to(tl.uint8)
            else:
                g = tl.load(AG)
                sf = (amax * (1.0 / 6.0) * g).to(tl.float8e4nv)
                scale = sf.to(tl.float32)
                effective_scale = scale * tl.div_rn(1.0, g)
                sf_byte = sf.to(tl.uint8, bitcast=True)
            inverse = tl.div_rn(1.0, effective_scale)
            inverse = tl.where(effective_scale == 0, 0.0, inverse)
            if USE_PTX_FP4:
                scaled = x * inverse[:, None]
                lo, hi = tl.split(tl.reshape(scaled, (CHUNKS, GROUP // 2, 2)))
                packed = _pack_e2m1x2(lo, hi)
            else:
                z = tl.minimum(tl.abs(x * inverse[:, None]), 6.0)
                # Round to nearest, ties to even E2M1 code.
                code = (z > 0.25).to(tl.uint8)
                code += (z >= 0.75).to(tl.uint8)
                code += (z > 1.25).to(tl.uint8)
                code += (z >= 1.75).to(tl.uint8)
                code += (z > 2.5).to(tl.uint8)
                code += (z >= 3.5).to(tl.uint8)
                code += (z > 5.0).to(tl.uint8)
                code |= tl.where((x < 0) & (code != 0), 8, 0).to(tl.uint8)
                pair = tl.reshape(code, (CHUNKS, GROUP // 2, 2))
                lo, hi = tl.split(pair)
                packed = lo | (hi << 4)
            byte = group[:, None] * (GROUP // 2) + tl.arange(0, GROUP // 2)[None, :]
            tl.store(Q + row * (K // 2) + byte, packed, (row < M) & (byte < K // 2))
            if (row == 0) & (pid1 == 0):
                if GROUP == 32:
                    tl.store(ALPHA, 1.0)
                else:
                    weight_scale = tl.load(WG)
                    if RECIPROCAL:
                        weight_scale = tl.div_rn(1.0, weight_scale)
                    tl.store(ALPHA, tl.div_rn(weight_scale, g))
        else:
            ratio = tl.where(amax > 0, amax / 448.0, 1.0)
            exponent = tl.minimum(tl.maximum(tl.ceil(tl.log2(ratio)), -127.0), 127.0)
            scale = tl.exp2(exponent)
            sf_byte = (exponent + 127).to(tl.uint8)
            values = (x / scale[:, None]).to(tl.float8e4nv)
            tl.store(Q + row * K + k, values, (row < M) & (k < K))
            if (row == 0) & (pid1 == 0):
                tl.store(ALPHA, 1.0)
    tl.store(
        S + _scale_offset(row, group, K // GROUP),
        sf_byte,
        (row < M) & (group < K // GROUP),
    )
    if PAD_SCALE_ROWS and row == 0:
        pad_end = ((M + 127) // 128) * 128
        pad_val = tl.full((CHUNKS,), 0 if FP4 and GROUP == 16 else 127, tl.uint8)
        group_mask = group < K // GROUP
        for pad_row in range(M, pad_end):
            tl.store(
                S + _scale_offset(pad_row.to(tl.int64), group, K // GROUP),
                pad_val,
                group_mask,
            )


_COMPILED: dict[tuple, object] = {}


def launch(kernel, args, constants, grid, *, device, num_warps=4, num_stages=3):
    """Resolve by static geometry, then launch the exact compiled callable."""
    key = (
        kernel.__name__,
        device.index,
        tuple(
            arg.dtype if isinstance(arg, torch.Tensor) else type(arg) for arg in args
        ),
        tuple(constants.items()),
        num_warps,
        num_stages,
    )
    compiled = _COMPILED.get(key)
    all_args = (*args, *constants.values())
    if compiled is None:
        raise_if_kernel_resolution_frozen(
            "triton.compile", target=kernel, cache_key=key
        )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "blockscaled kernel must be prewarmed before CUDA graph capture"
            )
        compiled = kernel[grid](
            *all_args,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
        if (
            compiled.metadata.global_scratch_size
            or compiled.metadata.profile_scratch_size
        ):
            raise RuntimeError(
                "blockscaled kernels require zero implicit Triton launch scratch"
            )
        _COMPILED[key] = compiled
    else:
        compiled[grid](*all_args)
