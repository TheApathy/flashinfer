"""Tensor-core projection with BF16 gate rounding and stream reduction."""

import triton
import triton.language as tl
from b12x.gemm.blockscaled._quantize import _pack_e2m1x2, _scale_offset


@triton.jit(do_not_specialize=["rows"])
def projection_gate(
    source,
    weight,
    normalized,
    out,
    rows,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
):
    num_pid_m = tl.cdiv(rows.to(tl.int64), BM)
    num_pid_h = tl.cdiv(H, BH)
    pid_0 = tl.program_id(0).to(tl.int64)
    pid_1 = tl.program_id(1).to(tl.int64)
    # Swizzle CTAs in CUDA's blockIdx.x-fastest launch order so GROUP_M row
    # tiles reuse weight and source tiles in L2 cache.
    pid = pid_1 * num_pid_m + pid_0
    num_pid_in_group = GROUP_M * num_pid_h
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M).to(tl.int32)
    rem = (pid % num_pid_in_group).to(tl.int32)
    pid_m = first_pid_m + (rem % group_size_m).to(tl.int64)
    pid_h = rem // group_size_m

    m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    lanes = tl.arange(0, S * BH)
    h = pid_h * BH + lanes % BH
    n = (lanes // BH * H + h).to(tl.int64)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, S * BH), 0, tl.float32)
    for step in range(tl.cdiv(R, BK)):
        k = step * BK + kk
        x = tl.load(
            source + m[:, None] * R + k[None, :],
            (m[:, None] < rows) & (k[None, :] < R),
            0,
        )
        w = tl.load(
            weight + n[:, None] * R + k[None, :],
            (h[:, None] < H) & (k[None, :] < R),
            0,
            eviction_policy="evict_last",
        )
        acc = tl.dot(x, tl.trans(w), acc)
    # Each stream's projection, sigmoid and product rounds before summation.
    logits = acc.to(tl.bfloat16).to(tl.float32)
    gate = tl.sigmoid(logits).to(tl.bfloat16)
    values = tl.load(
        normalized + m[:, None] * (S * H) + n[None, :],
        (m[:, None] < rows) & (h[None, :] < H),
        0,
        eviction_policy="evict_first",
    )
    products = (gate.to(tl.float32) * values.to(tl.float32)).to(tl.bfloat16)
    # Preserve the gate-reduction kernel's exact left-to-right FP32 additions.
    fp32_products = products.to(tl.float32)
    if S == 1:
        total = fp32_products
    elif S == 2:
        s0, s1 = tl.split(fp32_products.reshape((BM, 2, BH)).permute(0, 2, 1))
        total = s0 + s1
    elif S == 4:
        lo, hi = tl.split(fp32_products.reshape((BM, 2, 2, BH)).permute(0, 3, 2, 1))
        s0, s1 = tl.split(lo)
        s2, s3 = tl.split(hi)
        total = ((s0 + s1) + s2) + s3
    else:
        lo, hi = tl.split(
            fp32_products.reshape((BM, 2, 2, 2, BH)).permute(0, 4, 3, 2, 1)
        )
        q0, q1 = tl.split(lo)
        q2, q3 = tl.split(hi)
        s0, s1 = tl.split(q0)
        s2, s3 = tl.split(q1)
        s4, s5 = tl.split(q2)
        s6, s7 = tl.split(q3)
        total = ((((((s0 + s1) + s2) + s3) + s4) + s5) + s6) + s7
    output_h = pid_h * BH + tl.arange(0, BH)
    tl.store(
        out + m[:, None] * H + output_h[None, :],
        total / S,
        (m[:, None] < rows) & (output_h[None, :] < H),
    )


@triton.jit(do_not_specialize=["rows"])
def scaled_silu_fp8_and_inj(
    projected,
    next_injection,
    bottleneck_fp8,
    bottleneck_scale,
    rows,
    stride_proj,
    HAS_INJ: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    p_row = projected + row * stride_proj
    if HAS_INJ:
        inj_offs = tl.arange(0, S)
        inj_vals = tl.load(p_row + R + inj_offs)
        tl.store(next_injection + row * S + inj_offs, inj_vals)
    x = (
        tl.load(p_row + offs, mask=mask, other=0.0).to(tl.float32) * (1.0 / S)
    ).to(tl.bfloat16).to(tl.float32)
    b = (x * tl.sigmoid(x)).to(tl.bfloat16).to(tl.float32)
    rmax = tl.maximum(tl.max(tl.abs(b), axis=0), 1e-6)
    b_scale = rmax * (1.0 / 448.0)
    b_fp8 = (b * (1.0 / b_scale)).to(tl.float8e4nv)
    tl.store(bottleneck_fp8 + row * R + offs, b_fp8, mask=mask)
    tl.store(bottleneck_scale + row, b_scale)


@triton.jit(do_not_specialize=["rows"])
def projection_gate_fp8(
    source_fp8,
    source_scale,
    weight_fp8,
    weight_scale,
    normalized_fp8,
    norm_scale,
    out,
    rows,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
):
    num_pid_m = tl.cdiv(rows.to(tl.int64), BM)
    num_pid_h = tl.cdiv(H, BH)
    pid_0 = tl.program_id(0).to(tl.int64)
    pid_1 = tl.program_id(1).to(tl.int64)
    pid = pid_1 * num_pid_m + pid_0
    num_pid_in_group = GROUP_M * num_pid_h
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M).to(tl.int32)
    rem = (pid % num_pid_in_group).to(tl.int32)
    pid_m = first_pid_m + (rem % group_size_m).to(tl.int64)
    pid_h = rem // group_size_m

    m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    m_mask = m < rows
    lanes = tl.arange(0, S * BH)
    h = pid_h * BH + lanes % BH
    n = (lanes // BH * H + h).to(tl.int64)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, S * BH), dtype=tl.float32)
    for step in range(tl.cdiv(R, BK)):
        k = step * BK + kk
        x = tl.load(
            source_fp8 + m[:, None] * R + k[None, :],
            m_mask[:, None] & (k[None, :] < R),
            0.0,
        )
        w = tl.load(
            weight_fp8 + n[:, None] * R + k[None, :],
            (h[:, None] < H) & (k[None, :] < R),
            0.0,
            eviction_policy="evict_last",
        )
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.float32)
    s_sc = tl.load(source_scale + m, mask=m_mask, other=0.0)
    w_sc = tl.load(weight_scale + n, mask=(h < H), other=0.0)
    gate = tl.sigmoid(acc * (s_sc[:, None] * w_sc[None, :])).to(tl.bfloat16)
    n_sc = tl.load(norm_scale + m, mask=m_mask, other=0.0)
    values = tl.load(
        normalized_fp8 + m[:, None] * (S * H) + n[None, :],
        m_mask[:, None] & (h[None, :] < H),
        0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    products = gate.to(tl.float32) * values
    if S == 4:
        lo, hi = tl.split(products.reshape((BM, 2, 2, BH)).permute(0, 3, 2, 1))
        s0, s1 = tl.split(lo)
        s2, s3 = tl.split(hi)
        total = ((s0 + s1) + s2) + s3
    elif S == 2:
        s0, s1 = tl.split(products.reshape((BM, 2, BH)).permute(0, 2, 1))
        total = s0 + s1
    else:
        total = products
    output_h = pid_h * BH + tl.arange(0, BH)
    tl.store(
        out + m[:, None] * H + output_h[None, :],
        (total * (n_sc[:, None] * (1.0 / S))).to(tl.bfloat16),
        m_mask[:, None] & (output_h[None, :] < H),
        eviction_policy="evict_first",
    )


@triton.jit
def _e2m1x2_to_f32_pair(byte_u8):
    lo_f, hi_f = tl.inline_asm_elementwise(
        "{ .reg .b8 b0, b1, b2, b3; .reg .b16 h0, h1; .reg .b32 pair; "
        "mov.b32 {b0, b1, b2, b3}, $2; "
        "cvt.rn.f16x2.e2m1x2 pair, b0; "
        "mov.b32 {h0, h1}, pair; "
        "cvt.f32.f16 $0, h0; "
        "cvt.f32.f16 $1, h1; }",
        "=f,=f,r",
        args=[byte_u8.to(tl.uint32)],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )
    return lo_f, hi_f


@triton.jit(do_not_specialize=["rows", "row_offset"])
def projection_gate_fp8_nvfp4norm(
    source_fp8,
    source_scale,
    weight_fp8,
    weight_scale,
    norm_val_u8,
    norm_sf_u8,
    out_bf16,
    out_q_u8,
    out_sf_u8,
    out_gscale,
    out_a4_q_u8,
    out_a4_sf_u8,
    a4_gscale,
    rows,
    row_offset,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    NORM_INV_GSCALE: tl.constexpr,
    EMIT_NVFP4: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
    WRITE_BF16: tl.constexpr = True,
    EMIT_A4: tl.constexpr = False,
):
    num_pid_m = tl.cdiv(rows.to(tl.int64), BM)
    num_pid_h = tl.cdiv(H, BH)
    pid_0 = tl.program_id(0).to(tl.int64)
    pid_1 = tl.program_id(1).to(tl.int64)
    pid = pid_1 * num_pid_m + pid_0
    num_pid_in_group = GROUP_M * num_pid_h
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M).to(tl.int32)
    rem = (pid % num_pid_in_group).to(tl.int32)
    pid_m = first_pid_m + (rem % group_size_m).to(tl.int64)
    pid_h = rem // group_size_m

    m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    m_mask = m < rows
    lanes = tl.arange(0, S * BH)
    h = pid_h * BH + lanes % BH
    n = (lanes // BH * H + h).to(tl.int64)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, S * BH), dtype=tl.float32)
    for step in range(tl.cdiv(R, BK)):
        k = step * BK + kk
        x = tl.load(
            source_fp8 + m[:, None] * R + k[None, :],
            m_mask[:, None] & (k[None, :] < R),
            0.0,
        )
        w = tl.load(
            weight_fp8 + n[:, None] * R + k[None, :],
            (h[:, None] < H) & (k[None, :] < R),
            0.0,
            eviction_policy="evict_last",
        )
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.float32)
    s_sc = tl.load(source_scale + m, mask=m_mask, other=0.0)
    w_sc = tl.load(weight_scale + n, mask=(h < H), other=0.0)
    gate = tl.sigmoid(acc * (s_sc[:, None] * w_sc[None, :])).to(tl.bfloat16).to(tl.float32)
    gate_5d = gate.reshape((BM, S, BH // 16, 8, 2))
    g_lo, g_hi = tl.split(gate_5d)

    s_idx = tl.arange(0, S).to(tl.int64)
    b_col = pid_h * (BH // 2) + tl.arange(0, BH // 2).to(tl.int64)
    val_off = (
        m[:, None, None] * (S * H // 2)
        + s_idx[None, :, None] * (H // 2)
        + b_col[None, None, :]
    )
    b_u8 = tl.load(
        norm_val_u8 + val_off,
        mask=m_mask[:, None, None],
        other=0,
        eviction_policy="evict_first",
    )
    v_lo, v_hi = _e2m1x2_to_f32_pair(b_u8)
    v_lo = v_lo.reshape((BM, S, BH // 16, 8))
    v_hi = v_hi.reshape((BM, S, BH // 16, 8))

    g_col = (pid_h * (BH // 16) + tl.arange(0, BH // 16)).to(tl.int32)
    grp = s_idx[None, :, None].to(tl.int32) * (H // 16) + g_col[None, None, :]
    m_i32 = m.to(tl.int32)[:, None, None]
    sf_off = _scale_offset(m_i32, grp, S * H // 16)
    sf_f = (
        tl.load(norm_sf_u8 + sf_off, mask=m_mask[:, None, None], other=0)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * NORM_INV_GSCALE
    )

    p_lo = g_lo * v_lo * sf_f[:, :, :, None]
    p_hi = g_hi * v_hi * sf_f[:, :, :, None]
    sum_lo = tl.sum(p_lo, axis=1).reshape((BM, BH // 2)) * (1.0 / S)
    sum_hi = tl.sum(p_hi, axis=1).reshape((BM, BH // 2)) * (1.0 / S)

    out_bf = tl.join(sum_lo, sum_hi).reshape((BM, BH)).to(tl.bfloat16)
    if WRITE_BF16:
        output_h = pid_h * BH + tl.arange(0, BH)
        tl.store(
            out_bf16 + m[:, None] * H + output_h[None, :],
            out_bf,
            mask=m_mask[:, None] & (output_h[None, :] < H),
            eviction_policy="evict_first",
        )

    out_f32 = out_bf.to(tl.float32)
    amax_shared = tl.zeros((BM, BH // 16), dtype=tl.float32)
    if EMIT_NVFP4 or EMIT_A4:
        lo_g = out_f32.reshape((BM, BH // 16, 8, 2))
        x_lo, x_hi = tl.split(lo_g)
        amax_shared = tl.max(tl.maximum(tl.abs(x_lo), tl.abs(x_hi)), axis=2)

    if EMIT_NVFP4:
        g = tl.load(out_gscale)
        sf = (amax_shared * (1.0 / 6.0) * g).to(tl.float8e4nv)
        eff = sf.to(tl.float32) * tl.div_rn(1.0, g)
        inv = tl.where(eff == 0.0, 0.0, tl.div_rn(1.0, eff))
        packed = _pack_e2m1x2(x_lo * inv[:, :, None], x_hi * inv[:, :, None])
        pair_col = pid_h * (BH // 2) + tl.arange(0, BH // 2)
        g_row = (row_offset + m).to(tl.int64)
        tl.store(
            out_q_u8 + g_row[:, None] * (H // 2) + pair_col[None, :],
            packed.reshape((BM, BH // 2)),
            mask=m_mask[:, None] & (pair_col[None, :] < (H // 2)),
        )
        out_grp = pid_h * (BH // 16) + tl.arange(0, BH // 16)
        sf_b = sf.to(tl.uint8, bitcast=True)
        tl.store(
            out_sf_u8
            + _scale_offset(
                (row_offset + m).to(tl.int32)[:, None], out_grp[None, :], H // 16
            ),
            sf_b,
            mask=m_mask[:, None] & (out_grp[None, :] < (H // 16)),
        )

    if EMIT_A4:
        x_4d = out_f32.reshape((BM, BH // 16, 2, 8)).permute(0, 1, 3, 2)
        a4_lo, a4_hi = tl.split(x_4d)
        g_a4 = tl.load(a4_gscale)
        sf_a4 = tl.minimum(tl.div_rn(amax_shared * g_a4, 6.0), 448.0).to(tl.float8e4nv)
        eff_a4 = tl.div_rn(sf_a4.to(tl.float32), g_a4)
        inv_a4 = tl.where(eff_a4 == 0.0, 0.0, tl.div_rn(1.0, eff_a4))
        p_u8 = _pack_e2m1x2(a4_lo * inv_a4[:, :, None], a4_hi * inv_a4[:, :, None])
        p_perm = (
            p_u8.reshape((BM, 2, 2, 2, 4))
            .permute(0, 2, 3, 1, 4)
            .reshape((BM, BH // 2))
        )
        a4_row = (row_offset + m).to(tl.int64)
        a4_q_col = pid_h * (BH // 2) + tl.arange(0, BH // 2).to(tl.int64)
        tl.store(
            out_a4_q_u8 + a4_row[:, None] * (H // 2) + a4_q_col[None, :],
            p_perm,
            mask=m_mask[:, None] & (a4_q_col[None, :] < (H // 2)),
        )
        a4_sf_col = pid_h * (BH // 16) + tl.arange(0, BH // 16).to(tl.int64)
        tl.store(
            out_a4_sf_u8 + a4_row[:, None] * (H // 16) + a4_sf_col[None, :],
            sf_a4.to(tl.uint8, bitcast=True),
            mask=m_mask[:, None] & (a4_sf_col[None, :] < (H // 16)),
        )
