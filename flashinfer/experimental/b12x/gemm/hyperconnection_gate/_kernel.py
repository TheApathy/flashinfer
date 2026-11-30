"""Tensor-core projection with BF16 gate rounding and stream reduction."""

import math

import triton
import triton.language as tl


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
    x = tl.load(p_row + offs, mask=mask, other=0.0).to(tl.float32)
    b = x * tl.sigmoid(x) * (1.0 / math.sqrt(R))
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
