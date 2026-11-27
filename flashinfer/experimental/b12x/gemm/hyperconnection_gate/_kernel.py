"""Tensor-core projection with BF16 gate rounding and stream reduction."""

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
