# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-workspace persistent-head chunked Triton GDN prefill for SM120/SM121.

Keeps the [DK, BV] FP32 recurrent state resident in registers across the full
sequence, avoiding global workspace traffic and multi-window host launches on
low-SM Blackwell GPUs while preserving the b12x gdn_prefill contract.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


_BC = 16
_BV = 32
_NUM_WARPS = 2
_NUM_STAGES = 1


@triton.jit
def _gdn_triton_chunk_kernel(
    Q,
    K,
    V,
    A,
    B,
    A_log,
    Dt_bias,
    State,
    QueryStartLoc,
    InitIdx,
    FinalIdx,
    CkptIdx,
    CkptOff,
    NumSeqs,
    NumTokens,
    Out,
    scale,
    eps,
    token_capacity,
    seq_capacity,
    STRIDE_Q_T,
    STRIDE_Q_H,
    STRIDE_K_T,
    STRIDE_K_H,
    STRIDE_V_T,
    STRIDE_V_H,
    STRIDE_A_T,
    STRIDE_A_H,
    STRIDE_B_T,
    STRIDE_B_H,
    STRIDE_S_SLOT,
    STRIDE_S_H,
    STRIDE_S_V,
    STRIDE_O_T,
    STRIDE_O_H,
    STRIDE_FINAL_S,
    V_HEADS: tl.constexpr,
    HEAD_RATIO: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    QK_L2NORM: tl.constexpr,
    CHECKPOINT_EXPORT: tl.constexpr,
    HAS_NULL: tl.constexpr,
    NULL_SLOT: tl.constexpr,
):
    pid_hv = tl.program_id(0)
    seq_id = tl.program_id(1)

    v_tiles: tl.constexpr = DV // BV
    v_head = pid_hv // v_tiles
    v_tile = pid_hv % v_tiles
    k_head = v_head // HEAD_RATIO

    offs_k = tl.arange(0, DK)
    offs_v = v_tile * BV + tl.arange(0, BV)
    offs_c = tl.arange(0, BC)

    o_head_off = v_head.to(tl.int64) * STRIDE_O_H

    # Zero padded tail rows [live_tokens, token_capacity) once from seq_id == 0.
    if seq_id == 0:
        live_tokens = tl.minimum(tl.maximum(tl.load(NumTokens), 0), token_capacity)
        if live_tokens < token_capacity:
            zeros = tl.zeros((BV,), dtype=tl.bfloat16)
            t_tail = live_tokens
            while t_tail < token_capacity:
                tl.store(
                    Out + t_tail.to(tl.int64) * STRIDE_O_T + o_head_off + offs_v,
                    zeros,
                    eviction_policy="evict_first",
                )
                t_tail += 1

    live_seqs = tl.minimum(tl.maximum(tl.load(NumSeqs), 0), seq_capacity)
    if seq_id >= live_seqs:
        return

    seq_start = tl.load(QueryStartLoc + seq_id).to(tl.int64)
    seq_end = tl.load(QueryStartLoc + seq_id + 1).to(tl.int64)

    init_slot = tl.load(InitIdx + seq_id).to(tl.int64)
    final_slot = tl.load(FinalIdx + seq_id.to(tl.int64) * STRIDE_FINAL_S).to(tl.int64)
    init_is_null = (init_slot < 0) | (HAS_NULL & (init_slot == NULL_SLOT))
    final_is_null = (final_slot < 0) | (HAS_NULL & (final_slot == NULL_SLOT))

    if not init_is_null:
        s_base = State + init_slot * STRIDE_S_SLOT + v_head.to(tl.int64) * STRIDE_S_H
        h = tl.load(s_base + offs_v[None, :].to(tl.int64) * STRIDE_S_V + offs_k[:, None]).to(
            tl.float32
        )
    else:
        h = tl.zeros((DK, BV), dtype=tl.float32)

    ckpt_slot = tl.full((), -1, dtype=tl.int64)
    ckpt_off = tl.full((), -1, dtype=tl.int64)
    ckpt_is_null = True
    ckpt_abs = tl.full((), -1, dtype=tl.int64)
    if CHECKPOINT_EXPORT:
        ckpt_slot = tl.load(CkptIdx + seq_id).to(tl.int64)
        ckpt_off = tl.load(CkptOff + seq_id).to(tl.int64)
        ckpt_is_null = (ckpt_slot < 0) | (HAS_NULL & (ckpt_slot == NULL_SLOT))
        if (not ckpt_is_null) & (ckpt_off == 0):
            c_base = State + ckpt_slot * STRIDE_S_SLOT + v_head.to(tl.int64) * STRIDE_S_H
            tl.store(
                c_base + offs_v[None, :].to(tl.int64) * STRIDE_S_V + offs_k[:, None], h
            )
        if (not ckpt_is_null) & (ckpt_off > 0):
            ckpt_abs = seq_start + ckpt_off

    if seq_end > seq_start:
        a_log_h = tl.load(A_log + v_head).to(tl.float32)
        neg_exp_a_log2 = -tl.math.exp(a_log_h) * 1.4426950408889634
        dt_bias_h = tl.load(Dt_bias + v_head).to(tl.float32)

        eye = (offs_c[:, None] == offs_c[None, :]).to(tl.float32)
        tril_strict = offs_c[:, None] > offs_c[None, :]
        tril_causal = offs_c[:, None] >= offs_c[None, :]

        q_head_off = k_head.to(tl.int64) * STRIDE_Q_H
        k_head_off = k_head.to(tl.int64) * STRIDE_K_H
        v_head_off = v_head.to(tl.int64) * STRIDE_V_H
        a_head_off = v_head.to(tl.int64) * STRIDE_A_H
        b_head_off = v_head.to(tl.int64) * STRIDE_B_H

        t0 = seq_start
        while t0 < seq_end:
            step_end = tl.minimum(t0 + BC, seq_end)
            if CHECKPOINT_EXPORT:
                if (ckpt_abs > t0) & (ckpt_abs < step_end):
                    step_end = ckpt_abs

            t = t0 + offs_c.to(tl.int64)
            t_mask = t < step_end

            q_raw = tl.load(
                Q + t[:, None] * STRIDE_Q_T + q_head_off + offs_k[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            k_raw = tl.load(
                K + t[:, None] * STRIDE_K_T + k_head_off + offs_k[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            if QK_L2NORM:
                q_n = tl.where(
                    t_mask[:, None],
                    q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) + eps)[:, None],
                    0.0,
                )
                k_n = tl.where(
                    t_mask[:, None],
                    k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) + eps)[:, None],
                    0.0,
                )
            else:
                q_n = q_raw
                k_n = k_raw

            a_val = tl.load(
                A + t * STRIDE_A_T + a_head_off, mask=t_mask, other=0.0
            ).to(tl.float32)
            b_val = tl.load(
                B + t * STRIDE_B_T + b_head_off, mask=t_mask, other=0.0
            ).to(tl.float32)
            x_sp = a_val + dt_bias_h
            sp = tl.where(
                x_sp > 20.0,
                x_sp,
                tl.math.log(1.0 + tl.math.exp2(x_sp * 1.4426950408889634)),
            )
            g2 = tl.where(t_mask, neg_exp_a_log2 * sp, 0.0)
            beta = tl.where(t_mask, tl.sigmoid(b_val).to(tl.bfloat16).to(tl.float32), 0.0)

            g_cum2 = tl.cumsum(g2, axis=0)
            g_last2 = tl.sum(g2, axis=0)

            v = tl.load(
                V + t[:, None] * STRIDE_V_T + v_head_off + offs_v[None, :],
                mask=t_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)

            g_diff2 = tl.where(tril_causal, g_cum2[:, None] - g_cum2[None, :], -1e30)
            pair_decay = tl.where(tril_causal, tl.math.exp2(g_diff2), 0.0)

            k_bf16 = k_n.to(tl.bfloat16)
            q_bf16 = q_n.to(tl.bfloat16)
            kk = tl.dot(k_bf16, tl.trans(k_bf16), out_dtype=tl.float32)
            L = tl.where(tril_strict, kk * (beta[:, None] * pair_decay), 0.0)

            # Exact FP32 Neumann inversion for strictly lower-triangular 16x16 L:
            # (I + L)^{-1} = (I - L)(I + L^2)(I + L^4)(I + L^8).
            M = -L
            inv = eye - L
            P = tl.dot(M, M, input_precision="ieee")
            inv = inv + tl.dot(inv, P, input_precision="ieee")
            P = tl.dot(P, P, input_precision="ieee")
            inv = inv + tl.dot(inv, P, input_precision="ieee")
            P = tl.dot(P, P, input_precision="ieee")
            inv = inv + tl.dot(inv, P, input_precision="ieee")

            inv_bf16 = inv.to(tl.bfloat16)
            u = tl.dot(inv_bf16, (v * beta[:, None]).to(tl.bfloat16), out_dtype=tl.float32)
            exp_gc = tl.math.exp2(g_cum2)
            w = tl.dot(
                inv_bf16,
                (k_n * (beta * exp_gc)[:, None]).to(tl.bfloat16),
                out_dtype=tl.float32,
            )

            h_bf16 = h.to(tl.bfloat16)
            v_new = u - tl.dot(w.to(tl.bfloat16), h_bf16, out_dtype=tl.float32)
            v_new_bf16 = v_new.to(tl.bfloat16)

            q_g = (q_n * exp_gc[:, None]).to(tl.bfloat16)
            o_inter = tl.dot(q_g, h_bf16, out_dtype=tl.float32)
            qk = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32)
            o_intra = tl.dot(
                tl.where(tril_causal, qk * pair_decay, 0.0).to(tl.bfloat16),
                v_new_bf16,
                out_dtype=tl.float32,
            )
            o = ((o_inter + o_intra) * scale).to(tl.bfloat16)
            tl.store(
                Out + t[:, None] * STRIDE_O_T + o_head_off + offs_v[None, :],
                o,
                mask=t_mask[:, None],
                eviction_policy="evict_first",
            )

            k_suffix = tl.where(
                t_mask[:, None],
                k_n * tl.math.exp2(g_last2 - g_cum2)[:, None],
                0.0,
            ).to(tl.bfloat16)
            h = h * tl.math.exp2(g_last2) + tl.dot(
                tl.trans(k_suffix), v_new_bf16, out_dtype=tl.float32
            )

            t0 = step_end
            if CHECKPOINT_EXPORT:
                if (not ckpt_is_null) & (ckpt_off > 0) & (t0 == ckpt_abs):
                    c_base = (
                        State
                        + ckpt_slot * STRIDE_S_SLOT
                        + v_head.to(tl.int64) * STRIDE_S_H
                    )
                    tl.store(
                        c_base
                        + offs_v[None, :].to(tl.int64) * STRIDE_S_V
                        + offs_k[:, None],
                        h,
                    )

    if not final_is_null:
        f_base = State + final_slot * STRIDE_S_SLOT + v_head.to(tl.int64) * STRIDE_S_H
        tl.store(f_base + offs_v[None, :].to(tl.int64) * STRIDE_S_V + offs_k[:, None], h)


def supports_triton_chunk(caps, device, *, override=None) -> bool:
    """Return True when the persistent Triton chunk kernel should handle GDN prefill."""
    if override is not None or not caps.is_gdn:
        return False
    if caps.intermediate_dtype != torch.bfloat16 or caps.recurrence_policy == "sequential_k1":
        return False
    if caps.head_dim != 128 or caps.value_heads != 3 * caps.key_heads:
        return False
    if caps.max_tokens < 2048:
        return False
    if device is None:
        return False
    identity = getattr(device, "identity", device)
    capability = getattr(identity, "compute_capability", None)
    sm_count = getattr(identity, "sm_count", None)
    if capability is None or sm_count is None:
        return False
    return int(capability[0]) == 12 and int(sm_count) <= 64


def warmup_triton_chunk(caps, *, a_log_dtype, dt_bias_dtype, state_indices_dtype, ordinal):
    """Compile and cache the Triton chunk kernel for the prepared GDN geometry."""
    grid = (caps.value_heads * (caps.head_dim // _BV), caps.max_seqs)
    with torch.cuda.device(ordinal):
        compiled = _gdn_triton_chunk_kernel.warmup(
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            a_log_dtype,
            dt_bias_dtype,
            torch.float32,
            torch.int32,
            state_indices_dtype,
            state_indices_dtype,
            state_indices_dtype,
            torch.int32,
            torch.int32,
            torch.int32,
            torch.bfloat16,
            0.08838834764831845,
            1e-6,
            int(caps.max_tokens),
            int(caps.max_seqs),
            int(caps.key_heads * caps.head_dim),
            int(caps.head_dim),
            int(caps.key_heads * caps.head_dim),
            int(caps.head_dim),
            int(caps.value_heads * caps.head_dim),
            int(caps.head_dim),
            int(caps.value_heads),
            1,
            int(caps.value_heads),
            1,
            int(caps.value_heads * caps.head_dim * caps.head_dim),
            int(caps.head_dim * caps.head_dim),
            int(caps.head_dim),
            int(caps.value_heads * caps.head_dim),
            int(caps.head_dim),
            1,
            V_HEADS=caps.value_heads,
            HEAD_RATIO=caps.value_heads // caps.key_heads,
            DK=caps.head_dim,
            DV=caps.head_dim,
            BC=_BC,
            BV=_BV,
            QK_L2NORM=bool(caps.qk_l2norm),
            CHECKPOINT_EXPORT=bool(caps.checkpoint_export),
            HAS_NULL=caps.null_state_index is not None,
            NULL_SLOT=0 if caps.null_state_index is None else int(caps.null_state_index),
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
            grid=grid,
        )
    return (compiled,)


def run_triton_chunk(binding, *, scale: float, eps: float) -> None:
    """Launch the zero-workspace persistent Triton chunk kernel."""
    caps = binding._state.caps
    grid = (caps.value_heads * (caps.head_dim // _BV), binding.seq_capacity)
    _gdn_triton_chunk_kernel[grid](
        binding.q,
        binding.k,
        binding.v,
        binding.raw_g,
        binding.raw_beta,
        binding.A_log,
        binding.dt_bias,
        binding.recurrent_state,
        binding.cu_seqlens,
        binding.initial_state_indices,
        binding.final_state_indices,
        binding.checkpoint_state_indices,
        binding.checkpoint_offsets,
        binding.num_seqs,
        binding.num_tokens,
        binding.output,
        float(scale),
        float(eps),
        int(binding.token_capacity),
        int(binding.seq_capacity),
        binding.q.stride(0),
        binding.q.stride(1),
        binding.k.stride(0),
        binding.k.stride(1),
        binding.v.stride(0),
        binding.v.stride(1),
        binding.raw_g.stride(0),
        binding.raw_g.stride(1),
        binding.raw_beta.stride(0),
        binding.raw_beta.stride(1),
        binding.recurrent_state.stride(0),
        binding.recurrent_state.stride(1),
        binding.recurrent_state.stride(2),
        binding.output.stride(0),
        binding.output.stride(1),
        binding.final_state_indices.stride(0),
        V_HEADS=caps.value_heads,
        HEAD_RATIO=caps.value_heads // caps.key_heads,
        DK=caps.head_dim,
        DV=caps.head_dim,
        BC=_BC,
        BV=_BV,
        QK_L2NORM=bool(caps.qk_l2norm),
        CHECKPOINT_EXPORT=bool(caps.checkpoint_export),
        HAS_NULL=caps.null_state_index is not None,
        NULL_SLOT=0 if caps.null_state_index is None else int(caps.null_state_index),
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
