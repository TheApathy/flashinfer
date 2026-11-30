"""Indexed sparse paged causal GQA for Qwen3.8 Flash Next.

This private stage reads BF16 or globally scaled FP8 E4M3 main-cache K/V at
caller-selected logical token positions. It never writes either cache. Small
batches use split CuTe kernels to expose enough parallel work. Large prefill
batches use the direct selected-position entry of the paged CuTe engine. Every
unsupported geometry, layout, or device fails closed.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    program_keys,
    record_program,
)

from ._sparse_gqa_cute_config import (
    split_row_limit,
    _is_page_token_head_layout,
    is_candidate as _cute_is_candidate,
    is_qwen_geometry as _is_qwen_geometry,
)


_FP8_TRITON_DIRECT_MIN_ROWS = 512


@triton.jit
def _qsa_fp8_dense_prefix_4q_kernel(
    Q,
    K,
    V,
    K_descale,
    V_descale,
    BlockTable,
    ReqIds,
    QueryPos,
    Out,
    softmax_scale,
    num_cache_pages,
    table_batch,
    table_width,
    STRIDE_Q_ROW,
    STRIDE_Q_H: tl.constexpr,
    STRIDE_K_P,
    STRIDE_K_T,
    STRIDE_K_H,
    STRIDE_V_P,
    STRIDE_V_T,
    STRIDE_V_H,
    STRIDE_BT_B,
    STRIDE_OUT_ROW,
    STRIDE_OUT_H: tl.constexpr,
    SHARED_KV_STRIDES: tl.constexpr,
    HAS_DESCALE: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    PAGE_MASK: tl.constexpr,
    HEADS_PER_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_N: tl.constexpr,
    DENSE_PREFIX_LIMIT: tl.constexpr,
):
    r0 = tl.program_id(0).to(tl.int64) * 4
    kv_h = tl.program_id(1).to(tl.int64)
    req0 = tl.load(ReqIds + r0).to(tl.int64)
    req1 = tl.load(ReqIds + r0 + 1).to(tl.int64)
    req2 = tl.load(ReqIds + r0 + 2).to(tl.int64)
    req3 = tl.load(ReqIds + r0 + 3).to(tl.int64)
    qp0 = tl.load(QueryPos + r0).to(tl.int64)
    qp1 = tl.load(QueryPos + r0 + 1).to(tl.int64)
    qp2 = tl.load(QueryPos + r0 + 2).to(tl.int64)
    qp3 = tl.load(QueryPos + r0 + 3).to(tl.int64)
    ok = (
        (req0 >= 0)
        & (req0 < table_batch)
        & (req1 == req0)
        & (req2 == req0)
        & (req3 == req0)
        & (qp0 >= 0)
        & (qp0 < DENSE_PREFIX_LIMIT)
        & (qp1 >= 0)
        & (qp1 < DENSE_PREFIX_LIMIT)
        & (qp2 >= 0)
        & (qp2 < DENSE_PREFIX_LIMIT)
        & (qp3 >= 0)
        & (qp3 < DENSE_PREFIX_LIMIT)
    )
    if not ok:
        return

    k_scale = tl.load(K_descale) if HAS_DESCALE else 1.0
    v_scale = tl.load(V_descale) if HAS_DESCALE else 1.0
    offs_m = tl.arange(0, 32)
    r_local = (offs_m // 8).to(tl.int64)
    h_local = (offs_m % 8).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, TILE_N)

    q_ptrs = (
        Q
        + (r0 + r_local)[:, None] * STRIDE_Q_ROW
        + (kv_h * HEADS_PER_KV + h_local)[:, None] * STRIDE_Q_H
        + offs_d[None, :]
    )
    q_f32 = tl.load(q_ptrs).to(tl.float32)
    q_max = tl.max(tl.abs(q_f32), axis=1)
    q_scale = tl.maximum(q_max, 1e-6) * (1.0 / 256.0)
    q_fp8 = (q_f32 / q_scale[:, None]).to(tl.float8e4nv)
    qk_scale = q_scale * (softmax_scale * k_scale * 1.4426950408889634)

    q_pos_m = tl.where(
        r_local == 0,
        qp0,
        tl.where(r_local == 1, qp1, tl.where(r_local == 2, qp2, qp3)),
    )
    q_pos_max = tl.maximum(tl.maximum(qp0, qp1), tl.maximum(qp2, qp3))

    m_i = tl.full((32,), -1.0e20, dtype=tl.float32)
    l_i = tl.zeros((32,), dtype=tl.float32)
    acc = tl.zeros((32, HEAD_DIM), dtype=tl.float32)

    bt_row = BlockTable + req0 * STRIDE_BT_B
    k_h_off = kv_h * STRIDE_K_H
    v_h_off = kv_h * STRIDE_V_H
    n_iters = (q_pos_max + TILE_N) // TILE_N
    for ti in range(0, n_iters):
        pos = ti * TILE_N + offs_n
        in_range = pos <= q_pos_max
        page_idx = pos >> PAGE_SHIFT
        tok_in_page = pos & PAGE_MASK
        in_table = in_range & (page_idx < table_width)
        phys_page = tl.load(
            bt_row + tl.where(in_table, page_idx, 0), mask=in_table, other=-1
        ).to(tl.int64)
        kv_valid = in_table & (phys_page >= 0) & (phys_page < num_cache_pages)
        safe_phys = tl.where(kv_valid, phys_page, 0)
        safe_tok = tl.where(kv_valid, tok_in_page, 0)
        k_base = safe_phys * STRIDE_K_P + safe_tok * STRIDE_K_T + k_h_off
        k = tl.load(
            K + k_base[:, None] + offs_d[None, :],
            mask=kv_valid[:, None],
            other=0.0,
        )
        if SHARED_KV_STRIDES:
            v_base = k_base
        else:
            v_base = safe_phys * STRIDE_V_P + safe_tok * STRIDE_V_T + v_h_off
        v = tl.load(
            V + v_base[:, None] + offs_d[None, :],
            mask=kv_valid[:, None],
            other=0.0,
        )
        s = tl.dot(q_fp8, tl.trans(k), out_dtype=tl.float32) * qk_scale[:, None]
        causal = kv_valid[None, :] & (pos[None, :] <= q_pos_m[:, None])
        s = tl.where(causal, s, -1.0e20)
        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.where(causal, tl.math.exp2(s - m_ij[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        p_fp8 = (p * 256.0).to(tl.float8e4nv)
        acc = tl.dot(p_fp8, v, acc, out_dtype=tl.float32)
        m_i = m_ij

    inv_l = tl.where(
        l_i > 0.0, (v_scale * (1.0 / 256.0)) / tl.maximum(l_i, 1.0e-20), 0.0
    )
    out = (acc * inv_l[:, None]).to(tl.bfloat16)
    o_ptrs = (
        Out
        + (r0 + r_local)[:, None] * STRIDE_OUT_ROW
        + (kv_h * HEADS_PER_KV + h_local)[:, None] * STRIDE_OUT_H
        + offs_d[None, :]
    )
    tl.store(o_ptrs, out)


@triton.jit
def _qsa_fp8_direct_triton_kernel(
    Q,
    K,
    V,
    K_descale,
    V_descale,
    BlockTable,
    ReqIds,
    SelPos,
    QueryPos,
    Out,
    Gate,
    BlockMode,
    softmax_scale,
    num_cache_pages,
    table_batch,
    table_width,
    total_rows,
    STRIDE_Q_ROW,
    STRIDE_Q_H: tl.constexpr,
    STRIDE_K_P,
    STRIDE_K_T,
    STRIDE_K_H,
    STRIDE_V_P,
    STRIDE_V_T,
    STRIDE_V_H,
    STRIDE_BT_B,
    STRIDE_OUT_ROW,
    STRIDE_OUT_H: tl.constexpr,
    STRIDE_GATE_ROW,
    SHARED_KV_STRIDES: tl.constexpr,
    HAS_DESCALE: tl.constexpr,
    HAS_GATE: tl.constexpr,
    SEL_GROUPS: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    PAGE_MASK: tl.constexpr,
    HEADS_PER_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SEL_WIDTH: tl.constexpr,
    TILE_N: tl.constexpr,
    DENSE_PREFIX_LIMIT: tl.constexpr,
    SKIP_4Q_PREFIX: tl.constexpr,
    SKIP_4Q_MODE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    if SKIP_4Q_MODE:
        if row < (total_rows // 4) * 4:
            if tl.load(BlockMode + (row >> 2)) != 0:
                return
    if SKIP_4Q_PREFIX:
        r0 = (row // 4) * 4
        if r0 + 3 < total_rows:
            req0 = tl.load(ReqIds + r0).to(tl.int64)
            qp0 = tl.load(QueryPos + r0).to(tl.int64)
            if (req0 >= 0) & (req0 < table_batch) & (qp0 >= 0) & (qp0 < DENSE_PREFIX_LIMIT):
                req1 = tl.load(ReqIds + r0 + 1).to(tl.int64)
                req2 = tl.load(ReqIds + r0 + 2).to(tl.int64)
                req3 = tl.load(ReqIds + r0 + 3).to(tl.int64)
                qp1 = tl.load(QueryPos + r0 + 1).to(tl.int64)
                qp2 = tl.load(QueryPos + r0 + 2).to(tl.int64)
                qp3 = tl.load(QueryPos + r0 + 3).to(tl.int64)
                if (
                    (req1 == req0)
                    & (req2 == req0)
                    & (req3 == req0)
                    & (qp1 >= 0)
                    & (qp1 < DENSE_PREFIX_LIMIT)
                    & (qp2 >= 0)
                    & (qp2 < DENSE_PREFIX_LIMIT)
                    & (qp3 >= 0)
                    & (qp3 < DENSE_PREFIX_LIMIT)
                ):
                    return
    req = tl.load(ReqIds + row).to(tl.int64)
    offs_m = tl.arange(0, 16)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < HEADS_PER_KV
    if (req < 0) | (req >= table_batch):
        o_ptrs = (
            Out
            + row * STRIDE_OUT_ROW
            + (kv_h * HEADS_PER_KV + offs_m)[:, None] * STRIDE_OUT_H
            + offs_d[None, :]
        )
        tl.store(
            o_ptrs,
            tl.zeros((16, HEAD_DIM), dtype=tl.bfloat16),
            mask=m_mask[:, None],
        )
        return

    k_scale = tl.load(K_descale) if HAS_DESCALE else 1.0
    v_scale = tl.load(V_descale) if HAS_DESCALE else 1.0
    offs_n = tl.arange(0, TILE_N)

    q_ptrs = (
        Q
        + row * STRIDE_Q_ROW
        + (kv_h * HEADS_PER_KV + offs_m)[:, None] * STRIDE_Q_H
        + offs_d[None, :]
    )
    q_bf16 = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
    q_f32 = q_bf16.to(tl.float32)
    q_max = tl.max(tl.abs(q_f32), axis=1)
    q_scale = tl.maximum(q_max, 1e-6) * (1.0 / 256.0)
    q_fp8 = (q_f32 / q_scale[:, None]).to(tl.float8e4nv)
    qk_scale = q_scale * (softmax_scale * k_scale * 1.4426950408889634)

    m_i = tl.full((16,), -1.0e20, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, HEAD_DIM), dtype=tl.float32)

    sel_row_idx = row * SEL_GROUPS + (kv_h if SEL_GROUPS > 1 else 0)
    sel_row = SelPos + sel_row_idx * SEL_WIDTH
    bt_row = BlockTable + req * STRIDE_BT_B
    q_pos = tl.load(QueryPos + row).to(tl.int64)
    k_h_off = kv_h * STRIDE_K_H
    v_h_off = kv_h * STRIDE_V_H
    if DENSE_PREFIX_LIMIT > 0 and q_pos < DENSE_PREFIX_LIMIT:
        n_iters = (q_pos + TILE_N) // TILE_N
        for ti in range(0, n_iters):
            pos = ti * TILE_N + offs_n
            valid = (pos >= 0) & (pos <= q_pos)
            safe_pos = tl.where(valid, pos, 0)
            page_idx = safe_pos >> PAGE_SHIFT
            tok_in_page = safe_pos & PAGE_MASK
            in_table = valid & (page_idx < table_width)
            safe_page_idx = tl.where(in_table, page_idx, 0)
            phys_page = tl.load(
                bt_row + safe_page_idx, mask=in_table, other=-1
            ).to(tl.int64)
            valid = in_table & (phys_page >= 0) & (phys_page < num_cache_pages)
            safe_phys = tl.where(valid, phys_page, 0)
            safe_tok = tl.where(valid, tok_in_page, 0)
            k_base = safe_phys * STRIDE_K_P + safe_tok * STRIDE_K_T + k_h_off
            k = tl.load(
                K + k_base[:, None] + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            if SHARED_KV_STRIDES:
                v_base = k_base
            else:
                v_base = safe_phys * STRIDE_V_P + safe_tok * STRIDE_V_T + v_h_off
            v = tl.load(
                V + v_base[:, None] + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            s = tl.dot(q_fp8, tl.trans(k), out_dtype=tl.float32) * qk_scale[:, None]
            s = tl.where(valid[None, :], s, -1.0e20)
            m_ij = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.where(valid[None, :], tl.math.exp2(s - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            p_fp8 = (p * 256.0).to(tl.float8e4nv)
            acc = tl.dot(p_fp8, v, acc, out_dtype=tl.float32)
            m_i = m_ij
    else:
        for t in range(0, SEL_WIDTH, TILE_N):
            pos = tl.load(
                sel_row + t + offs_n,
                mask=(t + offs_n) < SEL_WIDTH,
                other=-1,
                eviction_policy="evict_first",
            ).to(tl.int64)
            valid = (pos >= 0) & (pos <= q_pos)
            safe_pos = tl.where(valid, pos, 0)
            page_idx = safe_pos >> PAGE_SHIFT
            tok_in_page = safe_pos & PAGE_MASK
            in_table = valid & (page_idx < table_width)
            safe_page_idx = tl.where(in_table, page_idx, 0)
            phys_page = tl.load(
                bt_row + safe_page_idx, mask=in_table, other=-1
            ).to(tl.int64)
            valid = in_table & (phys_page >= 0) & (phys_page < num_cache_pages)
            safe_phys = tl.where(valid, phys_page, 0)
            safe_tok = tl.where(valid, tok_in_page, 0)
            k_base = safe_phys * STRIDE_K_P + safe_tok * STRIDE_K_T + k_h_off
            k = tl.load(
                K + k_base[:, None] + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            if SHARED_KV_STRIDES:
                v_base = k_base
            else:
                v_base = safe_phys * STRIDE_V_P + safe_tok * STRIDE_V_T + v_h_off
            v = tl.load(
                V + v_base[:, None] + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            s = tl.dot(q_fp8, tl.trans(k), out_dtype=tl.float32) * qk_scale[:, None]
            s = tl.where(valid[None, :], s, -1.0e20)
            m_ij = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.where(valid[None, :], tl.math.exp2(s - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            p_fp8 = (p * 256.0).to(tl.float8e4nv)
            acc = tl.dot(p_fp8, v, acc, out_dtype=tl.float32)
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, (v_scale * (1.0 / 256.0)) / tl.maximum(l_i, 1.0e-20), 0.0)
    out = (acc * inv_l[:, None]).to(tl.bfloat16)
    if HAS_GATE:
        g_ptrs = Gate + row * STRIDE_GATE_ROW + (kv_h * HEADS_PER_KV + offs_m)
        g_logit = tl.load(g_ptrs, mask=m_mask, other=0.0).to(tl.float32)
        g_scale = tl.sigmoid(g_logit).to(tl.bfloat16)
        out = (out.to(tl.float32) * g_scale[:, None].to(tl.float32)).to(tl.bfloat16)
    o_ptrs = (
        Out
        + row * STRIDE_OUT_ROW
        + (kv_h * HEADS_PER_KV + offs_m)[:, None] * STRIDE_OUT_H
        + offs_d[None, :]
    )
    tl.store(o_ptrs, out, mask=m_mask[:, None])


def _can_use_fp8_triton_direct(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    selected_positions: torch.Tensor,
    output_lse: torch.Tensor | None,
    rows: int,
) -> bool:
    if (
        output_lse is not None
        or rows < _FP8_TRITON_DIRECT_MIN_ROWS
        or query.dtype != torch.bfloat16
        or key_cache.dtype != torch.float8_e4m3fn
        or value_cache.dtype != torch.float8_e4m3fn
        or int(query.shape[2]) != 256
        or not query.is_cuda
    ):
        return False
    q_heads = int(query.shape[1])
    kv_heads = int(key_cache.shape[2])
    if q_heads <= 0 or kv_heads <= 0 or q_heads % kv_heads != 0:
        return False
    if q_heads // kv_heads > 16:
        return False
    page_size = int(key_cache.shape[1])
    if page_size <= 0 or (page_size & (page_size - 1)) != 0:
        return False
    if selected_positions.ndim not in (2, 3):
        return False
    if selected_positions.ndim == 3 and int(selected_positions.shape[1]) not in (1, kv_heads):
        return False
    return torch.cuda.get_device_capability(query.device) in ((12, 0), (12, 1))


def _launch_fp8_triton_direct(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    softmax_scale: float,
    rows: int,
    dense_prefix_limit: int = 0,
    topk_group_ids: torch.Tensor | None = None,
    union_workspace: torch.Tensor | None = None,
    out_nvfp4_val: torch.Tensor | None = None,
    out_nvfp4_scale: torch.Tensor | None = None,
    out_nvfp4_gscale: torch.Tensor | None = None,
    skip_fallback: bool = False,
    _prepared: dict[str, object] | None = None,
) -> None:
    kv_heads = int(key_cache.shape[2])
    heads_per_kv = int(query.shape[1]) // kv_heads
    page_size = int(key_cache.shape[1])
    page_shift = page_size.bit_length() - 1
    page_mask = page_size - 1
    sel_width = int(selected_positions.shape[-1])
    sel_groups = int(selected_positions.shape[1]) if selected_positions.ndim == 3 else 1
    shared_kv = tuple(key_cache.stride()) == tuple(value_cache.stride())
    has_descale = k_descale is not None and v_descale is not None
    has_gate = output_gate is not None
    gate_tensor = output_gate if has_gate else query
    gate_stride = int(output_gate.stride(0)) if has_gate else 0
    k_desc = k_descale if has_descale else query
    v_desc = v_descale if has_descale else query
    prefix_limit = int(dense_prefix_limit)
    use_cute_4q = False
    if (
        topk_group_ids is not None
        and union_workspace is not None
        and rows >= 256
        and shared_kv
        and sel_groups == 1
        and page_size >= 4
        and int(key_cache.stride(0)) % 256 == 0
        and int(key_cache.stride(1)) % 256 == 0
    ):
        from ._sparse_gqa_fp8_cute import launch_fp8_cute_4q, union_workspace_bytes

        needed = union_workspace_bytes(rows // 4, int(topk_group_ids.shape[1]) * 4 + 8)
        if union_workspace.nbytes >= needed:
            use_cute_4q = True
    if use_cute_4q:
        from ._sparse_gqa_fp8_cute import launch_fp8_cute_4q

        attn_key = "fp8_4q_attn_gate_nvfp4" if out_nvfp4_val is not None else "fp8_4q_attn"
        block_mode = launch_fp8_cute_4q(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            k_descale=k_descale,
            v_descale=v_descale,
            block_table=block_table,
            request_ids=request_ids,
            query_positions=query_positions,
            topk_group_ids=topk_group_ids,
            union_workspace=union_workspace,
            output=output,
            softmax_scale=softmax_scale,
            rows=rows,
            dense_prefix_limit=prefix_limit,
            output_gate=output_gate,
            out_nvfp4_val=out_nvfp4_val,
            out_nvfp4_scale=out_nvfp4_scale,
            out_nvfp4_gscale=out_nvfp4_gscale,
            prepared_union=None if _prepared is None else _prepared.get("fp8_4q_union"),
            prepared_attn=None if _prepared is None else _prepared.get(attn_key),
        )
        if skip_fallback or out_nvfp4_val is not None:
            return
        with torch.cuda.device(query.device):
            _qsa_fp8_direct_triton_kernel[(rows, kv_heads)](
                query,
                key_cache,
                value_cache,
                k_desc,
                v_desc,
                block_table,
                request_ids,
                selected_positions,
                query_positions,
                output,
                gate_tensor,
                block_mode,
                float(softmax_scale),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                int(rows),
                int(query.stride(0)),
                int(query.stride(1)),
                int(key_cache.stride(0)),
                int(key_cache.stride(1)),
                int(key_cache.stride(2)),
                int(value_cache.stride(0)),
                int(value_cache.stride(1)),
                int(value_cache.stride(2)),
                int(block_table.stride(0)),
                int(output.stride(0)),
                int(output.stride(1)),
                gate_stride,
                SHARED_KV_STRIDES=shared_kv,
                HAS_DESCALE=has_descale,
                HAS_GATE=has_gate,
                SEL_GROUPS=sel_groups,
                PAGE_SHIFT=page_shift,
                PAGE_MASK=page_mask,
                HEADS_PER_KV=heads_per_kv,
                HEAD_DIM=256,
                SEL_WIDTH=sel_width,
                TILE_N=64,
                DENSE_PREFIX_LIMIT=prefix_limit,
                SKIP_4Q_PREFIX=False,
                SKIP_4Q_MODE=True,
                num_warps=2,
                num_stages=1,
            )
        return
    use_4q_prefix = prefix_limit > 0 and heads_per_kv == 8 and not has_gate and rows >= 4
    with torch.cuda.device(query.device):
        if use_4q_prefix:
            _qsa_fp8_dense_prefix_4q_kernel[(rows // 4, kv_heads)](
                query,
                key_cache,
                value_cache,
                k_desc,
                v_desc,
                block_table,
                request_ids,
                query_positions,
                output,
                float(softmax_scale),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                int(query.stride(0)),
                int(query.stride(1)),
                int(key_cache.stride(0)),
                int(key_cache.stride(1)),
                int(key_cache.stride(2)),
                int(value_cache.stride(0)),
                int(value_cache.stride(1)),
                int(value_cache.stride(2)),
                int(block_table.stride(0)),
                int(output.stride(0)),
                int(output.stride(1)),
                SHARED_KV_STRIDES=shared_kv,
                HAS_DESCALE=has_descale,
                PAGE_SHIFT=page_shift,
                PAGE_MASK=page_mask,
                HEADS_PER_KV=heads_per_kv,
                HEAD_DIM=256,
                TILE_N=64,
                DENSE_PREFIX_LIMIT=prefix_limit,
                num_warps=4,
                num_stages=1,
            )
        _qsa_fp8_direct_triton_kernel[(rows, kv_heads)](
            query,
            key_cache,
            value_cache,
            k_desc,
            v_desc,
            block_table,
            request_ids,
            selected_positions,
            query_positions,
            output,
            gate_tensor,
            selected_positions,
            float(softmax_scale),
            int(key_cache.shape[0]),
            int(block_table.shape[0]),
            int(block_table.shape[1]),
            int(rows),
            int(query.stride(0)),
            int(query.stride(1)),
            int(key_cache.stride(0)),
            int(key_cache.stride(1)),
            int(key_cache.stride(2)),
            int(value_cache.stride(0)),
            int(value_cache.stride(1)),
            int(value_cache.stride(2)),
            int(block_table.stride(0)),
            int(output.stride(0)),
            int(output.stride(1)),
            gate_stride,
            SHARED_KV_STRIDES=shared_kv,
            HAS_DESCALE=has_descale,
            HAS_GATE=has_gate,
            SEL_GROUPS=sel_groups,
            PAGE_SHIFT=page_shift,
            PAGE_MASK=page_mask,
            HEADS_PER_KV=heads_per_kv,
            HEAD_DIM=256,
            SEL_WIDTH=sel_width,
            TILE_N=64,
            DENSE_PREFIX_LIMIT=prefix_limit,
            SKIP_4Q_PREFIX=use_4q_prefix,
            SKIP_4Q_MODE=False,
            num_warps=2,
            num_stages=1,
        )


def _require_unit_inner_stride(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim == 0 or int(tensor.stride(-1)) != 1:
        raise ValueError(f"{name} must have unit inner stride")


def _validate_launch(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None,
    partial_output: torch.Tensor | None,
    partial_lse: torch.Tensor | None,
    softmax_scale: float,
    block_n: int,
    splits: int,
    output_gate: torch.Tensor | None = None,
    elementwise_gate: bool = False,
) -> tuple[int, int, int]:
    if not query.is_cuda:
        raise ValueError("QSA sparse GQA requires CUDA tensors")
    device = query.device
    from ..paged._selected_forward import _output_gate_stride

    if query.ndim != 3:
        raise ValueError("query must have shape [rows, q_heads, head_dim]")
    rows, q_heads, head_dim = map(int, query.shape)
    if elementwise_gate and output_gate is not None:
        if (
            output_gate.ndim != 2
            or tuple(output_gate.shape) != (rows, q_heads * head_dim)
            or output_gate.dtype != torch.bfloat16
            or output_gate.device != device
            or int(output_gate.stride(1)) != 1
        ):
            raise ValueError(
                "elementwise output_gate must be BF16 [rows, q_heads * head_dim] with unit inner stride"
            )
    else:
        _output_gate_stride(output_gate, query)
    if rows <= 0:
        raise ValueError("query must contain at least one active row")
    if query.dtype != torch.bfloat16:
        raise TypeError(f"query must be torch.bfloat16, got {query.dtype}")
    if head_dim not in (192, 256):
        raise ValueError("head_dim must be 192 or 256")
    _require_unit_inner_stride(query, "query")

    if key_cache.ndim != 4:
        raise ValueError("key_cache must have shape [pages, page, kv_heads, dim]")
    pages, page_size, kv_heads, cache_dim = map(int, key_cache.shape)
    if pages <= 0 or page_size <= 0 or kv_heads <= 0:
        raise ValueError("key_cache dimensions must be positive")
    if cache_dim != head_dim:
        raise ValueError("key_cache head dimension must match query")
    if q_heads % kv_heads:
        raise ValueError("q_heads must be divisible by kv_heads")
    if key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError("key_cache must be BF16 or FP8 E4M3FN")
    if value_cache.shape != key_cache.shape or value_cache.dtype != key_cache.dtype:
        raise ValueError("value_cache must match the key_cache shape and dtype")
    _require_unit_inner_stride(key_cache, "key_cache")
    _require_unit_inner_stride(value_cache, "value_cache")
    if key_cache.dtype == torch.float8_e4m3fn:
        if k_descale is None or v_descale is None:
            raise ValueError("FP8 QSA caches require k_descale and v_descale")
        for descale, name in ((k_descale, "k_descale"), (v_descale, "v_descale")):
            if (
                descale.device != device
                or descale.dtype != torch.float32
                or descale.numel() != 1
                or not descale.is_contiguous()
            ):
                raise ValueError(f"{name} must be one contiguous CUDA float32 value")

    tensors = (
        block_table,
        request_ids,
        selected_positions,
        query_positions,
        output,
        key_cache,
        value_cache,
    )
    if output_lse is not None:
        tensors += (output_lse,)
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("all QSA sparse GQA tensors must share one device")
    if block_table.ndim != 2 or block_table.dtype != torch.int32:
        raise TypeError("block_table must be rank-2 torch.int32")
    if not block_table.is_contiguous():
        raise ValueError("block_table must be contiguous")
    if request_ids.shape != (rows,) or request_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError("request_ids must be contiguous int32/int64 shape [rows]")
    if not request_ids.is_contiguous():
        raise ValueError("request_ids must be contiguous")
    if query_positions.shape != (rows,) or query_positions.dtype != torch.int64:
        raise TypeError("query_positions must be contiguous int64 shape [rows]")
    if not query_positions.is_contiguous():
        raise ValueError("query_positions must be contiguous")
    if (
        selected_positions.ndim not in (2, 3)
        or int(selected_positions.shape[0]) < rows
        or int(selected_positions.shape[-1]) <= 0
        or selected_positions.dtype != torch.int32
    ):
        raise TypeError(
            "selected_positions must be int32 [rows, width] or [rows, kv_heads, width]"
        )
    if selected_positions.ndim == 3 and selected_positions.shape[1] != kv_heads:
        raise ValueError("selection groups must match KV heads")
    if not selected_positions.is_contiguous():
        raise ValueError("selected_positions must be contiguous")
    if (
        output.ndim != 3
        or int(output.shape[0]) < rows
        or tuple(output.shape[1:]) != (q_heads, head_dim)
        or output.dtype != torch.bfloat16
    ):
        raise ValueError("output must be BF16 [capacity_rows, q_heads, head_dim]")
    _require_unit_inner_stride(output, "output")
    if output_lse is not None and (
        output_lse.ndim != 2
        or int(output_lse.shape[0]) < rows
        or int(output_lse.shape[1]) != q_heads
        or output_lse.dtype != torch.float32
        or not output_lse.is_contiguous()
    ):
        raise ValueError(
            "output_lse must be contiguous float32 [capacity_rows, q_heads]"
        )

    if rows > split_row_limit(int(key_cache.shape[2])):
        if not query.is_contiguous():
            raise ValueError("query must be contiguous for selected-position paging")
        if not (
            _is_page_token_head_layout(key_cache)
            and _is_page_token_head_layout(value_cache)
        ):
            raise ValueError(
                "selected-position paged K/V caches must have non-overlapping rows"
            )
        if not output.is_contiguous():
            raise ValueError("output must be contiguous for selected-position paging")

    block_n = int(block_n)
    splits = int(splits)
    if block_n not in (16, 64):
        raise ValueError("block_n must be 16 or 64")
    key_tiles = math.ceil(int(selected_positions.shape[-1]) / block_n)
    if splits <= 0 or splits & (splits - 1) or splits > key_tiles:
        raise ValueError(
            "splits must be a positive power of two not exceeding key tiles"
        )
    if not math.isfinite(float(softmax_scale)) or float(softmax_scale) <= 0:
        raise ValueError("softmax_scale must be finite and positive")

    if splits > 1:
        if partial_output is None or partial_lse is None:
            raise ValueError("split sparse GQA requires both partial tensors")
        if partial_output.device != device or partial_lse.device != device:
            raise ValueError("partial tensors must share the query device")
        if (
            partial_output.ndim != 4
            or int(partial_output.shape[0]) < rows
            or int(partial_output.shape[1]) < splits
            or tuple(partial_output.shape[2:]) != (q_heads, head_dim)
            or partial_output.dtype != torch.float32
        ):
            raise ValueError(
                "partial_output must be float32 [capacity_rows, >=splits, "
                "q_heads, head_dim]"
            )
        if (
            partial_lse.ndim != 3
            or int(partial_lse.shape[0]) < rows
            or int(partial_lse.shape[1]) < splits
            or int(partial_lse.shape[2]) != q_heads
            or partial_lse.dtype != torch.float32
        ):
            raise ValueError(
                "partial_lse must be float32 [capacity_rows, >=splits, q_heads]"
            )
        _require_unit_inner_stride(partial_output, "partial_output")
        _require_unit_inner_stride(partial_lse, "partial_lse")
    return rows, q_heads, head_dim


def compile_sparse_paged_gqa(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    direct_kv_warps: int,
    return_lse: bool = False,
    output_gate: torch.Tensor | None = None,
    fused_gate_nvfp4: bool = False,
) -> dict[str, object]:
    """Compile both legal QSA sparse-GQA ABIs and retain their raw carriers."""
    from ..paged._selected_forward import _compile, launch_sparse_gqa_merge

    result: dict[str, object] = {}
    for direct in (False, True):
        _, result["direct" if direct else "split"] = _compile(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            request_ids=request_ids,
            direct_output=direct,
            output_gate=output_gate if direct else None,
            return_lse=return_lse if direct else True,
            kv_warps=int(direct_kv_warps) if direct else 2,
            selection_width=int(selected_positions.shape[-1]),
            selection_groups=int(selected_positions.shape[1])
            if selected_positions.ndim == 3
            else 1,
        )
    # Split merge is a distinct CuTe ABI; compile-only returns its carrier.
    partial_output = torch.empty(
        (int(query.shape[0]), 1, int(query.shape[1]), int(query.shape[2])),
        dtype=torch.float32,
        device=query.device,
    )
    partial_lse = torch.empty(
        (int(query.shape[0]), 1, int(query.shape[1])),
        dtype=torch.float32,
        device=query.device,
    )
    output = torch.empty_like(query)
    output_lse = (
        torch.empty(
            (int(query.shape[0]), int(query.shape[1])),
            dtype=torch.float32,
            device=query.device,
        )
        if return_lse
        else None
    )
    result["merge"] = launch_sparse_gqa_merge(
        partial_output=partial_output,
        partial_lse=partial_lse,
        output=output,
        output_lse=output_lse,
        output_gate=output_gate,
        rows=int(query.shape[0]),
        splits=1,
    )
    if (
        not return_lse
        and key_cache.dtype == torch.float8_e4m3fn
        and int(query.shape[2]) == 256
        and query.is_cuda
        and torch.cuda.get_device_capability(query.device) in ((12, 0), (12, 1))
    ):
        kv_heads = int(key_cache.shape[2])
        q_heads = int(query.shape[1])
        page_size = int(key_cache.shape[1])
        sel_w = int(selected_positions.shape[-1])
        group_budget = (sel_w - 3) // 4
        if (
            kv_heads > 0
            and q_heads % kv_heads == 0
            and q_heads // kv_heads <= 16
            and page_size >= 4
            and (page_size & (page_size - 1)) == 0
            and group_budget in (512, 2048)
        ):
            from ._sparse_gqa_fp8_cute import compile_fp8_cute_4q

            dev_idx = query.device.index
            if dev_idx is None:
                dev_idx = torch.cuda.current_device()
            union_raw, attn_raw = compile_fp8_cute_4q(
                device_ordinal=dev_idx,
                heads_per_kv=q_heads // kv_heads,
                kv_heads=kv_heads,
                head_dim=256,
                page_shift=page_size.bit_length() - 1,
                group_budget=group_budget,
                req_is_i64=request_ids.dtype == torch.int64,
                has_descale=True,
                epilogue_mode="gate_bf16" if output_gate is not None else "bf16",
            )
            result["fp8_4q_union"] = union_raw
            result["fp8_4q_attn"] = attn_raw
            if output_gate is None and (q_heads * 256) % 64 == 0:
                _, attn_nvfp4_raw = compile_fp8_cute_4q(
                    device_ordinal=dev_idx,
                    heads_per_kv=q_heads // kv_heads,
                    kv_heads=kv_heads,
                    head_dim=256,
                    page_shift=page_size.bit_length() - 1,
                    group_budget=group_budget,
                    req_is_i64=request_ids.dtype == torch.int64,
                    has_descale=True,
                    epilogue_mode="gate_nvfp4",
                )
                result["fp8_4q_attn_gate_nvfp4"] = attn_nvfp4_raw
    return result


def launch_sparse_paged_gqa(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    partial_output: torch.Tensor | None,
    partial_lse: torch.Tensor | None,
    softmax_scale: float,
    block_n: int,
    splits: int,
    direct_kv_warps: int = 2,
    dense_prefix_limit: int = 0,
    topk_group_ids: torch.Tensor | None = None,
    union_workspace: torch.Tensor | None = None,
    out_nvfp4_val: torch.Tensor | None = None,
    out_nvfp4_scale: torch.Tensor | None = None,
    out_nvfp4_gscale: torch.Tensor | None = None,
    skip_fallback: bool = False,
    _prepared: dict[str, object] | None = None,
) -> torch.Tensor:
    """Launch the allocation-free CuTe Qwen sparse GQA into ``output``."""
    if compile_only_launches_enabled():
        from ..paged._selected_forward import _compile, launch_sparse_gqa_merge

        direct = int(query.shape[0]) > split_row_limit(int(key_cache.shape[2]))
        _, raw = _compile(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            request_ids=request_ids,
            direct_output=direct,
            output_gate=output_gate if direct else None,
            return_lse=output_lse is not None if direct else True,
            kv_warps=int(direct_kv_warps) if direct else 2,
            selection_width=int(selected_positions.shape[-1]),
            selection_groups=int(selected_positions.shape[1])
            if selected_positions.ndim == 3
            else 1,
        )
        for program in program_keys(raw):
            record_program(program)
        if not direct:
            launch_sparse_gqa_merge(
                partial_output=partial_output,
                partial_lse=partial_lse,
                output=output,
                output_lse=output_lse,
                output_gate=output_gate,
                rows=int(query.shape[0]),
                splits=splits,
            )
        return
    rows, _, _ = _validate_launch(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        output=output,
        output_lse=output_lse,
        output_gate=output_gate,
        elementwise_gate=out_nvfp4_val is not None,
        partial_output=partial_output,
        partial_lse=partial_lse,
        softmax_scale=softmax_scale,
        block_n=block_n,
        splits=splits,
    )
    if not _is_qwen_geometry(
        q_heads=int(query.shape[1]),
        kv_heads=int(key_cache.shape[2]),
        head_dim=int(query.shape[2]),
        selection_width=int(selected_positions.shape[-1]),
        block_n=block_n,
        splits=splits,
    ):
        raise NotImplementedError(
            "QSA sparse GQA has no CuTe implementation for q_heads="
            f"{int(query.shape[1])}, kv_heads={int(key_cache.shape[2])}, "
            f"head_dim={int(query.shape[2])}, page_size={int(key_cache.shape[1])}, "
            f"selection_width={int(selected_positions.shape[-1])}, "
            f"block_n={int(block_n)}, splits={int(splits)}"
        )
    if _prepared is not None:
        direct = rows > split_row_limit(int(key_cache.shape[2]))
        if direct and _can_use_fp8_triton_direct(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            selected_positions=selected_positions,
            output_lse=output_lse,
            rows=rows,
        ):
            _launch_fp8_triton_direct(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                k_descale=k_descale,
                v_descale=v_descale,
                block_table=block_table,
                request_ids=request_ids,
                selected_positions=selected_positions,
                query_positions=query_positions,
                output=output,
                output_gate=output_gate,
                softmax_scale=softmax_scale,
                rows=rows,
                dense_prefix_limit=dense_prefix_limit,
                topk_group_ids=topk_group_ids,
                union_workspace=union_workspace,
                out_nvfp4_val=out_nvfp4_val,
                out_nvfp4_scale=out_nvfp4_scale,
                out_nvfp4_gscale=out_nvfp4_gscale,
                skip_fallback=skip_fallback,
                _prepared=_prepared,
            )
            return output[:rows]
        from ..paged._selected_forward import (
            BFloat16,
            Float8E4M3FN,
            Float32,
            Int32,
            Int64,
            _fake_pointer,
            _pointer,
            current_cuda_stream,
            run_compiled,
        )

        raw = _prepared["direct" if direct else "split"]
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        kv_type = Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32),
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32),
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _fake_pointer(Float32) if direct else _pointer(partial_output, Float32),
                (
                    _pointer(output_lse, Float32)
                    if output_lse is not None
                    else _fake_pointer(Float32)
                )
                if direct
                else _pointer(partial_lse, Float32),
                _pointer(output, BFloat16),
                _pointer(output_gate, BFloat16)
                if output_gate is not None
                else _fake_pointer(BFloat16),
                (),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                float(softmax_scale),
                int(rows),
                1 if direct else int(splits),
                current_cuda_stream(),
            ),
        )
        if not direct:
            from ..paged._selected_forward import launch_sparse_gqa_merge

            # The merge helper has no runtime resolver here: its exact carrier
            # was retained in the QSA program map during preparation.
            merge = _prepared["merge"]
            from ..paged._selected_forward import run_compiled as run_merge

            run_merge(
                merge,
                (
                    _pointer(partial_output, Float32),
                    _pointer(partial_lse, Float32),
                    _pointer(output, BFloat16),
                    _pointer(output_lse, Float32)
                    if output_lse is not None
                    else _fake_pointer(Float32),
                    _pointer(output_gate, BFloat16)
                    if output_gate is not None
                    else _fake_pointer(BFloat16),
                    int(rows),
                    int(splits),
                    current_cuda_stream(),
                ),
            )
        return output[:rows]
    if rows > split_row_limit(int(key_cache.shape[2])):
        if _can_use_fp8_triton_direct(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            selected_positions=selected_positions,
            output_lse=output_lse,
            rows=rows,
        ):
            _launch_fp8_triton_direct(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                k_descale=k_descale,
                v_descale=v_descale,
                block_table=block_table,
                request_ids=request_ids,
                selected_positions=selected_positions,
                query_positions=query_positions,
                output=output,
                output_gate=output_gate,
                softmax_scale=softmax_scale,
                rows=rows,
                dense_prefix_limit=dense_prefix_limit,
                topk_group_ids=topk_group_ids,
                union_workspace=union_workspace,
                out_nvfp4_val=out_nvfp4_val,
                out_nvfp4_scale=out_nvfp4_scale,
                out_nvfp4_gscale=out_nvfp4_gscale,
                skip_fallback=skip_fallback,
                _prepared=_prepared,
            )
            return output[:rows]
        from ..paged._selected_forward import launch_selected_paged_gqa_direct

        launch_selected_paged_gqa_direct(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            k_descale=k_descale,
            v_descale=v_descale,
            block_table=block_table,
            request_ids=request_ids,
            selected_positions=selected_positions,
            query_positions=query_positions,
            output=output,
            output_lse=output_lse,
            output_gate=output_gate,
            softmax_scale=softmax_scale,
            kv_warps=int(direct_kv_warps),
        )
        return output[:rows]
    assert partial_output is not None and partial_lse is not None
    if not _cute_is_candidate(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        partial_output=partial_output,
        partial_lse=partial_lse,
        block_n=block_n,
        splits=splits,
    ):
        raise RuntimeError(
            "Qwen sparse GQA requires its CuTe layout and capacity contract"
        )

    from ._sparse_gqa_cute import (
        launch_sparse_gqa_merge,
        launch_sparse_gqa_split,
    )

    launch_sparse_gqa_split(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        partial_output=partial_output,
        partial_lse=partial_lse,
        softmax_scale=softmax_scale,
        splits=splits,
    )
    launch_sparse_gqa_merge(
        partial_output=partial_output,
        partial_lse=partial_lse,
        output=output,
        output_lse=output_lse,
        output_gate=output_gate,
        rows=rows,
        splits=splits,
    )
    return output[:rows]


__all__ = ["launch_sparse_paged_gqa"]
