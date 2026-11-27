# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for deterministic batch-invariant lowering contracts across M."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING
from b12x.gemm.bf16_gemv._tuning import GemvConfig, GemvQuery, TUNING as GEMV_TUNING
from b12x.gemm.blockscaled._tuning import (
    BlockscaledQuery,
    TUNING as BLOCKSCALED_TUNING,
)
from b12x.gemm.hyperconnection_gate._tuning import (
    Query as GateQuery,
    TUNING as GATE_TUNING,
)
from b12x.norm.hyperconnection._tuning import (
    HyperConnectionQuery,
    TUNING as HC_TUNING,
)


SM121 = SimpleNamespace(compute_capability=(12, 1), sm_count=48)


def test_encode_query_omits_false_deterministic_output():
    """Preserves warm non-deterministic tuning cache keys when deterministic_output=False."""
    dq = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.blockscaled.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=8,
        in_features=2560,
        out_features=16480,
        output_mode="provided",
        alpha_mode="unit",
    )
    assert "deterministic_output" not in DENSE_TUNING.encode_query(dq)
    dq_det = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.blockscaled.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=8,
        in_features=2560,
        out_features=16480,
        output_mode="provided",
        alpha_mode="unit",
        deterministic_output=True,
    )
    assert DENSE_TUNING.encode_query(dq_det)["deterministic_output"] is True

    bq = BlockscaledQuery(
        recipe="mxfp8", num_tokens=8, in_features=2560, padded_in_features=2560, out_features=16480
    )
    assert "deterministic_output" not in BLOCKSCALED_TUNING.encode_query(bq)
    bq_det = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=2560,
        padded_in_features=2560,
        out_features=16480,
        deterministic_output=True,
    )
    assert BLOCKSCALED_TUNING.encode_query(bq_det)["deterministic_output"] is True

    gq = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        in_features=2560,
        out_features=512,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
    )
    assert "deterministic_output" not in GEMV_TUNING.encode_query(gq)
    gq_det = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        in_features=2560,
        out_features=512,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        deterministic_output=True,
    )
    assert GEMV_TUNING.encode_query(gq_det)["deterministic_output"] is True

    hcq = HyperConnectionQuery(
        dtype="bfloat16", max_tokens=8, hidden_size=2560, streams=4, lowrank=320, operation="combine_norm"
    )
    assert "deterministic_output" not in HC_TUNING.encode_query(hcq)
    hcq_det = HyperConnectionQuery(
        dtype="bfloat16",
        max_tokens=8,
        hidden_size=2560,
        streams=4,
        lowrank=320,
        operation="combine_norm",
        deterministic_output=True,
    )
    assert HC_TUNING.encode_query(hcq_det)["deterministic_output"] is True

    gateq = GateQuery(max_rows=8, hidden_size=2560, streams=4, rank=320)
    assert "deterministic_output" not in GATE_TUNING.encode_query(gateq)
    gateq_det = GateQuery(max_rows=8, hidden_size=2560, streams=4, rank=320, deterministic_output=True)
    assert GATE_TUNING.encode_query(gateq_det)["deterministic_output"] is True


@pytest.mark.parametrize("in_features,out_features", [(2560, 16480), (6144, 2560), (2560, 1280), (640, 2560)])
def test_mxfp8_blockscaled_deterministic_locks_invariant_contract_across_m(in_features, out_features):
    """MXFP8 dense projections use identical quantized tile_k=128 split_k=1 swap_ab=False for M=1..4096."""
    for m in (1, 8, 64, 512, 4096):
        q = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=in_features,
            padded_in_features=in_features,
            out_features=out_features,
            activation_mode="auto",
            allow_bf16_atomic_reduction=False,
            deterministic_output=True,
            workspace_form="provided",
        )
        default_cfg = BLOCKSCALED_TUNING.default_config(q, SM121)
        BLOCKSCALED_TUNING.validate_config(q, default_cfg, SM121)
        assert default_cfg.mode == "quantized"

        choices = list(BLOCKSCALED_TUNING.choices(q, SM121))
        assert choices
        for _, cfg in choices:
            assert cfg.mode == "quantized"
            if cfg.dense_config is not None:
                assert cfg.dense_config["tile_k"] == 128
                assert cfg.dense_config["split_k_slices"] == 1
                assert cfg.dense_config["swap_ab"] is False
                assert cfg.dense_config["load_path"] == "tma"


def test_mxfp8_a16_explicit_deterministic_locks_packed_warp_mma():
    """Explicit activation_mode='a16' with deterministic_output locks packed warp-MMA across M=1..4096."""
    for m in (1, 8, 64, 512):
        q = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=2560,
            padded_in_features=2560,
            out_features=1280,
            activation_mode="a16",
            allow_bf16_atomic_reduction=False,
            deterministic_output=True,
            workspace_form="provided",
        )
        default_cfg = BLOCKSCALED_TUNING.default_config(q, SM121)
        BLOCKSCALED_TUNING.validate_config(q, default_cfg, SM121)
        assert default_cfg.mode == "a16"
        assert default_cfg.a16_backend == "packed"
        assert (default_cfg.tile_m, default_cfg.tile_k, default_cfg.split_k, default_cfg.mma_warps) == (
            16,
            64,
            1,
            4,
        )
        choices = list(BLOCKSCALED_TUNING.choices(q, SM121))
        assert choices
        for _, cfg in choices:
            assert cfg.mode == "a16"
            assert cfg.a16_backend == "packed"
            assert (cfg.tile_m, cfg.tile_k, cfg.split_k, cfg.mma_warps) == (16, 64, 1, 4)


@pytest.mark.parametrize(
    "in_features,out_features,expected_backend",
    [
        (2560, 1, "simt"),
        (2560, 512, "tc"),
        (10240, 336, "tc"),
        (2560, 2560, "tc"),
        (2560, 10240, "mma"),
        (2560, 248320, "mma"),
    ],
)
@pytest.mark.parametrize("output_contiguous", [True, False])
def test_bf16_gemv_deterministic_backend_is_m_invariant(
    in_features, out_features, expected_backend, output_contiguous
):
    """BF16 GEMV never picks cuBLAS ('torch') or split_k>1, and selects the exact same backend for M=1..4096."""
    for m in (1, 8, 64, 512, 4096):
        q = GemvQuery(
            source_dtype="bfloat16",
            weight_dtype="bfloat16",
            max_rows=m,
            in_features=in_features,
            out_features=out_features,
            source_contiguous=True,
            source_aligned=True,
            weight_contiguous=True,
            weight_aligned=True,
            output_contiguous=output_contiguous,
            deterministic_output=True,
        )
        default_cfg = GEMV_TUNING.default_config(q, SM121)
        GEMV_TUNING.validate_config(q, default_cfg, SM121)
        assert default_cfg.backend == expected_backend
        assert default_cfg.split_k == 1
        with pytest.raises(ValueError, match="cuBLAS"):
            GEMV_TUNING.validate_config(q, GemvConfig(backend="torch"), SM121)
        choices = list(GEMV_TUNING.choices(q, SM121))
        assert choices
        for _, cfg in choices:
            assert cfg.backend == expected_backend
            assert cfg.split_k == 1
            if expected_backend == "simt":
                assert cfg.block_threads == 256


def test_hyperconnection_norm_and_gate_deterministic_invariant_across_m():
    """HyperConnection combine_norm locks reduction_num_warps=8 and gate locks fused BK=64 across M."""
    for m in (1, 8, 64, 512, 4096):
        hcq = HyperConnectionQuery(
            dtype="bfloat16",
            max_tokens=m,
            hidden_size=2560,
            streams=4,
            lowrank=320,
            operation="combine_norm",
            deterministic_output=True,
        )
        hc_default = HC_TUNING.default_config(hcq, SM121)
        assert hc_default.reduction_num_warps == 8
        hc_choices = list(HC_TUNING.choices(hcq, SM121))
        assert hc_choices
        assert all(cfg.reduction_num_warps == 8 for _, cfg in hc_choices)

        gateq = GateQuery(max_rows=m, hidden_size=2560, streams=4, rank=320, deterministic_output=True)
        gate_choices = list(GATE_TUNING.choices(gateq, SM121))
        assert gate_choices
        assert all(cfg.implementation == "fused" and cfg.tile_k == 64 for _, cfg in gate_choices)


@pytest.mark.parametrize(
    "causal,window_left,expected_split_kv,expected_max_splits",
    [
        (True, -1, True, 4),
        (True, 1024, False, 1),
        (False, 512, False, 1),
    ],
)
def test_paged_decode_deterministic_splits_are_batch_invariant(
    causal, window_left, expected_split_kv, expected_max_splits
):
    """Paged decode attention keeps split_kv, max_splits, and head_splits invariant across max_batch."""
    from b12x.attention.paged_decode._tuning import (
        PagedDecodeQuery,
        TUNING as PAGED_DECODE_TUNING,
    )

    q_fast = PagedDecodeQuery(
        kv_dtype="float8_e4m3fn",
        num_q_heads=16,
        num_kv_heads=4,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        max_batch=1,
        max_q_per_req=1,
        window_left=window_left,
        causal=causal,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=48,
    )
    assert "deterministic_output" not in PAGED_DECODE_TUNING.encode_query(q_fast)

    configs = []
    for batch in (1, 2, 4, 8, 16, 32):
        q = PagedDecodeQuery(
            kv_dtype="float8_e4m3fn",
            num_q_heads=16,
            num_kv_heads=4,
            head_dim_qk=256,
            head_dim_vo=256,
            page_size=64,
            max_batch=batch,
            max_q_per_req=1,
            window_left=window_left,
            causal=causal,
            has_sinks=False,
            descale_layout="tensor",
            sm_count=48,
            deterministic_output=True,
        )
        assert PAGED_DECODE_TUNING.encode_query(q)["deterministic_output"] is True
        cfg = PAGED_DECODE_TUNING.default_config(q, SM121)
        PAGED_DECODE_TUNING.validate_config(q, cfg, SM121)
        assert cfg.split_kv is expected_split_kv
        assert cfg.max_splits == expected_max_splits
        configs.append(cfg)
    assert len(set(configs)) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for kernel execution")
def test_bf16_tc_gemv_multirow_bit_exact_m1_m8_m64():
    """TensorCoreGemvKernel (split_k=1) is 100% bit-exact across M=1, M=8, and M=64."""
    from b12x.gemm.bf16_gemv._tensor_core import compile_tc_projection

    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    x_full = torch.randn((64, 2560), dtype=torch.bfloat16, device=device)
    w = torch.randn((512, 2560), dtype=torch.bfloat16, device=device)

    run_m1 = compile_tc_projection(0, 1, 1, 512, 2560, "bfloat16")
    run_m8 = compile_tc_projection(0, 8, 1, 512, 2560, "bfloat16")
    run_m64 = compile_tc_projection(0, 64, 1, 512, 2560, "bfloat16")

    y1 = torch.empty((1, 512), dtype=torch.bfloat16, device=device)
    y8 = torch.empty((8, 512), dtype=torch.bfloat16, device=device)
    y64 = torch.empty((64, 512), dtype=torch.bfloat16, device=device)

    run_m1(x_full[:1].contiguous(), w, y1)
    run_m8(x_full[:8].contiguous(), w, y8)
    run_m64(x_full, w, y64)
    torch.cuda.synchronize()

    assert torch.equal(y1, y8[:1])
    assert torch.equal(y8, y64[:8])
    ref = (x_full.float() @ w.float().t()).bfloat16()
    assert torch.allclose(y64.float(), ref.float(), atol=0.1, rtol=1e-2)
