# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU lowering, candidate-space, and program-identity tests for low-SM Blackwell GEMM and GDN prefill."""

from __future__ import annotations

from dataclasses import replace
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.dense_gemm.compile import _DenseGemmLaunch, _dense_gemm_target_occupancy
from b12x._lib.utils.dtypes import get_cutlass_dtype
from b12x.gemm._preparation import _configured_lowering
from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING
from b12x.gemm.blockscaled._preparation import _fixed_lowering
from b12x.gemm.blockscaled._tuning import (
    BlockscaledQuery,
    FIXED_TUNING,
    FixedBlockscaledQuery,
    TUNING as BLOCKSCALED_TUNING,
)
from b12x.preparation import DeviceIdentity
from b12x.sequence._shared.delta_prefill.workspace import (
    LOW_SM_WINDOW_BYTES_BUDGET,
    WINDOW_BYTES_BUDGET,
    default_window_tiles,
    window_bytes_budget,
)
from b12x.sequence.gdn_prefill._tuning import GdnPrefillQuery, TUNING as GDN_TUNING

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")


@pytest.fixture(autouse=True)
def _reject_cuda_init(monkeypatch):
    def _fail():
        pytest.fail("host lowering tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", _fail)


@pytest.mark.parametrize(
    "name,out_features,in_features,expected_tile,expected_slices",
    (
        ("k_proj", 1024, 5120, (32, 64), 4),
        ("v_proj", 1024, 5120, (32, 64), 4),
        ("n3072_k3840_nonsplit", 3072, 3840, (16, 64), 1),
        ("n4096_k4096", 4096, 4096, (32, 64), 4),
        ("out_proj", 5120, 6144, (32, 64), 3),
        ("down_proj", 5120, 17408, (32, 64), 4),
        ("q_proj", 6144, 5120, (32, 64), 4),
        ("q_proj_k6144", 6144, 6144, (32, 64), 4),
        ("in_proj_qkv", 10240, 5120, (32, 64), 4),
        ("in_proj_qkv_k6144", 10240, 6144, (32, 64), 3),
        ("qgkv_proj", 14336, 5120, (32, 64), 4),
        ("in_proj_qkvz", 16384, 5120, (32, 64), 4),
        ("in_proj_qkvz_k6144", 16384, 6144, (32, 64), 3),
    ),
)
def test_fixed_lowering_tensor_fp8_m8_gb10_selects_wave_aware_split_k(
    name: str,
    out_features: int,
    in_features: int,
    expected_tile: tuple[int, int],
    expected_slices: int,
) -> None:
    del name
    query = FixedBlockscaledQuery(
        recipe="tensor_fp8",
        call_kind="packed",
        max_rows=8,
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
        input_dtype="float8_e4m3fn",
        output_dtype="bfloat16",
        expected_m=8,
    )
    lowering, use_block = _fixed_lowering(query, SimpleNamespace(identity=GB10))

    assert use_block is True
    assert lowering.block_fp8 is True
    assert lowering.mma_tiler_mn == expected_tile
    assert lowering.policy.split_k_slices == expected_slices
    assert lowering.evict_first is True
    if expected_slices > 1:
        assert lowering.policy.split_k_atomic_bf16 is True


def test_low_sm_block_fp8_decode_slices_avoids_three_way_without_atomic_turbo(
    monkeypatch,
) -> None:
    import b12x._lib.dense_gemm.config as dense_config

    monkeypatch.setattr(dense_config, "_B12X_DENSE_SPLITK_TURBO", False)
    # Without atomic BF16 turbo, split_k=3 is disallowed and policy clamps to <=2.
    assert dense_config._select_block_fp8_decode_slices(8, 5120, 6144, 48) != 3
    query = FixedBlockscaledQuery(
        recipe="tensor_fp8",
        call_kind="packed",
        max_rows=8,
        in_features=6144,
        padded_in_features=6144,
        out_features=5120,
        input_dtype="float8_e4m3fn",
        output_dtype="bfloat16",
        expected_m=8,
    )
    lowering, _ = _fixed_lowering(query, SimpleNamespace(identity=GB10))
    assert lowering.policy.split_k_slices in (1, 2)


def test_fixed_lowering_preserves_sm120_tensor_fp8_route() -> None:
    query = FixedBlockscaledQuery(
        recipe="tensor_fp8",
        call_kind="packed",
        max_rows=8,
        in_features=6144,
        padded_in_features=6144,
        out_features=5120,
        input_dtype="float8_e4m3fn",
        output_dtype="bfloat16",
        expected_m=8,
    )
    lowering, use_block = _fixed_lowering(query, SimpleNamespace(identity=SM120))

    assert use_block is False
    assert lowering.block_fp8 is False
    assert lowering.evict_first is False


def _nvfp4_query(
    m: int, n: int, k: int, *, output_dtype: str = "bfloat16"
) -> DenseGemmQuery:
    return DenseGemmQuery(
        recipe="nvfp4",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype=output_dtype,
        batch=1,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode="provided",
        alpha_mode="tensor",
        expected_m=m,
    )


def test_nvfp4_down_proj_choices_include_split_k_and_occ1_evict_first() -> None:
    query = _nvfp4_query(8, 5120, 17408)
    choices = [config for _, config in DENSE_TUNING.choices(query, GB10)]

    assert len(choices) <= 200
    assert {config.split_k_slices for config in choices} == {None, 2, 4}

    split_configs = [c for c in choices if c.split_k_slices in (2, 4)]
    assert split_configs
    assert all(c.load_path == "tma" and not c.swap_ab for c in split_configs)
    assert all(c.target_occupancy in (1, 2) for c in split_configs)
    assert any(c.evict_first and c.target_occupancy == 1 for c in split_configs)

    # Every choice must lower cleanly and map to a unique compiled launch key.
    compile_keys = set()
    for config in choices:
        lowering = _configured_lowering(query, config, GB10)
        assert lowering.policy.split_k_slices == (config.split_k_slices or 1)
        assert lowering.evict_first is config.evict_first
        split = lowering.policy.split_k_slices > 1
        atomic = split and lowering.policy.split_k_atomic_bf16
        out_dtype = get_cutlass_dtype(
            "float32" if split and not atomic else lowering.c_dtype
        )
        ab_dtype = get_cutlass_dtype(lowering.ab_dtype)
        sf_dtype = get_cutlass_dtype(lowering.sf_dtype)
        occupancy = lowering.target_occupancy_override or _dense_gemm_target_occupancy(
            n=lowering.n,
            k=lowering.k,
            l=lowering.l,
            ab_dtype=ab_dtype,
            c_dtype=out_dtype,
            tile_k=lowering.tile_k,
            mma_tiler_mn=lowering.mma_tiler_mn,
            cluster_shape_mn=lowering.cluster_shape_mn,
            sm_count=lowering.sm_count,
            load_path=lowering.load_path,
            swap_ab=lowering.swap_ab,
            b_tile_major=lowering.b_tile_major,
        )
        launch = _DenseGemmLaunch(
            n=lowering.n,
            k=lowering.k,
            l=lowering.l,
            c_l=lowering.kernel_c_l,
            a_major="k",
            b_major="k",
            c_major="n",
            ab_dtype=ab_dtype,
            sf_dtype=sf_dtype,
            c_dtype=out_dtype,
            alpha_dtype=get_cutlass_dtype(lowering.alpha_dtype),
            sf_vec_size=lowering.sf_vec_size,
            mma_k=lowering.mma_k,
            tile_k=lowering.tile_k,
            mma_tiler_mn=lowering.mma_tiler_mn,
            cluster_shape_mn=lowering.cluster_shape_mn,
            policy=lowering.policy,
            sm_count=lowering.sm_count,
            sm_version="sm_120",
            load_path=lowering.load_path,
            swap_ab=lowering.swap_ab,
            sfb_k_reuse=lowering.sfb_k_reuse,
            b_tile_major=lowering.b_tile_major,
            quantize_c=lowering.quantize_c,
            alpha_is_one=lowering.alpha_is_one,
            direct_sfa_live16=lowering.direct_sfa_live16,
            direct_m1_wo_a_inputs=lowering.direct_m1_wo_a_inputs,
            target_occupancy=occupancy,
            plain_fp8=lowering.plain_fp8,
            block_fp8=lowering.block_fp8,
            programmatic_serialization=lowering.programmatic_serialization,
            evict_first=lowering.evict_first,
        )
        compile_keys.add(launch.compile_key())
    assert len(compile_keys) == len(choices)


def test_nvfp4_gate_up_proj_choices_include_occ1_evict_first_without_explosion() -> (
    None
):
    query = _nvfp4_query(8, 34816, 5120)
    choices = [config for _, config in DENSE_TUNING.choices(query, GB10)]

    assert len(choices) <= 150
    evict_configs = [c for c in choices if c.evict_first]
    assert evict_configs
    assert all(c.target_occupancy == 1 for c in evict_configs)
    assert all(c.load_path == "tma" and not c.swap_ab for c in evict_configs)
    # Wide output already exceeds 3 * sm_count waves on GB10; default effort skips split-K.
    assert {c.split_k_slices for c in choices} == {None}

    # Blockscaled quantized search inherits the same NVFP4 candidates.
    bs_query = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=8,
        in_features=5120,
        padded_in_features=5120,
        out_features=34816,
        activation_mode="quantized",
        activation_scale_available=True,
        output_mode="provided",
        workspace_form="provided",
        expected_m=8,
    )
    bs_choices = [config for _, config in BLOCKSCALED_TUNING.choices(bs_query, GB10)]
    assert any(
        c.dense_config is not None
        and c.dense_config["evict_first"]
        and c.dense_config["target_occupancy"] == 1
        for c in bs_choices
    )


def test_nvfp4_split_k_and_evict_first_reject_invalid_configurations() -> None:
    query = _nvfp4_query(8, 5120, 17408)
    base = DENSE_TUNING.default_config(query, GB10)

    # Non-divisible K for tile_k=512 with 4 slices (17408 % 2048 != 0).
    with pytest.raises(ValueError, match="split-K"):
        DENSE_TUNING.validate_config(
            query, replace(base, tile_k=512, split_k_slices=4), GB10
        )

    # Swapped plan or cpasync cannot use split-K or evict-first.
    with pytest.raises(ValueError):
        DENSE_TUNING.validate_config(
            query, replace(base, tile_n=64, swap_ab=True, split_k_slices=2), GB10
        )
    with pytest.raises(ValueError):
        DENSE_TUNING.validate_config(
            query, replace(base, load_path="cpasync", split_k_slices=2), GB10
        )
    with pytest.raises(ValueError, match="evict-first"):
        DENSE_TUNING.validate_config(
            query, replace(base, tile_n=64, swap_ab=True, evict_first=True), GB10
        )

    # M > 16 disables NVFP4 split-K and evict-first.
    prefill = _nvfp4_query(32, 5120, 17408)
    with pytest.raises(ValueError):
        DENSE_TUNING.validate_config(prefill, replace(base, split_k_slices=2), GB10)
    with pytest.raises(ValueError):
        DENSE_TUNING.validate_config(prefill, replace(base, evict_first=True), GB10)

    # FP16 output rejects atomic BF16 split-K.
    fp16_query = _nvfp4_query(8, 5120, 17408, output_dtype="float16")
    with pytest.raises(ValueError, match="BF16"):
        DENSE_TUNING.validate_config(fp16_query, replace(base, split_k_slices=2), GB10)


def test_block_fp8_small_m_choices_include_evict_first_and_split_k() -> None:
    query = DenseGemmQuery(
        recipe="block_fp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=8,
        in_features=6144,
        out_features=5120,
        output_mode="provided",
        alpha_mode="unit",
        expected_m=8,
    )
    choices = [config for _, config in DENSE_TUNING.choices(query, GB10)]

    assert {c.split_k_slices for c in choices} == {1, 2, 3, 4}
    assert {c.evict_first for c in choices} == {False, True}

    default = DENSE_TUNING.default_config(query, GB10)
    assert default.split_k_slices == 3
    DENSE_TUNING.validate_config(query, default, GB10)

    # Non-BF16 output rejects atomic split_k=3.
    fp16_query = replace(query, output_dtype="float16")
    with pytest.raises(ValueError, match="split-K"):
        DENSE_TUNING.validate_config(fp16_query, default, GB10)

    # K not divisible by 3*128 rejects split_k=3.
    indivisible_query = replace(query, in_features=5120)
    with pytest.raises(ValueError, match="split-K"):
        DENSE_TUNING.validate_config(indivisible_query, default, GB10)


def test_nvfp4_down_proj_swiglu_choices_preserve_split_k_and_evict_first() -> None:
    bs_query = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=8,
        in_features=17408,
        padded_in_features=17408,
        out_features=5120,
        activation_mode="auto",
        source_activation="swiglu_bf16",
        activation_scale_available=True,
        output_mode="provided",
        workspace_form="provided",
        expected_m=8,
    )
    choices = [c for _, c in BLOCKSCALED_TUNING.choices(bs_query, GB10)]
    fused = [c for c in choices if c.mode == "quantized" and c.fuse_swiglu]
    assert fused
    assert {
        c.dense_config["split_k_slices"] for c in fused if c.dense_config is not None
    } == {None, 2, 4}
    assert any(
        c.dense_config is not None
        and c.dense_config["split_k_slices"] == 4
        and c.dense_config["target_occupancy"] == 1
        and c.dense_config["evict_first"]
        for c in fused
    )


def test_autotuner_l2_flush_sizing_and_per_sample_eviction(monkeypatch) -> None:
    from contextlib import contextmanager

    from b12x.preparation import _measurement

    # Verify _l2_flush_fn buffer sizing on GB10 (24/32 MiB L2) and SM120 (96 MiB L2).
    allocated = []
    real_ones = torch.ones
    real_empty = torch.empty

    def fake_ones(size, *, dtype, device):
        allocated.append((size * 4, dtype, device))
        return real_ones(1, dtype=dtype)

    def fake_empty(shape, *, dtype, device):
        return real_empty(shape, dtype=dtype)

    summed = []

    def fake_sum(buf, *, dim, out):
        summed.append((buf, dim, out))
        return out

    monkeypatch.setattr(torch, "ones", fake_ones)
    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch, "sum", fake_sum)

    for l2_bytes, expected_flush in (
        (24 << 20, 64 << 20),
        (32 << 20, 64 << 20),
        (96 << 20, 192 << 20),
    ):
        allocated.clear()
        summed.clear()
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev, l2=l2_bytes: SimpleNamespace(L2_cache_size=l2),
        )
        flush = _measurement._l2_flush_fn(torch.device("cpu"), enabled=True)
        assert callable(flush)
        assert allocated == [(expected_flush, torch.float32, torch.device("cpu"))]
        flush()
        assert len(summed) == 1

    assert _measurement._l2_flush_fn(torch.device("cpu"), enabled=False) is None

    # Verify _TimedCall.replay invokes eviction before produce on every timed sample.
    events_log: list[str] = []

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            del enable_timing

        def record(self, stream=None):
            del stream
            events_log.append("event")

    class _FakeGate:
        @contextmanager
        def hold(self, stream):
            del stream
            events_log.append("gate_enter")
            yield
            events_log.append("gate_exit")

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())

    call = SimpleNamespace(
        benchmark_producers=(),
        produce=lambda: events_log.append("produce"),
        reset=None,
        invoke=lambda: events_log.append("invoke"),
    )
    timer = _measurement._TimedCall(
        call,
        eviction=lambda: events_log.append("evict"),
        samples=2,
        gate=_FakeGate(),
    )
    events_log.clear()
    timer.replay()
    assert events_log == [
        "evict",
        "produce",
        "gate_enter",
        "event",
        "invoke",
        "event",
        "gate_exit",
        "evict",
        "produce",
        "gate_enter",
        "event",
        "invoke",
        "event",
        "gate_exit",
    ]


def test_gdn_prefill_window_tiles_scale_to_gb10_l2_and_preserve_sm120() -> None:
    assert window_bytes_budget(sm_count=48) == LOW_SM_WINDOW_BYTES_BUDGET
    assert window_bytes_budget(sm_count=188) == WINDOW_BYTES_BUDGET
    assert window_bytes_budget(l2_cache_bytes=96 << 20) == 36 << 20
    assert window_bytes_budget(l2_cache_bytes=24 << 20) == 9 << 20
    assert window_bytes_budget(l2_cache_bytes=32 << 20) == 12 << 20

    query = GdnPrefillQuery(
        key_heads=16,
        value_heads=48,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        qk_l2norm=True,
        checkpoint_export=True,
        max_tokens=2048,
        max_seqs=1,
    )
    gb10_default = GDN_TUNING.default_config(query, GB10)
    sm120_default = GDN_TUNING.default_config(query, SM120)

    assert 12 <= gb10_default.window_tiles <= 24
    assert sm120_default.window_tiles == default_window_tiles(48, 2048, 1)
    assert sm120_default.window_tiles == 55

    gb10_windows = {
        c.window_tiles
        for _, c in GDN_TUNING.choices(query, GB10)
        if c.algorithm == "sequential"
    }
    sm120_windows = {
        c.window_tiles
        for _, c in GDN_TUNING.choices(query, SM120)
        if c.algorithm == "sequential"
    }
    assert any(12 <= w <= 24 for w in gb10_windows)
    assert gb10_default.window_tiles in gb10_windows
    assert sm120_windows == {33, 55, 65, 129}


def test_tuning_contract_versions_invalidate_prior_selection_caches() -> None:
    assert DENSE_TUNING.candidate_contract_version >= 38
    assert BLOCKSCALED_TUNING.candidate_contract_version >= 62
    assert FIXED_TUNING.candidate_contract_version >= 3
    assert GDN_TUNING.candidate_contract_version >= 6


def test_offline_compile_keys_separate_new_axes() -> None:
    probe = """
import json, multiprocessing, os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from dataclasses import replace
from b12x._lib import compile_pool
compile_pool._initialize_worker(
    0, (12, 1), "synthetic-gb10", "NVIDIA GB10", 48, 232448, 232448,
    multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
from b12x._lib.compile_pool import CompileJob, describe_compilation
from b12x.preparation import DeviceIdentity
from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING
from b12x.gemm._preparation import _configured_lowering
from b12x.sequence.gdn_prefill._tuning import GdnPrefillQuery, TUNING as GDN_TUNING

gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

def dense_keys(lowering):
    job = CompileJob.create(
        "b12x._lib.dense_gemm.preparation:_compile_dense_lowering",
        lowering.to_dict(),
        0,
    )
    return sorted([p.dialect, p.name, p.key] for p in describe_compilation(job).programs)

q = DenseGemmQuery(
    recipe="nvfp4", entry_point="gemm.mm", weight_storage="native",
    output_dtype="bfloat16", batch=1, max_rows=8, in_features=17408,
    out_features=5120, output_mode="provided", alpha_mode="tensor", expected_m=8,
)
dflt = DENSE_TUNING.default_config(q, gb10)
dense_report = {
    "sk1": dense_keys(_configured_lowering(q, dflt, gb10)),
    "sk2": dense_keys(_configured_lowering(q, replace(dflt, split_k_slices=2), gb10)),
    "sk4": dense_keys(_configured_lowering(q, replace(dflt, split_k_slices=4), gb10)),
    "evict": dense_keys(_configured_lowering(q, replace(dflt, evict_first=True), gb10)),
}

bq = DenseGemmQuery(
    recipe="block_fp8", entry_point="gemm.mm", weight_storage="native",
    output_dtype="bfloat16", batch=1, max_rows=8, in_features=6144,
    out_features=5120, output_mode="provided", alpha_mode="unit", expected_m=8,
)
bdflt = DENSE_TUNING.default_config(bq, gb10)
bfp8_report = {
    "sk1": dense_keys(_configured_lowering(bq, replace(bdflt, split_k_slices=1), gb10)),
    "sk2": dense_keys(_configured_lowering(bq, replace(bdflt, split_k_slices=2), gb10)),
    "sk3": dense_keys(_configured_lowering(bq, replace(bdflt, split_k_slices=3), gb10)),
    "sk4": dense_keys(_configured_lowering(bq, replace(bdflt, split_k_slices=4), gb10)),
    "sk3_evict": dense_keys(_configured_lowering(bq, replace(bdflt, split_k_slices=3, evict_first=True), gb10)),
}

gq = GdnPrefillQuery(
    key_heads=16, value_heads=48, head_dim=128, model_dtype="bfloat16",
    state_dtype="float32", qk_l2norm=True, checkpoint_export=True,
    max_tokens=2048, max_seqs=1, max_state_slots=7, null_state_index=0,
)
def gdn_keys(cfg):
    job = CompileJob.create(
        "b12x.sequence._shared.delta_prefill.preparation:compile_prefill",
        "gdn_prefill", gq.to_dict(), GDN_TUNING.encode_config(cfg), 0,
    )
    return sorted([p.dialect, p.name, p.key] for p in describe_compilation(job).programs)

gdn_report = {
    "gb10": gdn_keys(GDN_TUNING.default_config(gq, gb10)),
    "sm120": gdn_keys(GDN_TUNING.default_config(gq, sm120)),
}
print(json.dumps({"dense": dense_report, "bfp8": bfp8_report, "gdn": gdn_report}))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    dense_keys = {json.dumps(v) for v in report["dense"].values()}
    bfp8_keys = {json.dumps(v) for v in report["bfp8"].values()}
    assert len(dense_keys) == 4
    assert len(bfp8_keys) == 5
    assert report["gdn"]["gb10"] != report["gdn"]["sm120"]


def test_mxfp8_low_sm_large_prefill_defaults_to_cublas_and_respects_determinism() -> None:
    q_out_8k = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=8192,
        in_features=6144,
        out_features=2560,
        output_mode="provided",
        alpha_mode="unit",
        expected_m=8192,
    )
    cfg_gb10 = DENSE_TUNING.default_config(q_out_8k, GB10)
    assert cfg_gb10.backend == "cublas"
    assert _configured_lowering(q_out_8k, cfg_gb10, GB10).cublas_mxfp8 is True

    # Deterministic mode must keep the deterministic CuTeDSL kernel.
    q_det = replace(q_out_8k, deterministic_output=True)
    cfg_det = DENSE_TUNING.default_config(q_det, GB10)
    assert cfg_det.backend == "cutedsl"
    assert _configured_lowering(q_det, cfg_det, GB10).cublas_mxfp8 is False

    # High-SM Blackwell keeps CuTeDSL default.
    cfg_sm120 = DENSE_TUNING.default_config(q_out_8k, SM120)
    assert cfg_sm120.backend == "cutedsl"

    # At M=4096, cuBLAS is selected across both K>N and wide-N (including N%128!=0 like 16480).
    q_out_4k = replace(q_out_8k, max_rows=4096, expected_m=4096)
    assert DENSE_TUNING.default_config(q_out_4k, GB10).backend == "cublas"

    q_in_4k = replace(
        q_out_4k,
        in_features=2560,
        out_features=16480,
    )
    assert DENSE_TUNING.default_config(q_in_4k, GB10).backend == "cublas"

    # At M=2048, wide-N (N>K) stays on CuTeDSL (128, 128) BK64.
    q_in_2k = replace(
        q_out_4k,
        max_rows=2048,
        expected_m=2048,
        in_features=2560,
        out_features=16384,
    )
    cfg_in_2k = DENSE_TUNING.default_config(q_in_2k, GB10)
    assert cfg_in_2k.backend == "cutedsl"
    lowering_in_2k = _configured_lowering(q_in_2k, cfg_in_2k, GB10)
    assert lowering_in_2k.mma_tiler_mn == (128, 128)
    assert lowering_in_2k.tile_k == 64

    # Blockscaled quantized_query exposes alpha_mode="unit" for mxfp8 so cuBLAS is eligible.
    from b12x.gemm.blockscaled._tuning import quantized_query

    bs_q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8192,
        in_features=6144,
        padded_in_features=6144,
        out_features=2560,
        expected_m=8192,
    )
    qq = quantized_query(bs_q, expected_m=8192)
    assert qq.alpha_mode == "unit"
    assert DENSE_TUNING.default_config(qq, GB10).backend == "cublas"
    from b12x.gemm.blockscaled._preparation import _dense_lowering
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig

    assert (
        _dense_lowering(
            bs_q, BlockscaledConfig(mode="quantized"), SimpleNamespace(identity=GB10)
        ).cublas_mxfp8
        is True
    )

