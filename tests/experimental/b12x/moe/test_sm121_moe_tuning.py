# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM121 MoE CSF defaults and W4A16 occupancy / A4-prefill warp tuning contract."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.moe.fused_moe import _preparation
from b12x.moe.fused_moe._tuning import TUNING, MoeDecodeConfig, MoeDecodeQuery
from b12x.preparation import DeviceIdentity, FrozenMapping

SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _qwen_w4a16_query(
    *,
    num_tokens: int = 16,
    num_experts: int = 512,
    hidden_size: int = 2560,
    intermediate_size: int = 640,
    top_k: int = 10,
    csf_inline_scales: bool = True,
    a4_prefill: bool | None = False,
    controls: FrozenMapping | None = None,
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="modelopt_nvfp4",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=num_experts,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        weight_layouts=("mma_packed",),
        w4a16_weight_layout="packed",
        w4a16_scale_format="e4m3_k16",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping() if controls is None else controls,
        shared_input_scales=True,
        csf_inline_scales=csf_inline_scales,
        a4_prefill=a4_prefill,
    )


@pytest.mark.parametrize(
    "mode,n,tokens,expected_inline",
    [
        ("nvfp4", 1024, 8, False),
        ("nvfp4", 1024, 16, True),
        ("nvfp4", 1024, 512, True),
        ("nvfp4", 1024, 1024, False),
        ("nvfp4", 1024, 2048, False),
        ("w4a8_mx", 1152, 8, True),
        ("w4a8_mx", 1152, 1024, True),
        ("w4a8_mx", 1152, 4096, False),
        ("w4a16", 640, 8, False),
        ("w4a16", 640, 16, True),
        ("w4a16", 640, 64, True),
    ],
)
def test_sm121_csf_defaults_match_sm120(mode, n, tokens, expected_inline):
    mx = mode == "w4a8_mx"
    experts, top_k = (384, 6) if mx else ((512, 10) if mode == "w4a16" else (288, 8))
    hidden = 5120 if mx else (2560 if mode == "w4a16" else 4096)
    query = replace(
        _qwen_w4a16_query(
            num_tokens=tokens,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=n,
            top_k=top_k,
            csf_inline_scales=True,
            a4_prefill=False if mode == "w4a16" else None,
        ),
        quant_mode=mode,
        quant_modes=(mode,),
        source_format="fp4_e8m0_k32" if mx else "modelopt_nvfp4",
        weight_layouts=("mma_packed",) if mode == "w4a16" else ("qmma_repacked",),
        w4a16_weight_layout="packed" if mode == "w4a16" else None,
        w4a16_scale_format="e4m3_k16" if mode == "w4a16" else None,
    )
    sm120_default = TUNING.configure(query, device=SM120, search=False).default
    sm121_default = TUNING.configure(query, device=SM121, search=False).default
    assert sm121_default.csf_inline_scales is expected_inline
    assert sm120_default.csf_inline_scales is expected_inline
    if mode == "w4a16":
        assert sm121_default == sm120_default


def test_config_deserialization_preserves_legacy_payloads():
    base = MoeDecodeConfig("w4a16", "internal", None, w4a16_route_mode="packed")
    payload = base.to_dict()
    assert payload["w4a16_small_m_occupancy"] == 1
    assert payload["w4a16_a4_prefill_warps"] == 8
    assert MoeDecodeConfig.from_config(FrozenMapping(payload)) == base

    legacy = dict(payload)
    del legacy["w4a16_small_m_occupancy"]
    del legacy["w4a16_a4_prefill_warps"]
    assert MoeDecodeConfig.from_config(FrozenMapping(legacy)) == base

    for field, bad in (
        ("w4a16_small_m_occupancy", True),
        ("w4a16_small_m_occupancy", "2"),
        ("w4a16_a4_prefill_warps", False),
        ("w4a16_a4_prefill_warps", "16"),
    ):
        invalid = dict(payload)
        invalid[field] = bad
        with pytest.raises(TypeError, match=field):
            MoeDecodeConfig.from_config(FrozenMapping(invalid))


@pytest.mark.parametrize("tokens", (8, 16, 32))
def test_w4a16_small_m_occupancy_candidates_and_validation(tokens):
    query = _qwen_w4a16_query(num_tokens=tokens)
    candidates = {
        config for _, config in TUNING.eligible_plan(query, SM121).candidates
    }
    occ2 = {c for c in candidates if c.w4a16_small_m_occupancy == 2}
    assert occ2
    for config in occ2:
        assert config.backend == "w4a16"
        assert config.w4a16_route_mode == "packed"
        assert config.w4a16_block_size_m == 8
        assert replace(config, w4a16_small_m_occupancy=1) in candidates

    three_stage = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        w4a16_tile_config=(128, 128, 128, 128),
        w4a16_block_size_m=8,
        w4a16_pipeline_stages=3,
        w4a16_small_m_occupancy=2,
    )
    assert three_stage in occ2
    assert TUNING.configure(query, device=SM121, override=three_stage).pinned == three_stage

    # Four stages with a 128x128 tile exceed two-CTA/SM shared-memory residency.
    four_stage = replace(three_stage, w4a16_pipeline_stages=4)
    assert four_stage not in candidates
    with pytest.raises(ValueError, match="residency"):
        TUNING.configure(query, device=SM121, override=four_stage)

    # Compact 128-thread tiles still fit two CTAs/SM at four stages.
    narrow_four_stage = replace(
        three_stage,
        w4a16_tile_config=(128, 64, 64, 128),
        w4a16_pipeline_stages=4,
    )
    assert narrow_four_stage in occ2

    # Non-M8 block sizes, invalid values, and unsupported weight/scale formats are rejected.
    with pytest.raises(ValueError, match="must be 1 or 2"):
        TUNING.configure(
            query,
            device=SM121,
            override=replace(three_stage, w4a16_small_m_occupancy=3),
        )
    with pytest.raises(ValueError, match="packed NVFP4 E4M3-K16 M8"):
        TUNING.configure(
            query,
            device=SM121,
            override=replace(three_stage, w4a16_block_size_m=16),
        )
    with pytest.raises(ValueError, match="packed NVFP4 E4M3-K16 M8"):
        TUNING.configure(
            query,
            device=SM121,
            override=MoeDecodeConfig(
                backend="w4a16",
                route_planner="internal",
                max_active_clusters=None,
                w4a16_route_mode="packed",
                w4a16_small_m_occupancy=2,
            ),
        )
    for unsupported in (
        replace(query, w4a16_weight_layout="modelopt"),
        replace(
            query,
            source_format="fp4_e8m0_k32",
            w4a16_scale_format="e8m0_k32",
        ),
        replace(query, a4_prefill=True, csf_inline_scales=False),
    ):
        assert not any(
            c.w4a16_small_m_occupancy == 2
            for _, c in TUNING.eligible_plan(unsupported, SM121).candidates
        )
        with pytest.raises(ValueError, match="packed NVFP4 E4M3-K16 M8"):
            TUNING.configure(unsupported, device=SM121, override=three_stage)


def test_w4a16_a4_prefill_warps_candidates_and_validation():
    controls = FrozenMapping({"w4a16_a4_prefill_enabled": True})
    query = _qwen_w4a16_query(
        num_tokens=512,
        csf_inline_scales=False,
        a4_prefill=True,
        controls=controls,
    )
    default_candidates = {
        config for _, config in TUNING.eligible_plan(query, SM121).candidates
    }
    w8 = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        w4a16_a4_prefill_warps=8,
    )
    w16 = replace(w8, w4a16_a4_prefill_warps=16)
    assert default_candidates == {w8, w16}
    assert TUNING.configure(query, device=SM121, search=False).default == w8
    assert TUNING.configure(query, device=SM121, override=w16).pinned == w16

    audit_candidates = {
        config
        for _, config in TUNING.eligible_plan(
            replace(query, autotune_effort="audit"), SM121
        ).candidates
    }
    assert default_candidates < audit_candidates
    assert {c.w4a16_a4_prefill_warps for c in audit_candidates} == {8, 16}

    with pytest.raises(ValueError, match="must be 8 or 16"):
        TUNING.configure(
            query,
            device=SM121,
            override=replace(w8, w4a16_a4_prefill_warps=4),
        )
    for unsupported in (
        replace(query, a4_prefill=False),
        replace(query, a4_prefill=None),
        replace(query, controls=FrozenMapping({"w4a16_a4_prefill_enabled": False})),
        replace(query, w4a16_weight_layout="modelopt"),
        replace(
            query,
            source_format="fp4_e8m0_k32",
            w4a16_scale_format="e8m0_k32",
        ),
        replace(query, hidden_size=384),
        replace(query, activation="relu2"),
        replace(query, apply_router_weight_on_input=True),
    ):
        assert all(
            c.w4a16_a4_prefill_warps == 8
            for _, c in TUNING.eligible_plan(unsupported, SM121).candidates
        )
        with pytest.raises(ValueError, match="16-warp A4 prefill"):
            TUNING.configure(unsupported, device=SM121, override=w16)


def test_lower_caps_plumbs_occupancy_and_a4_warps():
    from b12x.moe import fused_moe as moe

    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            a4_prefill=True,
        ),
        geometry=moe.MoEGeometry(
            num_experts=64, hidden_size=2560, intermediate_size=640
        ),
    )._impl

    decode_query = _qwen_w4a16_query(
        num_tokens=16,
        num_experts=64,
        csf_inline_scales=False,
        a4_prefill=False,
        controls=FrozenMapping({"w4a16_small_m_occupancy": 2}),
    )
    default_cfg = MoeDecodeConfig("w4a16", "internal", None, w4a16_route_mode="packed")
    explicit_occ1 = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        w4a16_tile_config=(128, 128, 128, 128),
        w4a16_block_size_m=8,
        w4a16_pipeline_stages=4,
        w4a16_small_m_occupancy=1,
    )
    explicit_occ2 = replace(
        explicit_occ1,
        w4a16_pipeline_stages=3,
        w4a16_small_m_occupancy=2,
    )
    device = torch.device("cuda", 0)
    assert (
        _preparation._lower_caps(
            decode_query, default_cfg, weight_plan, device
        ).w4a16_small_m_occupancy
        == 2
    )
    assert (
        _preparation._lower_caps(
            decode_query, explicit_occ1, weight_plan, device
        ).w4a16_small_m_occupancy
        == 1
    )
    assert (
        _preparation._lower_caps(
            replace(decode_query, controls=FrozenMapping({"w4a16_small_m_occupancy": 1})),
            explicit_occ2,
            weight_plan,
            device,
        ).w4a16_small_m_occupancy
        == 2
    )

    prefill_query = _qwen_w4a16_query(
        num_tokens=512,
        num_experts=64,
        csf_inline_scales=False,
        a4_prefill=True,
        controls=FrozenMapping(
            {"w4a16_a4_prefill_enabled": True, "w4a16_a4_prefill_warps": 8}
        ),
    )
    warps16 = replace(default_cfg, w4a16_a4_prefill_warps=16)
    assert (
        _preparation._lower_caps(
            prefill_query, default_cfg, weight_plan, device
        ).w4a16_a4_prefill_warps
        == 8
    )
    assert (
        _preparation._lower_caps(
            prefill_query, warps16, weight_plan, device
        ).w4a16_a4_prefill_warps
        == 16
    )
    legacy_prefill_query = replace(
        prefill_query,
        a4_prefill=None,
        controls=FrozenMapping(
            {"w4a16_a4_prefill_enabled": True, "w4a16_a4_prefill_warps": 16}
        ),
    )
    assert (
        _preparation._lower_caps(
            legacy_prefill_query, default_cfg, weight_plan, device
        ).w4a16_a4_prefill_warps
        == 16
    )


def _median_cuda_ms(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("tokens", (8, 16, 32))
def test_cuda_w4a16_small_m_occupancy_parity_and_bench(tokens):
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared
    from .test_w4a16_a4_prefill import _make_case, _prepare

    experts_n, hidden, inter, top_k = 64, 2560, 640, 10
    case = _make_case(
        700 + tokens,
        intermediate_size=inter,
        hidden_size=hidden,
        num_experts=experts_n,
        top_k=top_k,
    )
    dev = torch.device("cuda")
    a1g = torch.ones((1,), dtype=torch.float32, device=dev)
    a2g = torch.ones((experts_n,), dtype=torch.float32, device=dev)
    prepared = _prepare(case, a1g, a2g, csf=False)

    gen = torch.Generator(device=dev).manual_seed(900 + tokens)
    x = (torch.randn(tokens, hidden, device=dev, generator=gen) * 0.125).to(
        torch.bfloat16
    )
    probs = torch.rand(tokens, experts_n, device=dev, generator=gen)
    ids = torch.topk(probs, top_k, dim=-1).indices.to(torch.int32)
    wts = torch.softmax(
        torch.randn(tokens, top_k, device=dev, generator=gen), dim=-1
    )

    configs = {
        1: MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
            w4a16_tile_config=(128, 128, 128, 128),
            w4a16_block_size_m=8,
            w4a16_pipeline_stages=4,
            w4a16_small_m_occupancy=1,
        ),
        2: MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
            w4a16_tile_config=(128, 128, 128, 128),
            w4a16_block_size_m=8,
            w4a16_pipeline_stages=3,
            w4a16_small_m_occupancy=2,
        ),
    }

    outputs = {}
    timings = {}
    for occ, cfg in configs.items():
        plan = moe.plan_execution(
            experts=prepared,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
            invocation={"a4_prefill": False, "fast_math": True},
            override=cfg,
        )
        output = torch.empty_like(x)

        def allocate(state):
            return tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in state.scratch.scratch_specs()
            )

        def primer(state, out=output):
            scratch = allocate(state)
            binding = state.bind(
                scratch=scratch,
                a=x,
                experts=prepared,
                topk_weights=wts,
                topk_ids=ids,
                output=out,
            )
            return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

        with PreparationSession(device=dev, autotune=False, compile_workers=0) as session:
            req = plan.request(name=f"qwen-occ-{occ}-m{tokens}", prepare_call=primer)
            session.prepare((req,))
            state = require_prepared(req.plan, "moe.decode")
            binding = moe.bind(
                req.plan,
                scratch=allocate(state),
                a=x,
                experts=prepared,
                topk_weights=wts,
                topk_ids=ids,
                output=output,
            )
            assert binding.fused_launch.blocks_per_sm == occ
            outputs[occ] = binding.run().clone()
            timings[occ] = _median_cuda_ms(binding.run)

    torch.testing.assert_close(outputs[2], outputs[1], rtol=1e-2, atol=2e-2)
    print(
        f"[W4A16 E={experts_n} H={hidden} I={inter} M={tokens}] "
        f"occ=1(4stg): {timings[1]:.3f} ms | occ=2(3stg): {timings[2]:.3f} ms | "
        f"speedup: {timings[1] / timings[2]:.2f}x"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_a4_prefill_warps_parity_and_bench():
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared
    from .test_w4a16_a4_prefill import _make_case, _prepare

    experts_n, hidden, inter, top_k, tokens = 64, 2560, 640, 10, 512
    case = _make_case(
        811,
        intermediate_size=inter,
        hidden_size=hidden,
        num_experts=experts_n,
        top_k=top_k,
    )
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, a4_prefill=True),
        geometry=case["plan"].geometry,
    )
    dev = torch.device("cuda")
    a1g = torch.ones((1,), dtype=torch.float32, device=dev)
    a2g = torch.ones((experts_n,), dtype=torch.float32, device=dev)
    prepared = _prepare(case, a1g, a2g, csf=False)

    gen = torch.Generator(device=dev).manual_seed(911)
    x = (torch.randn(tokens, hidden, device=dev, generator=gen) * 0.125).to(
        torch.bfloat16
    )
    probs = torch.rand(tokens, experts_n, device=dev, generator=gen)
    ids = torch.topk(probs, top_k, dim=-1).indices.to(torch.int32)
    wts = torch.softmax(
        torch.randn(tokens, top_k, device=dev, generator=gen), dim=-1
    )

    outputs = {}
    timings = {}
    for warps in (8, 16):
        cfg = MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
            w4a16_a4_prefill_warps=warps,
        )
        plan = moe.plan_execution(
            experts=prepared,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
            invocation={"a4_prefill": True, "fast_math": True},
            override=cfg,
        )
        output = torch.empty_like(x)

        def allocate(state):
            return tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in state.scratch.scratch_specs()
            )

        def primer(state, out=output):
            scratch = allocate(state)
            binding = state.bind(
                scratch=scratch,
                a=x,
                experts=prepared,
                topk_weights=wts,
                topk_ids=ids,
                output=out,
                input_scales_static=True,
            )
            return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

        with PreparationSession(device=dev, autotune=False, compile_workers=0) as session:
            req = plan.request(name=f"qwen-a4-warps-{warps}", prepare_call=primer)
            session.prepare((req,))
            state = require_prepared(req.plan, "moe.decode")
            assert state.scratch.caps.w4a16_a4_prefill_warps == warps
            binding = moe.bind(
                req.plan,
                scratch=allocate(state),
                a=x,
                experts=prepared,
                topk_weights=wts,
                topk_ids=ids,
                output=output,
                input_scales_static=True,
            )
            assert binding.a4_prefill_launches is not None
            outputs[warps] = binding.run().clone()
            timings[warps] = _median_cuda_ms(binding.run)

    torch.testing.assert_close(outputs[16], outputs[8], rtol=0, atol=0)
    print(
        f"[A4-Prefill E={experts_n} H={hidden} I={inter} M={tokens}] "
        f"warps=8: {timings[8]:.3f} ms | warps=16: {timings[16]:.3f} ms | "
        f"speedup: {timings[8] / timings[16]:.2f}x"
    )


def test_deterministic_nvfp4_moe_avoids_micro_backend_across_m():
    for num_tokens in (1, 2, 6, 8, 12, 48, 128):
        det_query = replace(
            _qwen_w4a16_query(
                num_tokens=num_tokens,
                num_experts=512,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
                csf_inline_scales=False,
                a4_prefill=None,
            ),
            quant_mode="nvfp4",
            quant_modes=("nvfp4",),
            weight_layouts=("packed",),
            w4a16_weight_layout=None,
            w4a16_scale_format=None,
            deterministic_output=True,
        )
        det_default = TUNING.configure(det_query, device=SM121, search=False).default
        assert det_default.backend == "dynamic"
        space = TUNING.parameter_space(det_query, device=SM121)
        assert all(choice["backend"] != "micro" for choice in space.configurations())

    fast_query = replace(
        _qwen_w4a16_query(
            num_tokens=6,
            num_experts=512,
            hidden_size=2560,
            intermediate_size=640,
            top_k=10,
            csf_inline_scales=False,
            a4_prefill=None,
        ),
        quant_mode="nvfp4",
        quant_modes=("nvfp4",),
        weight_layouts=("packed",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        deterministic_output=False,
    )
    assert TUNING.configure(fast_query, device=SM121, search=False).default.backend == "micro"
