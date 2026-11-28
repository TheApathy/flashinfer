# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests ensuring W4A16 MoE honors deterministic_output=True."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from b12x.moe.fused_moe import _impl, _preparation
from b12x.moe.fused_moe._tuning import MoeDecodeConfig, MoeDecodeQuery
from b12x.preparation import FrozenMapping


def test_w4a16_core_workspace_plan_preserves_deterministic_output_and_disables_atomic_prefill(
    monkeypatch,
):
    monkeypatch.setattr(_impl, "get_num_sm", lambda _device: 48)
    monkeypatch.setattr(
        "b12x.moe._shared.kernels.w4a16.host.prefill_fused_sum_eligible",
        lambda *, enabled, **_kwargs: bool(enabled),
    )

    plan_det = _impl._plan_core_workspace(
        "w4a16",
        "w4a16",
        state_E=64,
        weight_E=64,
        k=2560,
        n=1280,
        num_topk=8,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        routed_rows=512,
        max_rows=512,
        activation="silu",
        w4a16_prefill_fused_sum=True,
        deterministic_output=True,
    )
    assert plan_det.deterministic_output is True
    assert plan_det.prefill_fused_sum_fp32 is False

    plan_fast = _impl._plan_core_workspace(
        "w4a16",
        "w4a16",
        state_E=64,
        weight_E=64,
        k=2560,
        n=1280,
        num_topk=8,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        routed_rows=512,
        max_rows=512,
        activation="silu",
        w4a16_prefill_fused_sum=True,
        deterministic_output=False,
    )
    assert plan_fast.deterministic_output is False
    assert plan_fast.prefill_fused_sum_fp32 is True


def test_w4a16_lower_caps_disables_prefill_fused_sum_when_deterministic():
    query = MoeDecodeQuery(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="modelopt_nvfp4",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=64,
        hidden_size=2560,
        intermediate_size=1280,
        top_k=8,
        num_tokens=64,
        routed_rows=512,
        route_num_experts=64,
        route_logits_dtype="bfloat16",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=True,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        weight_layouts=("packed",),
        w4a16_weight_layout="packed",
        w4a16_scale_format="e4m3_k16",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe="nvfp4",
        controls=FrozenMapping({"w4a16_prefill_fused_sum": True}),
    )
    config = MoeDecodeConfig(
        backend="w4a16", route_planner="internal", max_active_clusters=None
    )
    weight_plan = _impl.plan_b12x_fp4_moe_weights(
        quant_modes=("w4a16",),
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=64,
        hidden_size=2560,
        intermediate_size=1280,
    )
    caps = _preparation._lower_caps(query, config, weight_plan, torch.device("cpu"))
    assert caps.deterministic_output is True
    assert caps.w4a16_prefill_fused_sum is False


def test_prewarm_w4a16_skips_atomic_tc_decode_and_prefill_sum_when_deterministic(
    monkeypatch,
):
    # Ensure execution.py binds the real compile_w4a16_fused_moe before monkeypatching.
    from b12x.moe._shared.kernels.w4a16.kernel import execution as _w4a16_execution  # noqa: F401

    fused_calls: list[dict] = []
    sum_calls: list[dict] = []

    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(
            multi_processor_count=48,
            shared_memory_per_block_optin=99 * 1024,
        ),
    )
    monkeypatch.setattr(
        "b12x.moe._shared.kernels.w4a16.kernel.buffers._rot_scales_dummy",
        lambda _d: None,
    )
    monkeypatch.setattr(
        "b12x.moe._shared.kernels.w4a16.kernel.fused_launch.compile_w4a16_fused_moe",
        lambda **kwargs: fused_calls.append(kwargs) or SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(
        "b12x.moe._shared.kernels.w4a16.kernel.sum_launch.compile_w4a16_topk_sum",
        lambda **kwargs: sum_calls.append(kwargs) or SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(
        "b12x.moe._shared.kernels.w4a16.kernel.execution.pack_topk_routes_by_expert",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *args, **kwargs: torch.zeros(
            args[0] if isinstance(args[0], tuple) else args,
            dtype=kwargs.get("dtype", torch.int32),
            device="cpu",
        ),
    )

    workspace = SimpleNamespace(
        device=SimpleNamespace(type="cuda", index=0),
        dtype=torch.bfloat16,
        full_rotation=False,
        activation="silu",
        k=2560,
        n=1280,
        weight_E=64,
        route_E=64,
        num_topk=8,
        route_block_size_m=None,
        trellis_bits=0,
        trellis_codebook=None,
        trellis_tile_config=None,
        trellis_pair_kinds=None,
        intermediate_hadamard=False,
        packed_route_indices=torch.zeros(64, dtype=torch.int32),
        block_expert_ids=torch.zeros(64, dtype=torch.int32),
        packed_route_count=torch.zeros(1, dtype=torch.int32),
        expert_offsets=torch.zeros(65, dtype=torch.int32),
        planned_fused_moe_launches={},
        planned_topk_sum_launches={},
        planned_mapped_direct_launches={},
        planned_direct_topk_launches={},
        planned_tc_decode_launches={},
        planned_scale_format="e4m3_k16",
        planned_weight_layout="packed",
    )

    _impl._prewarm_w4a16_planned_launches(
        workspace,
        token_counts=(8, 64),
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        scale_format="e4m3_k16",
        weight_layout="packed",
        w13_layout="w13",
        collect_activation_amax=False,
        prefill_fused_sum=True,
        deterministic_output=True,
    )

    assert workspace.planned_tc_decode_launches == {}
    assert workspace.planned_mapped_direct_launches == {}
    assert fused_calls, "expected general W4A16 fused launches to be compiled"
    assert all(not call.get("tc_decode_fused_sum", False) for call in fused_calls)
    assert all(not call.get("prefill_fused_sum_fp32", False) for call in fused_calls)
    assert all(call.get("schedule_whole_tiles", False) for call in fused_calls)
    assert sum_calls, "expected deterministic W4A16TopKSum launches to be compiled"


def test_w4a16_whole_tile_schedule_selects_m_invariant_tiles():
    from b12x.moe._shared.kernels.w4a16.kernel.config import _select_tile_config
    from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel

    fc1_m8 = _select_tile_config(
        problem_m=8,
        problem_n=2560,
        problem_k=2560,
        top_k=8,
        moe_block_size=8,
        sms=48,
        max_shared_mem=99 * 1024,
        force_large_batch_tiles=True,
    )
    fc1_m64 = _select_tile_config(
        problem_m=64,
        problem_n=2560,
        problem_k=2560,
        top_k=8,
        moe_block_size=32,
        sms=48,
        max_shared_mem=99 * 1024,
        force_large_batch_tiles=True,
    )
    assert fc1_m8[:3] == fc1_m64[:3] == (64, 256, 256)

    fc2_m8 = _select_tile_config(
        problem_m=64,
        problem_n=2560,
        problem_k=1280,
        top_k=1,
        moe_block_size=8,
        sms=48,
        max_shared_mem=99 * 1024,
        force_large_batch_tiles=True,
    )
    fc2_m64 = _select_tile_config(
        problem_m=512,
        problem_n=2560,
        problem_k=1280,
        top_k=1,
        moe_block_size=32,
        sms=48,
        max_shared_mem=99 * 1024,
        force_large_batch_tiles=True,
    )
    assert fc2_m8[:3] == fc2_m64[:3] == (64, 256, 256)

    # Packed route-block W4A16 accepts schedule_whole_tiles=True and disables split-K.
    kernel = W4A16FusedMoeKernel(
        size_m=64,
        hidden_size=2560,
        intermediate_size=1280,
        num_experts=64,
        top_k=8,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=256,
        fc1_tile_k=64,
        fc2_tile_n=256,
        fc2_tile_k=64,
        moe_block_size=32,
        max_m_blocks=128,
        schedule_whole_tiles=True,
    )
    assert kernel.schedule_whole_tiles is True
    assert kernel.fc1.schedule_whole_tiles is True
    assert kernel.fc2.schedule_whole_tiles is True
    assert kernel.small_m_splitk is False


def test_w4a16_deterministic_tuning_pins_tile_and_disables_a4_prefill():
    from b12x.moe.fused_moe import _tuning

    device = SimpleNamespace(compute_capability=(12, 1), sm_count=48)
    for num_tokens in (1, 8, 64, 512, 4096):
        query = MoeDecodeQuery(
            quant_mode="w4a16",
            quant_modes=("w4a16",),
            source_format="modelopt_nvfp4",
            activation="silu",
            io_dtype="bfloat16",
            num_experts=64,
            hidden_size=2560,
            intermediate_size=1280,
            top_k=8,
            num_tokens=num_tokens,
            routed_rows=num_tokens * 8,
            route_num_experts=64,
            route_logits_dtype="bfloat16",
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=True,
            swiglu_limit=None,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            w13_layout="w13",
            weight_layouts=("packed",),
            w4a16_weight_layout="packed",
            w4a16_scale_format="e4m3_k16",
            w4a16_block_size_m=None,
            fast_math=True,
            numerical_recipe="nvfp4",
            controls=FrozenMapping({"w4a16_a4_prefill_enabled": True}),
            a4_prefill=True,
        )
        space = _tuning._tuning_parameters(query, device)
        tile_knob = next(k for k in space.knobs if k.name == "w4a16_tile_config")
        route_knob = next(k for k in space.knobs if k.name == "w4a16_route_mode")
        assert tile_knob.values == ((64, 256, 64, 256),)
        assert route_knob.values == ("packed",)

        default_cfg = _tuning._default_config(query, device)
        assert default_cfg.w4a16_route_mode == "packed"
        assert default_cfg.w4a16_tile_config == (64, 256, 64, 256)
        assert default_cfg.w4a16_block_size_m is not None
        assert default_cfg.w4a16_pipeline_stages is not None
        _tuning.validate_moe_decode_config(query, default_cfg, device)

        import pytest

        with pytest.raises(ValueError, match="canonical w4a16_tile_config"):
            _tuning.validate_moe_decode_config(
                query,
                MoeDecodeConfig(
                    backend="w4a16",
                    route_planner="internal",
                    max_active_clusters=None,
                    w4a16_route_mode="packed",
                ),
                device,
            )

        config = default_cfg
        weight_plan = _impl.plan_b12x_fp4_moe_weights(
            quant_modes=("w4a16",),
            source_format="modelopt_nvfp4",
            activation="silu",
            params_dtype=torch.bfloat16,
            num_experts=64,
            hidden_size=2560,
            intermediate_size=1280,
        )
        caps = _preparation._lower_caps(query, config, weight_plan, torch.device("cpu"))
        assert caps.w4a16_a4_prefill_enabled is False


def test_w4a16_cuda_batch_invariant_m8_m64_m512():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    from b12x.moe import fused_moe

    torch.manual_seed(7)
    device = torch.device("cuda:0")
    E, H, I, topk = 64, 2560, 1280, 8
    w13_q = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w13_sf = (torch.rand((E, 2 * I, H // 16), device=device) * 0.25 + 0.05).to(
        torch.float8_e4m3fn
    )
    w13_gs = torch.ones((E,), dtype=torch.float32, device=device)
    w2_q = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    w2_sf = (torch.rand((E, H, I // 16), device=device) * 0.25 + 0.05).to(
        torch.float8_e4m3fn
    )
    w2_gs = torch.ones((E,), dtype=torch.float32, device=device)
    a1_gs = torch.ones((E,), dtype=torch.float32, device=device)
    a2_gs = torch.ones((E,), dtype=torch.float32, device=device)

    weight_plan = fused_moe.plan_weights(
        quant_modes=("w4a16",),
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
    )
    experts = fused_moe.prepare_weights(
        plan=weight_plan,
        params_dtype=torch.bfloat16,
        w1_fp4=w13_q,
        w2_fp4=w2_q,
        w1_global_scale=w13_gs,
        w2_global_scale=w2_gs,
        w1_blockscale=w13_sf,
        w2_blockscale=w2_sf,
        a1_gscale=a1_gs,
        a2_gscale=a2_gs,
    )
    x512 = (torch.randn((512, H), device=device) * 0.5).to(torch.bfloat16)
    topk_ids512 = torch.stack(
        [torch.randperm(E, device=device)[:topk] for _ in range(512)]
    ).to(torch.int32)
    topk_w512 = torch.softmax(
        torch.randn((512, topk), device=device), dim=-1
    ).to(torch.float32)

    def run_case(M: int, bm: int) -> torch.Tensor:
        caps = fused_moe.Caps(
            device=device,
            max_tokens=M,
            num_topk=topk,
            weight_plan=weight_plan,
            quant_mode="w4a16",
            deterministic_output=True,
            w4a16_block_size_m=bm,
        )
        p = fused_moe.plan(caps)
        scratch = {
            spec.name: torch.empty(spec.nbytes, dtype=torch.uint8, device=device)
            for spec in p.scratch_specs()
        }
        out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        b = fused_moe.bind(
            p,
            scratch=scratch,
            a=x512[:M],
            experts=experts,
            topk_weights=topk_w512[:M],
            topk_ids=topk_ids512[:M],
            output=out,
        )
        fused_moe.run(binding=b)
        torch.cuda.synchronize()
        return out

    out8_bm8 = run_case(8, 8)
    out64_bm32 = run_case(64, 32)
    out64_bm8 = run_case(64, 8)
    out512_bm32 = run_case(512, 32)
    assert torch.equal(out8_bm8, out64_bm8[:8]), (
        f"M=8(bm=8) vs M=64(bm=8) max_diff={(out8_bm8 - out64_bm8[:8]).abs().max().item()}"
    )
    assert torch.equal(out8_bm8, out64_bm32[:8]), (
        f"M=8(bm=8) vs M=64(bm=32) max_diff={(out8_bm8 - out64_bm32[:8]).abs().max().item()}"
    )
    assert torch.equal(out64_bm32, out512_bm32[:64]), (
        f"M=64(bm=32) vs M=512(bm=32) max_diff={(out64_bm32 - out512_bm32[:64]).abs().max().item()}"
    )
