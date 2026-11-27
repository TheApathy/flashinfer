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
    assert sum_calls, "expected deterministic W4A16TopKSum launches to be compiled"
