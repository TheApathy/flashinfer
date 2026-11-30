"""Projection rounding, capacity, aliasing, and captured stream-gate execution."""

from dataclasses import replace
import inspect

import numpy as np
import pytest
import torch

from b12x.gemm import hyperconnection_gate as gate
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x._lib.runtime_control import kernel_resolution_guard
from ..conftest import require_b12x


def operands(rows, hidden=2560, streams=4, rank=320, capacity=None):
    require_b12x()
    torch.manual_seed(2153)
    options = dict(device="cuda", dtype=torch.bfloat16)
    return (
        torch.randn(rows, rank, **options) * 0.125,
        torch.randn(streams * hidden, rank, **options) * 0.125,
        torch.randn(rows, streams * hidden, **options),
        torch.empty(rows, hidden, **options),
        torch.empty(capacity or rows, streams * hidden, **options),
    )


def prepared(session, tensors, config):
    x, w, v, out, workspace = tensors
    plan = gate.plan(
        gate.Query(
            max_rows=x.shape[0],
            hidden_size=out.shape[1],
            streams=v.shape[1] // out.shape[1],
            rank=x.shape[1],
        ),
        override=config,
    )
    session.prepare(
        (
            plan.request(
                name="gate",
                prepare_call=lambda state: PreparedCall(
                    run=lambda: state.run(x, w, v, out, workspace)
                ),
            ),
        )
    )
    return plan


@pytest.mark.parametrize(
    "shape",
    [
        (1, 17, 1, 32),
        (6, 33, 2, 48),
        (48, 64, 8, 32),
        (129, 2560, 4, 320),
        (4096, 2560, 4, 320),
    ],
)
def test_fused_projection_matches_bf16_rounding_and_stream_tails(shape):
    tensors = operands(*shape)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gate.run(x, w, v, out=out, workspace=workspace, plan=plan)
        for scale in (0.01, 0.125, 1, 4):
            x.normal_(std=scale)
            v.normal_(std=scale)
            v[0].zero_()
            reference = gate.reference(x, w, v, streams=shape[2])
            out.fill_(float("nan"))
            workspace.fill_(float("nan"))
            before = torch.cuda.memory_allocated()
            with kernel_resolution_guard("captured hyperconnection gate"):
                graph.replay()
                torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == before
            torch.testing.assert_close(out, reference, rtol=0.008, atol=0.002)
            assert not out[0].count_nonzero()


@pytest.mark.parametrize("implementation", ["torch", "mma", "simt", "tc"])
def test_existing_projection_paths_reuse_the_same_contract(implementation):
    tensors = operands(6)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config(implementation=implementation))
        torch.testing.assert_close(
            out, gate.reference(x, w, v, streams=4), rtol=0.008, atol=0.002
        )
        assert plan.selection.config.implementation == implementation


def test_live_prefix_reuses_compiled_program_and_preserves_workspace_tail():
    x, w, v, out, workspace = tensors = operands(17, capacity=32)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        for rows in (1, 6, 0, 17, 3):
            workspace.fill_(19)
            with kernel_resolution_guard("live gate prefix"):
                gate.run(
                    x[:rows],
                    w,
                    v[:rows],
                    out=out[:rows],
                    workspace=workspace,
                    plan=plan,
                )
            torch.testing.assert_close(
                out[:rows],
                gate.reference(x[:rows], w, v[:rows], streams=4),
                rtol=0.008,
                atol=0.002,
            )
            assert torch.all(workspace == 19)


def test_gate_rejects_aliases_and_mismatched_geometry():
    x, w, v, out, workspace = tensors = operands(6)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        with pytest.raises(ValueError, match="overlap"):
            gate.run(x, w, v, out=out, workspace=v, plan=plan)
        with pytest.raises(ValueError, match="prepared shapes"):
            gate.run(x[:, :16], w, v, out=out, workspace=workspace, plan=plan)
        with pytest.raises(ValueError, match="workspace"):
            gate.run(x, w, v, out=out, workspace=workspace[:3], plan=plan)


def test_complete_gate_tuning_includes_fusion_and_eligible_projection_plans():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING

    query = gate.Query(max_rows=6, hidden_size=2560, streams=4, rank=320)
    choices = tuple(TUNING.parameter_space(query, None).configurations())
    assert {c["implementation"] for c in choices} == {
        "fused",
        "simt",
        "mma",
        "tc",
        "torch",
    }
    for choice in choices:
        TUNING.validate_config(query, gate.Config(**dict(choice)), None)
    with pytest.raises(ValueError, match="streams"):
        TUNING.validate_query(replace(query, streams=3), None)
    with pytest.raises(ValueError, match="multiple of 16"):
        TUNING.validate_query(replace(query, rank=17), None)
    for field, value in (("hidden_size", 65537), ("max_rows", 2**31), ("rank", 2**31)):
        with pytest.raises(ValueError, match="supported indexing"):
            TUNING.validate_query(replace(query, **{field: value}), None)


def test_other_architectures_retain_existing_projection_candidates():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING

    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(10, 3),
        sm_count=128,
        product_name="non-sm12x-test",
    )
    query = gate.Query(max_rows=6, hidden_size=2560, streams=4, rank=320)
    choices = tuple(TUNING.parameter_space(query, device).configurations())
    assert {c["implementation"] for c in choices} == {"simt", "mma", "tc", "torch"}
    assert TUNING.default_config(query, device).implementation != "fused"
    with pytest.raises(ValueError, match="SM120 or SM121"):
        TUNING.validate_config(query, gate.Config(), device)


def test_fused_tuning_space_exposes_large_m_and_eight_warp_configs():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING

    assert TUNING.config_schema_version == 1
    assert TUNING.candidate_contract_version == 2

    query = gate.Query(max_rows=4096, hidden_size=2560, streams=4, rank=320)
    for capability, sm_count, name in (
        ((12, 0), 188, "sm120-test"),
        ((12, 1), 48, "sm121-test"),
    ):
        device = DeviceIdentity(
            vendor="nvidia",
            compute_capability=capability,
            sm_count=sm_count,
            product_name=name,
        )
        default = TUNING.default_config(query, device)
        assert default == gate.Config(
            tile_m=128, tile_h=32, tile_k=64, num_warps=8, num_stages=3
        )
        TUNING.validate_config(query, default, device)
        small_query = gate.Query(max_rows=16, hidden_size=2560, streams=4, rank=320)
        assert TUNING.default_config(small_query, device) == gate.Config()

        fused_choices = [
            choice
            for choice in TUNING.parameter_space(query, device).configurations()
            if choice["implementation"] == "fused"
        ]
        assert {choice["tile_m"] for choice in fused_choices} == {16, 32, 64, 128}
        assert {choice["tile_h"] for choice in fused_choices} == {16, 32, 64}
        assert {choice["num_warps"] for choice in fused_choices} == {4, 8}

        for expected in (
            gate.Config(tile_m=64, tile_h=64, tile_k=64, num_warps=8, num_stages=3),
            gate.Config(tile_m=128, tile_h=32, tile_k=64, num_warps=8, num_stages=3),
            gate.Config(tile_m=128, tile_h=16, tile_k=64, num_warps=4, num_stages=2),
        ):
            TUNING.validate_config(query, expected, device)
            assert any(
                gate.Config(**dict(choice)) == expected for choice in fused_choices
            )


def test_fused_tuning_rejects_oversized_accumulators_and_invalid_warps():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING

    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="sm121-test",
    )
    query_s4 = gate.Query(max_rows=4096, hidden_size=2560, streams=4, rank=320)
    query_s8 = gate.Query(max_rows=4096, hidden_size=2560, streams=8, rank=320)

    # Accumulator footprint limit is tile_m * tile_h * streams <= 16384.
    for query, tile_m, tile_h in (
        (query_s4, 128, 64),
        (query_s8, 64, 64),
        (query_s8, 128, 32),
    ):
        with pytest.raises(ValueError, match="accumulator footprint"):
            TUNING.validate_config(
                query, gate.Config(tile_m=tile_m, tile_h=tile_h, num_warps=8), device
            )
        fused_choices = [
            choice
            for choice in TUNING.parameter_space(query, device).configurations()
            if choice["implementation"] == "fused"
        ]
        assert all(
            choice["tile_m"] * choice["tile_h"] * query.streams <= 16384
            for choice in fused_choices
        )

    for bad_warps in (1, 2, 6, 16):
        with pytest.raises(ValueError, match="warp count"):
            TUNING.validate_config(query_s4, gate.Config(num_warps=bad_warps), device)

    for bad_tile_m in (8, 96, 256):
        with pytest.raises(ValueError, match="M tile size"):
            TUNING.validate_config(query_s4, gate.Config(tile_m=bad_tile_m), device)

    for bad_tile_h in (8, 128):
        with pytest.raises(ValueError, match="H tile size"):
            TUNING.validate_config(query_s4, gate.Config(tile_h=bad_tile_h), device)


@pytest.mark.parametrize("streams", [1, 2, 4, 8])
def test_split_stream_reduction_preserves_left_to_right_fp32_order(streams):
    rng = np.random.default_rng(20261127 + streams)
    bm, bh = 16, 16
    # Wide exponent spread makes FP32 non-associativity observable bit-for-bit.
    exponents = rng.integers(-20, 20, size=(bm, streams, bh))
    mantissas = rng.uniform(0.5, 1.5, size=(bm, streams, bh))
    signs = rng.choice([-1.0, 1.0], size=(bm, streams, bh))
    grouped = (signs * mantissas * (2.0**exponents)).astype(np.float32)
    flat = grouped.reshape(bm, streams * bh)

    reference = np.zeros((bm, bh), dtype=np.float32)
    for stream in range(streams):
        reference = reference + grouped[:, stream, :]

    if streams == 1:
        actual = flat
    elif streams == 2:
        permuted = flat.reshape(bm, 2, bh).transpose(0, 2, 1)
        s0, s1 = permuted[..., 0], permuted[..., 1]
        actual = s0 + s1
    elif streams == 4:
        permuted = flat.reshape(bm, 2, 2, bh).transpose(0, 3, 2, 1)
        lo, hi = permuted[..., 0], permuted[..., 1]
        s0, s1 = lo[..., 0], lo[..., 1]
        s2, s3 = hi[..., 0], hi[..., 1]
        actual = ((s0 + s1) + s2) + s3
    else:
        permuted = flat.reshape(bm, 2, 2, 2, bh).transpose(0, 4, 3, 2, 1)
        lo, hi = permuted[..., 0], permuted[..., 1]
        q0, q1 = lo[..., 0], lo[..., 1]
        q2, q3 = hi[..., 0], hi[..., 1]
        s0, s1 = q0[..., 0], q0[..., 1]
        s2, s3 = q1[..., 0], q1[..., 1]
        s4, s5 = q2[..., 0], q2[..., 1]
        s6, s7 = q3[..., 0], q3[..., 1]
        actual = ((((((s0 + s1) + s2) + s3) + s4) + s5) + s6) + s7

    assert np.array_equal(actual.view(np.uint32), reference.view(np.uint32))

    # Verify the same reshape/permute/split index mapping with PyTorch tensors.
    flat_t = torch.from_numpy(flat)
    if streams == 1:
        actual_t = flat_t
    elif streams == 2:
        s0_t, s1_t = flat_t.reshape(bm, 2, bh).permute(0, 2, 1).unbind(-1)
        actual_t = s0_t + s1_t
    elif streams == 4:
        lo_t, hi_t = flat_t.reshape(bm, 2, 2, bh).permute(0, 3, 2, 1).unbind(-1)
        s0_t, s1_t = lo_t.unbind(-1)
        s2_t, s3_t = hi_t.unbind(-1)
        actual_t = ((s0_t + s1_t) + s2_t) + s3_t
    else:
        lo_t, hi_t = flat_t.reshape(bm, 2, 2, 2, bh).permute(0, 4, 3, 2, 1).unbind(-1)
        q0_t, q1_t = lo_t.unbind(-1)
        q2_t, q3_t = hi_t.unbind(-1)
        s0_t, s1_t = q0_t.unbind(-1)
        s2_t, s3_t = q1_t.unbind(-1)
        s4_t, s5_t = q2_t.unbind(-1)
        s6_t, s7_t = q3_t.unbind(-1)
        actual_t = ((((((s0_t + s1_t) + s2_t) + s3_t) + s4_t) + s5_t) + s6_t) + s7_t
    assert torch.equal(
        actual_t.view(torch.int32), torch.from_numpy(reference).view(torch.int32)
    )


def test_projection_gate_kernel_l2_swizzle_and_cache_policies():
    from b12x.gemm.hyperconnection_gate import _kernel

    source = inspect.getsource(_kernel.projection_gate.fn)
    assert 'eviction_policy="evict_last"' in source
    assert 'eviction_policy="evict_first"' in source
    assert "tl.trans(w)" in source
    assert "tl.split(" in source
    assert "GROUP_M: tl.constexpr = 8" in source

    group_m = 8
    for num_pid_m in (1, 2, 7, 8, 9, 32, 64, 129):
        for num_pid_h in (1, 3, 40, 80):
            seen = set()
            for pid_1 in range(num_pid_h):
                for pid_0 in range(num_pid_m):
                    pid = pid_1 * num_pid_m + pid_0
                    num_pid_in_group = group_m * num_pid_h
                    group_id = pid // num_pid_in_group
                    first_pid_m = group_id * group_m
                    group_size_m = min(num_pid_m - first_pid_m, group_m)
                    rem = pid % num_pid_in_group
                    pid_m = first_pid_m + (rem % group_size_m)
                    pid_h = rem // group_size_m
                    assert 0 <= pid_m < num_pid_m
                    assert 0 <= pid_h < num_pid_h
                    if num_pid_m == 1:
                        assert (pid_m, pid_h) == (0, pid_1)
                    seen.add((pid_m, pid_h))
            assert len(seen) == num_pid_m * num_pid_h


@pytest.mark.parametrize(
    "config",
    [
        gate.Config(tile_m=64, tile_h=64, tile_k=64, num_warps=8, num_stages=3),
        gate.Config(tile_m=128, tile_h=32, tile_k=64, num_warps=8, num_stages=3),
        gate.Config(tile_m=128, tile_h=16, tile_k=64, num_warps=4, num_stages=2),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 2560, 4, 320),
        (129, 2560, 4, 320),
        (4096, 2560, 4, 320),
    ],
)
def test_fused_large_tile_and_eight_warp_parity(config, shape):
    tensors = operands(*shape)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, config)
        out.fill_(float("nan"))
        gate.run(x, w, v, out=out, workspace=workspace, plan=plan)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out, gate.reference(x, w, v, streams=shape[2]), rtol=0.008, atol=0.002
        )


def test_custom_op_survives_fullgraph_compilation():
    x, w, v, out, workspace = tensors = operands(6)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())

        def run(x, v):
            return gate.run(x, w, v, out=out, workspace=workspace, plan=plan)

        compiled = torch.compile(run, fullgraph=True)
        for _ in range(2):
            x.normal_(std=0.125)
            v.normal_()
            torch.testing.assert_close(
                compiled(x, v),
                gate.reference(x, w, v, streams=4),
                rtol=0.008,
                atol=0.002,
            )


@pytest.mark.parametrize("implementation", ["fused", "simt"])
def test_compilation_does_not_copy_logit_workspace_capacity(implementation):
    tensors = operands(6, capacity=4096)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config(implementation=implementation))

        def run(x, v):
            return gate.run(x, w, v, out=out, workspace=workspace, plan=plan)

        compiled = torch.compile(run, fullgraph=True)
        compiled(x, v)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profiler:
            compiled(x, v)
            torch.cuda.synchronize()
        kernels = [
            event.name
            for event in profiler.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert len(kernels) == (1 if implementation == "fused" else 2), kernels
        if implementation == "fused":
            assert "projection_gate" in kernels[0]
