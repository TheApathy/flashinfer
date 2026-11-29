# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, parity, and microbenchmark tests for HyperConnection combine_norm L2 grid and warp tuning."""

from __future__ import annotations

from dataclasses import replace
import inspect
import statistics

import pytest
import torch

from b12x.norm import hyperconnection as hc
from b12x.norm.hyperconnection import _cute, _tuning
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

from ..conftest import require_b12x


def _combine_norm_query(
    *,
    max_tokens: int,
    hidden_size: int = 2560,
    streams: int = 4,
    effort: str = "default",
    weight_dtype: str = "float32",
    zero_centered: bool = False,
    output_mode: str = "provided",
) -> _tuning.HyperConnectionQuery:
    return _tuning.HyperConnectionQuery(
        dtype="bfloat16",
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        streams=streams,
        lowrank=320,
        operation="combine_norm",
        output_mode=output_mode,
        weight_dtype=weight_dtype,
        zero_centered=zero_centered,
        autotune_effort=effort,
    )


def _reference_combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    weight: torch.Tensor,
    *,
    streams: int,
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined = hc.reference.combine(
        state,
        block_output,
        injection_logits,
        streams=streams,
    )
    normalized = hc.reference.grouped_rmsnorm(
        combined,
        weight,
        streams=streams,
        eps=eps,
        zero_centered=zero_centered,
    )
    return combined, normalized


@pytest.mark.parametrize("max_tokens", [1, 8, 32, 128, 129, 4096])
def test_combine_norm_exposes_8_10_16_warps_across_token_counts(
    max_tokens: int,
) -> None:
    query = _combine_norm_query(max_tokens=max_tokens, hidden_size=2560)
    space = _tuning.TUNING.parameter_space(query, None)
    warp_choices = {choice["reduction_num_warps"] for choice in space.configurations()}
    assert warp_choices == {8, 10, 16}

    default = _tuning.TUNING.default_config(query, None)
    assert default.reduction_num_warps == 10
    _tuning.TUNING.validate_config(query, default, None)
    default_assignment = {
        key: value for key, value in default.to_dict().items() if key != "backend"
    }
    assert default_assignment in [dict(choice) for choice in space.configurations()]


@pytest.mark.parametrize("effort", ["off", "default", "audit"])
@pytest.mark.parametrize(
    "hidden_size,expected_default,expected_space",
    [
        (2560, 10, {8, 10, 16}),
        (2048, 8, {8, 10, 16}),
        (5120, 8, {8, 10, 16}),
        (2559, 8, {8}),
        (2561, 8, {8}),
    ],
)
def test_combine_norm_default_and_validation(
    effort: str,
    hidden_size: int,
    expected_default: int,
    expected_space: set[int],
) -> None:
    query = _combine_norm_query(
        max_tokens=4096,
        hidden_size=hidden_size,
        effort=effort,
    )
    default = _tuning.TUNING.default_config(query, None)
    assert default.reduction_num_warps == expected_default
    _tuning.TUNING.validate_config(query, default, None)

    space = _tuning.TUNING.parameter_space(query, None)
    warp_choices = {choice["reduction_num_warps"] for choice in space.configurations()}
    assert warp_choices == expected_space

    for valid_warps in expected_space:
        _tuning.TUNING.validate_config(
            query,
            replace(default, reduction_num_warps=valid_warps),
            None,
        )

    for invalid_warps in (1, 2, 4, 12, 32):
        with pytest.raises(ValueError, match="reduction_num_warps"):
            _tuning.TUNING.validate_config(
                query,
                replace(default, reduction_num_warps=invalid_warps),
                None,
            )

    if hidden_size % 8 != 0:
        for packed_only in (10, 16):
            with pytest.raises(ValueError, match="reduction_num_warps"):
                _tuning.TUNING.validate_config(
                    query,
                    replace(default, reduction_num_warps=packed_only),
                    None,
                )


def test_packed_combine_norm_geometry_and_l2_grid_invariants() -> None:
    k8 = _cute._PackedCombineNorm(4, 2560, zero_centered=False, fp32_weight=True, threads=256)
    k10 = _cute._PackedCombineNorm(4, 2560, zero_centered=False, fp32_weight=True, threads=320)
    k16 = _cute._PackedCombineNorm(4, 2560, zero_centered=False, fp32_weight=True, threads=512)
    assert (k8.packs, k8.items, k8._WARPS) == (320, 2, 8)
    assert (k10.packs, k10.items, k10._WARPS) == (320, 1, 10)
    assert (k16.packs, k16.items, k16._WARPS) == (320, 1, 16)

    # Verify the stream-inner 1D CTA mapping is a bijection that co-schedules
    # all streams of each token in consecutive blockIdx.x positions, including
    # token counts above CUDA's 65535 grid.y limit.
    streams = 4
    for tokens in (1, 8, 32, 4096, 70000):
        total_ctas = tokens * streams
        for token in (0, tokens // 2, tokens - 1):
            base = token * streams
            mapped = [
                ((base + s) // streams, (base + s) % streams) for s in range(streams)
            ]
            assert mapped == [(token, s) for s in range(streams)]
        assert (total_ctas - 1) // streams == tokens - 1
        assert (total_ctas - 1) % streams == streams - 1

    # Verify the CuTe kernels launch streams on the fast-varying blockIdx.x axis
    # and use non-coherent loads for read-only block_output and weight tensors.
    for cls in (_cute._PackedCombineNorm, _cute._CombineNorm, _cute._Combine):
        call_src = inspect.getsource(cls.__call__)
        kernel_src = inspect.getsource(cls.kernel)
        assert "tokens * Int32(self.streams)" in call_src
        assert "row_i // Int64(self.streams)" in kernel_src
        assert "row_i % Int64(self.streams)" in kernel_src

    packed_src = inspect.getsource(_cute._PackedCombineNorm.kernel)
    assert "ld_global_nc_v4_u32(output_base" in packed_src
    assert "ld_global_nc_v4_u32(\n" in packed_src or "ld_global_nc_v4_u32(weight_base" in packed_src
    assert "ld_global_v4_u32(state_base" in packed_src


def test_direct_cute_combine_norm_validates_warp_counts() -> None:
    state = torch.empty((1, 10240), dtype=torch.bfloat16)
    block = torch.empty((1, 2560), dtype=torch.bfloat16)
    logits = torch.empty((1, 4), dtype=torch.bfloat16)
    weight = torch.empty((10240,), dtype=torch.float32)
    out_c = torch.empty_like(state)
    out_n = torch.empty_like(state)

    with pytest.raises(ValueError, match="reduction_num_warps"):
        _cute.combine_norm(
            state,
            block,
            logits,
            weight,
            out_c,
            out_n,
            eps=1e-6,
            streams=4,
            hidden_size=2560,
            zero_centered=False,
            reduction_num_warps=12,
        )

    with pytest.raises(ValueError, match="reduction_num_warps"):
        _cute.combine_norm(
            state[:, : 4 * 2559],
            block[:, :2559],
            logits,
            weight[: 4 * 2559],
            out_c[:, : 4 * 2559],
            out_n[:, : 4 * 2559],
            eps=1e-6,
            streams=4,
            hidden_size=2559,
            zero_centered=False,
            reduction_num_warps=10,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens", [1, 8, 32, 4096])
@pytest.mark.parametrize("num_warps", [8, 10, 16])
@pytest.mark.parametrize(
    "weight_dtype,zero_centered",
    [
        (torch.float32, False),
        (torch.bfloat16, True),
        (torch.bfloat16, False),
    ],
)
@pytest.mark.parametrize("alias_state", [False, True])
def test_cuda_combine_norm_l2_grid_parity(
    tokens: int,
    num_warps: int,
    weight_dtype: torch.dtype,
    zero_centered: bool,
    alias_state: bool,
) -> None:
    device = require_b12x()
    streams, hidden_size, eps = 4, 2560, 1e-6
    width = streams * hidden_size
    generator = torch.Generator(device=device).manual_seed(20261127 + tokens + num_warps)

    state_init = (
        torch.randn((tokens, width), generator=generator, device=device, dtype=torch.bfloat16)
        * 0.5
    )
    state = state_init.clone()
    block_output = (
        torch.randn(
            (tokens, hidden_size), generator=generator, device=device, dtype=torch.bfloat16
        )
        * 0.5
    )
    merged_logits = torch.randn(
        (tokens, 336), generator=generator, device=device, dtype=torch.bfloat16
    )
    injection_logits = merged_logits[:, 320:324]
    weight = (
        torch.randn((width,), generator=generator, device=device, dtype=weight_dtype) * 0.25
    )
    if not zero_centered:
        weight.add_(1.0)

    combined_out = state if alias_state else torch.empty_like(state)
    normalized_out = torch.empty_like(state)

    plan = hc.plan(
        hc.Caps(
            device=device,
            max_tokens=tokens,
            hidden_size=hidden_size,
            streams=streams,
            lowrank=320,
        ),
        override=hc.HyperConnectionConfig(
            backend="cutedsl",
            reduction_block_h=4096,
            pointwise_block=256,
            reduction_num_warps=num_warps,
        ),
        invocation=FrozenMapping(
            {
                "operation": "combine_norm",
                "output_mode": "provided",
                "zero_centered": zero_centered,
                "weight_dtype": str(weight_dtype).removeprefix("torch."),
                "eps": eps,
            }
        ),
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="combine_norm_l2_parity",
                    prepare_call=lambda prepared: PreparedCall(
                        run=lambda: prepared.launch(
                            state_init.clone(),
                            block_output,
                            injection_logits,
                            weight,
                            torch.empty_like(state_init),
                            torch.empty_like(state_init),
                            eps=eps,
                        )
                    ),
                ),
            )
        )
        actual_combined, actual_normalized = hc.run_combine_norm(
            state,
            block_output,
            injection_logits,
            weight,
            eps=eps,
            plan=plan,
            zero_centered=zero_centered,
            out=(combined_out, normalized_out),
        )
        torch.cuda.synchronize(device)

    expected_combined, expected_normalized = _reference_combine_norm(
        state_init,
        block_output,
        injection_logits,
        weight,
        streams=streams,
        eps=eps,
        zero_centered=zero_centered,
    )

    if alias_state:
        assert actual_combined.data_ptr() == state.data_ptr()
    else:
        torch.testing.assert_close(state, state_init, rtol=0, atol=0)

    torch.testing.assert_close(actual_combined, expected_combined, rtol=0.01, atol=0.016)
    torch.testing.assert_close(
        actual_normalized, expected_normalized, rtol=0.01, atol=0.032
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens", [1, 8, 32, 4096])
@pytest.mark.parametrize("alias_state", [False, True])
def test_cuda_combine_l2_grid_parity(tokens: int, alias_state: bool) -> None:
    device = require_b12x()
    streams, hidden_size = 4, 2560
    width = streams * hidden_size
    generator = torch.Generator(device=device).manual_seed(20261128 + tokens)

    state_init = (
        torch.randn((tokens, width), generator=generator, device=device, dtype=torch.bfloat16)
        * 0.5
    )
    state = state_init.clone()
    block_output = (
        torch.randn(
            (tokens, hidden_size), generator=generator, device=device, dtype=torch.bfloat16
        )
        * 0.5
    )
    injection_logits = torch.randn(
        (tokens, 336), generator=generator, device=device, dtype=torch.bfloat16
    )[:, 320:324]
    out = state if alias_state else torch.empty_like(state)

    plan = hc.plan(
        hc.Caps(
            device=device,
            max_tokens=tokens,
            hidden_size=hidden_size,
            streams=streams,
            lowrank=320,
        ),
        invocation=FrozenMapping(
            {
                "operation": "combine",
                "output_mode": "provided",
            }
        ),
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="combine_l2_parity",
                    prepare_call=lambda prepared: PreparedCall(
                        run=lambda: prepared.launch(
                            state_init.clone(),
                            block_output,
                            injection_logits,
                            torch.empty_like(state_init),
                        )
                    ),
                ),
            )
        )
        actual = hc.run_combine(
            state,
            block_output,
            injection_logits,
            plan=plan,
            out=out,
        )
        torch.cuda.synchronize(device)

    expected = hc.reference.combine(
        state_init,
        block_output,
        injection_logits,
        streams=streams,
    )
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.016)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens", [8, 32, 4096])
def test_cuda_combine_norm_warp_microbenchmark(tokens: int) -> None:
    device = require_b12x()
    streams, hidden_size, eps = 4, 2560, 1e-6
    width = streams * hidden_size
    generator = torch.Generator(device=device).manual_seed(20261129 + tokens)

    state = (
        torch.randn((tokens, width), generator=generator, device=device, dtype=torch.bfloat16)
        * 0.3
    )
    block_output = (
        torch.randn(
            (tokens, hidden_size), generator=generator, device=device, dtype=torch.bfloat16
        )
        * 0.2
    )
    injection_logits = torch.randn(
        (tokens, 336), generator=generator, device=device, dtype=torch.bfloat16
    )[:, 320:324]
    weight = 1.0 + torch.randn((width,), generator=generator, device=device, dtype=torch.float32) * 0.03
    combined = torch.empty_like(state)
    normalized = torch.empty_like(state)

    expected_combined, expected_normalized = _reference_combine_norm(
        state,
        block_output,
        injection_logits,
        weight,
        streams=streams,
        eps=eps,
        zero_centered=False,
    )

    # Ideal L2-hit byte traffic: read state + combined write + normalized write
    # + single read of block_output per token + logits + L2-resident FP32 weight.
    ideal_bytes = (
        tokens * (3 * width * 2 + hidden_size * 2 + streams * 2) + width * 4
    )
    repeats = 20 if tokens >= 4096 else 100
    samples = 11

    results: dict[int, tuple[float, float]] = {}
    for num_warps in (8, 10, 16):
        plan = hc.plan(
            hc.Caps(
                device=device,
                max_tokens=tokens,
                hidden_size=hidden_size,
                streams=streams,
                lowrank=320,
            ),
            override=hc.HyperConnectionConfig(
                backend="cutedsl",
                reduction_block_h=4096,
                pointwise_block=256,
                reduction_num_warps=num_warps,
            ),
            invocation=FrozenMapping(
                {
                    "operation": "combine_norm",
                    "output_mode": "provided",
                    "zero_centered": False,
                    "weight_dtype": "float32",
                    "eps": eps,
                }
            ),
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"combine_norm_bench_w{num_warps}",
                        prepare_call=lambda prepared: PreparedCall(
                            run=lambda: prepared.launch(
                                state,
                                block_output,
                                injection_logits,
                                weight,
                                combined,
                                normalized,
                                eps=eps,
                            )
                        ),
                    ),
                )
            )
            # Warmup and verify parity for every candidate warp count.
            for _ in range(5):
                hc.run_combine_norm(
                    state,
                    block_output,
                    injection_logits,
                    weight,
                    eps=eps,
                    plan=plan,
                    zero_centered=False,
                    out=(combined, normalized),
                )
            torch.cuda.synchronize(device)
            torch.testing.assert_close(combined, expected_combined, rtol=0.01, atol=0.016)
            torch.testing.assert_close(
                normalized, expected_normalized, rtol=0.01, atol=0.032
            )

            sample_us: list[float] = []
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for _ in range(samples):
                start.record()
                for _ in range(repeats):
                    hc.run_combine_norm(
                        state,
                        block_output,
                        injection_logits,
                        weight,
                        eps=eps,
                        plan=plan,
                        zero_centered=False,
                        out=(combined, normalized),
                    )
                end.record()
                torch.cuda.synchronize(device)
                sample_us.append(start.elapsed_time(end) * 1000.0 / repeats)

            median_us = statistics.median(sample_us)
            gb_per_s = (ideal_bytes / 1e9) / (median_us / 1e6)
            results[num_warps] = (median_us, gb_per_s)

    summary = ", ".join(
        f"warps={warps}: {us:.2f} us ({gbps:.1f} GB/s)"
        for warps, (us, gbps) in results.items()
    )
    print(f"[combine_norm M={tokens} S={streams} H={hidden_size}] {summary}")
    assert all(us > 0.0 for us, _ in results.values())


def test_combine_norm_stream_residual_l2_threshold() -> None:
    l2_24m = 24 * 1024 * 1024
    # 4 streams x 2560 BF16 = 20 KiB/token -> half-L2 is 12 MiB (~614 tokens).
    assert not _cute._stream_combine_norm_residual(1, 4, 2560, l2_24m)
    assert not _cute._stream_combine_norm_residual(512, 4, 2560, l2_24m)
    assert _cute._stream_combine_norm_residual(1024, 4, 2560, l2_24m)
    assert _cute._stream_combine_norm_residual(16384, 4, 2560, l2_24m)
    assert not _cute._stream_combine_norm_residual(16384, 4, 2560, 0)
    k_stream = _cute._PackedCombineNorm(
        4, 2560, zero_centered=False, fp32_weight=True, threads=320, stream_residual=True
    )
    assert k_stream.stream_residual is True
