"""Complete per-invocation HyperConnection defaults and legal launch choices."""

from __future__ import annotations

import math
from dataclasses import dataclass

from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.preparation._efficiency import AutotuneEffort
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)


@dataclass(frozen=True, kw_only=True)
class HyperConnectionQuery:
    dtype: str
    max_tokens: int
    hidden_size: int
    streams: int
    lowrank: int
    operation: str
    output_mode: str = "provided"
    left_dtype: str = "bfloat16"
    right_dtype: str = "bfloat16"
    output_dtype: str = "bfloat16"
    token_mask: bool = False
    eps: float = 1.0e-6
    limit: float = float("inf")
    round_silu: bool = False
    clamp_after_silu: bool = False
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0
    zero_centered: bool = True
    weight_dtype: str = "bfloat16"
    add_residual: bool = False
    gate_stride: int = 0
    paired: bool = False
    autotune_effort: str = "default"
    indexed_rows: int = 0
    index_dtype: str = "int64"
    deterministic_output: bool = False


@dataclass(frozen=True, kw_only=True)
class HyperConnectionConfig:
    backend: str
    reduction_block_h: int
    pointwise_block: int
    reduction_num_warps: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "HyperConnectionConfig":
        expected = {
            "backend",
            "reduction_block_h",
            "pointwise_block",
            "reduction_num_warps",
        }
        if set(payload) != expected:
            raise ValueError(f"HyperConnection config fields must be {expected}")
        return cls(
            backend=str(payload["backend"]),
            reduction_block_h=int(payload["reduction_block_h"]),
            pointwise_block=int(payload["pointwise_block"]),
            reduction_num_warps=int(payload["reduction_num_warps"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "reduction_block_h": self.reduction_block_h,
            "pointwise_block": self.pointwise_block,
            "reduction_num_warps": self.reduction_num_warps,
        }


def _encode(query: HyperConnectionQuery) -> dict[str, object]:
    return {
        name: ("+inf" if name == "limit" and value == float("inf") else value)
        for name in query.__dataclass_fields__
        if name != "deterministic_output" or query.deterministic_output
        for value in (getattr(query, name),)
    }


def _default_config(
    query: HyperConnectionQuery,
    _device: DeviceIdentity | None,
) -> HyperConnectionConfig:
    reduction_block_h = 1 << (query.hidden_size - 1).bit_length()
    if query.operation == "combine_norm":
        reduction_num_warps = (
            8
            if query.deterministic_output
            else 10
            if query.hidden_size % 8 == 0 and query.hidden_size // 8 == 320
            else 8
        )
    elif _uses_triton_reduction(query) and reduction_block_h >= 2048:
        reduction_num_warps = 8
    else:
        reduction_num_warps = 4
    return HyperConnectionConfig(
        backend="cutedsl",
        reduction_block_h=reduction_block_h,
        pointwise_block=min(256, reduction_block_h)
        if query.operation == "gate_mean"
        else 256,
        reduction_num_warps=reduction_num_warps,
    )


def _validate(
    query: HyperConnectionQuery,
    config: HyperConnectionConfig,
    _device: DeviceIdentity | None,
) -> None:
    if config.backend != "cutedsl":
        raise ValueError(f"unsupported HyperConnection backend {config.backend!r}")
    if config.reduction_block_h < query.hidden_size:
        raise ValueError("reduction_block_h must cover hidden_size")
    for name, value in (
        ("reduction_block_h", config.reduction_block_h),
        ("pointwise_block", config.pointwise_block),
    ):
        if value <= 0 or value & (value - 1):
            raise ValueError(f"{name} must be a positive power of two")
    legal_warps = (
        ((8, 10, 16) if query.hidden_size % 8 == 0 else (8,))
        if query.operation == "combine_norm"
        else (1, 2, 4, 8)
    )
    if config.reduction_num_warps not in legal_warps:
        raise ValueError(f"reduction_num_warps must be one of {legal_warps}")


def _validate_query(query, device):
    if not isinstance(query, HyperConnectionQuery):
        raise TypeError("query must be HyperConnectionQuery")
    AutotuneEffort(query.autotune_effort)
    if query.operation not in (
        "grouped_rmsnorm",
        "scaled_silu",
        "gate_mean",
        "combine",
        "combine_norm",
        "engram_mix",
        "swiglu",
        "relu2",
        "add",
        "sigmoid",
        "head_gate",
    ):
        raise ValueError("unknown HyperConnection operation")
    if any(
        type(value) is not int or value <= 0
        for value in (
            query.max_tokens,
            query.hidden_size,
            query.streams,
            query.lowrank,
        )
    ):
        raise ValueError("HyperConnection dimensions must be positive integers")
    if query.output_mode not in ("provided", "functional"):
        raise ValueError("unknown HyperConnection output form")
    expected_mode = (
        "functional" if query.operation in ("combine", "combine_norm") else "provided"
    )
    if (
        query.operation not in ("combine", "combine_norm")
        and query.output_mode != expected_mode
    ):
        raise ValueError("output form is not supported by this operation")
    if query.dtype != "bfloat16" and not (
        query.operation == "grouped_rmsnorm" and query.dtype == "float32"
    ):
        raise ValueError("HyperConnection state dtype must be bfloat16")
    if query.operation not in ("add", "sigmoid", "grouped_rmsnorm") and any(
        value != "bfloat16"
        for value in (
            query.left_dtype,
            query.right_dtype,
            query.output_dtype,
        )
    ):
        raise ValueError("this HyperConnection operation requires BF16 operands")
    if any(
        value not in ("bfloat16", "float32")
        for value in (
            query.left_dtype,
            query.right_dtype,
            query.output_dtype,
        )
    ):
        raise ValueError("pointwise operands must be BF16 or FP32")
    if type(query.zero_centered) is not bool:
        raise TypeError("normalization centering must be a boolean")
    if query.weight_dtype not in ("bfloat16", "float32"):
        raise ValueError("affine weights must be BF16 or FP32")
    if query.operation not in ("grouped_rmsnorm", "combine_norm") and (
        not query.zero_centered or query.weight_dtype != "bfloat16"
    ):
        raise ValueError(
            "affine normalization controls require a normalization operation"
        )
    if (
        query.operation != "grouped_rmsnorm"
        and query.zero_centered
        and query.weight_dtype != "bfloat16"
    ):
        raise ValueError("zero-centered grouped RMSNorm requires BF16 weights")
    if type(query.add_residual) is not bool or (
        query.add_residual and query.operation != "grouped_rmsnorm"
    ):
        raise ValueError("residual addition requires grouped RMS normalization")
    if type(query.gate_stride) is not int or (
        query.gate_stride < query.streams
        if query.operation == "head_gate"
        else query.gate_stride != 0
    ):
        raise ValueError("head gates require a row stride covering every head")
    if type(query.paired) is not bool or (
        query.paired
        and (
            query.operation != "grouped_rmsnorm"
            or query.streams != 2
            or query.add_residual
            or query.dtype != "bfloat16"
        )
    ):
        raise ValueError(
            "paired normalization requires two BF16 streams without residual addition"
        )
    if type(query.indexed_rows) is not int or query.indexed_rows < 0:
        raise ValueError("indexed source row count must be nonnegative")
    if query.indexed_rows and (
        query.operation != "grouped_rmsnorm"
        or query.streams != 1
        or query.add_residual
        or query.paired
    ):
        raise ValueError(
            "indexed normalization requires one stream without residual addition"
        )
    if query.index_dtype not in ("int32", "int64"):
        raise ValueError("normalization indices must be int32 or int64")
    if query.operation == "sigmoid" and query.right_dtype != query.left_dtype:
        raise ValueError("sigmoid uses one input dtype")
    if not math.isfinite(query.eps) or query.eps <= 0:
        raise ValueError("normalization epsilon must be finite and positive")
    if math.isnan(query.limit) or query.limit <= 0:
        raise ValueError("activation limit must be positive or infinity")
    if (
        not math.isfinite(query.swiglu_alpha)
        or query.swiglu_alpha <= 0
        or not math.isfinite(query.swiglu_beta)
    ):
        raise ValueError("SwiGLU alpha must be positive and beta must be finite")
    if any(
        type(value) is not bool
        for value in (query.token_mask, query.round_silu, query.clamp_after_silu)
    ):
        raise TypeError("operand and rounding flags must be boolean")
    if query.operation != "swiglu" and (
        query.round_silu
        or query.clamp_after_silu
        or query.limit != float("inf")
        or query.swiglu_alpha != 1.0
        or query.swiglu_beta != 0.0
    ):
        raise ValueError("activation controls apply only to SwiGLU")
    if query.operation != "engram_mix" and query.token_mask:
        raise ValueError("token masks apply only to Engram mixing")


def _uses_triton_reduction(query):
    return query.operation == "grouped_rmsnorm" and (
        query.zero_centered
        or query.add_residual
        or query.paired
        or query.indexed_rows
        or query.dtype == "float32"
        or query.output_dtype == "float32"
    )


def _tuning_parameters(query, device):
    operation = query.operation
    covering = 1 << (query.hidden_size - 1).bit_length()
    # Wider gate partitions add only masked lanes after the covering block.
    blocks = tuple(1 << exponent for exponent in range(covering.bit_length()))
    triton_reduction = _uses_triton_reduction(query)
    values = {
        "reduction_block_h": (covering, 2 * covering)
        if triton_reduction
        else (covering,),
        "pointwise_block": blocks if operation == "gate_mean" else (256,),
        "reduction_num_warps": (
            (8,)
            if query.deterministic_output
            else (8, 10, 16)
            if query.hidden_size % 8 == 0
            else (8,)
        )
        if operation == "combine_norm"
        else (1, 2, 4, 8)
        if triton_reduction
        else (4,),
    }
    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        autotune_effort=AutotuneEffort(query.autotune_effort),
        predicates=(
            lambda c: (
                operation != "gate_mean" or c["pointwise_block"] >= min(8, covering)
            ),
        ),
        efficiency_predicates=(
            lambda c: (
                operation != "gate_mean" or c["pointwise_block"] >= min(32, covering)
            ),
        ),
    )


def _materialize_tuning(
    query: HyperConnectionQuery,
    device: DeviceIdentity | None,
    choice: FrozenMapping,
) -> HyperConnectionConfig:
    return HyperConnectionConfig(
        backend="cutedsl",
        reduction_block_h=choice["reduction_block_h"],
        pointwise_block=choice["pointwise_block"],
        reduction_num_warps=choice["reduction_num_warps"],
    )


TUNING = TuningContract(
    component_id="norm.hyperconnection",
    query_schema_version=29,
    config_schema_version=23,
    query_fields=frozenset(HyperConnectionQuery.__dataclass_fields__),
    config_fields=frozenset(HyperConnectionConfig.__dataclass_fields__),
    encode_query=_encode,
    encode_config=HyperConnectionConfig.to_dict,
    decode_config=HyperConnectionConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate,
    default_config=_default_config,
    candidate_contract_version=10,
    knobs=(
        Knob(name="reduction_block_h", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="pointwise_block", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="reduction_num_warps",
            values=(1, 2, 4, 8, 10, 16),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    materialize=_materialize_tuning,
    parameters=_tuning_parameters,
)


__all__ = [
    "HyperConnectionConfig",
    "HyperConnectionQuery",
    "TUNING",
]
