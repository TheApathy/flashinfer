"""Startup selection for unquantized BF16 and FP32 projections."""

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import Knob, ParameterBinding, ParameterSpace, TuningContract
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)


@dataclass(frozen=True, kw_only=True)
class GemvQuery:
    source_dtype: str
    weight_dtype: str
    max_rows: int
    in_features: int
    out_features: int
    source_contiguous: bool
    source_aligned: bool
    weight_contiguous: bool
    weight_aligned: bool
    output_dtype: str = "bfloat16"
    output_contiguous: bool = True
    output_aligned: bool = True
    bias_dtype: str | None = None
    deterministic_output: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class GemvConfig:
    backend: str
    rows_per_tile: int = 8
    block_threads: int = 128
    split_k: int = 1


def validate_query(query):
    if not isinstance(query, GemvQuery):
        raise TypeError("projection query must be GemvQuery")
    if any(
        dtype not in ("bfloat16", "float32")
        for dtype in (
            query.source_dtype,
            query.weight_dtype,
            query.output_dtype,
        )
    ) or query.bias_dtype not in (None, "bfloat16", "float32"):
        raise ValueError("unquantized projection requires BF16 or FP32 operands")
    if (
        not 0 < query.max_rows < 2**31
        or min(query.in_features, query.out_features) <= 0
    ):
        raise ValueError(
            "projection geometry must be positive and row capacity fit Int32"
        )
    for name in (
        "source_contiguous",
        "source_aligned",
        "weight_contiguous",
        "weight_aligned",
        "output_contiguous",
        "output_aligned",
        "deterministic_output",
    ):
        if type(getattr(query, name)) is not bool:
            raise TypeError(f"projection {name} must be a boolean")


def _mma_eligible(query):
    return query.source_dtype == query.weight_dtype == "bfloat16"


def _mma_preferred(query):
    return query.out_features >= 256 and query.in_features >= 16


def _tc_eligible(query):
    from ._tensor_core import TC_K_MULTIPLE, TC_MAX_ROWS

    return (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and query.output_dtype in ("bfloat16", "float32")
        and query.bias_dtype is None
        and (query.max_rows <= TC_MAX_ROWS or query.deterministic_output)
        and query.in_features % TC_K_MULTIPLE == 0
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.output_contiguous
    )


def _torch_eligible(query):
    if query.source_dtype != "bfloat16" or query.weight_dtype != "bfloat16":
        return False
    if query.output_dtype == "bfloat16":
        return query.bias_dtype in (None, "bfloat16")
    import torch

    return (
        query.output_dtype == "float32"
        and query.bias_dtype is None
        and hasattr(torch.ops.aten.mm, "dtype_out")
    )


def _prefill_eligible(query):
    return (
        query.bias_dtype is None
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.in_features % 64 == 0
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.output_contiguous
        and query.output_aligned
    )


def _deterministic_backend(query) -> str:
    """Single batch-invariant BF16/FP32 projection backend independent of max_rows."""
    if query.out_features >= 4096 and _mma_eligible(query) and _mma_preferred(query):
        return "mma"
    if query.out_features >= 64 and _tc_eligible(query):
        return "tc"
    if query.source_dtype == "bfloat16" and query.weight_dtype == "float32":
        return "mixed_vector"
    return "simt"


def _deterministic_simt_threads(query) -> int:
    return 256 if query.in_features >= 256 else 128


def default_config(query, device):
    if query.deterministic_output:
        backend = _deterministic_backend(query)
        if backend in ("simt", "mixed_vector"):
            return GemvConfig(
                backend=backend,
                rows_per_tile=8,
                block_threads=_deterministic_simt_threads(query),
                split_k=1,
            )
        return GemvConfig(backend=backend, rows_per_tile=8, block_threads=128, split_k=1)
    if _torch_eligible(query) and query.max_rows > 8:
        return GemvConfig(backend="torch")
    n_tiles = (query.out_features + 63) // 64
    minimum_mma_rows = 24 if n_tiles >= 64 else ((64 + n_tiles - 1) // n_tiles) * 32
    if (
        _mma_eligible(query)
        and _mma_preferred(query)
        and query.max_rows >= minimum_mma_rows
    ):
        return GemvConfig(backend="mma")
    rows_per_tile = 8
    if (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and query.in_features == 5120
        and query.out_features in (32, 384, 512)
        and query.max_rows <= 8
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
    ):
        rows_per_tile = 2 if query.out_features == 32 else 4
    return GemvConfig(backend="simt", rows_per_tile=rows_per_tile)


def _tc_split_k_candidates(query):
    from ._tensor_core import TC_MAX_ROWS, TC_SPLIT_K_VALUES, tc_chunk_k

    if query.deterministic_output or query.max_rows > TC_MAX_ROWS:
        return (1,)
    n_blocks = (query.out_features + 15) // 16
    chunks = query.in_features // tc_chunk_k(query.in_features)
    cands = []
    if n_blocks >= 32:
        cands.append(1)
    if n_blocks < 256:
        for sk in TC_SPLIT_K_VALUES:
            if sk == 1:
                continue
            if chunks % sk == 0 and 32 <= n_blocks * sk <= 1024:
                cands.append(sk)
    if not cands:
        cands.append(1)
    return tuple(cands)


def _validate_query(query, device):
    validate_query(query)


def validate_config(query, config, device):
    from ._tensor_core import TC_MAX_ROWS, TC_SPLIT_K_VALUES, tc_chunk_k

    if not isinstance(config, GemvConfig):
        raise TypeError("projection config must be GemvConfig")
    if query.deterministic_output and config.backend == "torch":
        raise ValueError("deterministic BF16 projection forbids cuBLAS backend 'torch'")
    if config.backend in ("simt", "mixed_vector"):
        if config.backend == "mixed_vector" and not (
            query.source_dtype == "bfloat16" and query.weight_dtype == "float32"
        ):
            raise ValueError(
                "mixed vector projection requires BF16 source and FP32 weights"
            )
        if type(config.rows_per_tile) is not int or config.rows_per_tile not in (
            1,
            2,
            4,
            8,
        ):
            raise ValueError("SIMT projection rows_per_tile must be 1, 2, 4 or 8")
        if type(config.block_threads) is not int or config.block_threads not in (
            128,
            256,
        ):
            raise ValueError("SIMT projection block_threads must be 128 or 256")
        if config.split_k != 1:
            raise ValueError("split_k only configures tensor-core projection")
        return
    if config.rows_per_tile != 8:
        raise ValueError("rows_per_tile only configures SIMT projection")
    if config.block_threads != 128:
        raise ValueError("block_threads only configures SIMT projection")
    if config.backend == "tc":
        if not _tc_eligible(query):
            raise ValueError("projection backend 'tc' is ineligible for this query")
        chunks = query.in_features // tc_chunk_k(query.in_features)
        if (
            type(config.split_k) is not int
            or config.split_k not in TC_SPLIT_K_VALUES
            or chunks % config.split_k != 0
            or (
                config.split_k > 1
                and (query.max_rows > TC_MAX_ROWS or query.deterministic_output)
            )
        ):
            raise ValueError("invalid split_k for tensor-core projection")
        return
    if config.split_k != 1:
        raise ValueError("split_k only configures tensor-core projection")
    if config.backend == "mma" and _mma_eligible(query):
        return
    if config.backend == "torch" and _torch_eligible(query):
        return
    if config.backend == "prefill" and _prefill_eligible(query):
        return
    raise ValueError(
        f"projection backend {config.backend!r} is ineligible for this query"
    )


def _parameters(query, device):
    if query.deterministic_output:
        backend = _deterministic_backend(query)
        if backend in ("simt", "mixed_vector"):
            threads = _deterministic_simt_threads(query)
            return ParameterSpace.create(
                TUNING.knobs,
                values={
                    "backend": (backend,),
                    "rows_per_tile": (1, 2, 4, 8),
                    "block_threads": (threads,),
                    "split_k": (1,),
                },
                autotune_effort=query.autotune_effort,
            )
        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "backend": (backend,),
                "rows_per_tile": (8,),
                "block_threads": (128,),
                "split_k": (1,),
            },
            autotune_effort=query.autotune_effort,
        )
    backends = ["simt"]
    if query.source_dtype == "bfloat16" and query.weight_dtype == "float32":
        backends.append("mixed_vector")
    if _mma_eligible(query):
        backends.append("mma")
    tc_splits = (1,)
    if _tc_eligible(query):
        backends.append("tc")
        tc_splits = _tc_split_k_candidates(query)
    if _prefill_eligible(query):
        backends.append("prefill")
    if _torch_eligible(query):
        backends.append("torch")
    split_values = tuple(dict.fromkeys((1, *tc_splits)))

    def eligible(choice):
        if choice["backend"] in ("simt", "mixed_vector"):
            return choice["split_k"] == 1
        if choice["backend"] == "tc":
            return (
                choice["rows_per_tile"] == 8
                and choice["block_threads"] == 128
                and choice["split_k"] in tc_splits
            )
        return (
            choice["rows_per_tile"] == 8
            and choice["block_threads"] == 128
            and choice["split_k"] == 1
        )

    n_blocks = (query.out_features + 15) // 16
    weight_bytes = query.in_features * query.out_features * 2
    min_dram_ctas = (
        96
        if (
            device is not None
            and device.sm_count >= 128
            and weight_bytes >= (1 << 20)
            and any(n_blocks * sk >= 96 for sk in tc_splits)
        )
        else 0
    )

    return ParameterSpace.create(
        TUNING.knobs,
        values={"backend": tuple(backends), "split_k": split_values},
        predicates=(eligible,),
        # The prefill GEMM is raced only by the audit; it never came within 2%
        # of a winner on the shapes it was preferred for.  Likewise, for
        # small-M decode shapes (M <= 16, N <= 4096) where single-launch
        # TC-GEMV is eligible, hot-L2 benchmarking over-favors cuBLASLt
        # two-kernel split-K which is slower in cold DRAM across 93 layers.
        # At M >= 17 cuBLASLt TMA beats TC-GEMV even in cold DRAM.
        # Similarly, on >=128-SM GPUs, DRAM-bound weights (>=1 MiB) need at
        # least 96 CTAs to hide GDDR7 latency; hot-L2 tuning otherwise picks
        # under-occupied split_k (e.g. 48 CTAs for router N=384).
        efficiency_predicates=(
            lambda choice: (
                (choice["backend"] != "mma" or _mma_preferred(query))
                and choice["backend"] != "prefill"
                and not (
                    choice["backend"] == "torch"
                    and _tc_eligible(query)
                    and query.max_rows <= 16
                    and query.out_features <= 4096
                )
                and not (
                    choice["backend"] == "tc"
                    and min_dram_ctas > 0
                    and n_blocks * choice["split_k"] < min_dram_ctas
                )
            ),
        ),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.bf16_gemv",
    query_schema_version=23,
    config_schema_version=24,
    query_fields=frozenset(field.name for field in fields(GemvQuery)),
    config_fields=frozenset(field.name for field in fields(GemvConfig)),
    encode_query=lambda query: {
        key: value
        for key, value in asdict(query).items()
        if key != "deterministic_output" or query.deterministic_output
    },
    encode_config=asdict,
    decode_config=lambda payload: GemvConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="backend", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="rows_per_tile", values=(1, 2, 4, 8), binding=ParameterBinding.COMPILE
        ),
        Knob(name="block_threads", values=(128, 256), binding=ParameterBinding.COMPILE),
        Knob(
            name="split_k",
            values=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 28, 56),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    candidate_contract_version=18,
    parameters=_parameters,
    materialize=lambda query, device, choice: GemvConfig(**dict(choice)),
)
