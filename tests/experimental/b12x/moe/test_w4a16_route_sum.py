from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a16.kernel import sum_launch
from b12x.moe._shared.kernels.w4a16.kernel.sum import W4A16TopKSumKernel
from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
    _w4a16_topk_sum_launch_flat,
    compile_w4a16_topk_sum,
)


@pytest.mark.parametrize(
    ("hidden_size", "expected_geometry"),
    [
        (8, (1, 1, 32)),
        (16, (1, 2, 32)),
        (128, (1, 16, 32)),
        (256, (1, 32, 32)),
        (384, (1, 48, 64)),
        (504, (1, 63, 64)),
        (512, (2, 32, 32)),
        (520, (3, 32, 32)),
        (768, (3, 32, 32)),
        (1024, (4, 32, 32)),
        (1536, (6, 32, 32)),
        (2040, (8, 32, 32)),
        (2048, (4, 64, 64)),
        (2560, (5, 64, 64)),
        (2880, (6, 64, 64)),
        (3072, (6, 64, 64)),
        (4096, (8, 64, 64)),
        (5120, (10, 64, 64)),
        (7168, (14, 64, 64)),
        (8192, (16, 64, 64)),
    ],
)
def test_vec8_tile_geometry_alignment_and_coverage(
    hidden_size: int, expected_geometry: tuple[int, int, int]
) -> None:
    kernel = W4A16TopKSumKernel(topk=10, hidden_size=hidden_size)
    assert kernel.vec8_fast_path is True
    assert (
        kernel.vec8_tiles_h,
        kernel.vec8_packs_per_tile,
        kernel.vec8_threads,
    ) == expected_geometry
    assert kernel.vec8_threads in (32, 64)
    assert kernel.vec8_packs_per_tile <= kernel.vec8_threads
    if kernel.vec8_tiles_h > 1:
        assert (kernel.vec8_packs_per_tile * 16) % 128 == 0

    packs = hidden_size // 8
    visited: list[int] = []
    for bidy in range(kernel.vec8_tiles_h):
        tile_start = bidy * kernel.vec8_packs_per_tile
        tile_end = min(tile_start + kernel.vec8_packs_per_tile, packs)
        for tid in range(kernel.vec8_threads):
            pack = tile_start + tid
            if pack < tile_end:
                visited.append(pack)
    assert visited == list(range(packs))


def test_vec8_fast_path_fallback_guards() -> None:
    assert W4A16TopKSumKernel(topk=8, hidden_size=4).vec8_fast_path is False
    assert W4A16TopKSumKernel(topk=33, hidden_size=2560).vec8_fast_path is False
    assert (
        W4A16TopKSumKernel(topk=8, hidden_size=2560, float32_output=True).vec8_fast_path
        is False
    )
    assert (
        W4A16TopKSumKernel(
            topk=8,
            hidden_size=2560,
            element_dtype="fp16",
            full_rotation=True,
            num_experts=8,
        ).vec8_fast_path
        is False
    )


def test_topk_sum_compile_spec_version(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_compile(kernel, *args, compile_spec, **kwargs):
        captured["kernel"] = kernel
        captured["compile_spec"] = compile_spec
        return lambda *launch_args: None

    monkeypatch.setattr(sum_launch, "_SUM_CACHE", {})
    monkeypatch.setattr(sum_launch, "b12x_compile", fake_compile)
    monkeypatch.setattr(sum_launch, "current_cuda_stream", lambda: cuda.CUstream(0))

    compile_w4a16_topk_sum(m=4096, topk=10, hidden_size=2560, apply_topk_weights=False)
    spec = captured["compile_spec"]
    assert spec.kernel_id == "moe.w4a16.topk_sum"
    assert spec.version == 8


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
@pytest.mark.parametrize(
    ("hidden_size", "topk", "apply_topk_weights", "element_dtype", "expected_threads"),
    [
        (2560, 10, False, "bf16", 64),
        (2560, 10, True, "bf16", 64),
        (1024, 8, False, "bf16", 32),
        (256, 9, True, "fp16", 32),
    ],
)
def test_vec8_offline_compile_streaming_ptx(
    tmp_path: Path,
    arch: str,
    hidden_size: int,
    topk: int,
    apply_topk_weights: bool,
    element_dtype: str,
    expected_threads: int,
) -> None:
    kernel = W4A16TopKSumKernel(
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        apply_topk_weights=apply_topk_weights,
    )
    cutlass_dtype = cutlass.BFloat16 if element_dtype == "bf16" else cutlass.Float16
    compiled = cute.compile(
        kernel,
        make_ptr(cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(0),
        Int32(0),
        1,
        cuda.CUstream(0),
        options=f"--gpu-arch={arch} --keep-ptx --dump-dir={tmp_path}",
        no_jit_engine=True,
    )
    ptx = compiled.__ptx__
    assert ptx is not None
    assert f".reqntid {expected_threads}, 1, 1" in ptx
    assert "ld.global.cs.v4.u32" in ptx
    assert "st.global.cs.v4.u32" in ptx
    assert "ld.global.v4.u32" not in ptx
    assert "st.global.v4.u32" not in ptx
    assert ".local " not in ptx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_ignores_unwritten_routes(ids_dtype, mapped, weighted):
    torch.manual_seed(911)
    rows, topk, hidden, experts = 64, 9, 256, 8
    ids = torch.randint(experts, (rows, topk), device="cuda", dtype=ids_dtype)
    values = torch.empty((rows, topk, hidden), device="cuda", dtype=torch.bfloat16)
    weights = torch.randint(1, 5, (rows, topk), device="cuda").float() / 4
    output = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
    expert_map = (
        torch.tensor([3, 2, -1, 1, 0, -1, 4, 5], device="cuda", dtype=torch.int32)
        if mapped
        else None
    )
    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        route_ids_dtype=ids_dtype,
        num_experts=experts if mapped else 0,
        route_num_experts=experts if mapped else 0,
        use_expert_map=mapped,
        apply_topk_weights=weighted,
    )

    def run():
        _w4a16_topk_sum_launch_flat(
            values,
            output,
            rows,
            topk,
            hidden,
            "bf16",
            torch.cuda.current_stream().cuda_stream,
            num_experts=experts,
            route_expert_ids=ids,
            expert_map=expert_map,
            topk_weights=weights if weighted else None,
            launcher=launcher,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard(), torch.cuda.graph(graph):
        run()
    for live in (64, 40, 8, 0, 56, 64):
        ids.random_(0, experts)
        ids[live:] = -1
        ids[0, 0] = experts
        ids[0, 1] = -7
        valid = (ids >= 0) & (ids < experts)
        if mapped:
            valid &= expert_map[ids.clamp(0, experts - 1).long()] >= 0
        values.normal_()
        values[~valid] = float("nan")
        expected_values = values.float().masked_fill(~valid[..., None], 0)
        if weighted:
            expected_values *= weights[..., None]
        expected = expected_values.sum(dim=1).bfloat16()
        output.fill_(float("nan"))
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("hidden_size", [256, 512, 520, 1024, 2560, 2880, 4096])
@pytest.mark.parametrize("element_dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_aligned_tile_buckets_bit_exact(
    hidden_size: int, element_dtype: str, weighted: bool
) -> None:
    torch.manual_seed(1234 + hidden_size)
    rows, topk, experts = 32, 10, 16
    torch_dtype = torch.bfloat16 if element_dtype == "bf16" else torch.float16
    ids = torch.randint(experts, (rows, topk), device="cuda", dtype=torch.int32)
    ids[0, 3] = -1
    ids[5, 7] = experts
    valid = (ids >= 0) & (ids < experts)
    values = torch.randn((rows, topk, hidden_size), device="cuda", dtype=torch_dtype)
    values[~valid] = float("nan")
    weights = torch.randn((rows, topk), device="cuda", dtype=torch.float32)
    output = torch.full(
        (rows, hidden_size), float("nan"), device="cuda", dtype=torch_dtype
    )

    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        num_experts=experts,
        route_ids_dtype=torch.int32,
        apply_topk_weights=weighted,
    )
    _w4a16_topk_sum_launch_flat(
        values,
        output,
        rows,
        topk,
        hidden_size,
        element_dtype,
        torch.cuda.current_stream().cuda_stream,
        num_experts=experts,
        route_expert_ids=ids,
        topk_weights=weights if weighted else None,
        launcher=launcher,
    )
    torch.cuda.synchronize()

    expected = torch.zeros((rows, hidden_size), device="cuda", dtype=torch.float32)
    for route in range(topk):
        mask = valid[:, route].unsqueeze(-1)
        term = torch.where(mask, values[:, route, :].float(), 0.0)
        if weighted:
            expected = torch.addcmul(expected, term, weights[:, route].unsqueeze(-1))
        else:
            expected = expected + term
    torch.testing.assert_close(output, expected.to(torch_dtype), rtol=0, atol=0)
