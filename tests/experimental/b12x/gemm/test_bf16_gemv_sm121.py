# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for BF16 GEMV SM121 warp-striping, streaming loads, and codegen."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys

import pytest
import torch

from b12x.gemm.bf16_gemv import _dual_tc, _kernel, _tensor_core
from b12x.gemm.bf16_gemv._dual_tc import DualBf16TCGemvKernel
from b12x.gemm.bf16_gemv._kernel import (
    MixedVectorGemvKernel,
    SmallNGemvKernel,
    _dot_bf16x8,
)
from b12x.gemm.bf16_gemv._tensor_core import TensorCoreGemvKernel, tc_chunk_k


@pytest.fixture(autouse=True)
def _reject_cuda_init(monkeypatch):
    def _fail():
        pytest.fail("host BF16 GEMV SM121 tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", _fail)


@pytest.mark.parametrize(
    "n,k,max_rows,split_k",
    [
        (248320, 2560, 8, 1),
        (324, 10240, 8, 1),
        (324, 10240, 8, 8),
        (324, 10240, 16, 8),
        (324, 10240, 32, 8),
        (512, 2560, 8, 1),
        (512, 2560, 8, 4),
        (256, 128, 8, 1),
        (256, 320, 8, 1),
        (256, 576, 8, 1),
        (256, 576, 32, 3),
    ],
)
def test_tc_gemv_warp_striped_k_chunks_biject_and_stay_contiguous(
    n: int, k: int, max_rows: int, split_k: int
) -> None:
    kernel = TensorCoreGemvKernel(n=n, k=k, max_rows=max_rows, split_k=split_k)
    assert kernel.chunk_k == tc_chunk_k(k)
    assert kernel.chunks_per_split == kernel.warps * kernel.chunks_per_warp

    visited: list[int] = []
    for k_split in range(split_k):
        split_chunk_base = k_split * kernel.chunks_per_split
        for step in range(kernel.chunks_per_warp):
            strip = [
                split_chunk_base + step * kernel.warps + warp
                for warp in range(kernel.warps)
            ]
            # Warps 0..W-1 read consecutive chunks (128B or 64B each) per step.
            assert strip == list(range(strip[0], strip[0] + kernel.warps))
            visited.extend(strip)

    assert sorted(visited) == list(range(k // kernel.chunk_k))


@pytest.mark.parametrize(
    "n_a,n_b,k,max_rows,split_k",
    [
        (324, 512, 2560, 8, 1),
        (324, 512, 2560, 8, 4),
        (324, 512, 2560, 8, 8),
        (324, 512, 2560, 16, 4),
        (324, 512, 2560, 32, 4),
        (324, 512, 10240, 8, 8),
    ],
)
def test_dual_tc_gemv_warp_striped_k_chunks_biject_and_stay_contiguous(
    n_a: int, n_b: int, k: int, max_rows: int, split_k: int
) -> None:
    kernel = DualBf16TCGemvKernel(
        n_a=n_a, n_b=n_b, k=k, max_rows=max_rows, split_k=split_k
    )
    assert kernel.chunks_per_split == kernel.warps * kernel.chunks_per_warp

    visited: list[int] = []
    for k_split in range(split_k):
        split_chunk_base = k_split * kernel.chunks_per_split
        for step in range(kernel.chunks_per_warp):
            strip = [
                split_chunk_base + step * kernel.warps + warp
                for warp in range(kernel.warps)
            ]
            assert strip == list(range(strip[0], strip[0] + kernel.warps))
            visited.extend(strip)

    assert sorted(visited) == list(range(k // 64))


def test_bf16_gemv_kernel_source_invariants_and_compile_spec_versions() -> None:
    tc_src = inspect.getsource(TensorCoreGemvKernel.kernel)
    assert "warp * self.chunks_per_warp" not in tc_src
    assert "Int32(step * self.warps) + warp" in tc_src
    assert "ld_global_cs_v4_u32" in tc_src
    assert "ld_global_nc_v4_u32(px)" in tc_src
    assert "self.chunks_per_warp >= 2 and self.max_m_tiles <= 2" in tc_src
    assert "step + 1 < self.chunks_per_warp" in tc_src
    assert '"gemm.bf16_projection.tc_multirow", 4, key' in inspect.getsource(
        _tensor_core.compile_tc_projection
    )

    dual_src = inspect.getsource(DualBf16TCGemvKernel.kernel)
    assert "warp * self.chunks_per_warp" not in dual_src
    assert "Int32(step * self.warps) + warp" in dual_src
    assert "ld_global_cs_v4_u32" in dual_src
    assert "ld_global_nc_v4_u32(px)" in dual_src
    assert "self.chunks_per_warp >= 2 and self.max_m_tiles <= 2" in dual_src
    assert "step + 1 < self.chunks_per_warp" in dual_src
    assert '"gemm.bf16_projection.dual_tc_multirow", 2, key' in inspect.getsource(
        _dual_tc.compile_dual_tc_projection
    )

    dot_src = inspect.getsource(_dot_bf16x8)
    assert "ld_global_nc_v4_u32" in dot_src
    assert "ld_global_v4_u32" not in dot_src

    simt_src = inspect.getsource(SmallNGemvKernel.kernel)
    assert "ld_global_cs_v4_u32" in simt_src
    assert "ld_global_v4_u32" not in simt_src

    mixed_src = inspect.getsource(MixedVectorGemvKernel.scalar_dot)
    assert "ld_global_cs_v4_u32" in mixed_src
    assert "ld_global_nc_v2_u32" in mixed_src
    assert "ld_global_v4_u32" not in mixed_src
    assert "ld_global_v2_u32" not in mixed_src

    assert '"gemm.bf16_projection.selected", 4, key' in inspect.getsource(
        _kernel.compile_projection
    )


def test_offline_sm121_compile_emits_streaming_weights_cached_x_without_spills() -> (
    None
):
    cuobjdump = shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump"
        if os.path.isfile("/usr/local/cuda/bin/cuobjdump")
        else None
    )
    probe = f"""
import glob, json, multiprocessing, os, re, subprocess, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from b12x._lib import compile_pool
compile_pool._initialize_worker(
    0, (12, 1), "synthetic-gb10", "NVIDIA GB10", 48, 232448, 232448,
    multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
import b12x._lib.compiler as compiler
from b12x._lib.compile_plan import program_keys
from b12x.gemm.bf16_gemv._dual_tc import compile_dual_tc_projection
from b12x.gemm.bf16_gemv._kernel import compile_projection
from b12x.gemm.bf16_gemv._tensor_core import compile_tc_projection

cache_dir = str(compiler._cute_compile_cache_dir())
cuobjdump = {cuobjdump!r}
cases = [
    ("tc_lm_head_m8_sk1", "tc", compile_tc_projection, (0, 8, 1, 248320, 2560, "bfloat16")),
    ("tc_hc_down_m8_sk1", "tc", compile_tc_projection, (0, 8, 1, 324, 10240, "bfloat16")),
    ("tc_hc_down_m8_sk8", "tc_splitk", compile_tc_projection, (0, 8, 8, 324, 10240, "bfloat16")),
    ("tc_hc_down_m16_sk1", "tc", compile_tc_projection, (0, 16, 1, 324, 10240, "bfloat16")),
    ("tc_hc_down_m16_sk8", "tc_splitk", compile_tc_projection, (0, 16, 8, 324, 10240, "bfloat16")),
    ("tc_hc_down_m32_sk1", "tc", compile_tc_projection, (0, 32, 1, 324, 10240, "bfloat16")),
    ("tc_hc_final_down_m4096_sk1", "tc", compile_tc_projection, (0, 4096, 1, 320, 10240, "bfloat16")),
    ("tc_router_m8_sk1", "tc", compile_tc_projection, (0, 8, 1, 512, 2560, "float32")),
    ("tc_router_m8_sk4", "tc_splitk", compile_tc_projection, (0, 8, 4, 512, 2560, "float32")),
    ("tc_k32_m8_pipe", "tc", compile_tc_projection, (0, 8, 1, 256, 576, "bfloat16")),
    ("tc_k32_m32_sk1", "tc", compile_tc_projection, (0, 32, 1, 256, 576, "bfloat16")),
    ("simt_lm_head_m8", "simt", compile_projection, (0, "simt", 8, 248320, 2560, "bfloat16", "bfloat16", "bfloat16", None, 128)),
    ("simt_router_m8", "simt", compile_projection, (0, "simt", 8, 512, 2560, "bfloat16", "bfloat16", "float32", None, 128)),
    ("mixed_vec_m8", "mixed", compile_projection, (0, "mixed_vector", 4, 128, 2560, "bfloat16", "float32", "float32", None, 128)),
    ("dual_tc_m8_sk4", "tc_splitk", compile_dual_tc_projection, (0, 8, 4, 324, 512, 2560)),
    ("dual_tc_m16_sk4", "tc_splitk", compile_dual_tc_projection, (0, 16, 4, 324, 512, 2560)),
    ("dual_tc_m32_sk4", "tc_splitk", compile_dual_tc_projection, (0, 32, 4, 324, 512, 2560)),
]
report = {{}}
for name, kind, fn_compile, args in cases:
    fn = fn_compile(*args)
    pk = program_keys(fn)[0]
    entry = {{"key": pk.key, "name": pk.name, "kind": kind}}
    if cuobjdump is not None:
        objs = glob.glob(os.path.join(cache_dir, "**", f"*{{pk.key}}*.o"), recursive=True)
        assert objs, f"missing compiled object for {{name}}"
        data = open(objs[0], "rb").read()
        pos = 4
        cubin = None
        while True:
            idx = data.find(b"\\x7fELF", pos)
            if idx == -1:
                break
            if idx + 20 <= len(data) and int.from_bytes(data[idx+18:idx+20], "little") == 190:
                cubin = data[idx:]
                break
            pos = idx + 1
        assert cubin is not None, f"missing embedded cubin for {{name}}"
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(cubin)
            cpath = f.name
        try:
            res = subprocess.run([cuobjdump, "-res-usage", cpath], capture_output=True, text=True, check=True).stdout
            sass = subprocess.run([cuobjdump, "-sass", cpath], capture_output=True, text=True, check=True).stdout
            entry["res"] = res
            entry["ef_128"] = sass.count("LDG.E.EF.128")
            entry["nc_128"] = sass.count("LDG.E.128.CONSTANT")
            entry["nc_64"] = sass.count("LDG.E.64.CONSTANT")
            entry["plain_128"] = len(re.findall(r"LDG\\.E\\.128(?!\\.CONSTANT)", sass))
            entry["plain_64"] = len(re.findall(r"LDG\\.E\\.64(?!\\.CONSTANT)", sass))
        finally:
            os.unlink(cpath)
    report[name] = entry
print(json.dumps(report))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len({entry["key"] for entry in report.values()}) == len(report)
    if cuobjdump is not None:
        for name, entry in report.items():
            assert "LOCAL:0" in entry["res"], (name, entry["res"])
            assert "STACK:0" in entry["res"], (name, entry["res"])
            assert entry["ef_128"] > 0, (name, entry)
            if entry["kind"] == "mixed":
                assert entry["nc_64"] > 0, (name, entry)
                assert entry["plain_128"] == 0, (name, entry)
                assert entry["plain_64"] == 0, (name, entry)
            else:
                assert entry["nc_128"] > 0, (name, entry)
                if entry["kind"] != "tc_splitk":
                    assert entry["plain_128"] == 0, (name, entry)
