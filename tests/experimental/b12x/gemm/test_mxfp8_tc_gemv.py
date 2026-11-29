# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for MXFP8MultiRowTCGemvKernel invariants, tuning, and SM121 codegen."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from b12x.gemm.blockscaled import _mxfp8_tc_gemv as tc_gemv
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    MXFP8MultiRowTCGemvKernel,
    effective_mxfp8_tc_gemv_warps,
    mxfp8_tc_gemv_flags_bytes,
    mxfp8_tc_gemv_workspace_bytes,
)
from b12x.gemm.blockscaled._tuning import (
    BlockscaledConfig,
    BlockscaledQuery,
    TUNING as BLOCKSCALED_TUNING,
    mxfp8_a16_tc_gemv_splits,
)
from b12x.preparation import DeviceIdentity

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")


@pytest.fixture(autouse=True)
def _reject_cuda_init(monkeypatch):
    def _fail():
        pytest.fail("host MXFP8 TC-GEMV tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", _fail)


@pytest.mark.parametrize(
    "padded_k,split_k,warps",
    [
        (2560, 1, 8),
        (6144, 1, 8),
        (6144, 2, 8),
        (6144, 3, 8),
        (6144, 3, 4),
        (2560, 4, 8),
        (640, 1, 8),
        (640, 2, 8),
        (256, 1, 4),
    ],
)
def test_warp_striped_k_chunks_biject_and_stay_contiguous(
    padded_k: int, split_k: int, warps: int
) -> None:
    kernel = MXFP8MultiRowTCGemvKernel(
        n=2560,
        in_features=padded_k,
        padded_k=padded_k,
        max_m_tiles=1,
        split_k=split_k,
        warps=warps,
        n_per_cta=16,
    )
    eff_warps = effective_mxfp8_tc_gemv_warps(padded_k, split_k, warps)
    assert kernel.warps == eff_warps
    assert kernel.chunks_per_split == kernel.warps * kernel.chunks_per_warp

    visited: list[int] = []
    for k_split in range(split_k):
        split_chunk_base = k_split * kernel.chunks_per_split
        for step in range(kernel.chunks_per_warp):
            strip = [
                split_chunk_base + step * kernel.warps + warp
                for warp in range(kernel.warps)
            ]
            # Warps 0..W-1 read consecutive 64-byte chunks within each step.
            assert strip == list(range(strip[0], strip[0] + kernel.warps))
            visited.extend(strip)

    assert sorted(visited) == list(range(padded_k // 64))


def test_kernel_source_uses_warp_striped_streaming_loads_and_n16_pipeline() -> None:
    src = inspect.getsource(MXFP8MultiRowTCGemvKernel.kernel)

    # Warp-striped chunk indexing replaces blocked warp*chunks_per_warp indexing.
    assert "warp * self.chunks_per_warp" not in src
    assert "Int32(step * self.warps) + warp" in src

    # Weight and scale reads stream via evict-first PTX while activations stay cached.
    assert "_ld_global_cs_v4_u32" in src
    assert "_ld_global_cs_u8" in src
    assert "_ld_global_nc_u8" not in src
    assert "ld_global_nc_v4_u32(px)" in src
    assert "ld.global.cs.v4.u32" in inspect.getsource(tc_gemv._ld_global_cs_v4_u32)
    assert "ld.global.cs.u8" in inspect.getsource(tc_gemv._ld_global_cs_u8)

    # Split n_tiles == 1 and n_tiles == 2 branches to verify 2-stage prefetch is
    # confined to n_tiles == 1 so n_tiles == 2 avoids register spills.
    n16_src, n32_src = src.split("        else:\n", 1)
    assert "step + 1 < self.chunks_per_warp" in n16_src
    assert "step + 1 < self.chunks_per_warp" not in n32_src

    # wo_projection._tc_gemv imports _ld_global_nc_u8 from this module.
    assert callable(tc_gemv._ld_global_nc_u8)

    # KernelCompileSpec versions are bumped to invalidate prior compiled cubins.
    assert '"gemm.blockscaled.mxfp8_tc_gemv", 6, key' in inspect.getsource(
        tc_gemv.compile_mxfp8_tc_gemv
    )
    assert '"gemm.blockscaled.mxfp8_tc_gemv_rope", 2, key' in inspect.getsource(
        tc_gemv.compile_mxfp8_tc_gemv_rope
    )


def test_split_k_3_tuning_and_validation_for_mxfp8_tc_gemv() -> None:
    assert BLOCKSCALED_TUNING.candidate_contract_version >= 64

    attn_out = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=6144,
        padded_in_features=6144,
        out_features=2560,
        activation_mode="a16",
        output_mode="provided",
        workspace_form="provided",
        expected_m=8,
    )
    splits_16 = mxfp8_a16_tc_gemv_splits(attn_out, n_per_cta=16)
    assert 3 in splits_16
    assert (attn_out.out_features // 16) * 3 == 480

    choices = [cfg for _, cfg in BLOCKSCALED_TUNING.choices(attn_out, GB10)]
    tc_sk3 = [
        cfg
        for cfg in choices
        if cfg.a16_backend == "tc_gemv" and cfg.split_k == 3 and cfg.tile_n == 16
    ]
    assert {cfg.mma_warps for cfg in tc_sk3} == {4, 8}
    for cfg in tc_sk3:
        BLOCKSCALED_TUNING.validate_config(attn_out, cfg, GB10)
        BLOCKSCALED_TUNING.validate_config(attn_out, cfg, SM120)

    # Workspace sizing must be respected for split_k=3.
    needed = mxfp8_tc_gemv_workspace_bytes(8, 2560, 3, 16)
    assert needed > 0
    assert mxfp8_tc_gemv_flags_bytes(2560, 3, 16) == 160 * 4
    assert 3 in mxfp8_a16_tc_gemv_splits(
        replace(attn_out, workspace_nbytes=needed), n_per_cta=16
    )
    assert 3 not in mxfp8_a16_tc_gemv_splits(
        replace(attn_out, workspace_nbytes=needed - 1), n_per_cta=16
    )
    with pytest.raises(ValueError, match="workspace"):
        BLOCKSCALED_TUNING.validate_config(
            replace(attn_out, workspace_nbytes=needed - 1), tc_sk3[0], GB10
        )

    # Non-divisible K rejects split_k=3 for tc_gemv.
    non_div = replace(attn_out, in_features=2560, padded_in_features=2560)
    assert 3 not in mxfp8_a16_tc_gemv_splits(non_div, n_per_cta=16)
    with pytest.raises(ValueError, match="TC-GEMV"):
        BLOCKSCALED_TUNING.validate_config(non_div, tc_sk3[0], GB10)

    # Non-tc_gemv A16 backend continues to reject split_k=3.
    non_tc = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=64,
        tile_k=64,
        split_k=3,
        mma_warps=4,
        a16_backend="auto",
    )
    with pytest.raises(ValueError, match="launch geometry"):
        BLOCKSCALED_TUNING.validate_config(attn_out, non_tc, GB10)


def test_offline_sm121_compile_emits_streaming_loads_without_spills() -> None:
    cuobjdump = shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump"
        if os.path.isfile("/usr/local/cuda/bin/cuobjdump")
        else None
    )
    probe = f"""
import glob, json, multiprocessing, os, subprocess, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from b12x._lib import compile_pool
compile_pool._initialize_worker(
    0, (12, 1), "synthetic-gb10", "NVIDIA GB10", 48, 232448, 232448,
    multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
import b12x._lib.compiler as compiler
from b12x._lib.compile_plan import program_keys
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    compile_mxfp8_tc_gemv,
    compile_mxfp8_tc_gemv_rope,
)

cache_dir = str(compiler._cute_compile_cache_dir())
cuobjdump = {cuobjdump!r}
cases = [
    ("n16_sk1", compile_mxfp8_tc_gemv, (0, 16480, 2560, 2560, 8, 1, 8, 16)),
    ("n16_sk3", compile_mxfp8_tc_gemv, (0, 2560, 6144, 6144, 8, 3, 8, 16)),
    ("n16_pad", compile_mxfp8_tc_gemv, (0, 256, 208, 256, 8, 1, 4, 16)),
    ("n32_sk1", compile_mxfp8_tc_gemv, (0, 2560, 2560, 2560, 32, 1, 8, 32)),
    ("rope_sk3", compile_mxfp8_tc_gemv_rope, (0, 2560, 6144, 6144, 8, 3, 8, 16, 512, 64)),
]
report = {{}}
for name, fn_compile, args in cases:
    fn = fn_compile(*args)
    pk = program_keys(fn)[0]
    entry = {{"key": pk.key, "name": pk.name}}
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
            entry["ef_u8"] = sass.count("LDG.E.EF.U8")
            entry["nc_128"] = sass.count("LDG.E.128.CONSTANT")
            entry["nc_u8"] = sass.count("LDG.E.U8.CONSTANT")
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
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len({entry["key"] for entry in report.values()}) == len(report)
    if cuobjdump is not None:
        for name, entry in report.items():
            assert "LOCAL:0" in entry["res"], (name, entry["res"])
            assert "STACK:0" in entry["res"], (name, entry["res"])
            assert entry["ef_128"] > 0, (name, entry)
            assert entry["ef_u8"] > 0, (name, entry)
            assert entry["nc_128"] > 0, (name, entry)
            assert entry["nc_u8"] == 0, (name, entry)
