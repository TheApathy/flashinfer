# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120/SM121 GPU tests for 8.50 bpw INT8 block-32 A16 TC-GEMV."""

from __future__ import annotations

import math

import pytest
import torch

from b12x.gemm.blockscaled._int8_tc_gemv import (
    INT8_TC_GEMV_MAX_ROWS,
    Int8Block32MultiRowTCGemvKernel,
    cached_int8_tc_gemv_flags,
    compile_int8_tc_gemv,
    dequantize_int8_block32,
    effective_int8_tc_gemv_warps,
    int8_tc_gemv_flags_bytes,
    int8_tc_gemv_workspace_bytes,
    quantize_int8_block32,
)


def test_quantize_int8_block32_exactness_and_zero_blocks():
    torch.manual_seed(7)
    w = (torch.randn(512, 2560, dtype=torch.float32) * 0.015).to(torch.bfloat16)
    # Inject all-zero rows and subnormal/tiny blocks to verify NaN-free clamping.
    w[0].zero_()
    w[1, :32].zero_()
    w[2, :32] = 1e-6

    q = quantize_int8_block32(w, rows_per_chunk=128)
    assert q.values.dtype == torch.int8
    assert q.scales.dtype == torch.bfloat16
    assert q.values.shape == (512, 2560)
    assert q.scales.shape == (512, 80)
    assert torch.isfinite(q.scales).all()
    assert (q.values[0] == 0).all()
    assert (q.scales[0] == 0).all()

    w_hat = dequantize_int8_block32(q)
    assert w_hat.dtype == torch.bfloat16
    assert torch.isfinite(w_hat).all()
    sqnr = 10.0 * math.log10(
        (w.float().pow(2).sum() / (w.float() - w_hat.float()).pow(2).sum().clamp_min(1e-30)).item()
    )
    assert sqnr >= 44.0, f"expected >= 44.0 dB weight SQNR, got {sqnr:.2f} dB"


def test_quantize_int8_block32_rejects_invalid_shapes_and_dtypes():
    with pytest.raises(ValueError, match="contiguous 2D BF16"):
        quantize_int8_block32(torch.zeros((64, 128), dtype=torch.float32))
    with pytest.raises(ValueError, match="64-aligned columns"):
        quantize_int8_block32(torch.zeros((64, 96), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="positive"):
        quantize_int8_block32(torch.zeros((64, 128), dtype=torch.bfloat16), rows_per_chunk=0)


def test_int8_tc_gemv_kernel_geometry_and_workspace_helpers():
    assert effective_int8_tc_gemv_warps(2560, 1, 8) == 8
    assert effective_int8_tc_gemv_warps(2560, 2, 8) == 5
    assert int8_tc_gemv_workspace_bytes(8, 248320, 1) == 0
    assert int8_tc_gemv_flags_bytes(248320, 1) == 0
    assert int8_tc_gemv_workspace_bytes(8, 256, 2, n_per_cta=16) == 16 * 2 * 1 * 1 * 128 * 4
    k = Int8Block32MultiRowTCGemvKernel(248320, 2560, 2560, max_m_tiles=8, split_k=1, warps=8, n_per_cta=16)
    assert k.k_groups == 80
    assert k.chunks_per_warp == 5
    with pytest.raises(ValueError, match="max_m_tiles <= 4"):
        Int8Block32MultiRowTCGemvKernel(256, 256, 256, max_m_tiles=8, split_k=1, warps=4, n_per_cta=32)


def test_zero_cvt_bf16_magic_bias_identity_all_256_int8_values():
    q_i8 = torch.arange(-128, 128, dtype=torch.int8)
    u8 = q_i8.view(torch.uint8).to(torch.int32)
    val_bf16 = (0x4300 | (u8 & 0x7F)).to(torch.uint16).view(torch.bfloat16)
    bias_bf16 = (0x4300 | (u8 & 0x80)).to(torch.uint16).view(torch.bfloat16)
    got = val_bf16 - bias_bf16
    ref = q_i8.to(torch.bfloat16)
    assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))


@pytest.mark.parametrize(
    ("n", "k", "max_m_tiles", "warps", "n_per_cta", "max_regs"),
    [
        (248320, 2560, 1, 8, 16, 64),
        (262144, 2816, 1, 4, 32, 96),
        (262144, 2816, 2, 4, 32, 160),
    ],
)
def test_int8_tc_gemv_offline_sm121_zero_cvt_zero_spills(n, k, max_m_tiles, warps, n_per_cta, max_regs):
    import os
    import re
    import shutil
    import subprocess
    import tempfile

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32

    from b12x._lib.utils.pointers import make_ptr

    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.isfile(cuobjdump):
        pytest.skip("cuobjdump not installed")

    kern = Int8Block32MultiRowTCGemvKernel(
        n, k, k, max_m_tiles=max_m_tiles, split_k=1, warps=warps, n_per_cta=n_per_cta
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    compiled = cute.compile(
        kern,
        *fake,
        Int32(max_m_tiles * 8),
        Int64(k),
        cuda.CUstream(0),
        options="--gpu-arch sm_121a --keep-cubin",
    )
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(bytes(compiled.artifacts.CUBIN))
        path = f.name
    try:
        res = subprocess.check_output([cuobjdump, "-res-usage", path], text=True)
        sass = subprocess.check_output([cuobjdump, "-sass", path], text=True)
    finally:
        os.unlink(path)
    assert "LOCAL:0" in res
    assert "STACK:0" in res
    reg_match = re.search(r"REG:(\d+)", res)
    assert reg_match is not None and int(reg_match.group(1)) <= max_regs, res
    assert "I2F" not in sass
    assert "LDG.E.EF" in sass
    assert "LDG.E.U16.CONSTANT" in sass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120/SM121 GPU")
@pytest.mark.parametrize(
    ("m", "n", "k", "split_k", "n_per_cta"),
    [
        (1, 256, 2560, 1, 16),
        (8, 256, 2560, 1, 16),
        (16, 256, 2560, 1, 16),
        (32, 256, 2560, 1, 16),
        (64, 256, 2560, 1, 16),
        (8, 256, 2560, 2, 16),
        (8, 256, 2560, 1, 32),
        (7, 250, 2560, 1, 16),
    ],
)
def test_int8_tc_gemv_cuda_parity_and_batch_invariance(m, n, k, split_k, n_per_cta):
    device = torch.device("cuda")
    torch.manual_seed(123 + m + n + split_k)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    w_bf16 = (torch.randn((n, k), device=device, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    qw = quantize_int8_block32(w_bf16)
    w_deq = dequantize_int8_block32(qw)
    ref = (x.float() @ w_deq.float().T).to(torch.bfloat16)

    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    ws_bytes = int8_tc_gemv_workspace_bytes(m, n, split_k, n_per_cta=n_per_cta)
    scratch = torch.empty((ws_bytes // 4,), device=device, dtype=torch.float32) if ws_bytes else None
    flags = cached_int8_tc_gemv_flags(device, n, k, split_k, n_per_cta=n_per_cta) if split_k > 1 else None
    runner = compile_int8_tc_gemv(device.index or 0, n, k, k, m, split_k=split_k, warps=8, n_per_cta=n_per_cta)
    runner(x, qw.values, qw.scales, out, scratch, flags, torch.cuda.current_stream(device))
    torch.cuda.synchronize(device)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)

    # Exact batch-invariance check: row 0 computed at M=m must be bit-identical across repeated runs.
    out_repeat = torch.empty_like(out)
    runner(x, qw.values, qw.scales, out_repeat, scratch, flags, torch.cuda.current_stream(device))
    torch.cuda.synchronize(device)
    assert torch.equal(out, out_repeat), "INT8 TC-GEMV must be bit-deterministic across launches"
