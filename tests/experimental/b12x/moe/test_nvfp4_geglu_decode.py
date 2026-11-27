# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU offline SM121 SASS and live CUDA parity tests for NVFP4 GeGLU MoE decode."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import pytest
import torch

from b12x.moe._shared.kernels.nvfp4_geglu_decode import (
    Nvfp4GegluStage1DecodeKernel,
    Nvfp4GegluStage2DecodeKernel,
    compile_nvfp4_geglu_decode,
)


def _dequant_nvfp4(weight: torch.Tensor, scale: torch.Tensor, scale_2: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=weight.device,
    )
    low = lut[(weight & 0x0F).long()]
    high = lut[(weight >> 4).long()]
    unpacked = torch.stack((low, high), dim=-1).flatten(-2)
    block_scale = scale.float().repeat_interleave(16, dim=-1)
    gain = scale_2.float()
    while gain.ndim < unpacked.ndim:
        gain = gain.unsqueeze(-1)
    return (unpacked * block_scale * gain).to(torch.bfloat16)


def test_nvfp4_geglu_decode_offline_sm121_zero_spills_zero_atomics():
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Uint8

    from b12x._lib.utils.pointers import make_ptr

    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.isfile(cuobjdump):
        pytest.skip("cuobjdump not installed")

    # Real SuperGemma4-26B shape: hidden=2816, inter=704, top_k=8, tokens=1
    s1 = Nvfp4GegluStage1DecodeKernel(2816, 704, 8, 1)
    s2 = Nvfp4GegluStage2DecodeKernel(2816, 704, 8, 1)
    fake_s1 = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    fake_s2 = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    for name, kern, fake in (("stage1", s1, fake_s1), ("stage2", s2, fake_s2)):
        compiled = cute.compile(
            kern, *fake, cuda.CUstream(0), options="--gpu-arch sm_121a --keep-cubin"
        )
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(bytes(compiled.artifacts.CUBIN))
            path = f.name
        try:
            res = subprocess.check_output([cuobjdump, "-res-usage", path], text=True)
            sass = subprocess.check_output([cuobjdump, "-sass", path], text=True)
        finally:
            os.unlink(path)
        assert "LOCAL:0" in res, f"{name} spilled local memory: {res}"
        assert "STACK:0" in res, f"{name} used stack: {res}"
        assert "LDG.E.EF" in sass, f"{name} missing streaming weight loads"
        assert "LDG.E.U16.CONSTANT" in sass, f"{name} missing cached scale loads"
        assert "ATOM" not in sass and "RED." not in sass, f"{name} emitted atomic ops"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120/SM121 CUDA GPU")
@pytest.mark.parametrize(("tokens", "valid_tokens"), [(1, 1), (4, 3), (8, 8), (8, 5)])
def test_nvfp4_geglu_decode_cuda_parity_and_batch_invariance(tokens, valid_tokens):
    device = torch.device("cuda:0")
    torch.manual_seed(101 + tokens + valid_tokens)
    experts, hidden, inter, top_k = 16, 2816, 704, 8

    x = (torch.randn((tokens, hidden), device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    w_gu = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), device=device, dtype=torch.uint8)
    s_gu = (torch.rand((experts, 2 * inter, hidden // 16), device=device) * 0.25 + 0.05).to(torch.float8_e4m3fn)
    g_gu = (torch.rand((experts, 2), device=device) * 0.1 + 0.05).to(torch.float32)
    w_dn = torch.randint(0, 256, (experts, hidden, inter // 2), device=device, dtype=torch.uint8)
    s_dn = (torch.rand((experts, hidden, inter // 16), device=device) * 0.25 + 0.05).to(torch.float8_e4m3fn)
    g_dn = (torch.rand((experts,), device=device) * 0.1 + 0.05).to(torch.float32)

    # Distinct top_k experts per token
    ids = torch.stack([torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)]).to(torch.int32)
    wts = torch.softmax(torch.randn((tokens, top_k), device=device), dim=-1).to(torch.float32)
    num_valid = torch.tensor([valid_tokens], device=device, dtype=torch.int32)

    intermediate = torch.empty((tokens * top_k, inter), device=device, dtype=torch.bfloat16)
    out = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)
    runner = compile_nvfp4_geglu_decode(0, hidden, inter, top_k, tokens)
    runner(
        x, w_gu, s_gu, g_gu, w_dn, s_dn, g_dn,
        ids.reshape(-1), wts.reshape(-1), num_valid, intermediate, out,
    )
    torch.cuda.synchronize(device)

    # Exact reference
    gate_w = _dequant_nvfp4(w_gu[:, :inter], s_gu[:, :inter], g_gu[:, 0])
    up_w = _dequant_nvfp4(w_gu[:, inter:], s_gu[:, inter:], g_gu[:, 1])
    dn_w = _dequant_nvfp4(w_dn, s_dn, g_dn)
    ref = torch.zeros_like(out)
    for t in range(valid_tokens):
        xt = x[t : t + 1]
        acc = torch.zeros((1, hidden), device=device, dtype=torch.float32)
        for r in range(top_k):
            e = int(ids[t, r].item())
            w_r = wts[t, r]
            g = torch.nn.functional.linear(xt, gate_w[e])
            u = torch.nn.functional.linear(xt, up_w[e])
            act = (torch.nn.functional.gelu(g.float(), approximate="tanh").to(torch.bfloat16).float() * u.float()).to(torch.bfloat16)
            proj = torch.nn.functional.linear(act, dn_w[e])
            acc = acc + (proj.float() * w_r).to(torch.bfloat16).float()
        ref[t] = acc.to(torch.bfloat16)[0]

    torch.testing.assert_close(out[:valid_tokens], ref[:valid_tokens], rtol=2e-2, atol=5e-2)
    if valid_tokens < tokens:
        assert (out[valid_tokens:] == 0).all()

    # Exact batch-invariance check: token 0 computed at M=1 must be BIT-IDENTICAL to M=tokens!
    if tokens > 1:
        inter1 = torch.empty((top_k, inter), device=device, dtype=torch.bfloat16)
        out1 = torch.empty((1, hidden), device=device, dtype=torch.bfloat16)
        runner1 = compile_nvfp4_geglu_decode(0, hidden, inter, top_k, 1)
        runner1(
            x[:1], w_gu, s_gu, g_gu, w_dn, s_dn, g_dn,
            ids[:1].reshape(-1), wts[:1].reshape(-1),
            torch.tensor([1], device=device, dtype=torch.int32), inter1, out1,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out1[0], out[0]), "NVFP4 GeGLU decode must be bit-identical across batch sizes"
