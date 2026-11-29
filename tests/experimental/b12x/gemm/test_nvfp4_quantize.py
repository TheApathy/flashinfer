# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parity, launch-geometry, and zero-scratch tests for b12x NVFP4 _quantize."""

from __future__ import annotations

import re

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from b12x._lib.intrinsics.reference import quantize_grouped_nvfp4_torch
from b12x.gemm.blockscaled import _a16, _quantize


def test_negative_zero_canonicalization_bit_trick_exhaustive() -> None:
    """Every byte 0x00..0xFF clears sign bit iff nibble magnitude is zero."""
    for byte in range(256):
        lo = byte & 0xF
        hi = (byte >> 4) & 0xF
        expected_lo = 0 if lo == 0x8 else lo
        expected_hi = 0 if hi == 0x8 else hi
        expected = expected_lo | (expected_hi << 4)
        mag = byte & 0x77
        nz = (mag + 0x77) | 0x77
        actual = byte & nz
        assert actual == expected, (
            f"byte=0x{byte:02x}: got 0x{actual:02x}, expected 0x{expected:02x}"
        )


@pytest.mark.parametrize(
    (
        "num_tokens",
        "expected_m",
        "k",
        "fp4",
        "group",
        "sm_count",
        "capability",
        "expected",
    ),
    [
        # GB10 (48 SMs, SM121) Qwen3.8-27B shapes
        (4096, None, 5120, True, 16, 48, (12, 1), (64, 2, True)),
        (4096, None, 17408, True, 16, 48, (12, 1), (128, 4, True)),
        (4096, None, 4096, True, 16, 48, (12, 1), (128, 4, True)),
        (64, 64, 5120, True, 16, 48, (12, 1), (128, 4, True)),
        (64, 64, 17408, True, 16, 48, (12, 1), (128, 4, True)),
        (16, 16, 5120, True, 16, 48, (12, 1), (32, 1, True)),
        (16, 16, 17408, True, 16, 48, (12, 1), (64, 2, True)),
        (8, 8, 5120, True, 16, 48, (12, 1), (16, 1, True)),
        (8, 8, 17408, True, 16, 48, (12, 1), (64, 2, True)),
        (1, 1, 5120, True, 16, 48, (12, 1), (16, 1, True)),
        (1, 1, 17408, True, 16, 48, (12, 1), (16, 1, True)),
        # Small K tail shapes
        (8, 8, 128, True, 16, 48, (12, 1), (8, 1, True)),
        (8, 8, 256, True, 16, 48, (12, 1), (16, 1, True)),
        (64, 64, 256, True, 16, 48, (12, 1), (16, 1, True)),
        # MXFP4 on SM120/SM121
        (4096, None, 5120, True, 32, 48, (12, 0), (64, 2, True)),
        (1, 1, 5120, True, 32, 48, (12, 0), (16, 1, True)),
        # MXFP8 and pre-Blackwell fall back to software/legacy geometry
        (4096, None, 5120, False, 32, 48, (12, 1), (16, 4, False)),
        (4096, None, 5120, True, 16, 132, (9, 0), (16, 4, False)),
    ],
)
def test_quantize_launch_config(
    num_tokens, expected_m, k, fp4, group, sm_count, capability, expected
) -> None:
    actual = _quantize.quantize_launch_config(
        num_tokens,
        expected_m,
        k,
        fp4=fp4,
        group=group,
        sm_count=sm_count,
        capability=capability,
    )
    assert actual == expected


@pytest.mark.parametrize(
    (
        "input_k",
        "k",
        "fp4",
        "group",
        "chunks",
        "num_warps",
        "swiglu",
        "pad_rows",
        "use_ptx",
    ),
    [
        (5120, 5120, True, 16, 64, 2, False, True, True),
        (5120, 5120, True, 16, 16, 1, False, True, True),
        (5120, 5120, True, 16, 8, 1, False, True, True),
        (4096, 4096, True, 16, 128, 4, False, True, True),
        (17408, 17408, True, 16, 64, 2, True, True, True),
        (17408, 17408, True, 16, 16, 1, True, False, True),
        (136, 256, True, 16, 16, 1, True, True, True),
        (5120, 5120, True, 32, 64, 2, False, True, True),
        (5120, 5120, True, 16, 16, 4, False, True, False),
        (5120, 5120, False, 32, 16, 4, False, True, False),
    ],
)
def test_quantize_offline_compile_zero_scratch_and_ptx(
    input_k, k, fp4, group, chunks, num_warps, swiglu, pad_rows, use_ptx
) -> None:
    """Offline SM121 compilation enforces zero Triton scratch and hardware PTX."""
    target = GPUTarget("cuda", 121, 32)
    sig = {
        "X": "*bf16",
        "Q": "*u8" if fp4 else "*fp8e4nv",
        "S": "*u8",
        "AG": "*fp32",
        "WG": "*fp32",
        "ALPHA": "*fp32",
        "M": "i32",
    }
    attrs = {
        (0,): [["tt.divisibility", 16]],
        (1,): [["tt.divisibility", 16]],
        (2,): [["tt.divisibility", 16]],
    }
    src = ASTSource(
        fn=_quantize._quantize,
        signature=sig,
        constexprs={
            "INPUT_K": input_k,
            "K": k,
            "FP4": fp4,
            "RECIPROCAL": False,
            "GROUP": group,
            "CHUNKS": chunks,
            "SWIGLU": swiglu,
            "PAD_SCALE_ROWS": pad_rows,
            "USE_PTX_FP4": use_ptx,
        },
        attrs=attrs,
    )
    compiled = triton_compile(
        src,
        target=target,
        options={"num_warps": num_warps, "num_stages": 1, "enable_fp_fusion": False},
    )
    assert compiled.metadata.global_scratch_size == 0
    assert compiled.metadata.profile_scratch_size == 0
    ptx = compiled.asm["ptx"]
    if fp4 and use_ptx:
        assert "cvt.rn.satfinite.e2m1x2.f32" in ptx
        assert compiled.metadata.shared == 0
        assert len(re.findall(r"bar\.sync", ptx)) == 0
        if chunks == num_warps * 32:
            assert len(re.findall(r"shfl\.sync", ptx)) == 0


def _run_quantize_direct(
    x: torch.Tensor,
    ag: torch.Tensor,
    wg: torch.Tensor,
    *,
    input_k: int,
    k: int,
    fp4: bool = True,
    reciprocal: bool = False,
    group: int = 16,
    chunks: int = 16,
    num_warps: int = 4,
    swiglu: bool = False,
    pad_scale_rows: bool = True,
    use_ptx_fp4: bool = False,
):
    m = x.shape[0]
    q = torch.empty(
        (m, k // 2 if fp4 else k),
        dtype=torch.uint8 if fp4 else torch.float8_e4m3fn,
        device=x.device,
    )
    scale_bytes = triton.cdiv(m, 128) * triton.cdiv(k // group, 4) * 512
    s = torch.full((scale_bytes,), 0xFF, dtype=torch.uint8, device=x.device)
    alpha = torch.empty((1,), dtype=torch.float32, device=x.device)
    constants = {
        "INPUT_K": input_k,
        "K": k,
        "FP4": fp4,
        "RECIPROCAL": reciprocal,
        "GROUP": group,
        "CHUNKS": chunks,
        "SWIGLU": swiglu,
        "PAD_SCALE_ROWS": pad_scale_rows,
        "USE_PTX_FP4": use_ptx_fp4,
    }
    grid = (m, triton.cdiv(k // group, chunks), 1)
    _quantize.launch(
        _quantize._quantize,
        (x, q, s, ag, wg, alpha, m),
        constants,
        grid,
        device=x.device,
        num_warps=num_warps,
        num_stages=1,
    )
    return q, s, alpha


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_ptx_exact_tie_boundaries_and_signed_zero() -> None:
    """Hardware PTX path matches software and Torch oracle bitwise at all E2M1 ties."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Blackwell SM100+/SM120+ required for e2m1x2 PTX")

    # Place 6.0 in each 16-element group so with ag=6.0 -> sf=6.0 -> effective_scale=1.0,
    # causing every value below to hit the exact E2M1 tie boundary without rescaling.
    group0 = [
        0.25,
        -0.25,
        0.75,
        -0.75,
        1.25,
        -1.25,
        1.75,
        -1.75,
        2.5,
        -2.5,
        3.5,
        -3.5,
        5.0,
        -5.0,
        6.0,
        -6.0,
    ]
    group1 = [
        -0.1,
        0.1,
        -0.0,
        0.0,
        10.0,
        -10.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.5,
        -1.5,
        2.0,
        -2.0,
        3.0,
        4.0,
    ]
    row = group0 + group1 + [0.0] * 16 + [-0.0] * 16 + group0 + group1 + group0 + group1
    assert len(row) == 128
    x = torch.tensor(
        [row, list(reversed(row))], dtype=torch.bfloat16, device="cuda"
    ).contiguous()
    ag = torch.tensor([6.0], dtype=torch.float32, device="cuda")
    wg = torch.tensor([0.25], dtype=torch.float32, device="cuda")

    q_sw, s_sw, a_sw = _run_quantize_direct(
        x, ag, wg, input_k=128, k=128, chunks=16, num_warps=4, use_ptx_fp4=False
    )
    for chunks, warps in ((8, 1), (16, 1), (32, 1), (64, 2)):
        q_hw, s_hw, a_hw = _run_quantize_direct(
            x,
            ag,
            wg,
            input_k=128,
            k=128,
            chunks=chunks,
            num_warps=warps,
            use_ptx_fp4=True,
        )
        torch.testing.assert_close(q_hw, q_sw, atol=0, rtol=0)
        torch.testing.assert_close(s_hw, s_sw, atol=0, rtol=0)
        torch.testing.assert_close(a_hw, a_sw, atol=0, rtol=0)
        # Verify no negative-zero nibble (0x8) is ever emitted.
        assert not bool(((q_hw & 0xF) == 0x8).any())
        assert not bool((((q_hw >> 4) & 0xF) == 0x8).any())

    # Compare against Torch reference oracle as well.
    q_ref, sf_ref = quantize_grouped_nvfp4_torch(
        x[None], torch.tensor([2], device="cuda"), ag
    )
    s_ref = _a16.scale_storage(sf_ref, 2, 128, 16)
    torch.testing.assert_close(q_hw.flatten(), q_ref.flatten(), atol=0, rtol=0)
    torch.testing.assert_close(s_hw, s_ref, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 8, 16, 64, 129, 4096])
@pytest.mark.parametrize("k,swiglu", [(5120, False), (17408, True)])
def test_nvfp4_ptx_parity_shapes(m: int, k: int, swiglu: bool) -> None:
    """PTX NVFP4 quantizer matches software path across decode, verify, and prefill."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Blackwell SM100+/SM120+ required for e2m1x2 PTX")

    torch.manual_seed(2026 + m + k)
    x = torch.randn((m, 2 * k if swiglu else k), dtype=torch.bfloat16, device="cuda")
    ag = torch.tensor([128.0], dtype=torch.float32, device="cuda")
    wg = torch.tensor([0.125], dtype=torch.float32, device="cuda")
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    cap = torch.cuda.get_device_capability(x.device)
    chunks, num_warps, use_ptx = _quantize.quantize_launch_config(
        m, m, k, fp4=True, group=16, sm_count=sm_count, capability=cap
    )
    assert use_ptx

    q_sw, s_sw, a_sw = _run_quantize_direct(
        x,
        ag,
        wg,
        input_k=k,
        k=k,
        chunks=16,
        num_warps=4,
        swiglu=swiglu,
        use_ptx_fp4=False,
    )
    q_hw, s_hw, a_hw = _run_quantize_direct(
        x,
        ag,
        wg,
        input_k=k,
        k=k,
        chunks=chunks,
        num_warps=num_warps,
        swiglu=swiglu,
        use_ptx_fp4=True,
    )
    torch.testing.assert_close(a_hw, a_sw, atol=0, rtol=0)
    if not swiglu:
        torch.testing.assert_close(q_hw, q_sw, atol=0, rtol=0)
        torch.testing.assert_close(s_hw, s_sw, atol=0, rtol=0)
    else:
        # SwiGLU uses rcp.approx.ftz.f32 (~23-bit precision before BF16 round);
        # verify scale match and near-100% bitwise agreement.
        byte_match = float((q_hw == q_sw).float().mean().item())
        scale_match = float((s_hw == s_sw).float().mean().item())
        assert scale_match > 0.9999, f"scale match {scale_match}"
        assert byte_match > 0.9999, f"byte match {byte_match}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_ptx_unpadded_tail_and_reciprocal() -> None:
    """PTX path preserves INPUT_K < K zero-padding and reciprocal weight scale."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Blackwell SM100+/SM120+ required for e2m1x2 PTX")

    torch.manual_seed(77)
    for swiglu in (False, True):
        x = torch.randn(
            (19, 272 if swiglu else 136), dtype=torch.bfloat16, device="cuda"
        )
        ag = torch.tensor([64.0], dtype=torch.float32, device="cuda")
        wg = torch.tensor([4.0], dtype=torch.float32, device="cuda")
        q_sw, s_sw, a_sw = _run_quantize_direct(
            x,
            ag,
            wg,
            input_k=136,
            k=256,
            reciprocal=True,
            chunks=16,
            num_warps=4,
            swiglu=swiglu,
            use_ptx_fp4=False,
        )
        q_hw, s_hw, a_hw = _run_quantize_direct(
            x,
            ag,
            wg,
            input_k=136,
            k=256,
            reciprocal=True,
            chunks=16,
            num_warps=1,
            swiglu=swiglu,
            use_ptx_fp4=True,
        )
        torch.testing.assert_close(a_hw, a_sw, atol=0, rtol=0)
        if not swiglu:
            torch.testing.assert_close(q_hw, q_sw, atol=0, rtol=0)
            torch.testing.assert_close(s_hw, s_sw, atol=0, rtol=0)
        else:
            assert float((q_hw == q_sw).float().mean().item()) > 0.999
            assert float((s_hw == s_sw).float().mean().item()) > 0.999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mxfp4_ptx_parity() -> None:
    """PTX path matches software path bit-for-bit on MXFP4 (GROUP=32)."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Blackwell SM100+/SM120+ required for e2m1x2 PTX")

    torch.manual_seed(99)
    x = torch.randn((33, 5120), dtype=torch.bfloat16, device="cuda")
    dummy = torch.ones((1,), dtype=torch.float32, device="cuda")
    q_sw, s_sw, a_sw = _run_quantize_direct(
        x,
        dummy,
        dummy,
        input_k=5120,
        k=5120,
        fp4=True,
        group=32,
        chunks=16,
        num_warps=4,
        use_ptx_fp4=False,
    )
    q_hw, s_hw, a_hw = _run_quantize_direct(
        x,
        dummy,
        dummy,
        input_k=5120,
        k=5120,
        fp4=True,
        group=32,
        chunks=64,
        num_warps=2,
        use_ptx_fp4=True,
    )
    torch.testing.assert_close(q_hw, q_sw, atol=0, rtol=0)
    torch.testing.assert_close(s_hw, s_sw, atol=0, rtol=0)
    torch.testing.assert_close(a_hw, a_sw, atol=0, rtol=0)
