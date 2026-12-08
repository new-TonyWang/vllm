# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.kernels.attention.dsa.fp4_to_fp8 import (
    widen_fp4_to_fp8,
    widen_fp4_to_fp8_and_scale_weights,
    widen_paged_fp4_to_fp8,
)
from vllm.utils.deep_gemm import (
    calc_diff,
    fp8_fp4_mqa_logits,
)
from vllm.utils.import_utils import has_deep_gemm


def _dequantize(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 2,
        dtype=torch.float64,
        device=payload.device,
    )
    values[8:] *= -1
    unpacked = torch.stack((payload & 15, payload >> 4), dim=-1).flatten(-2)
    exponents = (
        scales.int()
        if scales.dtype == torch.uint8
        else scales.unsqueeze(-1).view(torch.uint8).int()
    )
    scales = torch.exp2(exponents.double() - 127).repeat_interleave(32, dim=-1)
    return values[unpacked.long()] * scales


@pytest.mark.parametrize("packed_scales", [False, True])
@pytest.mark.parametrize("spread,exact", [(0, True), (14, True), (15, False)])
def test_widen_fp4_to_fp8_exactness_boundary(spread, exact, packed_scales):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    # Keep every 128-element vector's packed payload signed, as produced by
    # the FP4 quantizer, so its high nibble is a valid E2M1 code.
    payload = torch.randint(
        -128, 128, (512, 64), dtype=torch.int8, device=device, generator=generator
    ).view(torch.uint8)
    top = torch.randint(
        100, 140, (512, 1), dtype=torch.int32, device=device, generator=generator
    )
    offsets = torch.randint(
        spread + 1, (512, 4), dtype=torch.int32, device=device, generator=generator
    )
    offsets[:, 0] = 0
    offsets[:, 1] = spread
    scale_bytes = (top - offsets).to(torch.uint8)
    scales = scale_bytes.view(torch.int32).squeeze(-1) if packed_scales else scale_bytes

    fp8, scale = widen_fp4_to_fp8(payload, scales)
    actual = fp8.double() * scale.double().unsqueeze(-1)
    expected = _dequantize(payload, scale_bytes)
    assert torch.equal(actual, expected) is exact


def test_widen_fp4_to_fp8_indexer_q_uint8_output_buffers():
    """Use the capture-safe Q path with the model's unpacked scale bytes."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    payload = torch.randint(0, 256, (37, 32, 64), device="cuda", dtype=torch.uint8)
    scales = torch.randint(1, 128, (37, 32, 4), device="cuda", dtype=torch.uint8)
    values = torch.empty((37, 32, 128), device="cuda", dtype=torch.float8_e4m3fn)
    scale_out = torch.empty((37, 32), device="cuda", dtype=torch.float32)
    actual, actual_scale = widen_fp4_to_fp8(
        payload, scales, values_out=values, scale_out=scale_out
    )
    expected, expected_scale = widen_fp4_to_fp8(payload, scales)
    assert actual.data_ptr() == values.data_ptr()
    assert actual_scale.data_ptr() == scale_out.data_ptr()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(actual_scale, expected_scale)


def test_widen_fp4_to_fp8_folds_indexer_weights():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    payload = torch.randint(0, 256, (11, 32, 64), device="cuda", dtype=torch.uint8)
    scales = torch.randint(1, 128, (11, 32, 4), device="cuda", dtype=torch.uint8)
    weights = torch.randn(11, 32, device="cuda")
    values = torch.empty((11, 32, 128), device="cuda", dtype=torch.float8_e4m3fn)
    scale_out = torch.empty((11, 32), device="cuda")
    weights_out = torch.empty_like(weights)
    actual, actual_scale, actual_weights = widen_fp4_to_fp8_and_scale_weights(
        payload,
        scales,
        weights,
        values_out=values,
        scale_out=scale_out,
        weights_out=weights_out,
    )
    expected, expected_scale = widen_fp4_to_fp8(payload, scales)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(actual_scale, expected_scale)
    assert torch.equal(actual_weights, weights * expected_scale)


@pytest.mark.parametrize("exponent", [1, 2, 6, 7, 8, 30, 254])
def test_widen_fp4_to_fp8_exponent_extremes(exponent):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    payload = (
        torch.arange(64 * 32, dtype=torch.int32, device="cuda")
        .to(torch.uint8)
        .view(32, 64)
    )
    scales = torch.full((32, 4), exponent, dtype=torch.uint8, device="cuda")
    fp8, scale = widen_fp4_to_fp8(payload, scales)
    assert torch.equal(
        fp8.double() * scale.double().unsqueeze(-1), _dequantize(payload, scales)
    )


def _quantized_fp4(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pytest.importorskip("deep_gemm")
    from deep_gemm.utils import per_token_cast_to_fp4

    original_shape = rows.shape
    payload, scales = per_token_cast_to_fp4(
        rows.reshape(-1, original_shape[-1]),
        use_ue8m0=True,
        gran_k=32,
        use_packed_ue8m0=True,
    )
    payload = payload.view(torch.uint8).view(
        *original_shape[:-1], original_shape[-1] // 2
    )
    scales = scales.view(torch.uint8).view(*original_shape[:-1], 4)
    return payload, scales


@pytest.mark.parametrize("layout", ["no_cp", "packed"])
def test_sm90_widened_prefill_logits_match_fp4_operands(layout):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("SM90 is required")
    if not has_deep_gemm():
        pytest.skip("DeepGEMM is required")
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows, heads, keys = 17, 32, 1031
    if layout == "packed":
        rows = 512
        keys = 32768
    q = torch.randn(rows, heads, 128, device="cuda", generator=generator)
    k = torch.randn(keys, 128, device="cuda", generator=generator)
    q_fp4, q_scales = _quantized_fp4(q)
    k_fp4, k_scales = _quantized_fp4(k)
    q_fp8, q_vector_scale = widen_fp4_to_fp8(q_fp4, q_scales)
    k_fp8, k_fp8_scale = widen_fp4_to_fp8(k_fp4, k_scales)
    weights = torch.randn(rows, heads, device="cuda", generator=generator)
    if layout == "packed":
        starts = torch.where(
            torch.arange(rows, device="cuda") < rows // 2, 0, keys // 2
        ).to(torch.int32)
        lengths = (
            keys // 2
            - rows // 2
            + 1
            + torch.arange(rows, device="cuda", dtype=torch.int32) % (rows // 2)
        )
    else:
        starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
        lengths = torch.arange(1, rows + 1, device="cuda", dtype=torch.int32) * 59
    ends = starts + lengths
    width = int(lengths.max())
    logits = fp8_fp4_mqa_logits(
        (q_fp8, None),
        (k_fp8, k_fp8_scale),
        (weights * q_vector_scale).contiguous(),
        starts,
        ends,
        width,
    )

    expected = torch.zeros_like(logits, dtype=torch.float64)
    q_deq = _dequantize(q_fp4, q_scales)
    k_deq = _dequantize(k_fp4, k_scales)
    for row in range(rows):
        start, end = int(starts[row]), int(ends[row])
        scores = torch.einsum("hd,kd->hk", q_deq[row], k_deq[start:end])
        expected[row, : end - start] = (
            scores.relu() * weights[row, :, None].double()
        ).sum(0)

    diff = 0.0
    for row in range(rows):
        length = int(lengths[row])
        diff = max(diff, float(calc_diff(logits[row, :length], expected[row, :length])))
    assert diff < 1e-6


@pytest.mark.parametrize("page_size", [16, 32, 64])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paged_widen_bitwise(page_size):
    # Each vector's first 16 bytes encode a range of 16 consecutive pairs;
    # the other exponent anchors top. Negative UE8M0 exponents cannot occur.
    rows = 256 * 20 * 16
    idx = torch.arange(rows, device="cuda")
    top = idx // 320
    shift = idx // 16 % 20
    payload = (idx[:, None] * 16 + torch.arange(64, device="cuda")).byte()
    scales = torch.stack((top, (top - shift).clamp_min(0), top, top), dim=-1).byte()
    pages = rows // page_size
    cache = torch.empty((pages, page_size * 68 + 64), dtype=torch.uint8, device="cuda")[
        :, : page_size * 68
    ]
    cache[:, : page_size * 64] = payload.reshape(pages, -1)
    cache[:, page_size * 64 :] = scales.reshape(pages, -1)
    active = torch.arange(pages, device="cuda", dtype=torch.int32)
    out = torch.empty((pages, page_size, 1, 132), device="cuda", dtype=torch.uint8)
    widen_paged_fp4_to_fp8(
        cache.view(pages, page_size, 68), active, active[-1:] + 1, out
    )
    values, sf = widen_fp4_to_fp8(payload, scales)
    raw = out.flatten(1)
    assert torch.equal(
        raw[:, : page_size * 128], values.view(torch.uint8).reshape(pages, -1)
    )
    assert torch.equal(
        raw[:, page_size * 128 :], sf.view(torch.uint8).reshape(pages, -1)
    )
