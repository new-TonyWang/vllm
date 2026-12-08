# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact MXFP4 vector widening for DeepGEMM's FP8 indexer kernels."""

import functools

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

# FP4 values span binades -3 through 3. E4M3's six extra normal binades and
# subnormals preserve blocks down to 14 binades below the vector's maximum.
_FP4_TO_FP8_SHIFTS = 20
_E2M1_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 2, dtype=torch.float32
)
_E2M1_VALUES[8:] *= -1


@functools.cache
def _fp4_byte_to_fp8_pair(device: torch.device) -> torch.Tensor:
    byte = torch.arange(256, device=device)
    pair = _E2M1_VALUES.to(device)[torch.stack((byte & 15, byte >> 4), dim=-1)]
    scale = torch.exp2(
        6.0 - torch.arange(_FP4_TO_FP8_SHIFTS, dtype=torch.float32, device=device)
    )
    e4m3 = (scale[:, None, None] * pair).to(torch.float8_e4m3fn)
    return e4m3.view(torch.int16).flatten()


@triton.jit
def _widen_indexer_q(
    Q, SF, LUT, Out, Scale, sq0, sq1, ss0, ss1, HEADS: tl.constexpr, H: tl.constexpr
):
    row = tl.program_id(0)
    h = tl.program_id(1) * H + tl.arange(0, H)
    col = tl.arange(0, 64)
    exps = tl.load(SF + row * ss0 + h * ss1).to(tl.uint32)
    e = (exps[:, None] >> ((col[None, :] // 16) * 8)) & 255
    top = tl.max(e, 1).to(tl.int32)
    shift = tl.minimum(top[:, None] - e.to(tl.int32), 19)
    b = tl.load(Q + row * sq0 + h[:, None] * sq1 + col[None, :]).to(tl.uint8)
    pairs = tl.load(LUT + shift * 256 + b)
    tl.store(
        Out.to(tl.pointer_type(tl.int16))
        + (row * HEADS + h[:, None]) * 64
        + col[None, :],
        pairs,
    )
    bits = tl.where(top < 7, 1 << (top + 16), (top - 6) << 23)
    tl.store(Scale.to(tl.pointer_type(tl.int32)) + row * HEADS + h, bits)


@triton.jit
def _widen_indexer_q_and_scale_weights(
    Q,
    SF,
    LUT,
    Weights,
    Out,
    Scale,
    WeightsOut,
    sq0,
    sq1,
    ss0,
    ss1,
    sw0,
    sw1,
    HEADS: tl.constexpr,
    H: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1) * H + tl.arange(0, H)
    col = tl.arange(0, 64)
    exps = tl.load(SF + row * ss0 + h * ss1).to(tl.uint32)
    e = (exps[:, None] >> ((col[None, :] // 16) * 8)) & 255
    top = tl.max(e, 1).to(tl.int32)
    shift = tl.minimum(top[:, None] - e.to(tl.int32), 19)
    b = tl.load(Q + row * sq0 + h[:, None] * sq1 + col[None, :]).to(tl.uint8)
    pairs = tl.load(LUT + shift * 256 + b)
    tl.store(
        Out.to(tl.pointer_type(tl.int16))
        + (row * HEADS + h[:, None]) * 64
        + col[None, :],
        pairs,
    )
    bits = tl.where(top < 7, 1 << (top + 16), (top - 6) << 23)
    sf = bits.to(tl.float32, bitcast=True)
    weights = tl.load(Weights + row * sw0 + h * sw1)
    tl.store(Scale.to(tl.pointer_type(tl.int32)) + row * HEADS + h, bits)
    tl.store(WeightsOut + row * HEADS + h, weights * sf)


def widen_fp4_to_fp8(
    payload: torch.Tensor,
    scales: torch.Tensor,
    *,
    values_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Widen packed MXFP4 vectors to E4M3 and one FP32 scale per vector.

    Args:
        payload: Packed E2M1 values, `[..., 64]` for 128-element vectors.
        scales: Four UE8M0 bytes per vector, either `[..., 4]` uint8 or
            `[...]` int32.
        values_out: Optional E4M3 output buffer.
        scale_out: Optional FP32 output buffer.

    Returns:
        E4M3 values `[..., 128]` and FP32 scales `[...]`. Their product is
        exactly the MXFP4 dequantization while every block is within 14
        binades of the vector's largest block.

    """
    if payload.shape[-1] != 64 or payload.dtype not in (torch.uint8, torch.int8):
        raise ValueError("payload must be packed uint8 MXFP4 with shape [..., 64]")
    # The SM90 candidate consumer supplies persistent Q outputs. Avoid the
    # eager LUT indexing temporaries in the captured decode graph.
    packed_scale_bytes = (
        scales.dtype == torch.uint8
        and scales.shape == payload.shape[:-1] + (4,)
        and scales.stride(-1) == 1
        and scales.stride(-2) % 4 == 0
        and scales.storage_offset() % 4 == 0
    )
    if (
        payload.ndim == 3
        and payload.shape[1] == 32
        and payload.stride(2) == 1
        and (
            scales.dtype == torch.int32
            and scales.shape == payload.shape[:-1]
            or packed_scale_bytes
        )
        and values_out is not None
        and values_out.dtype == torch.float8_e4m3fn
        and values_out.shape == (*payload.shape[:-1], 128)
        and values_out.is_contiguous()
        and scale_out is not None
        and scale_out.dtype == torch.float32
        and scale_out.shape == payload.shape[:-1]
        and scale_out.is_contiguous()
    ):
        packed_scales = (
            scales.view(torch.int32).squeeze(-1) if packed_scale_bytes else scales
        )
        _widen_indexer_q[(payload.shape[0], 4)](
            payload,
            packed_scales,
            _fp4_byte_to_fp8_pair(payload.device),
            values_out,
            scale_out,
            *payload.stride()[:2],
            *packed_scales.stride(),
            32,
            8,
        )
        return values_out, scale_out
    if scales.shape == payload.shape[:-1] + (4,) and scales.dtype == torch.uint8:
        exponents = scales.int()
    elif scales.shape == payload.shape[:-1] and scales.dtype == torch.int32:
        exponents = scales.unsqueeze(-1).view(torch.uint8).int()
    else:
        raise ValueError("scales must be [..., 4] uint8 or [...] int32")

    top = exponents.amax(-1, keepdim=True)
    shifts = (top - exponents).clamp_max(_FP4_TO_FP8_SHIFTS - 1)
    index = payload.view(torch.uint8).unflatten(-1, (4, 16)) + shifts[..., None] * 256
    if values_out is None:
        values_out = torch.empty(
            payload.shape, dtype=torch.int16, device=payload.device
        )
    elif values_out.dtype == torch.float8_e4m3fn:
        values_out = values_out.view(torch.int16)
    if values_out.shape != payload.shape or values_out.dtype != torch.int16:
        raise ValueError("values_out must have payload's shape and an FP8/int16 dtype")
    if scale_out is None:
        scale_out = torch.empty(
            payload.shape[:-1], dtype=torch.float32, device=payload.device
        )
    if scale_out.shape != payload.shape[:-1] or scale_out.dtype != torch.float32:
        raise ValueError("scale_out must have shape [...] and dtype float32")
    pairs = _fp4_byte_to_fp8_pair(payload.device).index_select(0, index.flatten())
    values_out.flatten().copy_(pairs)
    top = top.squeeze(-1)
    torch.ldexp(torch.ones_like(top, dtype=torch.float32), top - 133, out=scale_out)
    return values_out.view(torch.float8_e4m3fn), scale_out


def widen_fp4_to_fp8_and_scale_weights(
    payload: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    *,
    values_out: torch.Tensor,
    scale_out: torch.Tensor,
    weights_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture-safe Q widening with the per-head scale folded into weights."""
    packed_scale_bytes = (
        scales.dtype == torch.uint8
        and scales.shape == payload.shape[:-1] + (4,)
        and scales.stride(-1) == 1
        and scales.stride(-2) % 4 == 0
        and scales.storage_offset() % 4 == 0
    )
    if not (
        payload.ndim == 3
        and payload.shape[1] == 32
        and payload.stride(2) == 1
        and (
            scales.dtype == torch.int32
            and scales.shape == payload.shape[:-1]
            or packed_scale_bytes
        )
        and weights.shape == payload.shape[:-1]
        and weights.dtype == torch.float32
        and values_out.shape == (*payload.shape[:-1], 128)
        and values_out.dtype == torch.float8_e4m3fn
        and values_out.is_contiguous()
        and scale_out.shape == payload.shape[:-1]
        and scale_out.dtype == torch.float32
        and scale_out.is_contiguous()
        and weights_out.shape == weights.shape
        and weights_out.dtype == weights.dtype
        and weights_out.is_contiguous()
    ):
        raise ValueError("invalid capture-safe Q/weights buffers")
    packed_scales = (
        scales.view(torch.int32).squeeze(-1) if packed_scale_bytes else scales
    )
    _widen_indexer_q_and_scale_weights[(payload.shape[0], 4)](
        payload,
        packed_scales,
        _fp4_byte_to_fp8_pair(payload.device),
        weights,
        values_out,
        scale_out,
        weights_out,
        *payload.stride()[:2],
        *packed_scales.stride(),
        *weights.stride(),
        32,
        8,
    )
    return values_out, scale_out, weights_out


@triton.jit
def _widen_paged_kernel(Cache, Active, Count, Out, P: tl.constexpr, stride, cap):
    cid = tl.program_id(0)
    count = tl.minimum(tl.load(Count), cap)
    row = tl.arange(0, P)
    col = tl.arange(0, 64)
    while cid < count:
        phys = tl.load(Active + cid).to(tl.int64)
        src = Cache + phys * stride
        dst = Out + cid.to(tl.int64) * (P * 132)
        exps = tl.load((src + P * 64).to(tl.pointer_type(tl.uint32)) + row)
        e = (exps[:, None] >> ((col[None, :] // 16) * 8)) & 255
        top = tl.max(e, 1).to(tl.int32)
        shift = tl.minimum(top[:, None] - e.to(tl.int32), 19)
        b = tl.load(src + row[:, None] * 64 + col[None, :])
        for hi in tl.static_range(2):
            nib = (b >> (4 * hi)) & 15
            mag = nib & 7
            # E2M1 magnitudes * 2: 0, 1, 2, 3, 4, 6, 8, 12.
            twice = tl.where(
                mag < 4,
                mag,
                (2 + (mag & 1)) << tl.maximum((mag.to(tl.int32) >> 1) - 1, 0),
            )
            factor = ((132 - shift) << 23).to(tl.float32, bitcast=True)
            f = twice.to(tl.float32) * factor
            bits = f.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(
                tl.uint8, bitcast=True
            ) | ((nib & 8) << 4)
            tl.store(dst + row[:, None] * 128 + col[None, :] * 2 + hi, bits)
        # Construct 2**(top-133) including subnormals without FTZ.
        sf = tl.where(top < 7, 1 << (top + 16), (top - 6) << 23)
        tl.store((dst + P * 128).to(tl.pointer_type(tl.int32)) + row, sf)
        cid += tl.num_programs(0)


def widen_paged_fp4_to_fp8(
    kv_cache: torch.Tensor,
    active_pages: torch.Tensor,
    num_active_pages: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Widen compact pages in DeepGEMM's split payload/scale layout."""
    cap, page_size, _, _ = out.shape
    assert page_size in (16, 32, 64) and kv_cache.shape[1] == page_size
    assert out.shape[2:] == (1, 132) and out.is_contiguous()
    assert kv_cache.dtype == out.dtype == torch.uint8
    if cap:
        grid = (min(cap, 4 * num_compute_units(out.device.index)),)
        _widen_paged_kernel[grid](
            kv_cache,
            active_pages,
            num_active_pages,
            out,
            page_size,
            kv_cache.stride(0),
            cap,
        )
