# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 and MXFP4 indexer scores over DSV4.1's candidate blocks."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float8E4M3FN, Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.cute.runtime import make_fake_tensor
from cutlass.utils import hopper_helpers

from vllm.cute_utils import cvt, mbarrier, recast_val, simple_tma_copy
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)


class CandidatePagePlanKernel(VllmCuTeDSLJitKernel[tuple[int, int]]):
    """Cache int32 page IDs; consumers derive offsets from sparse indices."""

    @staticmethod
    def kernel(key: tuple[int, int]) -> Any:
        page_size, sparse_block_size = key

        @cute.kernel
        def device_kernel(
            block_table: cute.Tensor,
            sparse_indices: cute.Tensor,
            valid_end: cute.Tensor,
            row_indices: cute.Tensor,
            physical_blocks: cute.Tensor,
        ):
            tile, row, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            block = tile * 256 + tid
            if block < sparse_indices.shape[1]:
                page = Int32(0)
                if block * sparse_block_size < valid_end[row]:
                    pos = sparse_indices[row, block] * sparse_block_size
                    page = block_table[row_indices[row], pos // page_size]
                physical_blocks[row, block] = page

        @cute.jit
        def entry(
            block_table: cute.Tensor,
            sparse_indices: cute.Tensor,
            valid_end: cute.Tensor,
            row_indices: cute.Tensor,
            physical_blocks: cute.Tensor,
            stream: CUstream,
        ):
            device_kernel(
                block_table, sparse_indices, valid_end, row_indices, physical_blocks
            ).launch(
                grid=(
                    cute.ceil_div(sparse_indices.shape[1], 256),
                    sparse_indices.shape[0],
                    1,
                ),
                block=(256, 1, 1),
                stream=stream,
            )

        return entry

    def get_warmup_keys(
        self, *, page_size: int, sparse_block_size: int
    ) -> list[tuple[int, int]]:
        return [(page_size, sparse_block_size)]

    def warmup_inputs(self, key: tuple[int, int]) -> tuple[Any, ...]:
        def matrix(dtype):
            return make_fake_tensor(
                dtype,
                (cute.sym_int(), cute.sym_int()),
                (cute.sym_int(), 1),
                assumed_align=dtype.width // 8,
            )

        def vector():
            return make_fake_tensor(Int32, (cute.sym_int(),), (1,), assumed_align=4)

        return matrix(Int32), matrix(Int32), vector(), vector(), matrix(Int32)

    @kernel_launcher
    def __call__(
        self,
        block_table: torch.Tensor,
        sparse_indices: torch.Tensor,
        valid_end: torch.Tensor,
        row_indices: torch.Tensor,
        physical_blocks: torch.Tensor,
        *,
        page_size: int,
        sparse_block_size: int,
    ) -> CuTeDSLLaunchSpec[tuple[int, int]]:
        assert physical_blocks.dtype == torch.int32
        return (page_size, sparse_block_size), (
            block_table,
            sparse_indices,
            valid_end,
            row_indices,
            physical_blocks,
        )


@cute.jit
def _fp4_shifts(exps: Uint32):
    top = Uint32(0)
    for i in cutlass.range_constexpr(4):
        top = cutlass.max(top, (exps >> (8 * i)) & 255)
    shifts = Uint32(0)
    for i in cutlass.range_constexpr(4):
        e = (exps >> (8 * i)) & 255
        shifts |= cutlass.min(top - e, Uint32(19)) << (8 * i)
    bits = (Uint32(1) << (top + 16)) if top < 7 else ((top - 6) << 23)
    return shifts, recast_val(bits, Float32)


@cute.jit
def _expand_four(nibbles: Uint32, lo: Uint32, hi: Uint32):
    mags = Uint32(cute.arch.prmt(lo, hi, nibbles & 0x7777))
    signs = Uint32(
        cute.arch.prmt(Uint32(0), Uint32(0x80808080), (nibbles & 0x8888) >> 1)
    )
    return Int32(mags | signs)


@cute.jit
def _stage_scales(
    tid,
    start,
    end,
    row,
    cache,
    sparse_indices,
    physical_blocks,
    page_stride,
    scales,
    shifts,
    page_size: cutlass.Constexpr,
    block_size: cutlass.Constexpr,
    tile_tokens: cutlass.Constexpr,
):
    for i in cutlass.range_constexpr(cute.ceil_div(tile_tokens, 128)):
        token = tid + i * 128
        if token < tile_tokens:
            col = start + token
            packed = Uint32(0)
            sf = Float32(0)
            if col < end:
                block = col // block_size
                base = Int64(physical_blocks[row, block]) * page_stride
                offset = (
                    sparse_indices[row, block] % (page_size // block_size)
                ) * block_size + col % block_size
                packed, sf = _fp4_shifts(Uint32(cache[base + page_size * 16 + offset]))
            shifts[token] = packed
            scales[token] = sf


@cute.jit
def _expand_staged(
    tid, start, end, words, shifts, lut, sk_words, tile_tokens: cutlass.Constexpr
):
    lane = tid % 8
    for i in cutlass.range_constexpr(tile_tokens // 16):
        token = tid // 8 + i * 16
        shift = (shifts[token] >> (lane // 2 * 8)) & 255
        lo, hi = lut[shift, 0], lut[shift, 1]
        for j in cutlass.range_constexpr(2):
            word = words[token, lane * 2 + j]
            for half in cutlass.range_constexpr(2):
                val = _expand_four(word >> (16 * half), lo, hi)
                sk_words[token, lane * 4 + j * 2 + half] = (
                    val if start + token < end else Int32(0)
                )


@cute.jit
def _expand_query(tid, row, q, q_exp, weights, sq, sw, lut):
    head, group = tid // 4, tid % 4
    shifts, sf = _fp4_shifts(Uint32(q_exp[row, head]))
    shift = (shifts >> (group * 8)) & 255
    lo, hi = lut[shift, 0], lut[shift, 1]
    for j in cutlass.range_constexpr(4):
        word = Uint32(q[row, head, group * 4 + j])
        for half in cutlass.range_constexpr(2):
            sq[head, group * 8 + j * 2 + half] = _expand_four(
                word >> (16 * half), lo, hi
            )
    if group == 0:
        sw[head] = weights[row, head] * sf


@cute.jit
def _score_tile(
    tid,
    row,
    start,
    end,
    sk,
    sq,
    scales,
    sw,
    weights,
    logits,
    tiled_mma,
    tile_tokens: cutlass.Constexpr,
    packed_q: cutlass.Constexpr,
):
    thread_mma = tiled_mma.get_slice(tid)
    a = tiled_mma.make_fragment_A(tiled_mma.get_slice(0).partition_A(sk))
    b = tiled_mma.make_fragment_B(tiled_mma.get_slice(0).partition_B(sq))
    coords = thread_mma.partition_C(cute.make_identity_tensor((tile_tokens, 32)))
    acc = cute.make_rmem_tensor(coords.shape, Float32)
    acc.fill(0)
    warpgroup.fence()
    for k in cutlass.range_constexpr(cute.size(a, mode=[2])):
        tiled_mma.set(warpgroup.Field.ACCUMULATE, k != 0)
        cute.gemm(tiled_mma, acc, a[None, None, k], b[None, None, k], acc)
    warpgroup.commit_group()
    warpgroup.wait_group(0)

    # Match DeepGEMM's FP32 reduction order, including scale placement.
    # Each group of four lanes owns two token rows and all 32 heads.
    for m in cutlass.range_constexpr(tile_tokens // 64):
        partial = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            i = m * 16 + j
            partial[j] = cute.arch.fmax(acc[i], Float32(0)) * (
                sw[coords[i][1]] if packed_q else weights[row, coords[i][1]]
            )
        for h in cutlass.range_constexpr(1, 4):
            for j in cutlass.range_constexpr(4):
                i = m * 16 + h * 4 + j
                partial[j] += cute.arch.fmax(acc[i], Float32(0)) * (
                    sw[coords[i][1]] if packed_q else weights[row, coords[i][1]]
                )
        token0 = coords[m * 16][0]
        token1 = coords[m * 16 + 2][0]
        sum0 = (partial[0] + partial[1]) * scales[token0]
        sum1 = (partial[2] + partial[3]) * scales[token1]
        for delta in cutlass.range_constexpr(2):
            sum0 += cute.arch.shuffle_sync_bfly(sum0, offset=1 << delta)
            sum1 += cute.arch.shuffle_sync_bfly(sum1, offset=1 << delta)
        if tid % 4 == 0:
            value0 = sum0
            value1 = sum1
            if start + token0 >= end:
                value0 = Float32(-float("inf"))
            if start + token1 >= end:
                value1 = Float32(-float("inf"))
            logits[row, start + token0] = value0
            logits[row, start + token1] = value1


@cute.jit
def _load_tile(
    tid,
    row,
    start,
    end,
    raw,
    bar,
    scales,
    shifts,
    tma,
    cache,
    sparse_indices,
    physical_blocks,
    page_stride,
    page_size: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    tokens: cutlass.Constexpr,
):
    if tid // 32 == 0:
        with cute.arch.elect_one():
            mbarrier.arrive_expect_tx(bar, tokens * 64)
        src = cute.zipped_divide(tma.tma_tensor, (bs, 64))
        dst = cute.zipped_divide(raw, (bs, 64))
        page, off = Int32(0), Int32(0)
        if tid < tokens // bs and start + tid * bs < end:
            idx = start // bs + tid
            page = physical_blocks[row, idx]
            off = sparse_indices[row, idx] % (page_size // bs)
        for b in cutlass.range_constexpr(tokens // bs):
            p = cute.arch.shuffle_sync(page, b)
            o = cute.arch.shuffle_sync(off, b)
            simple_tma_copy(tma.atom, src[None, (o, 0, p)], dst[None, (b, 0)], bar)
    _stage_scales(
        tid,
        start,
        end,
        row,
        cache,
        sparse_indices,
        physical_blocks,
        page_stride,
        scales,
        shifts,
        page_size,
        bs,
        tokens,
    )


class CandidatePagedLogitsKernel(
    VllmCuTeDSLJitKernel["CandidatePagedLogitsKernel.CompileKey"]
):
    @dataclass(frozen=True)
    class CompileKey:
        page_size: int
        sparse_block_size: int
        aligned_cache: bool = True
        use_tma: bool = True
        tile_tokens: int = 64
        use_fp4: bool = False
        tiles_per_cta: int = 1
        packed_q: bool = False

    @staticmethod
    def kernel(key: CompileKey) -> Any:
        page_size = key.page_size
        sparse_block_size = key.sparse_block_size
        tile_tokens = key.tile_tokens

        @cute.kernel
        def device_kernel(
            q: cute.Tensor,
            q_exp: cute.Tensor | None,
            cache: cute.Tensor,
            weights: cute.Tensor,
            sparse_indices: cute.Tensor,
            physical_blocks: cute.Tensor,
            valid_end: cute.Tensor,
            logits: cute.Tensor,
            page_stride: Int64,
            tiled_mma: cute.TiledMma,
            tma: cpasync.TmaInfo | None,
        ):
            tid, _, _ = cute.arch.thread_idx()
            row, tile, _ = cute.arch.block_idx()
            start = tile * tile_tokens * key.tiles_per_cta
            end = valid_end[row]
            if start < end:
                smem = utils.SmemAllocator()
                k_layout = cute.slice_(
                    hopper_helpers.make_smem_layout_a(
                        utils.LayoutEnum.ROW_MAJOR,
                        (tile_tokens, 32, 128),
                        Float8E4M3FN,
                        1,
                    ),
                    (None, None, 0),
                )
                q_layout = cute.slice_(
                    hopper_helpers.make_smem_layout_b(
                        utils.LayoutEnum.ROW_MAJOR,
                        (tile_tokens, 32, 128),
                        Float8E4M3FN,
                        1,
                    ),
                    (None, None, 0),
                )
                sk = smem.allocate_tensor(
                    Float8E4M3FN,
                    k_layout.outer,
                    byte_alignment=1024,
                    swizzle=k_layout.inner,
                )
                sq = smem.allocate_tensor(
                    Float8E4M3FN,
                    q_layout.outer,
                    byte_alignment=1024,
                    swizzle=q_layout.inner,
                )
                scales = smem.allocate_tensor(
                    Float32, cute.make_layout(tile_tokens), byte_alignment=16
                )
                lut = None
                if cutlass.const_expr(key.use_fp4):
                    # The same 160-byte table is used by the direct and TMA
                    # paths. Allocate it before the asynchronous copy so the
                    # TMA prologue and the conversion use one fixed layout.
                    lut = smem.allocate_tensor(Uint32, cute.make_layout((20, 2)))
                    if tid < 20:
                        f = recast_val((Uint32(132) - Uint32(tid)) << 23, Float32)
                        lut[tid, 0] = cvt.fp32x4_to_fp8x4(Float32(0), f, 2 * f, 3 * f)
                        lut[tid, 1] = cvt.fp32x4_to_fp8x4(4 * f, 6 * f, 8 * f, 12 * f)
                    cute.arch.sync_threads()
                if cutlass.const_expr(key.use_tma and not key.use_fp4):
                    assert tma is not None
                    loaded = smem.allocate_array(Int64, 1)
                    if tid == 0:
                        cute.arch.mbarrier_init(loaded, 1)
                        cute.arch.mbarrier_init_fence()
                    cute.arch.sync_threads()
                    if tid // 32 == 0:
                        with cute.arch.elect_one():
                            mbarrier.arrive_expect_tx(loaded, tile_tokens * 128)
                        src_tiles = cute.zipped_divide(
                            tma.tma_tensor, (sparse_block_size, 128)
                        )
                        dst_tiles = cute.zipped_divide(sk, (sparse_block_size, 128))
                        block_page = Int32(0)
                        block_offset = Int32(0)
                        if (
                            tid < tile_tokens // sparse_block_size
                            and start + tid * sparse_block_size < end
                        ):
                            idx = tile * (tile_tokens // sparse_block_size) + tid
                            block_page = physical_blocks[row, idx]
                            block_offset = sparse_indices[row, idx] % (
                                page_size // sparse_block_size
                            )
                        for block in cutlass.range_constexpr(
                            tile_tokens // sparse_block_size
                        ):
                            page = cute.arch.shuffle_sync(block_page, block)
                            offset = cute.arch.shuffle_sync(block_offset, block)
                            simple_tma_copy(
                                tma.atom,
                                src_tiles[None, (offset, 0, page)],
                                dst_tiles[None, (block, 0)],
                                loaded,
                            )
                # recast_tensor drops the pointer swizzle in CuTe DSL 4.8.
                sk_words = cute.make_tensor(
                    cute.recast_ptr(sk.iterator, k_layout.inner, Int32),
                    cute.recast_layout(32, 8, sk.layout),
                )
                sq_words = cute.make_tensor(
                    cute.recast_ptr(sq.iterator, q_layout.inner, Int32),
                    cute.recast_layout(32, 8, sq.layout),
                )
                copy = cute.make_copy_atom(
                    cpasync.CopyG2SOp(), Int32, num_bits_per_copy=128
                )
                q_vectors = cute.logical_divide(q, (None, None, 4))
                sq_vectors = cute.logical_divide(sq_words, (None, 4))
                sk_vectors = cute.logical_divide(sk_words, (None, 4))
                sw = None
                if cutlass.const_expr(key.packed_q):
                    sw = smem.allocate_tensor(Float32, cute.make_layout(32))
                    _expand_query(tid, row, q, q_exp, weights, sq_words, sw, lut)
                else:
                    for i in cutlass.range_constexpr(2):
                        head = tid // 8 + i * 16
                        cute.copy(
                            copy,
                            q_vectors[row, head, (None, tid % 8)],
                            sq_vectors[head, (None, tid % 8)],
                        )
                if cutlass.const_expr(key.use_tma and key.use_fp4):
                    stages = min(2, key.tiles_per_cta)
                    raw = smem.allocate_tensor(
                        Float8E4M3FN,
                        cute.make_layout(
                            (tile_tokens, 64, stages), stride=(64, 1, tile_tokens * 64)
                        ),
                        byte_alignment=1024,
                    )
                    words = cute.make_tensor(
                        cute.recast_ptr(raw.iterator, dtype=Uint32),
                        cute.make_layout(
                            (tile_tokens, 16, stages), stride=(16, 1, tile_tokens * 16)
                        ),
                    )
                    shifts = smem.allocate_tensor(
                        Uint32, cute.make_layout((tile_tokens, stages))
                    )
                    sf = smem.allocate_tensor(
                        Float32, cute.make_layout((tile_tokens, stages))
                    )
                    bars = smem.allocate_array(Int64, stages)
                    if tid < stages:
                        cute.arch.mbarrier_init(bars + tid, 1)
                        cute.arch.mbarrier_init_fence()
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    _load_tile(
                        tid,
                        row,
                        start,
                        end,
                        raw[None, None, 0],
                        bars,
                        sf[None, 0],
                        shifts[None, 0],
                        tma,
                        cache,
                        sparse_indices,
                        physical_blocks,
                        page_stride,
                        page_size,
                        sparse_block_size,
                        tile_tokens,
                    )
                    for step in cutlass.range(key.tiles_per_cta, unroll=1):
                        tile_start = start + step * tile_tokens
                        stage = step % stages
                        if tile_start < end:
                            if cutlass.const_expr(key.tiles_per_cta > 1):  # noqa: SIM102
                                if (
                                    step + 1 < key.tiles_per_cta
                                    and tile_start + tile_tokens < end
                                ):
                                    nxt = 1 - stage
                                    _load_tile(
                                        tid,
                                        row,
                                        tile_start + tile_tokens,
                                        end,
                                        raw[None, None, nxt],
                                        bars + nxt,
                                        sf[None, nxt],
                                        shifts[None, nxt],
                                        tma,
                                        cache,
                                        sparse_indices,
                                        physical_blocks,
                                        page_stride,
                                        page_size,
                                        sparse_block_size,
                                        tile_tokens,
                                    )
                            cute.arch.mbarrier_wait(bars + stage, (step // stages) % 2)
                            cute.arch.sync_threads()
                            _expand_staged(
                                tid,
                                tile_start,
                                end,
                                words[None, None, stage],
                                shifts[None, stage],
                                lut,
                                sk_words,
                                tile_tokens,
                            )
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_threads()
                            _score_tile(
                                tid,
                                row,
                                tile_start,
                                end,
                                sk,
                                sq,
                                sf[None, stage],
                                sw,
                                weights,
                                logits,
                                tiled_mma,
                                tile_tokens,
                                key.packed_q,
                            )
                            cute.arch.sync_threads()
                        else:
                            for i in cutlass.range_constexpr(
                                cute.ceil_div(tile_tokens, 128)
                            ):
                                if tid + i * 128 < tile_tokens:
                                    logits[row, tile_start + tid + i * 128] = Float32(
                                        -float("inf")
                                    )
                else:
                    if cutlass.const_expr(key.use_tma):
                        for i in cutlass.range_constexpr(
                            cute.ceil_div(tile_tokens, 128)
                        ):
                            token = tid + i * 128
                            if token < tile_tokens:
                                col = start + token
                                scale = Float32(0)
                                if col < end:
                                    block = col // sparse_block_size
                                    page = physical_blocks[row, block]
                                    base = Int64(page) * page_stride
                                    offset = (
                                        sparse_indices[row, block]
                                        % (page_size // sparse_block_size)
                                        * sparse_block_size
                                        + col % sparse_block_size
                                    )
                                    scale = recast_val(
                                        cache[base + page_size * 32 + offset], Float32
                                    )
                                scales[token] = scale
                    elif cutlass.const_expr(key.use_fp4 and not key.use_tma):
                        for i in cutlass.range_constexpr(tile_tokens // 16):
                            token = tid // 8 + i * 16
                            col = start + token
                            if col < end:
                                block = col // sparse_block_size
                                page = physical_blocks[row, block]
                                base = Int64(page) * page_stride
                                offset = (
                                    sparse_indices[row, block]
                                    % (page_size // sparse_block_size)
                                    * sparse_block_size
                                    + col % sparse_block_size
                                )
                                exp_word = Uint32(cache[base + page_size * 16 + offset])
                                group = tid % 8 // 2
                                group_exp = (exp_word >> (group * 8)) & Uint32(255)
                                top = group_exp
                                for g in cutlass.range_constexpr(4):
                                    top = cutlass.max(
                                        top,
                                        (exp_word >> (g * 8)) & Uint32(255),
                                    )
                                shift = cutlass.min(top - group_exp, Uint32(19))
                                assert lut is not None
                                lo, hi = lut[shift, 0], lut[shift, 1]
                                for word_idx in cutlass.range_constexpr(2):
                                    word = Uint32(
                                        cache[
                                            base + offset * 16 + tid % 8 * 2 + word_idx
                                        ]
                                    )
                                    for half in cutlass.range_constexpr(2):
                                        nibbles = word >> (16 * half)
                                        mags = Uint32(
                                            cute.arch.prmt(lo, hi, nibbles & 0x7777)
                                        )
                                        signs = Uint32(
                                            cute.arch.prmt(
                                                Uint32(0),
                                                Uint32(0x80808080),
                                                (nibbles & 0x8888) >> 1,
                                            )
                                        )
                                        sk_words[
                                            token, tid % 8 * 4 + 2 * word_idx + half
                                        ] = Int32(mags | signs)
                                if tid % 8 == 0:
                                    sf = (
                                        (Uint32(1) << (top + Uint32(16)))
                                        if top < 7
                                        else ((top - Uint32(6)) << Uint32(23))
                                    )
                                    scales[token] = recast_val(sf, Float32)
                            else:
                                for word_idx in cutlass.range_constexpr(4):
                                    sk_words[token, tid % 8 * 4 + word_idx] = Int32(0)
                                if tid % 8 == 0:
                                    scales[token] = Float32(0)
                    elif cutlass.const_expr(not key.use_tma):
                        for i in cutlass.range_constexpr(tile_tokens // 16):
                            token = tid // 8 + i * 16
                            col = start + token
                            scale = Float32(0)
                            base = Int64(0)
                            offset = Int32(0)
                            if col < end:
                                block = col // sparse_block_size
                                page = physical_blocks[row, block]
                                # Interleaved KV pools need 64-bit address arithmetic.
                                base = Int64(page) * page_stride
                                offset = (
                                    sparse_indices[row, block]
                                    % (page_size // sparse_block_size)
                                    * sparse_block_size
                                    + col % sparse_block_size
                                )
                                scale = recast_val(
                                    cache[base + page_size * 32 + offset], Float32
                                )
                            if cutlass.const_expr(key.aligned_cache):
                                src_ptr = (
                                    cache.iterator + base + offset * 32 + tid % 8 * 4
                                )
                                src = cute.make_tensor(
                                    cute.make_ptr(
                                        Int32,
                                        src_ptr.toint(),
                                        cute.AddressSpace.gmem,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(4),
                                )
                                pred = cute.make_rmem_tensor((4,), cutlass.Boolean)
                                pred.fill(col < end)
                                cute.copy(
                                    copy,
                                    src,
                                    sk_vectors[token, (None, tid % 8)],
                                    pred=pred,
                                )
                            else:
                                for j in cutlass.range_constexpr(4):
                                    value = Int32(0)
                                    if col < end:
                                        value = cache[
                                            base + offset * 32 + tid % 8 * 4 + j
                                        ]
                                    sk_words[token, tid % 8 * 4 + j] = value
                            if tid % 8 == 0:
                                scales[token] = scale
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    if cutlass.const_expr(key.use_tma):
                        cute.arch.mbarrier_wait(loaded, 0)
                    cute.arch.sync_threads()
                    cute.arch.fence_proxy("async.shared", space="cta")

                    _score_tile(
                        tid,
                        row,
                        start,
                        end,
                        sk,
                        sq,
                        scales,
                        sw,
                        weights,
                        logits,
                        tiled_mma,
                        tile_tokens,
                        key.packed_q,
                    )
            else:
                for i in cutlass.range_constexpr(
                    cute.ceil_div(tile_tokens * key.tiles_per_cta, 128)
                ):
                    if tid + i * 128 < tile_tokens * key.tiles_per_cta:
                        logits[row, start + tid + i * 128] = Float32(-float("inf"))

        @cute.jit
        def entry(
            q: cute.Tensor,
            q_exp: cute.Tensor | None,
            cache: cute.Tensor,
            weights: cute.Tensor,
            sparse_indices: cute.Tensor,
            physical_blocks: cute.Tensor,
            valid_end: cute.Tensor,
            logits: cute.Tensor,
            page_stride: Int64,
            page_count: Int32,
            stream: CUstream,
        ):
            tiled_mma = cute.make_tiled_mma(
                warpgroup.MmaF8Op(
                    Float8E4M3FN,
                    Float8E4M3FN,
                    Float32,
                    (64, 32, 32),
                    warpgroup.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
            )
            tma = None
            if cutlass.const_expr(key.use_tma):
                # Each page stores all FP8 key bytes before its FP32 scales.
                paged = cute.make_tensor(
                    cute.recast_ptr(cache.iterator, dtype=Float8E4M3FN),
                    cute.make_layout(
                        (page_size, 64 if key.use_fp4 else 128, page_count),
                        stride=(
                            64 if key.use_fp4 else 128,
                            1,
                            Int32(page_stride * 4),
                        ),
                    ),
                )
                tma_layout = (
                    cute.make_layout((sparse_block_size, 64), stride=(64, 1))
                    if key.use_fp4
                    else cute.make_composed_layout(
                        cute.make_swizzle(3, 4, 3),
                        0,
                        cute.make_layout((sparse_block_size, 128), stride=(128, 1)),
                    )
                )
                tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(),
                    paged,
                    tma_layout,
                    (sparse_block_size, 64)
                    if key.use_fp4
                    else (sparse_block_size, 128),
                )
            device_kernel(
                q,
                q_exp,
                cache,
                weights,
                sparse_indices,
                physical_blocks,
                valid_end,
                logits,
                page_stride,
                tiled_mma,
                tma,
            ).launch(
                grid=(
                    q.shape[0],
                    cute.ceil_div(logits.shape[1], tile_tokens * key.tiles_per_cta),
                    1,
                ),
                block=(128, 1, 1),
                stream=stream,
            )

        return entry

    def get_warmup_keys(
        self, *, page_size: int, sparse_block_size: int, use_fp4: bool = False
    ) -> list[CompileKey]:
        keys = [
            self.CompileKey(
                page_size,
                sparse_block_size,
                aligned_cache=aligned,
                use_tma=use_tma,
                tile_tokens=tile,
                use_fp4=use_fp4,
                packed_q=use_fp4,
            )
            for aligned, use_tma, tile in (
                (False, False, 64),
                (True, False, 64),
                (True, True, 64),
                (True, True, 128),
            )
        ]

        if use_fp4:
            keys.append(
                self.CompileKey(
                    page_size,
                    sparse_block_size,
                    tile_tokens=64,
                    use_fp4=True,
                    packed_q=True,
                    tiles_per_cta=16,
                )
            )
        return keys

    def warmup_inputs(self, key: CompileKey) -> tuple[Any, ...]:
        rows, width = cute.sym_int(), cute.sym_int(divisibility=64)
        return (
            make_fake_tensor(
                Int32,
                (rows, 32, 16 if key.packed_q else 32),
                (cute.sym_int(divisibility=4), 16 if key.packed_q else 32, 1),
                assumed_align=16,
            ),
            make_fake_tensor(
                Int32, (rows, 32), (cute.sym_int(), cute.sym_int()), assumed_align=4
            )
            if key.packed_q
            else None,
            make_fake_tensor(
                Int32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=16 if key.aligned_cache else 4,
            ),
            make_fake_tensor(Float32, (rows, 32), (cute.sym_int(), 1), assumed_align=4),
            make_fake_tensor(
                Int32, (rows, cute.sym_int()), (cute.sym_int(), 1), assumed_align=4
            ),
            make_fake_tensor(
                Int32, (rows, cute.sym_int()), (cute.sym_int(), 1), assumed_align=4
            ),
            make_fake_tensor(Int32, (rows,), (cute.sym_int(),), assumed_align=4),
            make_fake_tensor(
                Float32, (rows, width), (cute.sym_int(), 1), assumed_align=4
            ),
            Int64(0),
            Int32(0),
        )

    @kernel_launcher
    def __call__(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        weights: torch.Tensor,
        sparse_indices: torch.Tensor,
        physical_blocks: torch.Tensor,
        valid_end: torch.Tensor,
        logits: torch.Tensor,
        *,
        sparse_block_size: int,
        tile_tokens: int | None = None,
        q_scale: torch.Tensor | None = None,
        tiles_per_cta: int | None = None,
        use_fp4: bool = False,
    ) -> CuTeDSLLaunchSpec[CompileKey]:
        page_size = cache.shape[1]
        packed_q = q_scale is not None
        q_width = 64 if packed_q else 128
        if q_scale is not None:
            assert use_fp4 and q.dtype == torch.uint8
            if q_scale.dtype == torch.uint8:
                assert q_scale.shape == (*q.shape[:2], 4)
                q_scale = q_scale.view(torch.int32).squeeze(-1)
            assert q_scale.dtype == torch.int32 and q_scale.shape == q.shape[:2]
        else:
            assert q.dtype == torch.float8_e4m3fn
        assert q.shape[1:] == (32, q_width)
        assert q.stride(1) == q_width and q.stride(2) == 1
        assert q.stride(0) % 16 == 0 and q.storage_offset() % 16 == 0
        assert cache.dtype == torch.uint8
        cache_width = 68 if use_fp4 else 132
        assert cache.shape[2] == cache_width
        assert cache.stride(1) == cache_width and cache.stride(2) == 1
        assert cache.stride(0) % 4 == 0 and cache.storage_offset() % 4 == 0
        assert page_size in (16, 32, 64) and sparse_block_size in (8, 16)
        assert logits.dtype == weights.dtype == torch.float32
        assert weights.shape == q.shape[:2] and weights.stride(1) == 1
        assert sparse_indices.dtype == physical_blocks.dtype == torch.int32
        assert sparse_indices.stride(1) == physical_blocks.stride(1) == 1
        assert sparse_indices.shape == physical_blocks.shape
        assert valid_end.dtype == torch.int32 and valid_end.shape == (q.shape[0],)
        assert logits.shape == (
            q.shape[0],
            physical_blocks.shape[1] * sparse_block_size,
        )
        assert logits.stride(1) == 1
        aligned = cache.stride(0) % 16 == 0 and cache.storage_offset() % 16 == 0
        # The TMA descriptor uses a 32-bit page stride; retain 64-bit cp.async
        # addressing for unusually wide interleaved-cache layouts.
        use_tma = aligned and cache.stride(0) < 2**31
        if tile_tokens is None:
            # These dimensions stay fixed during CUDA Graph replay.
            tile_tokens = (
                128
                if use_tma
                and (16 <= q.shape[0] < 512 if use_fp4 else q.shape[0] >= 24)
                and logits.shape[1] % 128 == 0
                else 64
            )
        assert tile_tokens in (64, 128, 256) and logits.shape[1] % tile_tokens == 0
        if tiles_per_cta is None:
            tiles_per_cta = (
                16
                if use_fp4
                and use_tma
                and q.shape[0] >= 512
                and logits.shape[1] % (16 * tile_tokens) == 0
                else 1
            )
        assert (
            tiles_per_cta in (1, 2, 4, 8, 16)
            and logits.shape[1] % (tiles_per_cta * tile_tokens) == 0
        )
        assert tiles_per_cta == 1 or (use_fp4 and use_tma)
        cache_bytes = (cache.shape[0] - 1) * cache.stride(0) + page_size * cache_width
        cache_words = cache.as_strided((cache_bytes,), (1,)).view(torch.int32)
        return (
            self.CompileKey(
                page_size,
                sparse_block_size,
                aligned_cache=aligned,
                use_tma=use_tma,
                tile_tokens=tile_tokens,
                use_fp4=use_fp4,
                packed_q=packed_q,
                tiles_per_cta=tiles_per_cta,
            ),
            (
                q.view(torch.int32),
                q_scale,
                cache_words,
                weights,
                sparse_indices,
                physical_blocks,
                valid_end,
                logits,
                cache.stride(0) // 4,
                cache.shape[0],
            ),
        )


prepare_candidate_pages = CandidatePagePlanKernel()
candidate_paged_logits = CandidatePagedLogitsKernel()
