# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch.multiprocessing as mp

import vllm.model_executor.layers.sparse_attn_indexer as sparse_indexer
from tests.model_executor.layers.test_mla_short_prefill_indexer import (
    INDEXER_LAYER,
    _build_paged_cache,
    _make_candidates,
    _quant_q,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.models.deepseek_v41.attention import DeepseekV4IndexerCache
from vllm.v1.worker.workspace import init_workspace_manager

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="SM90 required",
)


def _dense_config(tmp_path, page_size, next_n, topk_backend):
    from transformers import LlamaConfig

    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=1024,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_topk_blocks=16,
        candidate_block_size=8,
    ).save_pretrained(tmp_path)
    config = create_vllm_config(
        model_name=str(tmp_path),
        max_model_len=1024,
        block_size=page_size,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
    )
    config.attention_config.indexer_kv_dtype = "mxfp4"
    config.attention_config.indexer_sparse_logits = False
    config.kernel_config.sparse_indexer_topk_backend = topk_backend
    if next_n > 1:
        config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=next_n - 1
        )
    return config


def _run_mxfp4_dense_indexer_case(
    tmp_path,
    batch: BatchSpec,
    *,
    next_n: int,
    topk_backend: str,
    page_size=64,
    before_forward=None,
    candidate_write=True,
) -> None:
    from deep_gemm.utils import cast_back_from_fp4

    torch.manual_seed(51)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    init_workspace_manager(device)
    config = _dense_config(tmp_path, page_size, next_n, topk_backend)
    common = create_common_attn_metadata(batch, page_size, device)
    rows = batch.compute_num_tokens()
    lens = torch.tensor(batch.seq_lens, dtype=torch.int32, device=device)
    cache, table = _build_paged_cache(lens, page_size, 128, "mxfp4", 64)
    common.block_table_tensor = table
    out = torch.empty((rows, 512), dtype=torch.int32, device=device)
    hidden = torch.empty((rows, 128), device=device)
    q, q_scale, q_deq = _quant_q(torch.randn(rows * 32, 128, device=device), "mxfp4")
    q = q.view(torch.uint8).view(rows, 32, 64)
    q_scale = q_scale.view(torch.int32).view(rows, 32)
    weights = torch.randn(rows, 32, device=device) / 16
    row_lens = torch.cat(
        [
            torch.arange(
                length - q_len + 1, length + 1, device=device, dtype=torch.int32
            )
            for length, q_len in zip(batch.seq_lens, batch.query_lens)
        ]
    )
    candidates = _make_candidates(row_lens, 16, 8).to(device)
    if not candidate_write:
        candidates[:, ::2] = -1  # Strict subset, even for short rows.
    with set_current_vllm_config(config):
        k_cache = DeepseekV4IndexerCache(
            68, torch.uint8, INDEXER_LAYER, config.cache_config
        )
        k_cache.bind_kv_cache(cache.transpose(1, 2))
        spec = k_cache.get_kv_cache_config(config).spec
        indexer = sparse_indexer.SparseAttnIndexer(
            k_cache,
            128,
            "ue8m0",
            512,
            128,
            1024,
            1024,
            out,
            skip_k_cache_insert=True,
            use_fp4_cache=True,
            candidate_blocks=candidates,
            candidate_block_size=8,
            candidate_write=candidate_write,
        )
        builder = k_cache.get_attn_backend().get_builder_cls()(
            spec, [INDEXER_LAYER], config, device, block_table_width=table.shape[1]
        )
        metadata = builder.build(0, common)
        if before_forward is not None:
            before_forward(metadata)
        context = ForwardContext(
            no_compile_layers=config.compilation_config.static_forward_context,
            attn_metadata={INDEXER_LAYER: metadata},
            slot_mapping={},
        )
        with override_forward_context(context):
            actual = indexer(hidden, (q, q_scale), None, weights)

    value_bytes = page_size * 64
    scale_bytes = 4 * page_size
    page_values = cache.as_strided(
        (cache.shape[0], cache.shape[1] * 68), (cache.stride(0), 1)
    )
    k_deq = cast_back_from_fp4(
        page_values[:, :value_bytes].reshape(-1, 64).view(torch.int8),
        page_values[:, value_bytes : value_bytes + scale_bytes]
        .view(torch.int32)
        .reshape(-1, 1),
        gran_k=32,
        use_packed_ue8m0=True,
    )
    assert metadata.prefill is not None
    row_requests = torch.empty(rows, dtype=torch.long, device=device)
    query_starts = common.query_start_loc
    for request in range(len(batch.seq_lens)):
        start = int(query_starts[request])
        end = int(query_starts[request + 1])
        row_requests[max(start, metadata.num_decode_tokens) : end] = request
    k_deq = k_deq.view(-1, page_size, 128)
    if metadata.num_decodes > 0:
        assert metadata.decode is not None
        row_requests[: metadata.num_decode_tokens] = torch.arange(
            metadata.num_decodes, device=device
        ).repeat_interleave(
            torch.tensor(batch.query_lens[: metadata.num_decodes], device=device)
        )
    block_table = table
    expected_logits = torch.full(
        (rows, 1024), -torch.inf, device=device, dtype=torch.float64
    )
    q_deq = q_deq.reshape(rows, 32, 128).double()
    for row in range(rows):
        positions = torch.arange(int(row_lens[row]), device=device)
        request_block_table = block_table[row_requests[row]]
        keys = k_deq[
            request_block_table[positions // page_size], positions % page_size
        ].double()
        scores = torch.einsum("hd,kd->hk", q_deq[row], keys)
        expected_logits[row, : int(row_lens[row])] = (
            scores.relu() * weights[row, :, None].double()
        ).sum(0)
    if not candidate_write:
        sparse_indexer._apply_candidate_mask(
            expected_logits, None, row_lens, candidates, 8
        )
        expected = expected_logits.topk(512, dim=1)
        valid_ids = expected.indices.masked_fill(~expected.values.isfinite(), -1)
        assert torch.equal(actual.sort(1).values, valid_ids.sort(1).values)
        return
    expected_topk = expected_logits.topk(512, dim=-1).indices.to(torch.int32)
    for row in range(rows):
        valid = (actual[row] >= 0) & (
            expected_logits[row, actual[row].clamp_min(0).long()] != -torch.inf
        )
        actual_indices = actual[row, valid].sort().values.cpu()
        expected_indices = expected_topk[row, : min(int(row_lens[row]), 512)]
        expected_indices = expected_indices.sort().values.cpu()
        assert torch.equal(actual_indices, expected_indices), row


@pytest.mark.parametrize("topk_backend", ["auto", "torch"])
@pytest.mark.parametrize("page_size", [32, 64])
@pytest.mark.parametrize("next_n", [1, 2, 3, 4])
def test_mxfp4_dense_indexer_prefill_and_decode(
    tmp_path, next_n, topk_backend, page_size
):
    """The real mixed-step entry point widens both prefill and paged decode K."""
    batch = BatchSpec([193, 130, 257], [next_n, next_n, 65])
    _run_mxfp4_dense_indexer_case(
        tmp_path, batch, next_n=next_n, topk_backend=topk_backend, page_size=page_size
    )


def test_mxfp4_dense_indexer_prefill_multiple_logits_windows(tmp_path, monkeypatch):
    """SM90 prefill with q_slice rows > dense_rows widens each sub-window once."""
    recorded_windows: list[tuple[int, int, int, int]] = []

    def install_subwindow_check(metadata) -> None:
        assert metadata.prefill is not None
        assert len(metadata.prefill.chunks) == 1
        monkeypatch.setattr(sparse_indexer, "dense_logits_rows", lambda max_k: 32)
        orig_mqa = sparse_indexer.fp8_fp4_mqa_logits

        def check_mqa_subwindow(
            q_arg, k_arg, chunk_weights, cu_ks, cu_ke, *args, **kwargs
        ):
            recorded_windows.append(
                (
                    q_arg[0].shape[0],
                    chunk_weights.shape[0],
                    cu_ks.shape[0],
                    cu_ke.shape[0],
                )
            )
            return orig_mqa(q_arg, k_arg, chunk_weights, cu_ks, cu_ke, *args, **kwargs)

        monkeypatch.setattr(sparse_indexer, "fp8_fp4_mqa_logits", check_mqa_subwindow)

    _run_mxfp4_dense_indexer_case(
        tmp_path,
        BatchSpec([257], [65]),
        next_n=1,
        topk_backend="auto",
        before_forward=install_subwindow_check,
    )
    assert recorded_windows == [(32, 32, 32, 32), (32, 32, 32, 32), (1, 1, 1, 1)]


def _tp2_worker(rank: int, port: int, tmp_path: str) -> None:
    import tempfile

    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    torch.accelerator.set_device_index(rank)
    init_distributed_environment(
        world_size=2,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
    )
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=2))
    ):
        initialize_model_parallel(tensor_model_parallel_size=2)
    with tempfile.TemporaryDirectory(dir=tmp_path) as rank_tmp:
        test_mxfp4_dense_indexer_prefill_and_decode(rank_tmp, 2, "auto", 64)
        torch.distributed.barrier()


@pytest.mark.distributed(num_gpus=2)
def test_mxfp4_dense_indexer_tp2(tmp_path):
    """Both TP ranks preserve MXFP4 widening numerics under NCCL."""
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(
        _tp2_worker,
        args=(port, str(tmp_path)),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("page_size", [32, 64])
def test_mxfp4_shared_decode_graph(tmp_path, page_size):
    config = _dense_config(tmp_path, page_size, 1, "torch")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    init_workspace_manager(device)
    torch.manual_seed(51)
    rows = 3
    lens = torch.tensor([580, 577, 7], device=device, dtype=torch.int32)
    cache, table = _build_paged_cache(lens, page_size, 128, "mxfp4", 64)
    common = create_common_attn_metadata(
        BatchSpec(lens.tolist(), [1] * rows), page_size, device
    )
    common.block_table_tensor = table
    q, sf, _ = _quant_q(torch.randn(rows * 32, 128, device=device), "mxfp4")
    query = (
        q.view(torch.uint8).view(rows, 32, 64),
        sf.view(torch.int32).view(rows, 32),
    )
    weights = torch.randn(rows, 32, device=device)
    hidden = weights.new_empty(rows, 128)
    with set_current_vllm_config(config):
        k_cache = DeepseekV4IndexerCache(
            68, torch.uint8, INDEXER_LAYER, config.cache_config
        )
        k_cache.bind_kv_cache(cache.transpose(1, 2))
        spec = k_cache.get_kv_cache_config(config).spec
        builder = k_cache.get_attn_backend().get_builder_cls()(
            spec, [INDEXER_LAYER], config, device, block_table_width=table.shape[1]
        )

        def layer(producer):
            return sparse_indexer.SparseAttnIndexer(
                k_cache,
                128,
                "ue8m0",
                512,
                128,
                1024,
                1024,
                table.new_empty((rows, 512)),
                skip_k_cache_insert=True,
                use_fp4_cache=True,
                widen_decode_kv=producer,
            )

        producer, consumer = layer(True), layer(False)
        metadata = builder.build(0, common)
        ctx = ForwardContext(
            no_compile_layers=config.compilation_config.static_forward_context,
            attn_metadata={INDEXER_LAYER: metadata},
            slot_mapping={},
        )
        with override_forward_context(ctx):

            def step():
                return producer(hidden, query, None, weights), consumer(
                    hidden, query, None, -weights
                )

            step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = step()
            original = table.clone()
            for i, lengths in enumerate(([576, 575, 0], [577, 545, 1], [543, 577, 0])):
                common.seq_lens.copy_(lens.new_tensor(lengths))
                table.copy_((original + i + 1) % cache.shape[0])
                table[1, :2].copy_(table[0, :2])
                # Change FP4 values, leaving their exponents intact.
                raw = cache.view(cache.shape[0], -1)
                raw[:, : page_size * 64].bitwise_xor_(0x35)
                builder.update_draft_decode_metadata(metadata)
                graph.replay()
                got = [t.clone() for t in outputs]
                # Independently widen all physical pages with the reference LUT;
                # no compact IDs or captured buffers enter this oracle.
                values, scales = sparse_indexer.widen_fp4_to_fp8(
                    raw[:, : page_size * 64].reshape(-1, 64),
                    raw[:, page_size * 64 :].reshape(-1, 4),
                )
                ref_k = torch.cat(
                    (
                        values.view(torch.uint8).reshape(cache.shape[0], -1),
                        scales.view(torch.uint8).reshape(cache.shape[0], -1),
                    ),
                    dim=1,
                ).view(-1, page_size, 1, 132)
                q8, qsf = sparse_indexer.widen_fp4_to_fp8(*query)
                decode = metadata.decode
                for actual, weight in zip(got, (weights, -weights)):
                    logits = sparse_indexer.fp8_fp4_paged_mqa_logits(
                        (q8.unsqueeze(1), None),
                        ref_k,
                        weight * qsf,
                        decode.seq_lens,
                        table,
                        decode.schedule_metadata,
                        1024,
                    )
                    expected = table.new_empty((rows, 512))
                    sparse_indexer.get_indexer_topk("torch")(
                        logits, decode.seq_lens, 1, expected, 512, 1024
                    )
                    assert torch.equal(actual, expected)


def test_mxfp4_ragged_decode(tmp_path):
    _run_mxfp4_dense_indexer_case(
        tmp_path, BatchSpec([575, 620, 257], [2, 4, 65]), next_n=4, topk_backend="torch"
    )


def test_mxfp4_prefill_consumer_entrypoint(tmp_path):
    """A real two-request consumer must not fill a short top-k with masked IDs."""
    _run_mxfp4_dense_indexer_case(
        tmp_path,
        BatchSpec([393, 231], [5, 3]),
        next_n=1,
        topk_backend="auto",
        candidate_write=False,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,ctx,nblocks,topk,compact",
    [
        (4, 123, 6, 48, True),  # Every candidate fits exactly.
        (8, 123, 6, 64, True),  # Wider output, padded with -1.
        (4, 32768, 6, 7, True),  # Score packed K, including nonzero request starts.
        (8, 32767, 6, 7, False),  # Below the scored compact context cutoff.
        (64, 32768, 128, 7, True),  # Packed workspace exactly at both limits.
        (65, 32768, 128, 7, False),  # Exceeds the packed-key cap.
        (8, 35, 6, 7, False),  # Short context with a strict subset.
    ],
)
def test_prefill_candidate_topk_matches_dense_mask(
    rows, ctx, nblocks, topk, compact, dtype
):
    # E2M1 payloads encode unary integers, giving exact scores with no cutoff
    # ties in BF16. Request 2 reverses the ramp to catch a missing K offset.
    device = "cuda"
    q = torch.full((rows, 32, 64), 0x22, dtype=torch.uint8, device=device)
    qs = torch.full((rows, 32), 0x7F7F7F7F, dtype=torch.int32, device=device)
    weights = torch.full((rows, 32), 1 / 32, device=device)
    ramp = torch.arange(ctx, device=device) % 128
    levels = torch.cat((ramp, 127 - ramp))
    nib = (torch.arange(128, device=device) < levels[:, None]).to(torch.uint8) * 2
    k = nib[:, ::2] | (nib[:, 1::2] << 4)
    sf = torch.full((2 * ctx, 4), 127, dtype=torch.uint8, device=device)
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    starts[rows // 2 :] = ctx
    lens = torch.full_like(starts, ctx)
    lens[0] = 0
    lens[1] = 3  # fewer valid positions than top-k
    ends = starts + lens
    blocks = torch.full((rows, nblocks), -1, dtype=torch.int32, device=device)
    blocks[:, :6] = torch.tensor([(ctx - 1) // 8, -1, 2, 0, 2, 1], device=device)
    saved = blocks.clone()
    wide = torch.empty(2 * ctx, 128, device=device, dtype=torch.float8_e4m3fn)
    ws = torch.empty(2 * ctx, device=device)
    out = torch.full((rows, topk), -99, dtype=torch.int32, device=device)
    used = sparse_indexer._try_sm90_compact_prefill(
        q,
        qs,
        weights,
        k,
        sf,
        wide,
        ws,
        starts,
        ends,
        ctx,
        blocks,
        8,
        out,
        dtype,
        "auto",
    )
    q8, qsf = sparse_indexer.widen_fp4_to_fp8(q, qs)
    kv = sparse_indexer.widen_fp4_to_fp8(k, sf)
    dense = sparse_indexer.fp8_fp4_mqa_logits(
        (q8, None),
        kv,
        weights * qsf,
        starts,
        ends,
        ctx,
        logits_dtype=dtype,
    )
    sparse_indexer._apply_candidate_mask(dense, None, lens, saved, 8)
    assert used is compact
    if not used:
        sparse_indexer.get_indexer_topk("auto").forward_prefill(
            sparse_indexer.as_fp32_logits(dense, lens), None, lens, out, topk
        )
        sparse_indexer._finish_prefill_topk(out, dense, remap=False)
    expected = dense.topk(out.shape[1], dim=1)
    ids = expected.indices.masked_fill(~expected.values.isfinite(), -1)
    assert torch.equal(out.sort(1).values, ids.sort(1).values)
    assert torch.equal(blocks, saved)
