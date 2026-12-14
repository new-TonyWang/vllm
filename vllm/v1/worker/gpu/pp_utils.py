# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

import queue
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)

PP_POSITIONS_KEY = "pp_positions"


@dataclass(slots=True)
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    ready: "_RecvReady"

    sampled_tokens: torch.Tensor  # [num_reqs, sample_len]
    num_sampled: torch.Tensor  # [num_reqs]
    num_rejected: torch.Tensor  # [num_reqs]
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]
    draft_tokens: torch.Tensor | None = None  # [num_reqs, num_speculative_steps]
    deferred_state: Any = None


class _RecvReady(Protocol):
    def wait(self, stream: torch.cuda.Stream) -> None: ...


class _SampledRelay(Protocol):
    def post_send(
        self,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        main_stream: torch.cuda.Stream,
    ) -> None: ...

    def post_recv(
        self,
        num_reqs: int,
        sample_len: int,
        recv_drafts: bool,
        main_stream: torch.cuda.Stream,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, _RecvReady]: ...

    def post_send_drafts(
        self, draft_tokens: torch.Tensor, main_stream: torch.cuda.Stream
    ) -> None: ...

    def close(self) -> None: ...


class _CpuRecv:
    """One in-flight gloo broadcast, filled in by the relay's recv thread."""

    __slots__ = ("enqueued", "event", "error")

    def __init__(self) -> None:
        self.enqueued = threading.Event()
        self.event = torch.cuda.Event()
        self.error: BaseException | None = None

    def wait_enqueued(self) -> None:
        """Block until the H2D copy is on the stream, so `event` is recordable.
        Only the enqueue is waited on; the copy itself stays a GPU-side
        dependency of the consuming stream."""
        self.enqueued.wait()
        if self.error is not None:
            raise self.error

    def wait(self, stream: torch.cuda.Stream) -> None:
        self.wait_enqueued()
        stream.wait_event(self.event)


class _CpuSampledRelay:
    """Carries the PP sampled-token broadcast over gloo instead of NCCL.

    A NCCL broadcast leaves one CTA resident on an SM until the peer produces
    the tokens, which under PP decode is most of a step. A kernel that needs
    every SM at once -- MegaMoE's `grid_sync` over `num_sms` CTAs at one CTA per
    SM -- cannot become resident while that SM is held, so the pipeline
    microbatches serialize. Gloo occupies no SM at all, and the payload is a few
    KB that is only consumed `pp_size` steps later, so a worker thread hides its
    latency and the enqueue stays off the calling thread.
    """

    def __init__(
        self,
        group,
        src_rank: int,
        device: torch.device,
        max_num_reqs: int,
        max_sample_len: int,
        pool_depth: int,
        num_speculative_steps: int = 0,
    ) -> None:
        from torch.distributed.constants import default_pg_timeout

        from vllm.distributed.utils import get_cpu_distributed_timeout_or_none

        self.group = group
        self.src_rank = src_rank
        self.device = device
        self.max_num_reqs = max_num_reqs
        self.max_sample_len = max_sample_len
        self.num_speculative_steps = num_speculative_steps
        self.stream = torch.cuda.Stream(device)
        self.max_bytes = self._nbytes(
            max_num_reqs, max_sample_len + num_speculative_steps
        )
        # Sends queue sampled and draft copies separately; receives hold one buffer.
        if num_speculative_steps and torch.distributed.get_rank() == src_rank:
            pool_depth *= 2
        self._free = deque(
            torch.empty(self.max_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(max(2, pool_depth))
        )
        self._free_lock = threading.Condition()
        # A PP rank either only sends (the last stage) or only receives, so one
        # worker thread keeps the collectives on `group` strictly ordered.
        self.tasks: queue.Queue = queue.Queue()
        self.error: BaseException | None = None
        self.closed = False
        self.close_timeout = (
            get_cpu_distributed_timeout_or_none() or default_pg_timeout
        ).total_seconds()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    @staticmethod
    def _nbytes(num_reqs: int, sample_len: int) -> int:
        return num_reqs * (sample_len * torch.int64.itemsize + 2 * torch.int32.itemsize)

    def _pack(self, buf: torch.Tensor, num_reqs: int, sample_len: int):
        """Split `buf` into the three fields, laid out back to back. Both sides
        pack identically, which is what lets them agree on the broadcast length
        without exchanging it -- as the NCCL path already relies on."""
        end = self._nbytes(num_reqs, sample_len)
        token_bytes = num_reqs * sample_len * torch.int64.itemsize
        sampled = buf[:token_bytes].view(torch.int64)
        rest = buf[token_bytes:end].view(torch.int32)
        return (
            sampled.view(num_reqs, sample_len),
            rest[:num_reqs],
            rest[num_reqs:],
            end,
        )

    def _acquire(self) -> torch.Tensor:
        if self.closed:
            raise RuntimeError("CPU sampled-token relay is closed")
        with self._free_lock:
            while not self._free:
                self._free_lock.wait(1.0)
                if self.error is not None:
                    raise self.error
            return self._free.popleft()

    def _release(self, buf: torch.Tensor) -> None:
        with self._free_lock:
            self._free.append(buf)
            self._free_lock.notify()

    def _serve(self) -> None:
        # Stream and device selection are thread-local.
        torch.accelerator.set_device_index(self.device.index)
        while True:
            task = self.tasks.get()
            if task is None:
                return
            try:
                # The caller allocates the device buffers under inference mode,
                # so writing them from this thread needs it too.
                with torch.inference_mode():
                    task()
            except BaseException as e:  # noqa: BLE001 - surfaced at consume
                self.error = e

    def post_send(
        self,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        main_stream: torch.cuda.Stream,
    ) -> None:
        if self.error is not None:
            raise self.error
        sampled_tokens = sampled_tokens.contiguous()
        num_reqs, sample_len = sampled_tokens.shape
        if (
            not 0 < num_reqs <= self.max_num_reqs
            or not 1 <= sample_len <= self.max_sample_len
        ):
            raise ValueError("Sampled-token payload exceeds the CPU relay buffer")
        assert sampled_tokens.dtype == torch.int64
        assert num_sampled.dtype == num_rejected.dtype == torch.int32
        buf = self._acquire()
        dst_sampled, dst_sampled_n, dst_rejected_n, nbytes = self._pack(
            buf, num_reqs, sample_len
        )
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            dst_sampled.copy_(sampled_tokens, non_blocking=True)
            dst_sampled_n.copy_(num_sampled, non_blocking=True)
            dst_rejected_n.copy_(num_rejected, non_blocking=True)
            ready = self.stream.record_event()
        for tensor in (sampled_tokens, num_sampled, num_rejected):
            tensor.record_stream(self.stream)

        def send() -> None:
            ready.synchronize()
            try:
                torch.distributed.broadcast(
                    buf[:nbytes], src=self.src_rank, group=self.group
                )
            finally:
                self._release(buf)

        self.tasks.put(send)

    def post_recv(
        self,
        num_reqs: int,
        sample_len: int,
        recv_drafts: bool,
        main_stream: torch.cuda.Stream,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, _CpuRecv]:
        if self.error is not None:
            raise self.error
        if (
            not 0 < num_reqs <= self.max_num_reqs
            or not 1 <= sample_len <= self.max_sample_len
        ):
            raise ValueError("Sampled-token payload exceeds the CPU relay buffer")
        if recv_drafts and not self.num_speculative_steps:
            raise ValueError("No draft tokens configured for the CPU relay")
        with torch.cuda.stream(main_stream):
            sampled_tokens = torch.empty(
                num_reqs, sample_len, dtype=torch.int64, device=self.device
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            draft_tokens = (
                torch.empty(
                    num_reqs,
                    self.num_speculative_steps,
                    dtype=torch.int64,
                    device=self.device,
                )
                if recv_drafts
                else None
            )
            ready = torch.cuda.current_stream(self.device).record_event()
        buf = self._acquire()
        handle = _CpuRecv()
        # Written on the relay stream, read on the main stream.
        sampled_tokens.record_stream(self.stream)
        combined.record_stream(self.stream)
        if draft_tokens is not None:
            draft_tokens.record_stream(self.stream)

        def recv() -> None:
            try:
                src_sampled, src_sampled_n, src_rejected_n, nbytes = self._pack(
                    buf, num_reqs, sample_len
                )
                torch.distributed.broadcast(
                    buf[:nbytes], src=self.src_rank, group=self.group
                )
                draft_src = None
                if draft_tokens is not None:
                    end = nbytes + draft_tokens.numel() * torch.int64.itemsize
                    draft_src = buf[nbytes:end]
                    torch.distributed.broadcast(
                        draft_src, src=self.src_rank, group=self.group
                    )
                with torch.cuda.stream(self.stream):
                    # Allocator reuse on the caller stream must finish first.
                    self.stream.wait_event(ready)
                    sampled_tokens.copy_(src_sampled, non_blocking=True)
                    combined[0].copy_(src_sampled_n, non_blocking=True)
                    combined[1].copy_(src_rejected_n, non_blocking=True)
                    if draft_tokens is not None:
                        assert draft_src is not None
                        draft_tokens.copy_(
                            draft_src.view(torch.int64).view_as(draft_tokens),
                            non_blocking=True,
                        )
                    handle.event.record(self.stream)
                handle.enqueued.set()
            except BaseException as e:  # noqa: BLE001
                self.error = e
                handle.error = e
                handle.enqueued.set()
                self._release(buf)
                return
            # The pinned source must outlive the async copy above.
            handle.event.synchronize()
            self._release(buf)

        self.tasks.put(recv)
        return sampled_tokens, combined, draft_tokens, handle

    def post_send_drafts(
        self, draft_tokens: torch.Tensor, main_stream: torch.cuda.Stream
    ) -> None:
        if self.error is not None:
            raise self.error
        if (
            not self.num_speculative_steps
            or draft_tokens.ndim != 2
            or draft_tokens.device != self.device
            or not 0 < draft_tokens.shape[0] <= self.max_num_reqs
            or draft_tokens.shape[1] != self.num_speculative_steps
            or draft_tokens.dtype != torch.int64
        ):
            raise ValueError("Invalid CPU draft-token payload")
        buf = self._acquire()
        nbytes = draft_tokens.numel() * torch.int64.itemsize
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            buf[:nbytes].view(torch.int64).view_as(draft_tokens).copy_(
                draft_tokens, non_blocking=True
            )
            ready = self.stream.record_event()
        draft_tokens.record_stream(self.stream)

        def send() -> None:
            try:
                ready.synchronize()
                torch.distributed.broadcast(
                    buf[:nbytes], src=self.src_rank, group=self.group
                )
            finally:
                self._release(buf)

        self.tasks.put(send)

    def close(self) -> None:
        """Drain queued broadcasts/copies before releasing the PP process group."""
        if not self.closed:
            self.closed = True
            self.tasks.put(None)
        self.thread.join(timeout=self.close_timeout)
        if self.thread.is_alive():
            raise TimeoutError(
                "CPU sampled-token relay did not drain before the shutdown timeout; "
                "terminate the worker without releasing in-flight buffers"
            )
        if self.error is not None:
            raise self.error


class _NcclSampledRelay:
    """Default sampled-token relay using a side-stream NCCL broadcast."""

    def __init__(
        self,
        group,
        last_rank: int,
        device: torch.device,
        num_speculative_steps: int,
    ) -> None:
        self.group = group
        self.last_rank = last_rank
        self.device = device
        self.num_speculative_steps = num_speculative_steps
        self.stream = torch.cuda.Stream(device)

    def post_send(
        self,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        main_stream: torch.cuda.Stream,
    ) -> None:
        if current_platform.is_xpu():
            main_stream.synchronize()
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            torch.distributed.broadcast(
                sampled_tokens.contiguous(),
                src=self.last_rank,
                group=self.group,
            )
            combined = torch.stack((num_sampled, num_rejected), dim=0)
            torch.distributed.broadcast(combined, src=self.last_rank, group=self.group)
            for tensor in (sampled_tokens, num_sampled, num_rejected):
                tensor.record_stream(self.stream)

    def post_recv(
        self,
        num_reqs: int,
        sample_len: int,
        recv_drafts: bool,
        main_stream: torch.cuda.Stream,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.cuda.Event]:
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            sampled_tokens = torch.empty(
                num_reqs, sample_len, dtype=torch.int64, device=self.device
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            torch.distributed.broadcast(
                sampled_tokens, src=self.last_rank, group=self.group
            )
            torch.distributed.broadcast(combined, src=self.last_rank, group=self.group)
            draft_tokens = None
            if recv_drafts:
                draft_tokens = sampled_tokens.new_empty(
                    num_reqs, self.num_speculative_steps
                )
                torch.distributed.broadcast(
                    draft_tokens, src=self.last_rank, group=self.group
                )
            event = self.stream.record_event()
            sampled_tokens.record_stream(main_stream)
            combined.record_stream(main_stream)
            if draft_tokens is not None:
                draft_tokens.record_stream(main_stream)
        return sampled_tokens, combined, draft_tokens, event

    def post_send_drafts(
        self, draft_tokens: torch.Tensor, main_stream: torch.cuda.Stream
    ) -> None:
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            torch.distributed.broadcast(
                draft_tokens, src=self.last_rank, group=self.group
            )
            draft_tokens.record_stream(self.stream)

    def close(self) -> None:
        pass


def _create_sampled_relay(
    backend: str,
    pp_group,
    device: torch.device,
    max_num_reqs: int,
    max_sample_len: int,
    ring_depth: int,
    num_speculative_steps: int,
) -> _SampledRelay:
    if backend == "rma":
        if pp_group.world_size < 2 or not current_platform.is_cuda():
            raise ValueError("RMA sampled-token broadcast requires CUDA PP >= 2")
        from vllm.distributed.device_communicators.nccl_rma import (
            NcclRmaSampledRelay,
        )

        relay = NcclRmaSampledRelay(
            pp_group.cpu_group,
            device,
            max_num_reqs,
            ring_depth + 2,
            max_sample_len,
            num_speculative_steps,
        )
        logger.info_once(
            "PP sampled-token broadcast uses NCCL Zero-SM RMA "
            "(%d bytes/slot, %d slots)",
            relay.stride,
            relay.depth,
        )
        return relay

    if backend == "cpu":
        cpu_relay = _CpuSampledRelay(
            pp_group.make_sibling_cpu_group(group_desc="pp_broadcast_cpu"),
            pp_group.last_rank,
            device,
            max_num_reqs,
            max_sample_len,
            ring_depth + 2,
            num_speculative_steps,
        )
        logger.info_once(
            "PP sampled-token broadcast runs over gloo (%d bytes/step, "
            "pool depth %d); no SM is held while waiting on the peer.",
            cpu_relay.max_bytes,
            len(cpu_relay._free),
        )
        return cpu_relay

    if backend != "nccl":
        raise ValueError(f"Unsupported VLLM_PP_SAMPLED_BROADCAST value: {backend!r}")
    return _NcclSampledRelay(
        pp_group.make_sibling_device_group(group_desc="pp_broadcast"),
        pp_group.last_rank,
        device,
        num_speculative_steps,
    )


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""
    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    need_sampled_mask = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    if input_batch.max_seq_len_np is not None:
        # Also exclude final prefill chunks whose single sampled token reaches
        # the request's length cap.
        finished_prefill = prefill_len + 1 >= input_batch.max_seq_len_np
        finished_prefill &= input_batch.is_prefilling_np
        need_sampled_mask &= ~finished_prefill
    return need_sampled_mask if need_sampled_mask.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    The sampled-token relay owns its communication resources separately from
    the inter-stage hidden-state p2p ops.
    """

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        self.is_last_rank = get_pp_group().is_last_rank
        self.last_rank = get_pp_group().last_rank
        self.max_sample_len = num_speculative_steps + 1
        self.num_speculative_steps = num_speculative_steps
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        # Only XPU can disable microbatching via VLLM_XPU_PP_MICROBATCH.
        ring_depth = get_pp_group().world_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            ring_depth = 1
        self.queue: deque[PendingRecv | None] = (
            deque() if self.is_last_rank else deque([None] * ring_depth)
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        self.relay: _SampledRelay = _create_sampled_relay(
            envs.VLLM_PP_SAMPLED_BROADCAST,
            get_pp_group(),
            device,
            max_num_reqs,
            self.max_sample_len,
            ring_depth,
            num_speculative_steps,
        )
        # Whether sampled tokens were broadcast this step.
        self.sampled_tokens_broadcast = False
        # Aux hidden states taken by earlier stages, and by this non-last stage.
        self.upstream_aux_keys: tuple[str, ...] = ()
        self.local_aux_keys: tuple[str, ...] = ()
        self.num_aux_hidden_states = 0
        # Whether positions depend on encoder outputs, which only the first
        # stage has, so later stages use the first stage's positions.
        self.relay_positions = False
        # The intermediate tensors this stage receives sharded across TP ranks.
        self.sequence_parallel: frozenset[str] = frozenset()

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def close(self) -> None:
        self.relay.close()

    def _sample_len(self, input_batch: InputBatch) -> int:
        # Width of the sampled-token broadcast. Must be the same on all ranks.
        return self.max_sample_len if input_batch.num_draft_tokens > 0 else 1

    def configure_aux_hidden_state_relay(self, model: torch.nn.Module) -> None:
        from vllm.model_executor.models.interfaces import get_eagle_decoder

        decoder = get_eagle_decoder(model)
        assert decoder is not None
        self.upstream_aux_keys, self.local_aux_keys = (
            decoder.aux_hidden_state_slot_keys()
        )
        self.num_aux_hidden_states = len(decoder.aux_hidden_state_layers)

    def relay_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        output_intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        """Forward earlier stages' aux hidden states next to this stage's."""
        missing = [
            key
            for key in self.local_aux_keys
            if key not in output_intermediate_tensors.tensors
        ]
        if missing:
            raise RuntimeError(
                f"The model did not send aux hidden states {missing} to the next "
                "PP stage; its forward must add pack_local_aux_hidden_states() "
                "to the IntermediateTensors it returns."
            )
        if not self.upstream_aux_keys:
            return output_intermediate_tensors
        assert intermediate_tensors is not None
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {key: intermediate_tensors[key] for key in self.upstream_aux_keys}
        )

    def allocate_intermediate_tensors(
        self,
        model: torch.nn.Module,
        dtype: torch.dtype,
        max_num_tokens: int,
        num_position_dims: int,
    ) -> IntermediateTensors:
        """What a non-first stage receives: the intermediate tensors its model
        declares, as it allocates them, plus the positions the first stage
        relays and the aux hidden states earlier stages take."""
        tensors = model.make_empty_intermediate_tensors(
            max_num_tokens, dtype, self.device
        )
        # A model declares a tensor sequence parallel by allocating one TP
        # rank's rows of it.
        rows = {k: t.shape[0] for k, t in tensors.items()}
        self.sequence_parallel = frozenset(
            k for k, n in rows.items() if n != max_num_tokens
        )
        if self.sequence_parallel:
            sp_rows = cdiv(max_num_tokens, get_tp_group().world_size)
            assert all(rows[k] == sp_rows for k in self.sequence_parallel), (
                f"Intermediate tensors of {rows} rows for {max_num_tokens} tokens"
            )
        if self.relay_positions:
            tensors[PP_POSITIONS_KEY] = torch.zeros(
                (max_num_tokens, num_position_dims),
                dtype=torch.int64,
                device=self.device,
            )
        if self.upstream_aux_keys:
            from vllm.model_executor.models.interfaces import get_eagle_decoder

            decoder = cast(torch.nn.Module, get_eagle_decoder(model))
            for key in self.upstream_aux_keys:
                tensors[key] = torch.zeros(
                    (max_num_tokens, decoder.config.hidden_size),
                    dtype=dtype,
                    device=self.device,
                )
        return tensors

    def send_positions(
        self, output_intermediate_tensors: IntermediateTensors, positions: torch.Tensor
    ) -> IntermediateTensors:
        """Add this step's positions to the tensors sent to the next stage."""
        if not self.relay_positions:
            return output_intermediate_tensors
        # Token-major, since IntermediateTensors are sliced along dim 0.
        token_major = positions.movedim(-1, 0).contiguous()
        return IntermediateTensors(
            output_intermediate_tensors.tensors | {PP_POSITIONS_KEY: token_major}
        )

    def receive_positions(
        self,
        intermediate_tensors: IntermediateTensors,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> None:
        """Overwrite the locally prepared positions with the first stage's."""
        if not self.relay_positions:
            return
        received = intermediate_tensors[PP_POSITIONS_KEY][:num_tokens]
        positions[..., :num_tokens].copy_(received.movedim(0, -1))

    def intermediate_tensor_inputs(
        self, persistent: IntermediateTensors, num_tokens: int
    ) -> IntermediateTensors:
        """Views of the persistent intermediate tensors for a batch padded to
        `num_tokens`: `cdiv(num_tokens, tp_size)` rows of the sequence-parallel
        ones."""
        sp_rows = cdiv(num_tokens, get_tp_group().world_size)
        return IntermediateTensors(
            {
                k: v[: sp_rows if k in self.sequence_parallel else num_tokens]
                for k, v in persistent.items()
            }
        )

    def copy_received(
        self,
        persistent: IntermediateTensors,
        received: IntermediateTensors,
        num_tokens: int,
        num_tokens_padded: int,
    ) -> None:
        """Copy the received tokens into the persistent intermediate tensors.

        The previous stage sends the first `num_tokens` rows of each tensor, so
        every TP rank receives `min(cdiv(padded, tp_size), num_tokens)` rows of a
        sequence-parallel one, `padded` being that stage's padded batch size.
        Where that differs from this stage's count, every TP rank sees it and
        the rows are re-split for this stage's padding."""
        tp = get_tp_group()
        sp_rows = cdiv(num_tokens_padded, tp.world_size)
        for k, dst in persistent.items():
            src = received[k]
            if k not in self.sequence_parallel:
                src = src[:num_tokens]
            elif src.shape[0] != min(sp_rows, num_tokens):
                # The previous stage padded the batch to another size.
                src = tp.all_gather(src, 0)[:num_tokens]
                src = src[tp.rank_in_group * sp_rows :][:sp_rows]
            # Some PP transports receive into the persistent tensors.
            if src.data_ptr() != dst.data_ptr():
                dst[: src.shape[0]].copy_(src)

    def prepare_intermediate_tensors(
        self,
        persistent: IntermediateTensors,
        received: IntermediateTensors | None,
        positions: torch.Tensor,
        input_batch: InputBatch,
    ) -> IntermediateTensors:
        """The model's intermediate tensors for this step: what the previous
        stage sent (nothing in dummy runs) copied into the persistent tensors,
        as views for the padded batch. CUDA graph padding can differ between
        stages, so only the unpadded tokens are copied."""
        if received is not None:
            num_tokens = input_batch.num_tokens
            self.copy_received(
                persistent, received, num_tokens, input_batch.num_tokens_after_padding
            )
            self.receive_positions(received, positions, num_tokens)
        return self.intermediate_tensor_inputs(
            persistent, input_batch.num_tokens_after_padding
        )

    def add_upstream_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        model_output: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Turn the last stage's model output, which carries only the aux hidden
        states this stage took, into the full list the speculator reads. Call it
        once per forward."""
        if isinstance(model_output, tuple):
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states, aux_hidden_states = model_output, []
        if self.upstream_aux_keys:
            assert intermediate_tensors is not None
            aux_hidden_states = [
                intermediate_tensors[key] for key in self.upstream_aux_keys
            ] + aux_hidden_states
        if len(aux_hidden_states) != self.num_aux_hidden_states:
            raise RuntimeError(
                f"The last PP stage has {len(aux_hidden_states)} aux hidden states "
                f"for {self.num_aux_hidden_states} requested layers; the model's "
                "forward must take them at global layer indices."
            )
        return hidden_states, aux_hidden_states

    def get_prev_sampled_outputs(self) -> dict[str, torch.Tensor | None] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`.
        """
        if not self.queue:
            return None
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            return None
        slot.ready.wait(self.main_stream)

        # Skip requests which did not need sampled output and/or those already
        # finished. The post_update kernel skips the -1 entries.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                return None
            # Filter excluded request indices.
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)

        return dict(
            sampled_tokens=slot.sampled_tokens,
            num_sampled=slot.num_sampled,
            num_rejected=slot.num_rejected,
            idx_mapping=idx_mapping,
            draft_tokens=slot.draft_tokens,
            deferred_state=slot.deferred_state,
        )

    def broadcast_drafts(self, draft_tokens: torch.Tensor) -> None:
        """Broadcast draft proposals so non-last ranks can embed real token ids."""
        assert self.is_last_rank
        if self.sampled_tokens_broadcast:
            self.relay.post_send_drafts(draft_tokens, self.main_stream)

    def receive(
        self, input_batch: InputBatch, recv_drafts: bool, deferred_state: Any = None
    ) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch. `recv_drafts` must match whether the last rank
        calls `broadcast_drafts` for this step."""
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            return False

        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]
        sampled_tokens, combined, draft_tokens, ready = self.relay.post_recv(
            input_batch.num_reqs,
            self._sample_len(input_batch),
            recv_drafts,
            self.main_stream,
        )
        num_sampled, num_rejected = combined.unbind(dim=0)
        self.queue[-1] = PendingRecv(
            ready,
            sampled_tokens,
            num_sampled,
            num_rejected,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
            draft_tokens,
            deferred_state,
        )
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
    ) -> None:
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            self.sampled_tokens_broadcast = False
            return

        assert sampled_token_ids.dtype == torch.int64
        assert sampled_token_ids.shape[-1] == self._sample_len(input_batch)
        self.sampled_tokens_broadcast = True
        self.relay.post_send(
            sampled_token_ids, num_sampled, num_rejected, self.main_stream
        )
