# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-window sampled-token relay using NCCL host-initiated RMA."""

from types import SimpleNamespace

import torch
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.pynccl_wrapper import (
    NCCL_WIN_COLL_SYMMETRIC,
    NCCL_WIN_STRICT_ORDERING,
    buffer_type,
    cudaStream_t,
    ncclDataTypeEnum,
    ncclWaitSignalDesc,
)

_TOKEN_BYTES = torch.int64.itemsize
_COUNT_BYTES = 2 * torch.int32.itemsize


class NcclRmaSampledRelay:
    """Last-stage broadcast FIFO; every receiver acknowledges after copying out.

    The window and communicator are owned here, not by the CAI tensor. Calls
    are enqueued outside model graph capture; close only after all peers stop
    submitting work. No host synchronization is needed between steps.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_num_reqs: int,
        depth: int,
        max_sample_len: int = 1,
        num_speculative_steps: int = 0,
    ) -> None:
        if device.type != "cuda" or torch.distributed.get_world_size(group) < 2:
            raise ValueError("NCCL RMA sampled-token relay requires CUDA and PP >= 2")
        if min(max_num_reqs, depth, max_sample_len) <= 0 or num_speculative_steps < 0:
            raise ValueError("RMA window dimensions must be positive")
        self.device = device
        self.depth = depth
        self.max_num_reqs = max_num_reqs
        self.max_sample_len = max_sample_len
        self.num_speculative_steps = num_speculative_steps
        self.draft_offset = max_num_reqs * (
            max_sample_len * _TOKEN_BYTES + _COUNT_BYTES
        )
        self.stride = (
            self.draft_offset + max_num_reqs * num_speculative_steps * _TOKEN_BYTES
        )
        self.sequence = 0
        self.draft_sequence = 0
        self.draft_slot: tuple[int, int] | None = None
        self.ptr = buffer_type()
        self.window = None
        self.buffer = None
        self.closed = False
        self.comm = PyNcclCommunicator(group, device)
        if not self.comm.available:
            raise RuntimeError("NCCL RMA requires an available PyNccl communicator")
        self.sender = self.comm.world_size - 1
        self.is_sender = self.comm.rank == self.sender
        self.peers = tuple(range(self.sender)) if self.is_sender else (self.sender,)
        self.stream = torch.cuda.Stream(device)
        self.stream_ptr = cudaStream_t(self.stream.cuda_stream)
        self.nccl = self.comm.nccl
        try:
            self.nccl.require_rma_support()
            # opCnt, peer, sigIdx, ctx: only index/context zero in NCCL 2.30.
            self.wait_desc = (ncclWaitSignalDesc * len(self.peers))(
                *(ncclWaitSignalDesc(1, peer, 0, 0) for peer in self.peers)
            )
            with torch.accelerator.device_index(device.index):
                self.ptr = self.nccl.ncclMemAlloc(depth * self.stride)
                self.window = self.nccl.ncclCommWindowRegister(
                    self.comm.comm,
                    self.ptr,
                    depth * self.stride,
                    NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_STRICT_ORDERING,
                )
                cai = dict(
                    shape=(depth * self.stride,),
                    typestr="|u1",
                    data=(self.ptr.value, False),
                    version=3,
                )
                self.buffer = torch.as_tensor(
                    SimpleNamespace(__cuda_array_interface__=cai), device=device
                )
        except Exception:
            self.buffer = None
            self.nccl.ncclCommAbort(self.comm.comm)
            if self.ptr.value:
                self.nccl.ncclMemFree(self.ptr)
            raise

    def _wait(self) -> None:
        self.nccl.ncclWaitSignal(self.wait_desc, self.comm.comm, self.stream_ptr)

    def _slot(
        self, num_reqs: int, sample_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if self.closed:
            raise RuntimeError("NCCL RMA relay is closed")
        if not 0 < num_reqs <= self.max_num_reqs:
            raise ValueError("Sampled-token count exceeds the registered RMA window")
        if not 1 <= sample_len <= self.max_sample_len:
            raise ValueError("Sample length exceeds the registered RMA window")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Submit the RMA relay outside model CUDA graph capture")
        offset = self.sequence % self.depth * self.stride
        assert self.buffer is not None
        token_bytes = num_reqs * sample_len * _TOKEN_BYTES
        slot = self.buffer[offset : offset + token_bytes + num_reqs * _COUNT_BYTES]
        return (
            slot[:token_bytes].view(torch.int64).view(num_reqs, sample_len),
            slot[token_bytes:].view(torch.int32).view(2, num_reqs),
            offset,
        )

    def _drafts(self, num_reqs: int, offset: int) -> torch.Tensor:
        assert self.buffer is not None
        start = offset + self.draft_offset
        size = num_reqs * self.num_speculative_steps * _TOKEN_BYTES
        return (
            self.buffer[start : start + size]
            .view(torch.int64)
            .view(num_reqs, self.num_speculative_steps)
        )

    def _put(self, offset: int, nbytes: int) -> None:
        assert self.ptr.value is not None and self.window is not None
        for peer in self.peers:
            self.nccl.ncclPutSignal(
                buffer_type(self.ptr.value + offset),
                nbytes,
                ncclDataTypeEnum.ncclUint8,
                peer,
                self.window,
                offset,
                0,
                0,
                0,
                self.comm.comm,
                self.stream_ptr,
            )

    def post_send(
        self,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        main_stream: torch.cuda.Stream,
    ) -> None:
        assert self.is_sender
        n = sampled_tokens.shape[0]
        if (
            sampled_tokens.ndim != 2
            or sampled_tokens.dtype != torch.int64
            or num_sampled.shape != (n,)
            or num_rejected.shape != (n,)
            or num_sampled.dtype != torch.int32
            or num_rejected.dtype != torch.int32
            or any(
                t.device != self.device
                for t in (sampled_tokens, num_sampled, num_rejected)
            )
        ):
            raise ValueError("Invalid RMA sampled-token payload")
        dst, counts, offset = self._slot(n, sampled_tokens.shape[1])
        assert self.ptr.value is not None
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            if self.sequence >= self.depth:
                # A fast receiver cannot release a slot still used by another.
                self._wait()
            dst.copy_(sampled_tokens)
            counts[0].copy_(num_sampled)
            counts[1].copy_(num_rejected)
            self._put(offset, dst.numel() * _TOKEN_BYTES + n * _COUNT_BYTES)
        for tensor in (sampled_tokens, num_sampled, num_rejected):
            tensor.record_stream(self.stream)
        self.sequence += 1
        self.draft_slot = (n, offset)

    def post_recv(
        self,
        num_reqs: int,
        sample_len: int,
        recv_drafts: bool,
        main_stream: torch.cuda.Stream,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.cuda.Event]:
        assert not self.is_sender
        if recv_drafts and not self.num_speculative_steps:
            raise ValueError("No draft tokens configured for the RMA relay")
        src, counts, offset = self._slot(num_reqs, sample_len)
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            sampled = torch.empty_like(src)
            combined = torch.empty_like(counts)
            draft_src = self._drafts(num_reqs, offset) if recv_drafts else None
            drafts = torch.empty_like(draft_src) if draft_src is not None else None
            self._wait()
            sampled.copy_(src)
            combined.copy_(counts)
            if recv_drafts:
                assert draft_src is not None and drafts is not None
                self._wait()
                drafts.copy_(draft_src)
            self.nccl.ncclSignal(
                self.sender,
                0,
                0,
                0,
                self.comm.comm,
                self.stream_ptr,
            )
            event = self.stream.record_event()
        # Only these allocator-owned copies escape; the CAI slot stays private.
        sampled.record_stream(main_stream)
        combined.record_stream(main_stream)
        if drafts is not None:
            drafts.record_stream(main_stream)
        self.sequence += 1
        self.draft_sequence += int(recv_drafts)
        return sampled, combined, drafts, event

    def post_send_drafts(
        self, draft_tokens: torch.Tensor, main_stream: torch.cuda.Stream
    ) -> None:
        assert self.is_sender
        if self.closed:
            raise RuntimeError("NCCL RMA relay is closed")
        if not self.num_speculative_steps or self.draft_slot is None:
            raise ValueError("Drafts require an unmatched sampled-token send")
        n, offset = self.draft_slot
        if (
            draft_tokens.shape != (n, self.num_speculative_steps)
            or draft_tokens.dtype != torch.int64
            or draft_tokens.device != self.device
        ):
            raise ValueError("Invalid RMA draft-token payload")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Submit the RMA relay outside model CUDA graph capture")
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            self._drafts(n, offset).copy_(draft_tokens)
            self._put(offset + self.draft_offset, draft_tokens.numel() * _TOKEN_BYTES)
        draft_tokens.record_stream(self.stream)
        self.draft_slot = None
        self.draft_sequence += 1

    def close(self) -> None:
        if self.closed:
            return
        sequences: list[tuple[int, int] | None] = [None] * self.comm.world_size
        submitted = (self.sequence, self.draft_sequence)
        torch.distributed.all_gather_object(sequences, submitted, group=self.comm.group)
        if any(sequence != submitted for sequence in sequences):
            raise RuntimeError(
                f"Mismatched RMA send/receive counts at close: {sequences}; "
                "terminate the workers without freeing in-flight windows"
            )
        with torch.accelerator.device_index(self.device.index):
            if self.is_sender:
                for _ in range(min(self.sequence, self.depth)):
                    self._wait()
            self.stream.synchronize()
            self.buffer = None
            assert self.window is not None
            self.nccl.ncclCommWindowDeregister(self.comm.comm, self.window)
            self.nccl.ncclMemFree(self.ptr)
            self.nccl.ncclCommDestroy(self.comm.comm)
        self.closed = True
