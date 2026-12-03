"""1-step deferred pinned async D2H scalar logger for single-GPU SFT training."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from halo.env import deferred_metric_logging_enabled

_PINNED_LOG_SLOTS = 4
_DEFERRED_SCALAR_COUNT = 6  # [tr_loss, grad_norm, acc_num, acc_den, input_tokens_delta, output_tokens_delta]


@dataclass
class _PendingDeferredLog:
    """One logging window queued for 1-step-deferred host read via pinned async D2H copy."""

    step: int
    epoch: float | None
    window_steps: int
    learning_rate: float | None
    start_time: float | None
    has_grad_norm: bool
    has_token_acc: bool
    attended_tokens: int
    flos_delta: float
    host_scalars: list[float]
    dev_slot_indices: tuple[int, ...]
    pinned_scalars: torch.Tensor | None
    copied_event: torch.cuda.Event | None
    settle_verdict: tuple[int, Any] | None


class DeferredScalarLogger:
    """1-step deferred scalar loss/grad_norm/metric logger using reusable pinned async D2H staging.

    Eliminates per-step ``.item()`` / ``cudaStreamSynchronize`` stalls between ``optimizer.step()`` and the next
    step's batch/graph launch while preserving exact ``step``, ``epoch``, ``losses``, ``grad_norms``,
    ``total_loss_scalar``, and ``NonFiniteStepGuardMixin`` semantics.
    """

    def __init__(self, *, max_depth: int = 1) -> None:
        self._max_depth = max(1, max_depth)
        self._queue: deque[_PendingDeferredLog] = deque()
        self._free_pinned: dict[int, list[torch.Tensor]] = {}

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    def _acquire_pinned(self, count: int, use_cuda: bool) -> torch.Tensor:
        pool = self._free_pinned.get(count)
        if pool:
            return pool.pop()
        return torch.empty((count,), dtype=torch.float64, pin_memory=use_cuda)

    def _release_pinned(self, buf: torch.Tensor) -> None:
        count = int(buf.numel())
        pool = self._free_pinned.setdefault(count, [])
        if len(pool) < _PINNED_LOG_SLOTS:
            pool.append(buf)

    def can_defer(self, trainer: Any, tr_loss: torch.Tensor) -> bool:
        """Whether this logging window may defer its host read by one step."""
        if not deferred_metric_logging_enabled():
            return False
        pc = getattr(trainer, "parallelism_config", None)
        if pc is not None and pc.world_size != 1:
            return False
        if not isinstance(tr_loss, torch.Tensor):
            return False
        control = getattr(trainer, "control", None)
        return not (
            control is not None and (control.should_evaluate or control.should_save or control.should_training_stop)
        )

    def enqueue(
        self,
        *,
        tr_loss: torch.Tensor,
        grad_norm: torch.Tensor | float | None,
        token_acc_num: torch.Tensor | float | None,
        token_acc_den: torch.Tensor | float | None,
        step: int,
        epoch: float | None,
        window_steps: int,
        learning_rate: float | None,
        start_time: float | None,
        attended_tokens: int,
        input_tokens_delta: torch.Tensor | int,
        output_tokens_delta: torch.Tensor | int | None,
        flos_delta: float,
        settle_verdict: tuple[int, Any] | None = None,
    ) -> None:
        """Queue an async D2H copy of this window's CUDA scalars and zero ``tr_loss`` without syncing.

        Host scalars (Python ints/floats and CPU tensors) stay on host directly without round-tripping through
        pageable H2D copies.
        """
        use_cuda = tr_loss.is_cuda
        device = tr_loss.device
        has_grad_norm = grad_norm is not None
        has_token_acc = token_acc_num is not None and token_acc_den is not None

        raw_slots: tuple[Any, ...] = (
            tr_loss,
            grad_norm if has_grad_norm else 0.0,
            token_acc_num if has_token_acc else 0.0,
            token_acc_den if has_token_acc else 0.0,
            input_tokens_delta,
            output_tokens_delta if output_tokens_delta is not None else 0.0,
        )
        host_scalars = [0.0] * _DEFERRED_SCALAR_COUNT
        dev_tensors: list[torch.Tensor] = []
        dev_indices: list[int] = []
        for idx, val in enumerate(raw_slots):
            if isinstance(val, torch.Tensor):
                if val.is_cuda:
                    dev_tensors.append(val.detach().reshape(()).to(device=device, dtype=torch.float64))
                    dev_indices.append(idx)
                else:
                    host_scalars[idx] = float(val.detach().item())
            else:
                host_scalars[idx] = float(val)

        pinned: torch.Tensor | None = None
        copied_event: torch.cuda.Event | None = None
        if dev_tensors:
            packed = torch.stack(dev_tensors)
            pinned = self._acquire_pinned(len(dev_tensors), use_cuda)
            pinned.copy_(packed, non_blocking=use_cuda)
            if use_cuda:
                copied_event = torch.cuda.Event()
                copied_event.record(torch.cuda.current_stream(device))

        # Reset device accumulator in place (async, zero host sync).
        tr_loss.zero_()

        self._queue.append(
            _PendingDeferredLog(
                step=step,
                epoch=epoch,
                window_steps=window_steps,
                learning_rate=learning_rate,
                start_time=start_time,
                has_grad_norm=has_grad_norm,
                has_token_acc=has_token_acc,
                attended_tokens=attended_tokens,
                flos_delta=flos_delta,
                host_scalars=host_scalars,
                dev_slot_indices=tuple(dev_indices),
                pinned_scalars=pinned,
                copied_event=copied_event,
                settle_verdict=settle_verdict,
            )
        )

    def flush_ready(self, emit_fn: Callable[[dict[str, Any]], None]) -> int:
        """Flush any queued entries whose CUDA D2H event has already completed (zero blocking)."""
        flushed = 0
        while self._queue:
            head = self._queue[0]
            if head.copied_event is not None and not head.copied_event.query():
                break
            self._emit_entry(self._queue.popleft(), emit_fn)
            flushed += 1
        return flushed

    def flush_if_full(self, emit_fn: Callable[[dict[str, Any]], None]) -> int:
        """Ensure queue stays below ``max_depth`` by flushing the oldest entry."""
        flushed = 0
        while len(self._queue) >= self._max_depth:
            self._emit_entry(self._queue.popleft(), emit_fn)
            flushed += 1
        return flushed

    def flush_all(self, emit_fn: Callable[[dict[str, Any]], None]) -> int:
        """Synchronously drain all pending deferred logs in FIFO order."""
        flushed = 0
        while self._queue:
            self._emit_entry(self._queue.popleft(), emit_fn)
            flushed += 1
        return flushed

    def _emit_entry(self, entry: _PendingDeferredLog, emit_fn: Callable[[dict[str, Any]], None]) -> None:
        if entry.copied_event is not None:
            entry.copied_event.synchronize()
        vals = list(entry.host_scalars)
        if entry.pinned_scalars is not None:
            dev_vals = entry.pinned_scalars.tolist()
            self._release_pinned(entry.pinned_scalars)
            for slot_idx, v in zip(entry.dev_slot_indices, dev_vals, strict=True):
                vals[slot_idx] = v

        tr_loss_scalar, grad_norm_scalar, acc_num, acc_den, in_tok_f, out_tok_f = vals
        payload = {
            "step": entry.step,
            "epoch": entry.epoch,
            "window_steps": entry.window_steps,
            "learning_rate": entry.learning_rate,
            "start_time": entry.start_time,
            "tr_loss_scalar": float(tr_loss_scalar),
            "grad_norm": float(grad_norm_scalar) if entry.has_grad_norm else None,
            "mean_token_accuracy": (float(acc_num) / float(acc_den) if acc_den > 0.0 else 0.0)
            if entry.has_token_acc
            else None,
            "attended_tokens": entry.attended_tokens,
            "input_tokens_delta": round(in_tok_f),
            "output_tokens_delta": round(out_tok_f),
            "flos_delta": entry.flos_delta,
            "settle_verdict": entry.settle_verdict,
        }
        emit_fn(payload)
