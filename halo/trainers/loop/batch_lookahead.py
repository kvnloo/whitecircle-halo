"""The next optimizer step's batches, drawn while the GPU is still executing the current step.

After a step-end device sync, the reference kit's or a callback's, every host call before the next step's first
kernel launch is GPU idle time. A trainer that draws one step ahead hands the next step its batches from host
memory and copies the first to the device behind the current step's queued kernels."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterator

from torch.utils.data import BatchSampler, IterableDataset, SequentialSampler

_END = object()


def _index_source(loader):
    """The sampler that orders a loader's batches: the one inside torch's own ``BatchSampler``, else the batch
    sampler or the sampler itself."""
    index = loader.batch_sampler if loader.batch_sampler is not None else loader.sampler
    return index.sampler if isinstance(index, BatchSampler) else index


def supports_batch_lookahead(loader) -> bool:
    """Whether drawing one of ``loader``'s batches ahead of the trainer changes nothing. A main-thread ``next`` then
    runs no dataset code (a map-style dataset behind worker processes), reads no global RNG (a sequential sampler, or
    one with its own generator) and takes its batches in dispatch order; the batch count is known and the loader keeps
    no resumable state a draw would move."""
    if loader.num_workers <= 0 or isinstance(loader.dataset, IterableDataset):
        return False
    # Out-of-order workers hand back whichever batch finished first, so the moment of a draw picks the next batch.
    if not getattr(loader, "in_order", True):
        return False
    if hasattr(getattr(loader, "base_dataloader", loader), "state_dict"):
        return False
    try:
        len(loader)
    except TypeError:
        return False
    index = _index_source(loader)
    return isinstance(index, SequentialSampler) or getattr(index, "generator", None) is not None


class BatchLookahead:
    """An epoch iterator drawn one optimizer step ahead of the trainer that consumes it.

    ``fill`` pulls the next optimizer step's batches up to the epoch's last and stages the first for the device;
    ``next`` serves the drawn batches in order, and each one's fetch wait is booked to the step that trains it, as
    with an undrawn iterator. A pull that fails keeps its error for the trainer's own ``next``, which raises it where
    a run without the lookahead would have."""

    def __init__(
        self,
        source: Iterator,
        *,
        epoch_batches: int,
        step_batches: int,
        report: Callable[[float], None],
        stage: Callable[[object], None],
    ):
        self.source = source
        self._left = epoch_batches
        self._step_batches = step_batches
        self._report = report
        self._stage = stage
        self._buffer: deque[tuple[object, float]] = deque()
        self._staged: object = None
        self._failure: Exception | None = None
        self._end_wait: float | None = None

    def __iter__(self) -> BatchLookahead:
        return self

    def __next__(self):
        if self._buffer:
            batch, wait = self._buffer.popleft()
        elif self._failure is not None:
            raise self._failure
        elif self._end_wait is not None:
            wait, self._end_wait = self._end_wait, None
            batch = _END
        else:
            batch, wait = self._draw()
        self._report(wait)
        if batch is _END:
            raise StopIteration
        return batch

    def fill(self) -> None:
        """Draw the next optimizer step's batches, short of the epoch's last, and stage the first of them. The last
        batch is left to the step that trains it: accelerate's loader marks the end of the epoch as it hands that batch
        out, and a step that finds the mark early trims its gathers."""
        # A draw moves one batch from the count left into the buffer, so this bound holds for the whole fill.
        wanted = min(self._step_batches, self._left + len(self._buffer) - 1)
        while len(self._buffer) < wanted and self._failure is None:
            try:
                batch, wait = self._draw()
            except Exception as error:
                self._failure = error
                break
            if batch is _END:
                self._end_wait = wait
                break
            self._buffer.append((batch, wait))
        if self._buffer and self._buffer[0][0] is not self._staged:
            self._staged = self._buffer[0][0]
            self._stage(self._staged)

    def _draw(self) -> tuple[object, float]:
        """``(batch, host seconds the pull blocked)``; ``_END`` for the batch once the iterator is exhausted."""
        start = time.perf_counter()
        try:
            batch = next(self.source)
        except StopIteration:
            self._left = 0
            return _END, time.perf_counter() - start
        self._left -= 1
        return batch, time.perf_counter() - start
