#!/usr/bin/env python
"""Single-GPU SFT draws the next optimizer step's host prologue behind the current step's kernels and changes
nothing else: the lookahead serves an epoch's batches in order and draws no further than the trainer asks, a loader
a draw would change is left alone, a staged batch trains as the undrawn one, and a finished log's callbacks run
behind the step's kernels."""

import hashlib
import time
import types

import pytest
import torch
import torch.utils.data as torch_data
from datasets import Dataset
from transformers import PrinterCallback, Qwen3Config, Qwen3ForCausalLM, TrainerCallback
from trl import SFTConfig

from halo.callbacks.parameter_stats import ParameterStatsCallback
from halo.trainers import sft as sft_module
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.batch_lookahead import BatchLookahead, supports_batch_lookahead
from halo.trainers.sft import DistributedSFTTrainer
from scripts.benchmarks.reference import recording
from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config

SLEEP = 0.2
ROWS = 10
SEQ_LEN = 8
VOCAB = 18
SEQUENTIAL = {"train_sampling_strategy": "sequential"}


class _Source:
    """An iterator over ``range(count)`` that counts its pulls, sleeps on its second batch and can fail on one."""

    def __init__(self, count, *, fail_at=None):
        self.count, self.fail_at, self.pulls, self.index = count, fail_at, 0, 0

    def __iter__(self):
        return self

    def __next__(self):
        self.pulls += 1
        if self.index >= self.count:
            raise StopIteration
        index, self.index = self.index, self.index + 1
        if index == self.fail_at:
            raise ValueError("bad row")
        if index == 1:
            time.sleep(SLEEP)
        return index


def _lookahead(source, *, epoch_batches, step_batches, waits, staged):
    return BatchLookahead(
        source, epoch_batches=epoch_batches, step_batches=step_batches, report=waits.append, stage=staged.append
    )


def test_the_lookahead_serves_the_epoch_in_order_and_draws_what_the_trainer_takes():
    """Ten batches by four: the trainer asks for 4, 4 and 2, and the fill after the last step draws nothing."""
    source, waits, staged = _Source(ROWS), [], []
    lookahead = _lookahead(source, epoch_batches=ROWS, step_batches=4, waits=waits, staged=staged)
    served = []
    for request in (4, 4, 2):
        lookahead.fill()
        served += [next(lookahead) for _ in range(request)]
    lookahead.fill()
    assert served == list(range(ROWS))
    assert source.pulls == ROWS, "a draw past the epoch's end would have pulled the iterator once more"
    assert staged == [0, 4, 8], "the first batch of each optimizer step is staged once"


def test_the_epoch_s_last_batch_is_left_to_the_step_that_trains_it():
    """Three batches by two: the first step draws its two ahead, the last batch waits for its own step."""
    source = _Source(3)
    lookahead = _lookahead(source, epoch_batches=3, step_batches=2, waits=[], staged=[])
    lookahead.fill()
    assert [next(lookahead), next(lookahead)] == [0, 1] and source.pulls == 2
    lookahead.fill()
    assert source.pulls == 2, "the last batch is drawn by the step that trains it"
    assert next(lookahead) == 2 and source.pulls == 3


def test_a_draw_books_its_fetch_wait_to_the_step_that_trains_the_batch():
    """The slow second batch is drawn during step 1; its wait lands in step 2's window, not step 1's."""
    waits, staged = [], []
    lookahead = _lookahead(_Source(3), epoch_batches=3, step_batches=1, waits=waits, staged=staged)
    lookahead.fill()
    assert waits == [], "a fill books no wait: the batches it drew belong to a later step"
    next(lookahead)
    lookahead.fill()
    assert sum(waits) < 0.5 * SLEEP
    next(lookahead)
    assert sum(waits) > 0.5 * SLEEP


def test_an_undrawn_batch_is_pulled_at_once_and_the_end_of_a_short_iterator_is_booked_once_per_pull():
    """Without a fill the lookahead is the plain timed iterator, an exhausted one included."""
    source, waits, staged = _Source(2), [], []
    lookahead = _lookahead(source, epoch_batches=5, step_batches=4, waits=waits, staged=staged)
    assert [next(lookahead), next(lookahead)] == [0, 1]
    assert waits[0] < 0.5 * SLEEP < waits[1]
    pulls = source.pulls
    with pytest.raises(StopIteration):
        next(lookahead)
    assert source.pulls == pulls + 1 and len(waits) == 3
    lookahead.fill()
    assert source.pulls == pulls + 1, "nothing is left to draw"


def test_a_failed_draw_raises_at_the_trainer_s_own_next_after_the_drawn_batches():
    source, staged = _Source(3, fail_at=1), []
    lookahead = _lookahead(source, epoch_batches=3, step_batches=3, waits=[], staged=staged)
    lookahead.fill()
    assert source.pulls == 2 and staged == [0]
    assert next(lookahead) == 0
    with pytest.raises(ValueError, match="bad row"):
        next(lookahead)
    lookahead.fill()
    assert source.pulls == 2, "a failed pull is retried by nothing: the trainer's next raised it"


class _Rows(torch_data.Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, index):
        return torch.tensor(index)


class _Stream(torch_data.IterableDataset):
    def __iter__(self):
        yield from range(4)


class _Unmeasured:
    """A sampler with its own generator and no length, so its loader has none either."""

    def __init__(self):
        self.generator = torch.Generator().manual_seed(0)

    def __iter__(self):
        yield from torch.randperm(12, generator=self.generator).tolist()


class _StatefulLoader:
    """A loader over a dataloader with a ``state_dict`` a draw ahead would move."""

    dataset, num_workers, batch_sampler = _Rows(), 1, None
    sampler = torch_data.SequentialSampler(_Rows())
    base_dataloader = types.SimpleNamespace(state_dict=dict)

    def __len__(self):
        return 6


def test_a_map_style_loader_behind_workers_with_a_sequential_or_seeded_sampler_supports_a_draw_ahead():
    rows = _Rows()
    seeded = torch_data.RandomSampler(rows, generator=torch.Generator().manual_seed(0))
    assert supports_batch_lookahead(torch_data.DataLoader(rows, batch_size=2, num_workers=1))
    assert supports_batch_lookahead(torch_data.DataLoader(rows, batch_size=2, num_workers=1, sampler=seeded))
    assert supports_batch_lookahead(
        torch_data.DataLoader(rows, batch_size=2, num_workers=1, sampler=torch_data.SequentialSampler(rows))
    )


@pytest.mark.parametrize(
    "build",
    [
        lambda: torch_data.DataLoader(_Rows(), batch_size=2, num_workers=0),
        lambda: torch_data.DataLoader(_Rows(), batch_size=2, num_workers=1, sampler=torch_data.RandomSampler(_Rows())),
        lambda: torch_data.DataLoader(_Rows(), batch_size=2, num_workers=1, sampler=_Unmeasured()),
        lambda: torch_data.DataLoader(_Stream(), batch_size=2, num_workers=1),
        _StatefulLoader,
        lambda: torch_data.DataLoader(_Rows(), batch_size=2, num_workers=1, in_order=False),
    ],
    ids=["no-workers", "global-rng-sampler", "no-length", "iterable", "stateful", "out-of-order"],
)
def test_a_loader_a_draw_ahead_would_change_is_refused(build):
    assert not supports_batch_lookahead(build())


def _bare_trainer():
    """The trainer's batch staging and serving with no run around them: a training model on one GPU, on the CPU."""
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = types.SimpleNamespace(training=True)
    trainer.args = types.SimpleNamespace(device=torch.device("cpu"))
    trainer.parallelism_config = types.SimpleNamespace(world_size=1, is_cp_mode=False)
    trainer.is_deepspeed_enabled = False
    trainer._signature_columns = ["input_ids"]
    return trainer


def test_staging_keeps_the_current_step_s_metadata_installed_until_the_staged_step_prepares(monkeypatch):
    """The next batch is copied and its metadata set aside; the running step keeps reading its own until it trains."""
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    trainer = _bare_trainer()
    current, upcoming = {"input_ids": torch.tensor([[1, 2]])}, {"input_ids": torch.tensor([[3, 4, 5]])}
    trainer._prepare_inputs(current)
    trainer._stage_batch(upcoming)
    assert trainer._staged_batch.batch is upcoming
    assert trainer._cpu_mask_attended[1] == 2, "the two-token batch of the running step"
    staged = trainer._staged_batch.prepared
    assert trainer._prepare_inputs(upcoming) is staged
    assert torch.equal(staged["input_ids"], upcoming["input_ids"])
    assert trainer._staged_batch is None
    assert trainer._cpu_mask_attended[1] == 3 and trainer._cpu_batch_meta.input_ids_ref() is staged["input_ids"]


def test_an_unpinned_batch_is_not_staged_and_a_failed_staging_is_left_to_the_step():
    """A pageable copy would wait for the queued kernels; a failed one is raised where the undrawn run raises it."""
    batch = {"input_ids": torch.tensor([[1, 2]])}
    trainer = _bare_trainer()
    trainer._stage_batch(batch)
    assert trainer._staged_batch is None, "an unpinned host batch is copied by its own step"
    assert torch.equal(trainer._prepare_inputs(batch)["input_ids"], batch["input_ids"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "is_pinned", lambda self: True)
        trainer._stage_batch({})
    assert trainer._staged_batch is None
    with pytest.raises(ValueError, match="The batch received was empty"):
        trainer._prepare_inputs({})


class _StepBase:
    """The trainer under the spine: its step queues the kernels, or fails to."""

    failing = False

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.events.append("step")
        if self.failing:
            raise RuntimeError("kernel launch failed")
        return torch.tensor(1.0)


class _Host(DistributedTrainerMixin, _StepBase):
    def __init__(self, events):
        self.events = events
        self._pp_runner = None
        self.parallelism_config = types.SimpleNamespace(is_cp_mode=False)
        self.accelerator = types.SimpleNamespace(sync_gradients=False)
        self.callback_handler = types.SimpleNamespace(callbacks=[])

    def _warn_once_on_thin_memory_margin(self):
        pass

    def _set_window_end(self, is_last):
        pass

    def _finish_fsdp2_backward(self, model):
        pass

    def _flush_deferred_logs(self, **how):
        self.events.append(how)


def _spine_step(monkeypatch, overlap):
    monkeypatch.setenv("HALO_HOST_PROLOGUE_OVERLAP", "1" if overlap else "0")
    events = []
    return _Host(events), events


@pytest.mark.parametrize("overlap", [True, False])
def test_a_finished_log_s_callbacks_run_behind_the_step_s_kernels_only_under_the_overlap(monkeypatch, overlap):
    host, events = _spine_step(monkeypatch, overlap)
    host.training_step(None, {"x": torch.tensor(1.0)})
    undrawn = [{"ready_only": True}, "step"]
    assert events == (undrawn[::-1] if overlap else undrawn)


@pytest.mark.parametrize("overlap", [True, False])
def test_a_failing_step_flushes_its_pending_logs_once(monkeypatch, overlap):
    host, events = _spine_step(monkeypatch, overlap)
    host.failing = True
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        host.training_step(None, {"x": torch.tensor(1.0)})
    assert events.count({"all_pending": True}) == 1 and events[-1] == {"all_pending": True}


class _OwnLog(TrainerCallback):
    """A callback with an ``on_log`` of its own: whether that reads a live gradient cannot be known."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        pass


def _flush_events(monkeypatch, callbacks):
    """The spine's events for one step under the overlap, with ``callbacks`` registered."""
    host, events = _spine_step(monkeypatch, overlap=True)
    host.callback_handler.callbacks = callbacks
    host.training_step(None, {"x": torch.tensor(1.0)})
    return events


def test_shipped_callbacks_log_behind_the_step_and_a_callback_with_its_own_on_log_logs_ahead_of_it(monkeypatch):
    """The reference recorder runs as a script, so its ``on_log`` is known by its file rather than its module."""
    shipped = [PrinterCallback(), ParameterStatsCallback()]
    shipped.append(recording.RecordingCallback(recording.BatchRecorder(), "script", "config", 0.0))
    behind, ahead = ["step", {"ready_only": True}], [{"ready_only": True}, "step"]
    assert _flush_events(monkeypatch, shipped) == behind
    assert _flush_events(monkeypatch, [*shipped, _OwnLog()]) == ahead


_draws = []
# Bound once: a second run of a test would else wrap the first run's recorder again.
_inherited_step = DistributedTrainerMixin.training_step
_stage_batch, _prepare_inputs = DistributedSFTTrainer._stage_batch, DistributedSFTTrainer._prepare_inputs


class _SpyLookahead(BatchLookahead):
    """A lookahead that reports every pull to ``_draws``, the end of the iterator included."""

    def _draw(self):
        batch, wait = super()._draw()
        _draws.append(batch)
        return batch, wait


class _DrawCount(TrainerCallback):
    """Counts the batches the lookahead has drawn by each optimizer step's end."""

    def __init__(self):
        self.at_step_end = []

    def on_step_end(self, args, state, control, **kwargs):
        self.at_step_end.append(len(_draws))


def _row(index):
    return [2 + index] * SEQ_LEN


def _first_token(batch):
    return batch["input_ids"][0][0].item()


def _digest(batch):
    """A sha256 over every integer tensor of a host batch, ids and labels alike, as the reference recorder hashes one."""
    sha = hashlib.sha256()
    for key in sorted(batch):
        if isinstance(batch[key], torch.Tensor):
            value = batch[key].detach().to(torch.int64).contiguous()
            sha.update(f"{key}|{tuple(value.shape)}".encode())
            sha.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def _train(tmp_path, monkeypatch, *, overlap, grad_accum, workers=1, **schedule):
    """One flag setting of a run: each micro-batch's first token, digest and loss, the digests of the batches the
    lookahead drew, how many batches were staged and served from the staging, the optimizer steps taken, and the
    batches drawn by each step's end."""
    _draws.clear()
    counts, trained, draw_count = {"staged": 0, "served": 0}, [], _DrawCount()
    monkeypatch.setenv("HALO_HOST_PROLOGUE_OVERLAP", "1" if overlap else "0")
    monkeypatch.setattr(sft_module, "BatchLookahead", _SpyLookahead)
    inherited = _inherited_step

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = inherited(self, model, inputs, num_items_in_batch)
        trained.append((_first_token(inputs), _digest(inputs), loss.detach().clone()))
        return loss

    stage, prepare = _stage_batch, _prepare_inputs

    def staging(self, batch):
        counts["staged"] += 1
        return stage(self, batch)

    def preparing(self, inputs):
        staged = getattr(self, "_staged_batch", None)
        counts["served"] += staged is not None and staged.batch is inputs
        return prepare(self, inputs)

    monkeypatch.setattr(DistributedTrainerMixin, "training_step", training_step)
    monkeypatch.setattr(DistributedSFTTrainer, "_stage_batch", staging)
    monkeypatch.setattr(DistributedSFTTrainer, "_prepare_inputs", preparing)
    torch.manual_seed(0)
    args = SFTConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        max_length=SEQ_LEN,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        logging_steps=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        dataloader_num_workers=workers,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        **schedule,
    )
    trainer = DistributedSFTTrainer(
        model=Qwen3ForCausalLM(
            Qwen3Config(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                vocab_size=VOCAB,
                pad_token_id=0,
                eos_token_id=1,
            )
        ),
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [_row(index) for index in range(ROWS)]}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        callbacks=[draw_count],
    )
    trainer.train()
    assert trainer._batch_lookahead is None and trainer._staged_batch is None, "released with the epoch"
    return trained, [_digest(batch) for batch in _draws], counts, trainer.state.global_step, draw_count.at_step_end


def _tokens(trained):
    return [token for token, _, _ in trained]


def _digests(trained):
    return [digest for _, digest, _ in trained]


def _same_training(drawn, undrawn):
    assert _tokens(drawn[0]) == _tokens(undrawn[0]), "the same host batches in the same order"
    assert _digests(drawn[0]) == _digests(undrawn[0]), "the same inputs and labels in every micro-batch"
    assert all(torch.equal(a, b) for (_, _, a), (_, _, b) in zip(drawn[0], undrawn[0], strict=True))
    assert drawn[3] == undrawn[3], "the same optimizer steps"
    assert undrawn[1] == [] and undrawn[2] == {"staged": 0, "served": 0}, "the flag off draws nothing ahead"


@pytest.mark.parametrize("grad_accum", [1, 3], ids=["accum-1", "accum-3"])
def test_a_max_steps_run_trains_the_same_batches_and_draws_nothing_past_its_last_step(
    tmp_path, monkeypatch, grad_accum
):
    """Four optimizer steps of a ten-batch epoch: under accumulation the last holds the one-batch remainder."""
    schedule = {**SEQUENTIAL, "max_steps": 4}
    undrawn = _train(tmp_path / "off", monkeypatch, overlap=False, grad_accum=grad_accum, **schedule)
    drawn = _train(tmp_path / "on", monkeypatch, overlap=True, grad_accum=grad_accum, **schedule)
    _same_training(drawn, undrawn)
    assert drawn[1] == _digests(drawn[0]), "the drawn batches are those the run trained, in order"
    drawn_by_step_end = {1: [2, 3, 4, 4], 3: [6, 9, 9, 10]}[grad_accum]
    assert drawn[4] == drawn_by_step_end, "the epoch's last batch is drawn by the step that trains it"
    assert undrawn[4] == [0, 0, 0, 0]


def test_an_epoch_run_draws_to_the_epoch_s_end_and_no_further(tmp_path, monkeypatch):
    """One epoch of ten batches by four: 4, 4 and 2 batches, and no pull on the exhausted iterator."""
    schedule = {**SEQUENTIAL, "max_steps": -1, "num_train_epochs": 1.0}
    undrawn = _train(tmp_path / "off", monkeypatch, overlap=False, grad_accum=4, **schedule)
    drawn = _train(tmp_path / "on", monkeypatch, overlap=True, grad_accum=4, **schedule)
    _same_training(drawn, undrawn)
    assert drawn[1] == _digests(drawn[0]) and drawn[3] == 3
    assert drawn[4] == [8, 9, 10], "the last batch waits for its own step; no pull on the exhausted iterator"


def test_a_shuffled_order_is_unchanged(tmp_path, monkeypatch):
    """The default sampler shuffles from its own generator, so a draw ahead neither reorders nor reseeds it."""
    schedule = {"max_steps": 5, "train_sampling_strategy": "random"}
    undrawn = _train(tmp_path / "off", monkeypatch, overlap=False, grad_accum=1, **schedule)
    drawn = _train(tmp_path / "on", monkeypatch, overlap=True, grad_accum=1, **schedule)
    _same_training(drawn, undrawn)
    order = torch.randperm(ROWS, generator=torch.Generator().manual_seed(42)).tolist()
    assert _tokens(drawn[0]) == [_row(index)[0] for index in order[:5]]
    assert _tokens(drawn[0]) != [_row(index)[0] for index in range(5)], "the sampler shuffled"


def test_a_staged_batch_trains_exactly_as_an_unstaged_one(tmp_path, monkeypatch):
    """Three steps: the first two stage the next batch, the last draws nothing."""
    schedule = {**SEQUENTIAL, "max_steps": 3}
    undrawn = _train(tmp_path / "off", monkeypatch, overlap=False, grad_accum=1, **schedule)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "is_pinned", lambda self: True)
        drawn = _train(tmp_path / "on", monkeypatch, overlap=True, grad_accum=1, **schedule)
    _same_training(drawn, undrawn)
    assert drawn[2] == {"staged": 2, "served": 2}, "every optimizer step but the last staged and served one batch"


def test_a_loader_without_workers_keeps_the_synchronous_fetch(tmp_path, monkeypatch):
    """Dataset code on the main thread may read the RNG a step reads, so the flag draws nothing ahead."""
    schedule = {**SEQUENTIAL, "max_steps": 3}
    undrawn = _train(tmp_path / "off", monkeypatch, overlap=False, grad_accum=1, workers=0, **schedule)
    drawn = _train(tmp_path / "on", monkeypatch, overlap=True, grad_accum=1, workers=0, **schedule)
    _same_training(drawn, undrawn)
    assert drawn[1] == [] and drawn[2] == {"staged": 0, "served": 0}, "the flag on draws nothing ahead either"


def test_a_loader_that_delivers_out_of_order_keeps_the_synchronous_fetch(tmp_path, monkeypatch):
    """A draw ahead of out-of-order workers would pick the next batch by completion time, so the flag draws nothing."""
    schedule = {**SEQUENTIAL, "max_steps": 3, "dataloader_in_order": False}
    undrawn = _train(tmp_path / "off", monkeypatch, overlap=False, grad_accum=1, **schedule)
    drawn = _train(tmp_path / "on", monkeypatch, overlap=True, grad_accum=1, **schedule)
    _same_training(drawn, undrawn)
    assert drawn[1] == [] and drawn[2] == {"staged": 0, "served": 0}, "the flag on draws nothing ahead either"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
