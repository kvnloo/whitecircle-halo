"""CPU tests for zero-sync single-GPU SFT host fast paths:
- CPU pre-compacted labels + scalar shadow cache in ``_prepare_compacted_targets``
- CPU batch metadata precomputation for token/attention-FLOPs accounting
- Single-GPU non-fullstep ``DeferredScalarLogger`` integration without leaking next-step ``_loss_metrics``
- Single-GPU pinned CPU batching (``loader.device=None``), ``_fast_idempotent_train``, fp64 ``local_grad_norm``,
  pure-host ``world_sums``, and calibrated default gates (LoRAFusion bwd ``2048``, ``lm_head`` MXFP8 ``512``)
"""

from __future__ import annotations

import contextlib
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import Trainer

from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import deferred_metric_logging_enabled
from halo.kernels.logprobs import (
    register_cpu_mask_all_ones,
    register_cpu_precompacted_labels,
    register_cpu_scalar_shadow,
)
from halo.kernels.sm120_nvfp4_dense import lm_head_lowp_min_tokens
from halo.models.families import inkling2
from halo.trainers.cuda_graph_decoder import _build_causal_mask_mapping, _lorafusion_bwd_min_tokens
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.dataloaders import _fast_idempotent_train
from halo.trainers.metrics import world_metrics as wm
from halo.trainers.metrics.token_metrics import TokenMetricsMixin, _CpuBatchMeta, count_attended_tokens
from halo.trainers.metrics.world_metrics import WorldMetrics, world_sums
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.sft import DistributedSFTTrainer


def test_cpu_precompacted_targets_all_valid_and_masked_parity(monkeypatch):
    """Pre-compacted CPU metadata avoids torch.nonzero and matches eager compacted CE bit-for-bit."""
    torch.manual_seed(0)
    lm_head = nn.Linear(16, 37, bias=False)
    hidden = torch.randn(2, 8, 16, requires_grad=True)

    # Case 1: all shifted labels valid -> valid_idx=None fast path (zero nonzero, zero index_select).
    labels_all = torch.randint(0, 37, (2, 8))
    ref_loss, ref_acc = inkling2._compacted_chunked_softcap_ce(
        hidden, lm_head, labels_all, softcap=30.0, return_token_accuracy=True
    )

    register_cpu_precompacted_labels(labels_all, None, n_active=14, all_valid=True)
    num_items = torch.tensor(14, dtype=torch.long)
    register_cpu_scalar_shadow(num_items, 14.0)

    def _forbid_nonzero(*args, **kwargs):
        raise AssertionError("torch.nonzero must not run when CPU pre-compacted metadata hits")

    monkeypatch.setattr(torch, "nonzero", _forbid_nonzero)
    pre = inkling2._prepare_compacted_targets(
        labels_all, None, device=hidden.device, ignore_index=-100, num_items_in_batch=num_items
    )
    assert pre is not None
    valid_idx, active_labels, n_active, inv_denom, expected, is_shift = pre
    assert valid_idx is None
    assert n_active == 14
    assert inv_denom == pytest.approx(1.0 / 14.0)
    assert expected == (2, 8)
    assert is_shift is False

    fast_loss, fast_acc = inkling2._compacted_chunked_softcap_ce(
        hidden,
        lm_head,
        labels_all,
        softcap=30.0,
        return_token_accuracy=True,
        precomputed_targets=pre,
    )
    assert torch.equal(fast_loss, ref_loss)
    assert torch.equal(fast_acc, ref_acc)


def test_cpu_precompacted_targets_partially_masked_parity(monkeypatch):
    """Partially masked labels with precomputed valid_idx match eager compacted CE bit-for-bit without nonzero."""
    torch.manual_seed(1)
    lm_head = nn.Linear(16, 37, bias=False)
    hidden = torch.randn(2, 8, 16)
    labels = torch.randint(0, 37, (2, 8))
    labels[0, 1:4] = -100
    labels[1, 5:] = -100

    ref_loss, ref_acc = inkling2._compacted_chunked_softcap_ce(
        hidden, lm_head, labels, softcap=30.0, return_token_accuracy=True
    )

    shift_valid = labels[..., 1:] != -100
    valid_idx = torch.nonzero(shift_valid.reshape(-1), as_tuple=False).squeeze(-1)
    register_cpu_precompacted_labels(labels, valid_idx, n_active=int(valid_idx.numel()), all_valid=False)

    monkeypatch.setattr(
        torch, "nonzero", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected nonzero"))
    )
    pre = inkling2._prepare_compacted_targets(
        labels, None, device=hidden.device, ignore_index=-100, num_items_in_batch=None
    )
    assert pre is not None and pre[0] is valid_idx and pre[2] == int(valid_idx.numel())
    fast_loss, fast_acc = inkling2._compacted_chunked_softcap_ce(
        hidden,
        lm_head,
        labels,
        softcap=30.0,
        return_token_accuracy=True,
        precomputed_targets=pre,
    )
    assert torch.equal(fast_loss, ref_loss)
    assert torch.equal(fast_acc, ref_acc)


def test_cpu_batch_meta_matches_token_and_attention_accounting():
    """TokenMetricsMixin consumes _CpuBatchMeta for input tokens, output tokens, and attention FLOPs identically."""

    class _FakeLayout:
        def flops_for_documents(self, lengths: torch.Tensor, own_tokens=None) -> torch.Tensor:
            return (lengths.to(torch.float64) ** 2).sum()

    class _Harness(TokenMetricsMixin):
        def __init__(self):
            self.args = SimpleNamespace(include_num_input_tokens_seen="all")
            self._attention_work_bound = True
            self._attention_layout = _FakeLayout()
            self.state = SimpleNamespace(num_input_tokens_seen=0)

    inputs = {
        "input_ids": torch.arange(16).reshape(2, 8),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]]),
        "labels": torch.tensor([[-100, -100, 1, 2, 3, 4, -100, -100], [0, 1, 2, 3, 4, 5, 6, 7]]),
    }
    eager = _Harness()
    eager._track_num_input_tokens(inputs)
    eager._accumulate_unmasked_output_tokens(eager._extract_output_token_count(inputs))
    eager._accumulate_attention_flops(inputs)

    fast = _Harness()
    fast._cpu_batch_meta = _CpuBatchMeta(
        input_ids_ref=weakref.ref(inputs["input_ids"]),
        attended_tokens=int(count_attended_tokens(inputs).item()),
        output_tokens=int((inputs["labels"] != -100).sum().item()),
        doc_lengths=fast._extract_document_lengths(inputs),
        tree_lengths=None,
    )
    fast._track_num_input_tokens(inputs)
    fast._accumulate_unmasked_output_tokens(fast._extract_output_token_count(inputs))
    fast._accumulate_attention_flops(inputs)

    assert isinstance(fast._unsummed_input_tokens, int)
    assert fast._unsummed_input_tokens == int(eager._unsummed_input_tokens.item())
    assert int(fast._local_unmasked_token_accum.item()) == int(eager._local_unmasked_token_accum.item())
    assert fast.drain_step_work() == eager.drain_step_work()


def test_non_fullstep_sft_deferred_logging_preserves_next_step_metrics(monkeypatch):
    """Single-GPU SFT extracts deferrable train metrics and skips draining Step N+1's metrics during Step N's emit."""
    logged: list[tuple[int, dict[str, float]]] = []

    def _capture_trainer_log(self, logs, start_time=None):
        logged.append((self.state.global_step, dict(logs)))

    monkeypatch.setattr(Trainer, "log", _capture_trainer_log)

    class _Trainer(DistributedSFTTrainer):
        def __init__(self):
            self.parallelism_config = ParallelismConfig()
            self._ep_config = None
            self.model = SimpleNamespace(training=True)
            self.state = SimpleNamespace(global_step=1, epoch=0.1, num_input_tokens_seen=0, total_flos=0.0)
            self.control = SimpleNamespace(
                should_log=True, should_evaluate=False, should_save=False, should_training_stop=False
            )
            self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
            self._metrics = {"train": {"mean_token_accuracy": [], "num_attended_tokens_seen": []}, "eval": {}}
            self._total_train_tokens = 0
            self._total_loss_scalar = 0.0
            self._globalstep_last_logged = 0
            self._window_loss_scale = 1.0
            self._window_steps_skipped = 0
            self._pp_runner = None
            self._ep_layers = lambda: []
            self._unread_verdict = None

    trainer = _Trainer()
    # Step 1 records simple train metrics with host int attended_tokens.
    trainer._loss_metrics["train"].fraction("mean_token_accuracy", torch.tensor(8.0), 10)
    trainer._loss_metrics["train"].sum("attended_tokens", 16)

    extracted = DistributedTrainerMixin._extract_deferrable_sft_loss_metrics(trainer)
    assert extracted is not None
    acc_num, acc_den, attended = extracted
    assert float(acc_num.item()) == 8.0 and acc_den == 10 and attended == 16

    # Enqueue Step 1 into DeferredScalarLogger on CPU (simulate CUDA deferred path) and clear Step 1's _records.
    trainer._loss_metrics["train"]._records = {}
    trainer._get_deferred_scalar_logger().enqueue(
        tr_loss=torch.tensor(2.5),
        grad_norm=torch.tensor(1.25),
        token_acc_num=acc_num,
        token_acc_den=acc_den,
        step=1,
        epoch=0.1,
        window_steps=1,
        learning_rate=1e-4,
        start_time=None,
        attended_tokens=attended,
        input_tokens_delta=16,
        output_tokens_delta=10,
        flos_delta=100.0,
        settle_verdict=None,
    )

    # Step 2 records its own _loss_metrics BEFORE Step 1's deferred log is flushed!
    trainer.state.global_step = 2
    trainer._loss_metrics["train"].fraction("mean_token_accuracy", torch.tensor(5.0), 10)
    trainer._loss_metrics["train"].sum("attended_tokens", 16)

    # Flush Step 1's deferred log; sft.log MUST NOT drain Step 2's _loss_metrics!
    assert trainer._flush_deferred_logs(all_pending=True) == 1
    assert len(logged) == 1
    logged_step, logged_dict = logged[0]
    assert logged_step == 1
    assert logged_dict["loss"] == pytest.approx(2.5)
    assert logged_dict["grad_norm"] == pytest.approx(1.25)
    assert logged_dict["mean_token_accuracy"] == pytest.approx(0.8)
    assert logged_dict["num_attended_tokens_seen"] == 16

    # Step 2's _loss_metrics must still be intact for Step 2!
    extracted2 = DistributedTrainerMixin._extract_deferrable_sft_loss_metrics(trainer)
    assert extracted2 is not None
    assert float(extracted2[0].item()) == 5.0 and extracted2[1] == 10 and extracted2[2] == 16

    # Rejects tensor attended_tokens or extra metric keys cleanly.
    trainer._loss_metrics["train"].sum("attended_tokens", torch.tensor(16))
    assert DistributedTrainerMixin._extract_deferrable_sft_loss_metrics(trainer) is None


def test_training_step_exception_flushes_pending_deferred_log_without_masking(monkeypatch):
    """If step N+1 raises while step N's deferred SFT log is pending, step N flushes and the original error propagates."""
    logged: list[tuple[int, dict[str, float]]] = []
    monkeypatch.setattr(
        Trainer, "log", lambda self, logs, start_time=None: logged.append((self.state.global_step, dict(logs)))
    )

    def _raise_step(self, model, inputs, num_items_in_batch=None):
        raise self._exc

    monkeypatch.setattr(Trainer, "training_step", _raise_step)

    class _FailingTrainer(DistributedSFTTrainer):
        def __init__(self, exc: BaseException):
            self._exc = exc
            self.parallelism_config = ParallelismConfig()
            self._ep_config = None
            self.model = SimpleNamespace(training=True)
            self.state = SimpleNamespace(global_step=2, epoch=0.2, num_input_tokens_seen=0, total_flos=0.0)
            self.control = SimpleNamespace(
                should_log=True, should_evaluate=False, should_save=False, should_training_stop=False
            )
            self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
            self._metrics = {"train": {"mean_token_accuracy": [], "num_attended_tokens_seen": []}, "eval": {}}
            self._total_train_tokens = 0
            self._total_loss_scalar = 0.0
            self._globalstep_last_logged = 1
            self._window_loss_scale = 1.0
            self._window_steps_skipped = 0
            self._pp_runner = None
            self._ep_layers = lambda: []
            self._unread_verdict = None
            self._memory_margin_checked = True
            self._attention_work_bound = True
            self._attention_layout = None
            self.accelerator = SimpleNamespace(sync_gradients=True)
            self.maybe_activation_offload_context = contextlib.nullcontext()

        def _set_window_end(self, is_end: bool) -> None:
            pass

    # Case 1: pending deferred log from Step 1 is still unready at step start, then Step 2 raises RuntimeError.
    trainer = _FailingTrainer(RuntimeError("boom-step-2"))
    dl = trainer._get_deferred_scalar_logger()
    dl.enqueue(
        tr_loss=torch.tensor(1.75),
        grad_norm=torch.tensor(0.5),
        token_acc_num=torch.tensor(9.0),
        token_acc_den=10,
        step=1,
        epoch=0.1,
        window_steps=1,
        learning_rate=1e-4,
        start_time=None,
        attended_tokens=16,
        input_tokens_delta=16,
        output_tokens_delta=10,
        flos_delta=50.0,
        settle_verdict=None,
    )
    # Simulate an in-flight CUDA event whose query() is False during ready_only flush, then completes on synchronize().
    dl._queue[0].copied_event = SimpleNamespace(query=lambda: False, synchronize=lambda: None)

    with pytest.raises(RuntimeError, match="boom-step-2"):
        trainer.training_step(trainer.model, {"input_ids": torch.zeros((1, 4), dtype=torch.long)})

    assert dl.pending_count == 0
    assert len(logged) == 1 and logged[0][0] == 1 and logged[0][1]["loss"] == pytest.approx(1.75)

    # Case 2: even if flushing itself raises (e.g., poisoned CUDA stream), the original error is NEVER masked.
    trainer2 = _FailingTrainer(RuntimeError("primary-oom-or-fault"))
    dl2 = trainer2._get_deferred_scalar_logger()
    dl2.enqueue(
        tr_loss=torch.tensor(2.0),
        grad_norm=None,
        token_acc_num=None,
        token_acc_den=None,
        step=1,
        epoch=0.1,
        window_steps=1,
        learning_rate=1e-4,
        start_time=None,
        attended_tokens=16,
        input_tokens_delta=0,
        output_tokens_delta=0,
        flos_delta=0.0,
        settle_verdict=None,
    )
    dl2._queue[0].copied_event = SimpleNamespace(
        query=lambda: False,
        synchronize=lambda: (_ for _ in ()).throw(RuntimeError("secondary-flush-failure")),
    )
    with pytest.raises(RuntimeError, match="primary-oom-or-fault"):
        trainer2.training_step(trainer2.model, {"input_ids": torch.zeros((1, 4), dtype=torch.long)})


def test_lorafusion_and_lowp_default_gates(monkeypatch):
    """Verify calibrated default gates: LoRAFusion bwd M>=2048, lm_head M>=1024, deferred logging on."""
    for key in (
        "HALO_LORAFUSION_BWD_MIN_TOKENS",
        "HALO_LM_HEAD_LOWP_MIN_TOKENS",
        "HALO_DEFERRED_METRIC_LOGGING",
    ):
        monkeypatch.delenv(key, raising=False)
    assert _lorafusion_bwd_min_tokens() == 2048
    assert lm_head_lowp_min_tokens() == 1024
    assert deferred_metric_logging_enabled() is True

    monkeypatch.setenv("HALO_LORAFUSION_BWD_MIN_TOKENS", "4096")
    assert _lorafusion_bwd_min_tokens() == 4096


def test_single_gpu_train_dataloader_clears_device_placement(monkeypatch):
    """Single-GPU CUDA SFT clears loader.device so batches stay on pinned CPU until async _prepare_input."""
    fake_loader = SimpleNamespace(device=torch.device("cuda:0"))
    monkeypatch.setattr(Trainer, "get_train_dataloader", lambda self: fake_loader)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class _LoaderHarness(DistributedSFTTrainer):
        def __init__(self):
            self.parallelism_config = ParallelismConfig()
            self._dataset_presharded = False
            self.is_deepspeed_enabled = False
            self.args = SimpleNamespace(use_cpu=False, n_gpu=1)

    trainer = _LoaderHarness()
    out = trainer.get_train_dataloader()
    assert out is fake_loader
    assert out.device is None


def test_cpu_mask_all_ones_skips_torch_all_in_causal_mask_mapping(monkeypatch):
    """Pre-registered CPU all-ones mask avoids torch.all() inside _build_causal_mask_mapping on B=1."""
    backbone = SimpleNamespace(config=SimpleNamespace(_attn_implementation="inkling2_relative_flex"))
    embeds = torch.zeros(1, 8, 16)
    pos = torch.arange(8).unsqueeze(0)

    mask_ones = torch.ones(1, 8, dtype=torch.long)
    register_cpu_mask_all_ones(mask_ones, True)
    monkeypatch.setattr(
        torch, "all", lambda *a, **k: (_ for _ in ()).throw(AssertionError("torch.all must not run on cache hit"))
    )
    out = _build_causal_mask_mapping(backbone, 1, 8, mask_ones, pos, lambda: embeds)
    assert out == {"full_attention": None, "sliding_attention": None, "linear_attention": None}

    mask_padded = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    register_cpu_mask_all_ones(mask_padded, False)
    out_pad = _build_causal_mask_mapping(backbone, 1, 8, mask_padded, pos, lambda: embeds)
    assert out_pad["full_attention"] is not None and torch.equal(out_pad["full_attention"], mask_padded)


def test_world_sums_single_rank_host_fast_path(monkeypatch):
    """Single-rank world_sums on plain ints/floats/CPU tensors avoids collective_device() allocation."""
    monkeypatch.setattr(
        wm, "collective_device", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no device alloc"))
    )
    assert world_sums([1024, 0.25, torch.tensor(512, dtype=torch.long)]) == [1024.0, 0.25, 512.0]


def test_fast_train_mode_guard_skips_redundant_walks_and_tracks_eval():
    """_fast_idempotent_train turns repeated model.train(True) into O(1) while delegating on eval/re-entry."""

    class _CountingTrainModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)
            self.train_calls = 0

        def train(self, mode: bool = True):
            self.train_calls += 1
            return super().train(mode)

    m = _CountingTrainModel()
    with _fast_idempotent_train(m):
        m.train()
        assert m.train_calls == 1 and m.training is True
        m.train()
        m.train(True)
        assert m.train_calls == 1, "redundant train(True) must be O(1) no-op"
        m.eval()
        assert m.train_calls == 2 and m.training is False
        m.train()
        assert m.train_calls == 3 and m.training is True
        m.train()
        assert m.train_calls == 3

    assert "train" not in m.__dict__
    m.train()
    assert m.train_calls == 4


def test_single_gpu_clip_grad_norm_defers_scale_to_optimizer():
    """Single-GPU _clip_grad_norm defers clip_coefficient to defer_grad_scale instead of in-place _foreach_mul_."""

    class _FakeDeferOpt:
        def __init__(self, params):
            self.param_groups = [{"params": list(params)}]
            self.deferred_scales: list[torch.Tensor] = []

        def defer_grad_scale(self, scale: torch.Tensor) -> None:
            self.deferred_scales.append(scale.clone())

    class _PlainAccelerator:
        def clip_grad_norm_(self, *args, **kwargs):
            raise AssertionError("should defer scaling directly on single-GPU defer_grad_scale optimizer")

    class _Harness(GradientClippingMixin):
        def __init__(self, model):
            self.args = SimpleNamespace(fp16=False, max_grad_norm=1.0)
            self.parallelism_config = ParallelismConfig()
            self._ep_config = None
            self._fsdp_wrapped = False
            self.accelerator = _PlainAccelerator()
            self.optimizer = _FakeDeferOpt(model.parameters())

    lin = nn.Linear(4, 4, bias=False)
    lin.weight.grad = torch.full_like(lin.weight, 2.0)  # norm = sqrt(16 * 4) = 8.0
    grad_before = lin.weight.grad.clone()
    trainer = _Harness(lin)
    norm = trainer._clip_grad_norm(lin)
    assert float(norm.item()) == pytest.approx(8.0)
    assert len(trainer.optimizer.deferred_scales) == 1
    assert float(trainer.optimizer.deferred_scales[0].item()) == pytest.approx(1.0 / (8.0 + 1e-6), rel=1e-5)
    assert torch.equal(lin.weight.grad, grad_before), "deferred clip must not mutate p.grad in place"

    # Overflow-safety check: a finite 1e25 gradient must produce finite total_norm (1e25, NOT inf) and exact clip_coef.
    huge = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    huge.grad = torch.tensor([1e25], dtype=torch.float32)
    mod_huge = nn.Module()
    mod_huge.register_parameter("huge", huge)
    trainer_huge = _Harness(mod_huge)
    norm_huge = trainer_huge._clip_grad_norm(mod_huge)
    assert torch.isfinite(norm_huge)
    assert float(norm_huge.item()) == pytest.approx(1e25, rel=1e-6)
    assert float(trainer_huge.optimizer.deferred_scales[0].item()) == pytest.approx(1e-25, rel=1e-6)

    # Normal mixed-dtype parity against stock torch.nn.utils.clip_grad_norm_.
    torch.manual_seed(7)
    ref_a = nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    ref_b = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    ref_a.grad = torch.randn(4, 4, dtype=torch.bfloat16) * 3.0
    ref_b.grad = torch.randn(4, dtype=torch.float32) * 2.0
    got_a = nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    got_b = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    got_a.grad = ref_a.grad.clone()
    got_b.grad = ref_b.grad.clone()
    mod_mix = nn.Module()
    mod_mix.register_parameter("a", got_a)
    mod_mix.register_parameter("b", got_b)
    exact_fp64_norm = torch.cat([got_a.grad.double().flatten(), got_b.grad.double().flatten()]).norm()
    ref_norm = torch.nn.utils.clip_grad_norm_([ref_a, ref_b], max_norm=1.0)
    trainer_mix = _Harness(mod_mix)
    got_norm = trainer_mix._clip_grad_norm(mod_mix)
    assert float(got_norm.item()) == pytest.approx(float(exact_fp64_norm.item()), rel=1e-6)
    assert float(got_norm.item()) == pytest.approx(float(ref_norm.item()), rel=5e-3)
    scale = trainer_mix.optimizer.deferred_scales[0]
    assert torch.allclose(got_a.grad * scale, ref_a.grad, rtol=1e-2, atol=1e-3)
    assert torch.allclose(got_b.grad * scale, ref_b.grad, rtol=5e-3, atol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
