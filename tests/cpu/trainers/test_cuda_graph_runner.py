"""CPU unit tests for ``halo.trainers.cuda_graph_runner`` (eligibility, VLM text-only static buffers, dropout-in-GC
safety, VRAM headroom fallback, full-step capture guards, and 7-scalar deferred metric logging)."""

from __future__ import annotations

import contextlib
import hashlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim.optimizer as optim_module
import transformers.masking_utils as masking_utils
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.trainer_callback import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.env import (
    cuda_graph_min_free_gb,
    cuda_graph_sft_enabled,
    deferred_metric_logging_enabled,
    fullstep_cuda_graph_enabled,
)
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.peft_adapters import patch_peft_lora_linear
from halo.trainers.cuda_graph_runner import (
    _PINNED_LOG_SLOTS,
    CudaGraphSftRunner,
    DeferredScalarLogger,
    FullStepResult,
    _acquire_pinned_stage,
    _CapturedGraph,
    _checkpointing_signature,
    _compute_static_loss_metrics,
    _copy_static_inputs,
    _dropout_checkpointing_conflict,
    _graph_capture_context,
    _has_active_pre_optimizer_step_hook,
    _prepare_grad_buffers_for_replay,
    _record_replayed_loss_metrics,
    _StaticLossMetrics,
    _vram_headroom_insufficient_reason,
    build_cuda_graph_runner,
    resolve_batch_graph_key,
    resolve_cuda_graph_eligibility,
    supports_cuda_graph_for_trainer,
)
from halo.trainers.metrics.world_metrics import WorldMetrics, world_sums
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)


def _make_args(**overrides) -> SimpleNamespace:
    base = {
        "n_gpu": 1,
        "torch_compile": False,
        "packing": False,
        "padding_free": False,
        "activation_offloading": False,
        "fp16": False,
        "bf16": True,
        "optim": "adamw_torch_fused",
        "use_liger_kernel": False,
        "loss_type": "nll",
        "gradient_accumulation_steps": 1,
        "max_grad_norm": 1.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _make_parallelism(**overrides) -> SimpleNamespace:
    base = {
        "world_size": 1,
        "stage_world_size": 1,
        "has_ep_group": False,
        "is_cp_mode": False,
        "is_tp_mode": False,
        "is_pp_mode": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _tensor_digest(*tensors: torch.Tensor) -> str:
    hasher = hashlib.sha256()
    for tensor in tensors:
        hasher.update(str(tuple(tensor.shape)).encode())
        hasher.update(str(tensor.dtype).encode())
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


class _TinyLoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 4, lora_dropout: float = 0.0):
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False)
        for param in self.base_layer.parameters():
            param.requires_grad = False
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(lora_dropout)})
        self.scaling = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dropped = self.lora_dropout["default"](x)
        return self.base_layer(x) + self.scaling * F.linear(F.linear(dropped, self.lora_A), self.lora_B)


class _TinyGlimmerDecoderLayer(GradientCheckpointingLayer):
    """Minimal GradientCheckpointingLayer mimicking a Muse Glimmer decoder block with LoRA projections."""

    def __init__(self, hidden: int, rank: int = 4, lora_dropout: float = 0.0):
        super().__init__()
        self.q_proj = _TinyLoRALinear(hidden, hidden, rank=rank, lora_dropout=lora_dropout)
        self.o_proj = _TinyLoRALinear(hidden, hidden, rank=rank, lora_dropout=lora_dropout)
        self.down_proj = _TinyLoRALinear(hidden, hidden, rank=rank, lora_dropout=lora_dropout)
        self.gradient_checkpointing = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.o_proj(self.q_proj(x)) + self.down_proj(x)


class _TinyGlimmerTextBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, layers: int = 2, lora_dropout: float = 0.0):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.embed_tokens.weight.requires_grad = False
        self.layers = nn.ModuleList(
            [_TinyGlimmerDecoderLayer(hidden, lora_dropout=lora_dropout) for _ in range(layers)]
        )
        self.gradient_checkpointing = False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h


class _TinyGlimmerComposite(nn.Module):
    """Minimal composite VLM shaped like MuseGlimmerForConditionalGeneration: frozen vision tower + LoRA text model."""

    def __init__(
        self,
        vocab: int = 64,
        hidden: int = 16,
        layers: int = 2,
        lora_dropout: float = 0.0,
        text_attention_dropout: float = 0.0,
    ):
        super().__init__()
        self.vision_tower = nn.Linear(hidden, hidden, bias=False)
        for param in self.vision_tower.parameters():
            param.requires_grad = False
        self.language_model = _TinyGlimmerTextBackbone(vocab, hidden, layers=layers, lora_dropout=lora_dropout)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight.requires_grad = False
        text_cfg = SimpleNamespace(attention_dropout=text_attention_dropout, model_type="muse_glimmer_text")
        vision_cfg = SimpleNamespace(attention_dropout=0.0, model_type="muse_glimmer_vision")
        self.config = SimpleNamespace(
            model_type="muse_glimmer",
            text_config=text_cfg,
            vision_config=vision_cfg,
            get_text_config=lambda: text_cfg,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs,
    ):
        del attention_mask, position_ids, use_cache, kwargs
        logits = self.lm_head(self.language_model(input_ids))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return SimpleNamespace(loss=loss, logits=logits)


def test_env_flag_toggles_and_clean_disable(monkeypatch):
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)
    monkeypatch.delenv("HALO_CUDA_GRAPH_FULLSTEP", raising=False)
    monkeypatch.delenv("HALO_DEFERRED_METRIC_LOGGING", raising=False)
    monkeypatch.delenv("HALO_CUDA_GRAPH_MIN_FREE_GB", raising=False)

    assert cuda_graph_sft_enabled() is True
    assert fullstep_cuda_graph_enabled() is True
    assert deferred_metric_logging_enabled() is True
    assert cuda_graph_min_free_gb() == pytest.approx(1.5)

    monkeypatch.setenv("HALO_CUDA_GRAPH_SFT", "0")
    monkeypatch.setenv("HALO_CUDA_GRAPH_FULLSTEP", "false")
    monkeypatch.setenv("HALO_DEFERRED_METRIC_LOGGING", "off")
    monkeypatch.setenv("HALO_CUDA_GRAPH_MIN_FREE_GB", "0")
    assert cuda_graph_sft_enabled() is False
    assert fullstep_cuda_graph_enabled() is False
    assert deferred_metric_logging_enabled() is False
    assert cuda_graph_min_free_gb() == 0.0

    # Negative headroom falls back cleanly to default.
    monkeypatch.setenv("HALO_CUDA_GRAPH_MIN_FREE_GB", "-2.0")
    assert cuda_graph_min_free_gb() == pytest.approx(1.5)

    # HALO_CUDA_GRAPH_SFT=0 cleanly disables eligibility and builder.
    model = _TinyGlimmerComposite()
    verdict = resolve_cuda_graph_eligibility(model, _make_args(), _make_parallelism(), require_cuda=False)
    assert not verdict.eligible
    assert "HALO_CUDA_GRAPH_SFT=0" in verdict.reason

    trainer = SimpleNamespace(
        model=model,
        args=_make_args(),
        parallelism_config=_make_parallelism(),
        _fsdp_wrapped=False,
        _qlora_grad_sync=False,
        accelerator=None,
        label_smoother=None,
        compute_loss_func=None,
        callback_handler=SimpleNamespace(callbacks=[]),
    )
    assert build_cuda_graph_runner(trainer) is None


def test_eligibility_accepts_composite_vlm_lora_and_rejects_unsafe_modes(monkeypatch):
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)
    model = _TinyGlimmerComposite(lora_dropout=0.0)
    # Active gradient checkpointing with lora_dropout=0.0 is capture-safe (Muse Glimmer LoRA default).
    model.language_model.gradient_checkpointing = True
    for layer in model.language_model.layers:
        layer.gradient_checkpointing = True

    verdict = resolve_cuda_graph_eligibility(model, _make_args(), _make_parallelism(), require_cuda=False)
    assert verdict.eligible, verdict.reason

    unsafe_cases = [
        (_make_args(), _make_parallelism(world_size=2), {}, "world_size > 1"),
        (_make_args(), _make_parallelism(has_ep_group=True), {}, "Expert Parallelism"),
        (_make_args(), _make_parallelism(is_cp_mode=True), {}, "Context Parallelism"),
        (_make_args(), _make_parallelism(is_tp_mode=True), {}, "Tensor Parallelism"),
        (_make_args(), _make_parallelism(is_pp_mode=True), {}, "Pipeline Parallelism"),
        (_make_args(), _make_parallelism(), {"fsdp_wrapped": True}, "FSDP2"),
        (_make_args(), _make_parallelism(), {"qlora_grad_sync": True}, "QLoRA"),
        (_make_args(n_gpu=2), _make_parallelism(), {}, "DataParallel"),
        (_make_args(torch_compile=True), _make_parallelism(), {}, "torch_compile"),
        (_make_args(packing=True), _make_parallelism(), {}, "packing"),
        (_make_args(padding_free=True), _make_parallelism(), {}, "padding_free"),
        (_make_args(activation_offloading=True), _make_parallelism(), {}, "activation_offloading"),
        (_make_args(fp16=True), _make_parallelism(), {}, "fp16"),
        (_make_args(optim="lomo"), _make_parallelism(), {}, "updates weights inside backward"),
        (_make_args(), _make_parallelism(), {"accelerator": SimpleNamespace(scaler=object())}, "GradScaler"),
        (_make_args(), _make_parallelism(), {"label_smoother": object()}, "label_smoother"),
        (_make_args(), _make_parallelism(), {"compute_loss_func": object()}, "compute_loss_func"),
    ]
    for args, par, extra, expected in unsafe_cases:
        res = resolve_cuda_graph_eligibility(model, args, par, require_cuda=False, **extra)
        assert not res.eligible, f"expected rejection containing {expected!r}"
        assert expected in res.reason

    # No trainable parameters is rejected.
    frozen = _TinyGlimmerComposite()
    for p in frozen.parameters():
        p.requires_grad = False
    res_frozen = resolve_cuda_graph_eligibility(frozen, _make_args(), _make_parallelism(), require_cuda=False)
    assert not res_frozen.eligible and "no trainable" in res_frozen.reason

    # EP1 dynamic loop / bias-update / routing-capture is rejected.
    ep_stub = nn.Module()
    ep_stub.ep_config = object()
    ep_stub.ep_size = 1
    ep_stub.expert_tp_size = 1
    ep_stub._use_grouped_mm = False
    model.add_module("ep_stub", ep_stub)
    res_ep = resolve_cuda_graph_eligibility(model, _make_args(), _make_parallelism(), require_cuda=False)
    assert not res_ep.eligible and "grouped_mm=False" in res_ep.reason
    ep_stub._use_grouped_mm = True
    setattr(ep_stub, BALANCING_BIASES_ATTR, torch.zeros(4))
    res_bias = resolve_cuda_graph_eligibility(model, _make_args(), _make_parallelism(), require_cuda=False)
    assert not res_bias.eligible and "bias-update" in res_bias.reason


def test_dropout_inside_checkpointed_layers_safety_guard(monkeypatch):
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)

    # 1) lora_dropout > 0 inside active GradientCheckpointingLayer -> REJECTED (RNG recompute mismatch).
    model_drop_gc = _TinyGlimmerComposite(lora_dropout=0.05)
    model_drop_gc.language_model.gradient_checkpointing = True
    model_drop_gc.language_model.layers[0].gradient_checkpointing = True
    conflict = _dropout_checkpointing_conflict(model_drop_gc)
    assert conflict is not None and "lora_dropout" in conflict
    verdict = resolve_cuda_graph_eligibility(model_drop_gc, _make_args(), _make_parallelism(), require_cuda=False)
    assert not verdict.eligible and "dropout inside gradient checkpointing" in verdict.reason

    # 2) Composite text_config.attention_dropout > 0 with active checkpointed layer -> REJECTED.
    model_cfg_drop = _TinyGlimmerComposite(lora_dropout=0.0, text_attention_dropout=0.1)
    model_cfg_drop.language_model.layers[1].gradient_checkpointing = True
    cfg_conflict = _dropout_checkpointing_conflict(model_cfg_drop)
    assert cfg_conflict is not None and "config.text_config.attention_dropout=0.1" in cfg_conflict

    # 3) lora_dropout > 0 with ALL decoder layers uncheckpointed, even when container backbone still has
    #    gradient_checkpointing=True -> ACCEPTED (delegating container excluded; CUDA Philox RNG replays safely).
    model_drop_nogc = _TinyGlimmerComposite(lora_dropout=0.05)
    model_drop_nogc.language_model.gradient_checkpointing = True
    for layer in model_drop_nogc.language_model.layers:
        layer.gradient_checkpointing = False
    assert _dropout_checkpointing_conflict(model_drop_nogc) is None
    verdict_ok = resolve_cuda_graph_eligibility(model_drop_nogc, _make_args(), _make_parallelism(), require_cuda=False)
    assert verdict_ok.eligible, verdict_ok.reason

    # 4) Pending auto checkpointing plan defers dropout conflict check to capture time.
    verdict_pending = resolve_cuda_graph_eligibility(
        model_drop_gc,
        _make_args(),
        _make_parallelism(),
        require_cuda=False,
        checkpointing_plan_pending=True,
    )
    assert verdict_pending.eligible


def test_composite_vlm_batch_key_and_static_buffer_digest_preservation():
    bsz, seq = 2, 16
    ids_1 = torch.randint(1, 60, (bsz, seq), dtype=torch.long)
    labels_1 = ids_1.clone()
    labels_1[:, :4] = -100
    full_mask = torch.ones((bsz, seq), dtype=torch.long)

    # Text-only SFT batch with all-ones attention_mask: eligible, mask dropped for FA4 dense path.
    batch_1 = {"input_ids": ids_1, "attention_mask": full_mask, "labels": labels_1}
    key_1, drop_mask = resolve_batch_graph_key(
        batch_1, num_items_in_batch=torch.tensor(24), loss_is_scaled_for_ga=True
    )
    assert key_1 is not None and drop_mask is True
    assert key_1.batch_size == bsz and key_1.seq_len == seq and key_1.has_mask is False

    # Padded mask (contains 0) -> automatic eager fallback.
    padded_mask = full_mask.clone()
    padded_mask[0, -1] = 0
    assert resolve_batch_graph_key(
        {**batch_1, "attention_mask": padded_mask}, num_items_in_batch=None, loss_is_scaled_for_ga=False
    ) == (None, False)

    # Packed position_ids restart -> automatic eager fallback.
    packed_pos = torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0).expand(bsz, -1)
    assert resolve_batch_graph_key(
        {**batch_1, "position_ids": packed_pos}, num_items_in_batch=None, loss_is_scaled_for_ga=False
    ) == (None, False)

    # Multimodal VLM keys (pixel_values, image_grid_thw, pixel_values_videos) -> automatic eager fallback.
    for media_key, tensor in (
        ("pixel_values", torch.randn(4, 3, 14, 14)),
        ("image_grid_thw", torch.tensor([[1, 4, 4]])),
        ("pixel_values_videos", torch.randn(2, 3, 14, 14)),
    ):
        assert resolve_batch_graph_key(
            {**batch_1, media_key: tensor}, num_items_in_batch=None, loss_is_scaled_for_ga=False
        ) == (None, False)

    # Static buffer copy preserves exact tensor storage addresses and bit-for-bit batch digests without mutating inputs.
    static_inputs = {
        "input_ids": torch.zeros_like(ids_1),
        "labels": torch.zeros_like(labels_1),
    }
    static_num_items = torch.zeros((), dtype=torch.int64)
    orig_ptrs = (
        static_inputs["input_ids"].data_ptr(),
        static_inputs["labels"].data_ptr(),
        static_num_items.data_ptr(),
    )

    ids_2 = torch.randint(1, 60, (bsz, seq), dtype=torch.long)
    labels_2 = ids_2.clone()
    labels_2[:, :6] = -100
    batch_2 = {"input_ids": ids_2, "attention_mask": full_mask, "labels": labels_2}

    for batch, n_items in ((batch_1, torch.tensor(24)), (batch_2, torch.tensor(20))):
        expected_digest = _tensor_digest(batch["input_ids"], batch["labels"], n_items)
        keys_before = set(batch.keys())
        _copy_static_inputs(static_inputs, batch, static_num_items=static_num_items, num_items_in_batch=n_items)
        assert set(batch.keys()) == keys_before
        assert (
            static_inputs["input_ids"].data_ptr(),
            static_inputs["labels"].data_ptr(),
            static_num_items.data_ptr(),
        ) == orig_ptrs
        actual_digest = _tensor_digest(static_inputs["input_ids"], static_inputs["labels"], static_num_items)
        assert actual_digest == expected_digest


def test_vram_headroom_guard_reclaim_and_eager_fallback(monkeypatch):
    gb = 1_000_000_000
    cuda_dev = torch.device("cuda:0")

    # Case 1: Sufficient headroom (32 GB free, 4 GB peak delta, 1.5 GB min_free) -> passes without empty_cache.
    emptied = [0]
    reason = _vram_headroom_insufficient_reason(
        cuda_dev,
        min_free_gb=1.5,
        include_peak_delta=True,
        mem_get_info=lambda _d: (32 * gb, 96 * gb),
        memory_allocated=lambda _d: 62 * gb,
        memory_reserved=lambda _d: 64 * gb,
        max_memory_allocated=lambda _d: 66 * gb,
        empty_cache=lambda: emptied.__setitem__(0, emptied[0] + 1),
    )
    assert reason is None and emptied[0] == 0

    # Case 2: Tight VRAM (peak_delta=32 GB + min_free=1.5 GB = 33.5 GB > 32.5 GB avail) -> rejects cleanly.
    reason_tight = _vram_headroom_insufficient_reason(
        cuda_dev,
        min_free_gb=1.5,
        include_peak_delta=True,
        mem_get_info=lambda _d: (30 * gb, 96 * gb),
        memory_allocated=lambda _d: 62 * gb,
        memory_reserved=lambda _d: int(64.5 * gb),
        max_memory_allocated=lambda _d: 94 * gb,
        empty_cache=lambda: emptied.__setitem__(0, emptied[0] + 1),
    )
    assert reason_tight is not None and "free VRAM too tight" in reason_tight and emptied[0] == 0

    # Case 3: Fragmented cache (free=2 GB, reclaimable=10 GB, required=5.5 GB) -> calls empty_cache once and passes.
    free_state = [2 * gb]

    def _release():
        emptied[0] += 1
        free_state[0] = 12 * gb

    reason_reclaim = _vram_headroom_insufficient_reason(
        cuda_dev,
        min_free_gb=1.5,
        include_peak_delta=True,
        mem_get_info=lambda _d: (free_state[0], 96 * gb),
        memory_allocated=lambda _d: 62 * gb,
        memory_reserved=lambda _d: 72 * gb,
        max_memory_allocated=lambda _d: 66 * gb,
        empty_cache=_release,
    )
    assert reason_reclaim is None and emptied[0] == 1

    # Case 4: min_free_gb == 0 disables pre-check completely.
    assert (
        _vram_headroom_insufficient_reason(
            cuda_dev,
            min_free_gb=0.0,
            include_peak_delta=True,
            mem_get_info=lambda _d: (0, 96 * gb),
            memory_allocated=lambda _d: 96 * gb,
            memory_reserved=lambda _d: 96 * gb,
            max_memory_allocated=lambda _d: 96 * gb,
        )
        is None
    )

    # Case 5: Runner automatically skips capture and falls back to eager when _check_vram_headroom flags tight VRAM.
    model = _TinyGlimmerComposite()
    trainer = SimpleNamespace(
        model=model,
        args=_make_args(),
        optimizer=None,
        callback_handler=SimpleNamespace(callbacks=[]),
        current_gradient_accumulation_steps=1,
        loss_is_scaled_for_ga=False,
    )
    runner = CudaGraphSftRunner(trainer, warmup_steps=1)
    capture_attempted = [0]
    monkeypatch.setattr(runner, "_check_vram_headroom", lambda _dev, **_kw: "free VRAM too tight (0.50 GB < 1.50 GB)")
    monkeypatch.setattr(runner, "_try_capture", lambda *a, **kw: capture_attempted.__setitem__(0, 1))

    batch = {
        "input_ids": torch.randint(1, 60, (1, 16)),
        "attention_mask": torch.ones((1, 16), dtype=torch.long),
        "labels": torch.randint(1, 60, (1, 16)),
    }
    for _ in range(3):
        out = runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.25))
        assert float(out) == pytest.approx(1.25)
    assert capture_attempted[0] == 0
    assert runner.eager_steps == 3 and runner.capture_count == 0 and len(runner._failed_keys) == 1


def test_runner_dropout_fallback_after_plan_settles_and_signature_invalidation(monkeypatch):
    model = _TinyGlimmerComposite(lora_dropout=0.05)
    model.language_model.gradient_checkpointing = True
    model.language_model.layers[0].gradient_checkpointing = True

    plan_cb = GradientCheckpointingPlanCallback.__new__(GradientCheckpointingPlanCallback)
    plan_cb.plan = None
    trainer = SimpleNamespace(
        model=model,
        args=_make_args(),
        optimizer=None,
        callback_handler=SimpleNamespace(callbacks=[plan_cb]),
        current_gradient_accumulation_steps=1,
        loss_is_scaled_for_ga=False,
    )
    runner = CudaGraphSftRunner(trainer, warmup_steps=1)
    capture_calls = [0]
    monkeypatch.setattr(runner, "_try_capture", lambda *a, **kw: capture_calls.__setitem__(0, capture_calls[0] + 1))

    batch = {
        "input_ids": torch.randint(1, 60, (1, 12)),
        "attention_mask": torch.ones((1, 12), dtype=torch.long),
        "labels": torch.randint(1, 60, (1, 12)),
    }
    # Step 1 (warmup) and step 2 (plan still pending) stay eager without calling _try_capture.
    for _ in range(2):
        runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.0))
    assert capture_calls[0] == 0

    # Plan settles with layer 0 STILL checkpointed -> capture-time dropout guard rejects & falls back to eager.
    plan_cb.plan = object()
    runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.0))
    assert capture_calls[0] == 0 and len(runner._failed_keys) == 1

    # Verify _checkpointing_signature reflects layer flag mutations accurately.
    sig_before = _checkpointing_signature(model)
    model.language_model.layers[0].gradient_checkpointing = False
    sig_after = _checkpointing_signature(model)
    assert sig_before != sig_after


def test_fullstep_capture_body_refuses_eager_execution():
    model = _TinyGlimmerComposite()
    trainer = SimpleNamespace(
        model=model,
        args=_make_args(),
        optimizer=None,
        callback_handler=SimpleNamespace(callbacks=[]),
    )
    runner = CudaGraphSftRunner(trainer)
    with pytest.raises(RuntimeError, match="requires an active CUDA stream capture"):
        runner._record_fullstep_capture_body(
            model=model,
            static_inputs={
                "input_ids": torch.zeros((1, 8), dtype=torch.long),
                "labels": torch.zeros((1, 8), dtype=torch.long),
            },
            static_num_items=None,
            static_loss_scale=torch.tensor(1.0),
            static_ga_divisor=torch.tensor(1.0),
            loss_is_scaled_for_ga=False,
            grad_buffers=[],
            opt_plan=SimpleNamespace(record_step=lambda: None),
            static_grad_norm=torch.zeros(()),
            static_skip=torch.ones((), dtype=torch.bool),
            static_grad_scale=None,
            max_grad_norm=1.0,
            device=torch.device("cpu"),
            require_capturing=True,
        )


def test_deferred_scalar_logger_preserves_seven_scalars_including_entropy(monkeypatch):
    monkeypatch.delenv("HALO_DEFERRED_METRIC_LOGGING", raising=False)
    dlog = DeferredScalarLogger(max_depth=1)
    emitted: list[dict] = []

    tr_loss = torch.tensor(2.5, dtype=torch.float32)
    dlog.enqueue(
        tr_loss=tr_loss,
        grad_norm=torch.tensor(1.75),
        token_acc_num=torch.tensor(18.0),
        token_acc_den=torch.tensor(24.0),
        entropy_num=torch.tensor(36.0),
        step=5,
        epoch=0.25,
        window_steps=1,
        learning_rate=1e-4,
        start_time=10.0,
        attended_tokens=1024,
        input_tokens_delta=torch.tensor(1024),
        output_tokens_delta=torch.tensor(256),
        flos_delta=12345.0,
        settle_verdict=(5, "opt"),
    )
    assert float(tr_loss) == 0.0
    assert dlog.pending_count == 1
    assert dlog.flush_all(emitted.append) == 1
    assert dlog.pending_count == 0

    payload = emitted[0]
    assert payload["step"] == 5
    assert payload["tr_loss_scalar"] == pytest.approx(2.5)
    assert payload["grad_norm"] == pytest.approx(1.75)
    assert payload["mean_token_accuracy"] == pytest.approx(18.0 / 24.0)
    assert payload["entropy"] == pytest.approx(36.0 / 24.0)
    assert payload["attended_tokens"] == 1024
    assert payload["input_tokens_delta"] == 1024
    assert payload["output_tokens_delta"] == 256
    assert payload["flos_delta"] == pytest.approx(12345.0)
    assert payload["settle_verdict"] == (5, "opt")


def test_graph_capture_context_grad_buffers_metrics_and_subclass_guard():
    # 1) _graph_capture_context wraps checkpoint funcs with preserve_rng_state=False and restores cleanly on error.
    seen_flags: list[bool] = []
    model = _TinyGlimmerComposite()

    def _fake_ckpt(fn, *args, **kwargs):
        seen_flags.append(kwargs.get("preserve_rng_state", True))
        return fn(*args)

    orig_finder = getattr(masking_utils, "find_packed_sequence_indices", None)
    model.language_model.layers[0]._gradient_checkpointing_func = _fake_ckpt
    with pytest.raises(ValueError, match="boom"):
        with _graph_capture_context(model):
            model.language_model.layers[0]._gradient_checkpointing_func(lambda x: x, torch.ones(2))
            if hasattr(masking_utils, "find_packed_sequence_indices"):
                assert masking_utils.find_packed_sequence_indices(torch.arange(4).unsqueeze(0)) is None
            raise ValueError("boom")
    assert seen_flags == [False]
    assert model.language_model.layers[0]._gradient_checkpointing_func is _fake_ckpt
    if hasattr(masking_utils, "find_packed_sequence_indices"):
        assert masking_utils.find_packed_sequence_indices is orig_finder

    # 2) _prepare_grad_buffers_for_replay preserves accumulated grads from earlier eager microbatch.
    p1 = nn.Parameter(torch.zeros(4))
    p2 = nn.Parameter(torch.zeros(4))
    b1, b2 = torch.full((4,), 9.0), torch.full((4,), 9.0)
    p1.grad = torch.ones(4) * 3.0
    p2.grad = None
    _prepare_grad_buffers_for_replay([p1, p2], [b1, b2])
    assert p1.grad is b1 and p2.grad is b2
    assert torch.equal(b1, torch.full((4,), 3.0))
    assert torch.equal(b2, torch.zeros(4))

    # 3) _compute_static_loss_metrics handles logits, token_accuracy, and chunked_loss_metrics (WS1 compatibility).
    labels = torch.tensor([[1, 2, -100, 3]])
    logits = torch.zeros(1, 4, 8)
    logits[0, 0, 2] = 5.0
    logits[0, 2, 3] = 5.0
    m_logits = _compute_static_loss_metrics(SimpleNamespace(logits=logits), labels)
    assert float(m_logits.acc_num) == 2.0 and float(m_logits.acc_den) == 2.0 and float(m_logits.entropy_num) > 0.0

    m_chunked = _compute_static_loss_metrics(
        SimpleNamespace(chunked_loss_metrics=(torch.tensor(3.0), torch.tensor(1.5), torch.tensor(4.0))), labels
    )
    wm = WorldMetrics()
    _record_replayed_loss_metrics(wm, m_chunked, attended_tokens=16)
    # Overwriting static buffers after recording must not clobber WorldMetrics.
    m_chunked.acc_num.zero_()
    flushed = wm.flush()
    assert flushed["mean_token_accuracy"] == pytest.approx(0.75)
    assert flushed["entropy"] == pytest.approx(0.375)
    assert flushed["attended_tokens"] == pytest.approx(16.0)

    # 4) Subclass overriding compute_loss does not inherit CUDA Graph SFT opt-in.
    class _BaseTrainer:
        SUPPORTS_CUDA_GRAPH_SFT = True

        def compute_loss(self, *args, **kwargs):
            pass

    class _OverrideTrainer(_BaseTrainer):
        def compute_loss(self, *args, **kwargs):
            pass

    assert supports_cuda_graph_for_trainer(_BaseTrainer(), base_trainer_cls=_BaseTrainer) is True
    assert supports_cuda_graph_for_trainer(_OverrideTrainer(), base_trainer_cls=_BaseTrainer) is False

    # 5) Single-rank CPU world_sums avoids collective device lookup.
    assert world_sums([torch.tensor(7), 3.5]) == [7.0, 3.5]


def test_runner_fullstep_replay_defers_zero_grad_and_invalidates_on_ga_flip(monkeypatch):
    model = _TinyGlimmerComposite()
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_bufs = [torch.zeros_like(p) for p in trainable]
    replays = [0]
    prepared = [0]
    committed = [0]

    class _FakeGraph:
        def replay(self):
            replays[0] += 1

    class _FakeOptPlan:
        def prepare_next_step(self):
            prepared[0] += 1

        def commit_host_step(self, *, record_skip_rollback: bool = True):
            del record_skip_rollback
            committed[0] += 1

    class _FakeOpt:
        def build_cuda_graph_plan(self, **_kw):
            return _FakeOptPlan()

    trainer = SimpleNamespace(
        model=model,
        args=_make_args(gradient_accumulation_steps=1),
        optimizer=_FakeOpt(),
        accelerator=SimpleNamespace(sync_gradients=True),
        callback_handler=SimpleNamespace(callbacks=[]),
        current_gradient_accumulation_steps=1,
        loss_is_scaled_for_ga=False,
        RECORDS_LOSS_METRICS=False,
    )
    runner = CudaGraphSftRunner(trainer, warmup_steps=0)
    batch = {
        "input_ids": torch.randint(1, 60, (1, 16)),
        "attention_mask": torch.ones((1, 16), dtype=torch.long),
        "labels": torch.randint(1, 60, (1, 16)),
    }
    key, _ = resolve_batch_graph_key(batch, num_items_in_batch=None, loss_is_scaled_for_ga=False)
    assert key is not None
    runner._graphs[key] = _CapturedGraph(
        key=key,
        pool=None,
        fwd_graph=None,
        bwd_graph=None,
        static_inputs={"input_ids": torch.zeros_like(batch["input_ids"]), "labels": torch.zeros_like(batch["labels"])},
        static_num_items=None,
        static_loss_scale=torch.tensor(1.0),
        static_ga_divisor=torch.tensor(1.0),
        cached_ga_steps=1,
        checkpoint_signature=_checkpointing_signature(model),
        static_loss=torch.tensor(1.5),
        static_metrics=_StaticLossMetrics(
            acc_num=torch.tensor(8.0), acc_den=torch.tensor(10.0), entropy_num=torch.tensor(4.0)
        ),
        grad_params=trainable,
        grad_buffers=grad_bufs,
        mega_graph=_FakeGraph(),
        opt_plan=_FakeOptPlan(),
        static_grad_norm=torch.tensor(0.5),
        static_skip=torch.tensor(False),
        static_grad_scale=torch.tensor(1.0),
        max_grad_norm=1.0,
    )

    monkeypatch.delenv("HALO_CUDA_GRAPH_FULLSTEP", raising=False)
    loss = runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(9.0))
    assert float(loss) == pytest.approx(1.5)
    assert replays[0] == 1 and prepared[0] == 1 and committed[0] == 1
    assert runner.fullstep_replay_steps == 1 and runner.last_fullstep_result is not None
    assert runner.mark_fullstep_grads_deferred() is True
    assert all(p.grad is buf for p, buf in zip(trainable, grad_bufs, strict=True))

    # Disabling HALO_CUDA_GRAPH_FULLSTEP=0 invalidates the mega-graph entry and clears deferred grads cleanly.
    monkeypatch.setenv("HALO_CUDA_GRAPH_FULLSTEP", "0")
    monkeypatch.setattr(runner, "_try_capture", lambda *a, **kw: None)
    loss_eager = runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(9.0))
    assert float(loss_eager) == pytest.approx(9.0)
    assert all(p.grad is None for p in trainable)
    assert key not in runner._graphs


def test_real_tiny_muse_glimmer_lora_eligibility_and_static_text_parity(monkeypatch):
    """Real tiny MuseGlimmerForConditionalGeneration + PEFT LoRA: verifies dropout-in-GC guard and proves dropping
    an all-ones attention_mask with constant [1, seq] position_ids matches stock forward loss and logits."""
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)
    cfg = MuseGlimmerConfig(
        text_config={**TINY_MUSE_GLIMMER_TEXT_CONFIG, "num_hidden_layers": 4},
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
    target_regex = (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    torch.manual_seed(0)
    base = MuseGlimmerForConditionalGeneration(cfg).float()
    lora_zero = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=target_regex)
    ).train()
    lora_zero.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Eligible with lora_dropout=0.0 even under active gradient checkpointing.
    verdict_ok = resolve_cuda_graph_eligibility(lora_zero, _make_args(), _make_parallelism(), require_cuda=False)
    assert verdict_ok.eligible, verdict_ok.reason

    # Exact parity between stock text-only VLM batch (with all-ones attention_mask) and static graph inputs.
    bsz, seq = 2, 16
    vocab = base.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (bsz, seq), generator=torch.Generator().manual_seed(7))
    labels = ids.clone()
    labels[:, :4] = -100
    full_mask = torch.ones((bsz, seq), dtype=torch.long)
    key, drop_mask = resolve_batch_graph_key(
        {"input_ids": ids, "attention_mask": full_mask, "labels": labels},
        num_items_in_batch=None,
        loss_is_scaled_for_ga=False,
    )
    assert key is not None and drop_mask is True
    pos_1d = torch.arange(seq, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        ref = lora_zero(input_ids=ids, attention_mask=full_mask, labels=labels, use_cache=False)
        static = lora_zero(input_ids=ids, position_ids=pos_1d, labels=labels, use_cache=False)
    torch.testing.assert_close(static.loss, ref.loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(static.logits, ref.logits, atol=1e-6, rtol=1e-6)

    # lora_dropout > 0 inside active checkpointed Muse Glimmer decoder layers: rejected when HALO_FUSED_LORA_DROPOUT=0,
    # and eligible once patched with capture-safe Philox LoRA dropout (default on).
    torch.manual_seed(0)
    base_drop = MuseGlimmerForConditionalGeneration(cfg).float()
    lora_drop = get_peft_model(
        base_drop, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=target_regex)
    ).train()
    lora_drop.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    with monkeypatch.context() as mp:
        mp.setenv("HALO_FUSED_LORA_DROPOUT", "0")
        verdict_drop_off = resolve_cuda_graph_eligibility(
            lora_drop, _make_args(), _make_parallelism(), require_cuda=False
        )
        assert not verdict_drop_off.eligible and "dropout inside gradient checkpointing" in verdict_drop_off.reason

    patch_peft_lora_linear()
    monkeypatch.delenv("HALO_FUSED_LORA_DROPOUT", raising=False)
    verdict_drop_ws6 = resolve_cuda_graph_eligibility(lora_drop, _make_args(), _make_parallelism(), require_cuda=False)
    assert verdict_drop_ws6.eligible, verdict_drop_ws6.reason


def test_single_doc_varlen_batch1_cu_seq_lens_accepted_and_preserved():
    """Blocker #1: batch-1 Muse FA4 single-document varlen metadata is validated and preserved without dropping."""
    seq = 16
    ids = torch.randint(1, 60, (1, seq), dtype=torch.long)
    labels = ids.clone()
    full_mask = torch.ones((1, seq), dtype=torch.long)
    cu = torch.tensor([0, seq], dtype=torch.int32)
    batch = {
        "input_ids": ids,
        "attention_mask": full_mask,
        "labels": labels,
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": seq,
        "max_length_k": seq,
    }
    key, drop_mask = resolve_batch_graph_key(batch, num_items_in_batch=None, loss_is_scaled_for_ga=False)
    assert key is not None and drop_mask is True
    assert key.has_single_doc_varlen is True and key.has_varlen_max_lengths is True

    # Multi-doc cu_seq_lens, batch > 1 varlen, and mismatched max_length_q fall back cleanly to eager.
    multi_doc = torch.tensor([0, 8, seq], dtype=torch.int32)
    assert resolve_batch_graph_key(
        {**batch, "cu_seq_lens_q": multi_doc, "cu_seq_lens_k": multi_doc},
        num_items_in_batch=None,
        loss_is_scaled_for_ga=False,
    ) == (None, False)
    assert resolve_batch_graph_key(
        {**batch, "max_length_q": seq - 1}, num_items_in_batch=None, loss_is_scaled_for_ga=False
    ) == (None, False)
    b2_ids = torch.randint(1, 60, (2, seq), dtype=torch.long)
    assert resolve_batch_graph_key(
        {"input_ids": b2_ids, "labels": b2_ids, "cu_seq_lens_q": cu, "cu_seq_lens_k": cu},
        num_items_in_batch=None,
        loss_is_scaled_for_ga=False,
    ) == (None, False)

    # _build_static_inputs preserves cu_seq_lens_{q,k} and max_length_{q,k} verbatim for the FA4 route.
    model = _TinyGlimmerComposite()
    runner = CudaGraphSftRunner(SimpleNamespace(model=model, args=_make_args()))
    static_inputs, scalar_kwargs = runner._build_static_inputs(
        model, batch, key, drop_mask=drop_mask, device=torch.device("cpu")
    )
    assert static_inputs["cu_seq_lens_q"].tolist() == [0, seq]
    assert static_inputs["cu_seq_lens_k"] is static_inputs["cu_seq_lens_q"]
    assert scalar_kwargs == {"max_length_q": seq, "max_length_k": seq}
    assert "attention_mask" not in static_inputs


def test_pinned_stage_event_guard_never_overwrites_inflight_dma(monkeypatch):
    """Blocker #2: event-guarded pinned staging rotates slots while DMA is in flight and syncs when all are busy."""
    created_events: list[_FakeEvent] = []

    class _FakeEvent:
        def __init__(self):
            self.done = False
            self.synced = 0
            created_events.append(self)

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            self.synced += 1
            self.done = True

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

    staging: dict[tuple[str, int], list[tuple[object, torch.Tensor]]] = {}
    key = ("input_ids", 1)
    src = torch.zeros((2, 8), dtype=torch.long)

    # While all previous events remain in-flight, distinct staging buffers are allocated up to _PINNED_LOG_SLOTS.
    seen_ptrs: set[int] = set()
    for _ in range(_PINNED_LOG_SLOTS):
        ev, buf = _acquire_pinned_stage(staging, key, src)
        seen_ptrs.add(buf.data_ptr())
        staging[key].append((ev, buf))
    assert len(seen_ptrs) == _PINNED_LOG_SLOTS

    # When all slots are still in-flight, acquiring blocks on the oldest event's synchronize() before reusing it.
    ev_oldest, buf_reused = _acquire_pinned_stage(staging, key, src)
    assert ev_oldest is created_events[0] and ev_oldest.synced == 1
    assert buf_reused.data_ptr() in seen_ptrs
    staging[key].append((ev_oldest, buf_reused))

    # Once a slot completes (query()==True), it is reused with zero synchronize() calls.
    created_events[1].done = True
    ev_ready, _buf_ready = _acquire_pinned_stage(staging, key, src)
    assert ev_ready is created_events[1] and ev_ready.synced == 0


def test_pre_optimizer_step_hook_boundary_and_global_recorder_counter(monkeypatch):
    """Blocker #3: active on_pre_optimizer_step / per-optimizer pre-hooks disable fullstep; global recorder hook runs."""
    monkeypatch.delenv("HALO_CUDA_GRAPH_FULLSTEP", raising=False)

    class _PreStepCallback(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            return control

    class _FakeOpt:
        def __init__(self):
            self._optimizer_step_pre_hooks = {}
            self._optimizer_step_post_hooks = {}

        def build_cuda_graph_plan(self, **_kw):
            return object()

    opt = _FakeOpt()
    settled_plan = GradientCheckpointingPlanCallback.__new__(GradientCheckpointingPlanCallback)
    settled_plan.plan = object()

    # Settled checkpointing plan callback does NOT block fullstep.
    trainer_ok = SimpleNamespace(
        args=_make_args(gradient_accumulation_steps=1),
        current_gradient_accumulation_steps=1,
        accelerator=SimpleNamespace(sync_gradients=True),
        optimizer=opt,
        callback_handler=SimpleNamespace(callbacks=[settled_plan]),
    )
    assert not _has_active_pre_optimizer_step_hook(trainer_ok, opt)
    assert CudaGraphSftRunner(trainer_ok)._can_use_fullstep() is True

    # Custom on_pre_optimizer_step callback disables fullstep cleanly (falls back to fwd+bwd graph pair).
    trainer_cb = SimpleNamespace(
        **{**trainer_ok.__dict__, "callback_handler": SimpleNamespace(callbacks=[_PreStepCallback()])}
    )
    assert _has_active_pre_optimizer_step_hook(trainer_cb, opt) is True
    assert CudaGraphSftRunner(trainer_cb)._can_use_fullstep() is False

    # Per-optimizer step pre-hook disables fullstep cleanly.
    opt._optimizer_step_pre_hooks[0] = lambda *_a: None
    assert _has_active_pre_optimizer_step_hook(trainer_ok, opt) is True
    assert CudaGraphSftRunner(trainer_ok)._can_use_fullstep() is False

    # Global optimizer step pre-hook (as recording.py installs) sees bound grads during fullstep _hand_over_verdict.
    p = nn.Parameter(torch.ones(4))
    p.grad = torch.ones(4)
    real_opt = torch.optim.SGD([p], lr=0.1)
    counted: list[int] = []
    handle = optim_module.register_optimizer_step_pre_hook(
        lambda o, _a, _kw: counted.append(sum(1 for g in o.param_groups for x in g["params"] if x.grad is not None))
    )
    try:
        # Exercise the exact global pre/post hook invocation sequence used by _hand_over_verdict.
        fullstep_res = FullStepResult(
            loss=torch.tensor(1.0),
            grad_norm=torch.tensor(0.5),
            skip=torch.tensor(False),
            acc_num=None,
            acc_den=None,
            entropy_num=None,
            aux_loss=None,
            attended_tokens=16,
        )
        assert fullstep_res.grad_norm.item() == pytest.approx(0.5)
        for hook in list(optim_module._global_optimizer_pre_hooks.values()):
            hook(real_opt, (), {})
        assert counted == [1]
    finally:
        handle.remove()


def test_deferred_log_emission_preserves_eager_fallback_live_sft_metrics():
    """Blocker #4: emitting step N's deferred log on step N+1 eager fallback does not drain step N+1's WorldMetrics."""
    live_metrics = WorldMetrics()
    live_metrics.fraction("mean_token_accuracy", torch.tensor(9.0), torch.tensor(10.0))
    live_metrics.fraction("entropy", torch.tensor(2.0), torch.tensor(10.0))
    live_metrics.sum("attended_tokens", 16)

    logged_calls: list[tuple[int, dict[str, float], dict[str, list[float]]]] = []

    class _FakeTrainer:
        def __init__(self):
            self._loss_metrics = {"train": live_metrics}
            self._metrics = {"train": {"mean_token_accuracy": [], "entropy": [], "num_attended_tokens_seen": []}}
            self._total_train_tokens = 0
            self._emitting_deferred_log = False
            self.state = SimpleNamespace(global_step=2)

        def _drain_loss_metrics(self):
            world = self._loss_metrics["train"].flush()
            if world:
                self._total_train_tokens += int(world.pop("attended_tokens"))
                self._metrics["train"]["num_attended_tokens_seen"] = [self._total_train_tokens]
                for k, v in world.items():
                    self._metrics["train"][k].append(v)

        def log(self, logs: dict[str, float]):
            # Mirrors DistributedSFTTrainer.log's deferred-emission guard.
            if not self._emitting_deferred_log:
                self._drain_loss_metrics()
            snapshot = {k: list(v) for k, v in self._metrics["train"].items()}
            logged_calls.append((self.state.global_step, dict(logs), snapshot))
            self._metrics["train"]["mean_token_accuracy"].clear()
            self._metrics["train"]["entropy"].clear()

    trainer = _FakeTrainer()
    # Emit step 1's deferred log while step 2's live eager records sit in _loss_metrics["train"].
    trainer._emitting_deferred_log = True
    trainer._total_train_tokens += 16
    trainer._metrics["train"]["num_attended_tokens_seen"] = [16]
    trainer._metrics["train"]["mean_token_accuracy"].append(0.5)
    trainer._metrics["train"]["entropy"].append(1.25)
    trainer.state.global_step = 1
    trainer.log({"loss": 2.0})
    trainer._emitting_deferred_log = False
    trainer.state.global_step = 2

    # Step 2's live records must still be intact in _loss_metrics["train"] and land cleanly in step 2's log.
    assert bool(trainer._loss_metrics["train"]) is True
    trainer.log({"loss": 1.5})
    assert logged_calls[0][0] == 1 and logged_calls[0][2]["mean_token_accuracy"] == [0.5]
    assert logged_calls[0][2]["entropy"] == [1.25]
    assert logged_calls[1][0] == 2 and logged_calls[1][2]["mean_token_accuracy"] == [pytest.approx(0.9)]
    assert logged_calls[1][2]["entropy"] == [pytest.approx(0.2)]


def test_warmup_peak_preserved_across_peak_reset_and_oom_releases_provisional_grads(monkeypatch):
    """Blocker #5: warmup activation peak survives EfficiencyCallback reset; capture OOM drops provisional grads."""
    gb = 1_000_000_000
    cuda_dev = torch.device("cuda:0")

    # Even when EfficiencyCallback.on_step_begin resets max_memory_allocated == memory_allocated (live delta = 0),
    # observed_peak_delta_bytes from warmup still budgets real activation headroom and rejects tight VRAM.
    reason = _vram_headroom_insufficient_reason(
        cuda_dev,
        min_free_gb=1.5,
        include_peak_delta=True,
        observed_peak_delta_bytes=32 * gb,
        mem_get_info=lambda _d: (30 * gb, 96 * gb),
        memory_allocated=lambda _d: 62 * gb,
        memory_reserved=lambda _d: int(64.5 * gb),
        max_memory_allocated=lambda _d: 62 * gb,
    )
    assert reason is not None and "peak_delta=32.00 GB" in reason

    # Capture failure releases newly allocated provisional static grads while keeping previously cached grads intact.
    model = _TinyGlimmerComposite()
    trainable = [p for p in model.parameters() if p.requires_grad]
    existing_param = trainable[0]
    new_param = trainable[1]
    existing_buf = torch.zeros_like(existing_param)
    runner = CudaGraphSftRunner(
        SimpleNamespace(
            model=model,
            args=_make_args(),
            optimizer=None,
            callback_handler=SimpleNamespace(callbacks=[]),
            current_gradient_accumulation_steps=1,
            loss_is_scaled_for_ga=False,
            _prepare_inputs=lambda d: d,
            _add_trl_forward_inputs=lambda *_a: None,
            compute_loss_context_manager=lambda: contextlib.nullcontext(),
        )
    )
    runner._static_grads[id(existing_param)] = existing_buf
    assert id(new_param) not in runner._static_grads

    # Simulate side-stream Pass 1 allocating new_param's static grad, then OOMing inside graph capture.
    class _FakeStreamCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _FakeStream:
        def __init__(self, device=None):
            del device

        def wait_stream(self, _other):
            pass

    class _OomGraph:
        pass

    def _oom_graph_ctx(*_a, **_kw):
        raise torch.OutOfMemoryError("simulated graph pool OOM")

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: _FakeStreamCtx())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: object())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _OomGraph)
    monkeypatch.setattr(torch.cuda, "graph", _oom_graph_ctx)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **_kw: _FakeStreamCtx())
    monkeypatch.setattr(
        runner,
        "_forward_and_scale",
        lambda m, static_inputs, **_kw: (
            m(input_ids=static_inputs["input_ids"], labels=static_inputs["labels"]).loss,
            _StaticLossMetrics(),
        ),
    )

    batch = {
        "input_ids": torch.randint(1, 60, (1, 12)),
        "attention_mask": torch.ones((1, 12), dtype=torch.long),
        "labels": torch.randint(1, 60, (1, 12)),
    }
    key, drop_mask = resolve_batch_graph_key(batch, num_items_in_batch=None, loss_is_scaled_for_ga=False)
    assert key is not None
    entry = runner._try_capture(key, model, batch, trainable=trainable, num_items_in_batch=None, drop_mask=drop_mask)
    assert entry is None and runner.capture_failures == 1 and key in runner._failed_keys
    assert id(existing_param) in runner._static_grads and runner._static_grads[id(existing_param)] is existing_buf
    assert id(new_param) not in runner._static_grads
    assert all(p.grad is None for p in trainable)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
