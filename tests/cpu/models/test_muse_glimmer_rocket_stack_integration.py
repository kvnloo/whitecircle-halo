"""Integration tests verifying WS1 (chunked CE + vision offload), WS2 (fused pointwise), WS3 (SM120 dense LoRA),
WS4 (selective GC + COAT FP8 actcomp), and WS5 (static CUDA Graph runner) compose cleanly on Muse Glimmer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

import halo.kernels.fused_lora as fused_lora_mod
import halo.kernels.sm120_dense_lowp as lowp_mod
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
)
from halo.kernels.coat_actcomp import CoatActCompStats, coat_actcomp_context
from halo.kernels.fused_lora import discover_sm120_dense_lora_modules, fused_lora_linear
from halo.kernels.sm120_dense_lowp import (
    _get_sr_seed_counter,
    _SM120FrozenLinearFunction,
    _sr_seed_counters,
    preserve_sm120_sr_seed_counter,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing_plan import (
    PlanContext,
    apply_invocation_plan,
    resolve_invocation_plan,
    resolve_layer_passes,
)
from halo.models.introspection.module_tree import media_module_names
from halo.models.peft_adapters import patch_peft_lora_linear
from halo.models.upstream.muse_glimmer import (
    install_frozen_vision_residency,
    install_muse_chunked_loss,
    static_muse_chunked_loss,
)
from halo.trainers.cuda_graph_runner import (
    CudaGraphSftRunner,
    _active_checkpoint_modules,
    _CapturedGraph,
    _checkpointing_plan_pending,
    _checkpointing_signature,
    _dropout_checkpointing_conflict,
    _graph_capture_context,
    _has_active_pre_optimizer_step_hook,
    _StaticLossMetrics,
    resolve_cuda_graph_eligibility,
)
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)

pytestmark = pytest.mark.cpu

_LORA_TEXT_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
_GIB = 1024**3


def _tiny_muse_model(*, num_layers: int = 4) -> MuseGlimmerForConditionalGeneration:
    cfg = MuseGlimmerConfig(
        text_config={**TINY_MUSE_GLIMMER_TEXT_CONFIG, "num_hidden_layers": num_layers},
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return MuseGlimmerForConditionalGeneration(cfg).float()


def _make_args(**overrides):
    defaults = {
        "n_gpu": 1,
        "torch_compile": False,
        "packing": False,
        "padding_free": False,
        "activation_offloading": False,
        "fp16": False,
        "optim": "adamw_torch_fused",
        "gradient_accumulation_steps": 1,
        "max_grad_norm": 1.0,
        "output_dir": "/tmp/halo-muse-rocket-test",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_parallelism():
    return SimpleNamespace(
        world_size=1,
        stage_world_size=1,
        has_ep_group=False,
        is_cp_mode=False,
        is_tp_mode=False,
        is_pp_mode=False,
    )


@pytest.mark.parametrize("train_head", [False, True])
def test_ws1_static_chunked_ce_matches_eager_and_stock_without_nonzero_sync(monkeypatch, train_head):
    """Static chunked CE (used inside WS5 warmup & capture) avoids 1-arg torch.where syncs, returns a device tensor
    for token counts, matches stock/eager loss+gradients, and keeps COAT hooks off the transient logits recompute."""
    stock = _tiny_muse_model(num_layers=2).train()
    chunked = _tiny_muse_model(num_layers=2).train()
    chunked.load_state_dict(stock.state_dict())
    for m in (stock, chunked):
        m.lm_head.weight.requires_grad_(train_head)
    install_muse_chunked_loss(chunked)

    vocab = stock.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 12), generator=torch.Generator().manual_seed(11))
    labels = ids.clone()
    labels[:, :5] = -100
    labels[1, -2:] = -100
    valid_tokens = int((labels[:, 1:] != -100).sum().item())
    num_items = torch.tensor(float(valid_tokens), dtype=torch.float32)

    # 1) Stock full-logits baseline
    stock_out = stock(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
    stock_out.loss.backward()
    stock_grads = {name: p.grad.detach().clone() for name, p in stock.named_parameters() if p.grad is not None}

    # 2) Eager compacted WS1 path
    eager_out = chunked(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
    eager_out.loss.backward()
    eager_grads = {name: p.grad.detach().clone() for name, p in chunked.named_parameters() if p.grad is not None}
    chunked.zero_grad(set_to_none=True)

    # 3) Static zero-sync WS1 path under COAT + forbidden 1-arg torch.where (nonzero sync guard)
    orig_where = torch.where

    def _no_nonzero_where(*args, **kwargs):
        if len(args) == 1 and not kwargs:
            raise AssertionError("1-arg torch.where (nonzero D2H sync) is forbidden during CUDA Graph capture")
        return orig_where(*args, **kwargs)

    monkeypatch.setattr(torch, "where", _no_nonzero_where)
    coat_stats = CoatActCompStats()
    with (
        static_muse_chunked_loss(True),
        coat_actcomp_context(chunked, enabled=True, min_numel=1, min_last_dim=16, stats=coat_stats),
    ):
        static_out = chunked(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
        static_out.loss.backward()

    static_hits, static_ent, static_tokens = static_out.chunked_loss_metrics
    eager_hits, eager_ent, eager_tokens = eager_out.chunked_loss_metrics
    assert isinstance(static_tokens, torch.Tensor) and static_tokens.ndim == 0
    assert int(static_tokens.item()) == eager_tokens == valid_tokens
    assert int(static_hits.item()) == int(eager_hits.item())
    torch.testing.assert_close(static_ent, eager_ent, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(static_out.loss, stock_out.loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(static_out.loss, eager_out.loss, atol=1e-5, rtol=1e-5)

    for name, ref_grad in stock_grads.items():
        actual_grad = chunked.get_parameter(name).grad
        assert actual_grad is not None, f"missing gradient for {name}"
        torch.testing.assert_close(actual_grad, ref_grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(actual_grad, eager_grads[name], atol=1e-4, rtol=1e-4)


def test_ws1_vision_residency_hook_is_capture_safe_noop_after_offload():
    """Once frozen media modules are on CPU, subsequent text forwards perform zero .to() device transfers."""
    model = _tiny_muse_model(num_layers=2).train()
    backbone = model.model
    media = tuple(backbone.get_submodule(name) for name in media_module_names(backbone))
    assert len(media) >= 1
    for module in media:
        for param in module.parameters():
            param.requires_grad_(False)
    install_frozen_vision_residency(backbone, media)

    to_calls = 0
    orig_to = torch.nn.Module.to

    def _counting_to(self, *args, **kwargs):
        nonlocal to_calls
        if self in media:
            to_calls += 1
        return orig_to(self, *args, **kwargs)

    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (1, 8))
    labels = ids.clone()
    with torch.no_grad():
        # Already on CPU on a CPU test host -> zero transfers even on step 1, and zero inside capture context.
        orig_method = torch.nn.Module.to
        torch.nn.Module.to = _counting_to  # type: ignore[method-assign]
        try:
            model(input_ids=ids, labels=labels, use_cache=False)
            with _graph_capture_context(model):
                model(input_ids=ids, labels=labels, use_cache=False)
        finally:
            torch.nn.Module.to = orig_method  # type: ignore[method-assign]
    assert to_calls == 0


def test_ws3_sr_seed_counter_does_not_stash_graph_pool_tensor_during_capture(monkeypatch):
    """If _get_sr_seed_counter initializes while capturing, it must not leak a capture-pool tensor globally."""
    dev = torch.device("cpu")
    _sr_seed_counters.pop(0, None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    real_ones = torch.ones
    monkeypatch.setattr(
        torch, "ones", lambda shape, dtype=None, device=None: real_ones(shape, dtype=dtype, device=dev)
    )
    counter = _get_sr_seed_counter(_FakeCudaDevice())  # type: ignore[arg-type]
    assert counter.shape == (1,) and counter.dtype == torch.int32 and int(counter.item()) == 1
    assert 0 not in _sr_seed_counters


def test_ws4_step2_step3_to_ws5_cuda_graph_handoff_on_muse_glimmer_lora_dropout(monkeypatch):
    """End-to-end 5-module handoff on Muse Glimmer + LoRA(dropout=0.05):
    - Step 0/1: stock 4/4 GC + lora_dropout=0.05 -> WS5 stays armed (deferred by WS4 pending callback).
    - Step 2: WS4 relaxes text GC (with Step-3 refinement scheduled) -> callback.is_settled stays False, so WS5 stays
      eager on Step 3 (and keeps WS4's on_pre_optimizer_step active) rather than capturing or failing prematurely.
    - Step 3: WS4 settles to 0/4 text GC (vision_tower blocks remain untouched with gradient_checkpointing=True!) ->
      callback.is_settled becomes True.
    - Step 4: WS5 sees 0 active text checkpointed modules (media subgraphs excluded!), passes dropout gate, and
      triggers capture with static_muse_chunked_loss + COAT state tracking!
    """
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)
    monkeypatch.delenv("HALO_COAT_ACTCOMP", raising=False)
    monkeypatch.delenv("HALO_GRADIENT_CHECKPOINTING_STEP3_REFINE", raising=False)

    base = _tiny_muse_model(num_layers=4)
    apply_muse_glimmer_pointwise(base)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=_LORA_TEXT_REGEX),
    ).train()
    patch_peft_lora_linear()
    install_muse_chunked_loss(base)
    discovered = discover_sm120_dense_lora_modules(model, respect_min_params=False)
    assert len(discovered) == 4 * 7  # 4 layers x (q,k,v,o,gate,up,down)

    passes = resolve_layer_passes(model)
    assert passes == (1, 1, 1, 1)
    ctx = PlanContext(
        num_layers=4,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=False,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        layer_passes=passes,
        max_tokens_per_micro_batch=16,
        attn_implementation="sdpa",
        preserve_rng_state=True,
        world_size=1,
    )
    reader = MemoryReader(
        allocated=lambda: 10 * _GIB,
        peak=lambda: 12 * _GIB,
        reserved_peak=lambda: 13 * _GIB,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    cb = GradientCheckpointingPlanCallback(ctx, total_device_bytes=96 * _GIB, reader=reader, allow_coat_actcomp=True)
    args = _make_args()

    class _FakeTrainer(SimpleNamespace):
        SUPPORTS_COAT_ACTCOMP = True

    trainer = _FakeTrainer(
        model=model,
        args=args,
        parallelism_config=_make_parallelism(),
        callback_handler=SimpleNamespace(callbacks=[cb]),
        optimizer=SimpleNamespace(),
        current_gradient_accumulation_steps=1,
        accelerator=SimpleNamespace(sync_gradients=True),
        loss_is_scaled_for_ga=False,
    )

    # Before Step 2: 4/4 text layers are checkpointed with lora_dropout=0.05, so direct check rejects,
    # BUT checkpointing_plan_pending=True keeps WS5 eligible and arms the runner!
    assert _dropout_checkpointing_conflict(model) is not None
    assert not cb.is_settled
    assert _checkpointing_plan_pending(trainer) is True
    assert _has_active_pre_optimizer_step_hook(trainer, trainer.optimizer) is True
    verdict = resolve_cuda_graph_eligibility(
        model,
        args,
        trainer.parallelism_config,
        require_cuda=False,
        checkpointing_plan_pending=_checkpointing_plan_pending(trainer),
    )
    assert verdict.eligible, verdict.reason

    runner = CudaGraphSftRunner(trainer, warmup_steps=2)
    capture_calls: list[dict] = []

    def _fake_capture(key, m, inputs, *, trainable, num_items_in_batch, drop_mask, coat_active=False):
        capture_calls.append({"key": key, "coat_active": coat_active})
        return _CapturedGraph(
            key=key,
            pool=None,
            fwd_graph=None,
            bwd_graph=None,
            static_inputs={},
            static_num_items=None,
            static_loss_scale=torch.tensor(1.0),
            static_ga_divisor=torch.tensor(1.0),
            cached_ga_steps=1,
            checkpoint_signature=_checkpointing_signature(m),
            static_loss=torch.tensor(1.0),
            static_metrics=_StaticLossMetrics(),
            grad_params=[],
            grad_buffers=[],
            coat_active=coat_active,
        )

    replays = 0

    def _fake_replay(entry, m, inputs, *, num_items_in_batch):
        nonlocal replays
        replays += 1
        runner.replay_steps += 1
        return entry.static_loss

    monkeypatch.setattr(runner, "_check_vram_headroom", lambda device, key=None: None)
    monkeypatch.setattr(runner, "_try_capture", _fake_capture)
    monkeypatch.setattr(runner, "_replay", _fake_replay)

    vocab = base.config.text_config.vocab_size
    batch = {
        "input_ids": torch.randint(0, vocab, (1, 16)),
        "attention_mask": torch.ones((1, 16), dtype=torch.long),
        "labels": torch.randint(0, vocab, (1, 16)),
    }

    # Step 1 & Step 2: warmup eager steps
    runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.0))
    runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.0))
    assert runner.eager_steps == 2 and len(capture_calls) == 0

    # Simulate Step-2 end: WS4 sets plan to partial 2/4 GC + COAT=ON and schedules Step-3 refinement!
    partial_plan = resolve_invocation_plan(
        SimpleNamespace(
            peak=20 * _GIB,
            head_phase_peak=18 * _GIB,
            backward_peak=19 * _GIB,
            layer_recompute_bytes=2 * _GIB,
            layer_input_bytes=128 * 1024 * 1024,
            reserved_peak=21 * _GIB,
            non_torch_bytes=0,
        ),
        passes,
        budget_bytes=24 * _GIB,
    )
    # Force partial checkpointing + awaiting Step 3 to verify WS5 does NOT prematurely fail on Step 3!
    cb.plan = SimpleNamespace(every_n_layers=1)
    cb.invocation_plan = partial_plan
    cb.coat_actcomp_active = True
    cb._awaiting_step3_refine = True
    assert not cb.is_settled
    assert _checkpointing_plan_pending(trainer) is True
    assert _has_active_pre_optimizer_step_hook(trainer, trainer.optimizer) is True

    # Step 3 begin: _awaiting_step3_refine -> False, _step3_active -> True (still NOT settled!)
    cb._awaiting_step3_refine = False
    cb._step3_active = True
    assert not cb.is_settled
    assert _checkpointing_plan_pending(trainer) is True
    assert _has_active_pre_optimizer_step_hook(trainer, trainer.optimizer) is True

    # Step 3 runs eager — MUST NOT capture and MUST NOT permanently add key to _failed_keys!
    runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.0))
    assert runner.eager_steps == 3
    assert len(capture_calls) == 0
    assert len(runner._failed_keys) == 0

    # Step 3 end: WS4 relaxes text layers to 0/4 GC (leaving vision_tower blocks untouched with GC=True!)
    # and settles!
    zero_plan = resolve_invocation_plan(
        SimpleNamespace(
            peak=20 * _GIB,
            head_phase_peak=18 * _GIB,
            backward_peak=19 * _GIB,
            layer_recompute_bytes=1 * _GIB,
            layer_input_bytes=16 * 1024 * 1024,
            reserved_peak=21 * _GIB,
            non_torch_bytes=0,
        ),
        passes,
        budget_bytes=80 * _GIB,
    )
    assert zero_plan.checkpointed_invocations == 0
    apply_invocation_plan(model, zero_plan)
    cb.invocation_plan = zero_plan
    cb._step3_active = False

    assert cb.is_settled is True
    assert _checkpointing_plan_pending(trainer) is False
    assert _has_active_pre_optimizer_step_hook(trainer, trainer.optimizer) is False
    # Vision tower layers still have gradient_checkpointing=True, yet text-path active ckpt modules is empty!
    assert any(getattr(m, "gradient_checkpointing", False) for m in base.model.vision_tower.modules())
    assert _active_checkpoint_modules(model) == set()
    assert _dropout_checkpointing_conflict(model) is None

    # Step 4: WS5 captures with COAT=ON!
    runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.0))
    assert len(capture_calls) == 1
    assert capture_calls[0]["coat_active"] is True
    assert replays == 1

    # Step 5: steady replay with COAT=ON (no recapture)
    runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.0))
    assert len(capture_calls) == 1
    assert replays == 2

    # Step 6: if COAT flips OFF, stale entry invalidates and cleanly recaptures with coat_active=False!
    cb.coat_actcomp_active = False
    runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(1.0))
    assert len(capture_calls) == 2
    assert capture_calls[1]["coat_active"] is False
    assert replays == 3


def test_ws3_fused_and_frozen_backward_preserve_owner_id_under_coat_bypass(monkeypatch):
    """Both _FusedLoraLinearFunction and _SM120FrozenLinearFunction must pass the original registered frozen weight
    owner (exact id) to sm120_dense_linear_bwd_dx under COAT saved_tensors_hooks, avoiding detach() cache misses."""
    base_weight = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16), requires_grad=False)
    lora_a = torch.nn.Parameter(torch.randn(4, 16, dtype=torch.bfloat16), requires_grad=True)
    lora_b = torch.nn.Parameter(torch.randn(16, 4, dtype=torch.bfloat16), requires_grad=True)

    seen_ids_fused: list[int] = []
    seen_ids_frozen: list[int] = []

    def _spy_fused_bwd(grad_out, weight):
        seen_ids_fused.append(id(weight))
        assert weight is base_weight, "COAT detach() changed frozen base_weight identity in _FusedLoraLinearFunction"
        return torch.mm(grad_out, weight)

    def _spy_frozen_bwd(grad_out, weight):
        seen_ids_frozen.append(id(weight))
        assert weight is base_weight, "COAT detach() changed frozen weight identity in _SM120FrozenLinearFunction"
        return torch.mm(grad_out, weight)

    monkeypatch.setattr(
        fused_lora_mod, "sm120_dense_linear_fwd", lambda x, w, b=None: torch.nn.functional.linear(x, w, b)
    )
    monkeypatch.setattr(fused_lora_mod, "sm120_dense_linear_bwd_dx", _spy_fused_bwd)
    monkeypatch.setattr(lowp_mod, "sm120_dense_linear_fwd", lambda x, w, b=None: torch.nn.functional.linear(x, w, b))
    monkeypatch.setattr(lowp_mod, "sm120_dense_linear_bwd_dx", _spy_frozen_bwd)

    with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16):
        x1 = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
        fused_lora_linear(x1, base_weight, None, lora_a, lora_b, None, 2.0).sum().backward()

        x2 = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
        _SM120FrozenLinearFunction.apply(x2, base_weight, None).sum().backward()

    assert seen_ids_fused == [id(base_weight)]
    assert seen_ids_frozen == [id(base_weight)]


def test_ws3_preserve_sr_seed_counter_restores_across_warmup():
    """preserve_sm120_sr_seed_counter restores pre-existing and lazily-created SR counters after side-stream warmup."""
    fake_cuda = SimpleNamespace(type="cuda", index=7)
    _sr_seed_counters.pop(7, None)
    try:
        # 1) Pre-existing counter mutated during warmup (including on exception) is restored identically.
        counter = torch.tensor([42], dtype=torch.int32)
        _sr_seed_counters[7] = counter
        with preserve_sm120_sr_seed_counter(fake_cuda):  # type: ignore[arg-type]
            _sr_seed_counters[7].add_(9)
            assert int(_sr_seed_counters[7].item()) == 51
        assert int(_sr_seed_counters[7].item()) == 42

        with pytest.raises(RuntimeError), preserve_sm120_sr_seed_counter(fake_cuda):  # type: ignore[arg-type]
            _sr_seed_counters[7].add_(3)
            raise RuntimeError("boom")
        assert int(_sr_seed_counters[7].item()) == 42

        # 2) Lazily created counter inside warmup resets back to initial seed 1.
        _sr_seed_counters.pop(7, None)
        with preserve_sm120_sr_seed_counter(fake_cuda):  # type: ignore[arg-type]
            _sr_seed_counters[7] = torch.tensor([7], dtype=torch.int32)
        assert int(_sr_seed_counters[7].item()) == 1
    finally:
        _sr_seed_counters.pop(7, None)


def test_sft_trainer_preserves_mixin_training_step_for_benchmark_recording():
    """DistributedSFTTrainer delegates COAT + CUDA Graph dispatch inside _run_training_step so
    DistributedTrainerMixin.training_step remains the outermost training_step seam for reference recording."""
    assert DistributedSFTTrainer.training_step is DistributedTrainerMixin.training_step
    assert DistributedSFTTrainer.SUPPORTS_COAT_ACTCOMP is True
    assert DistributedSFTTrainer.SUPPORTS_CUDA_GRAPH_SFT is True
