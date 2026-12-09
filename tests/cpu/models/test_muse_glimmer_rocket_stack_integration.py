"""Integration tests verifying WS1-WS5, WS6-WS9, WS10/WS10B (single-pass LM-head + fused Triton CE), WS12 v3
(1-pass centered RMSNorm + bit-exact fused post-norm residual add, non-persistent bwd amax), and WS13 (sibling COAT
FP8 dedup + pre-capture CUDA cache flush) compose cleanly on Muse Glimmer."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

import halo.env as env_mod
import halo.kernels.coat_actcomp as coat_mod
import halo.kernels.fused_lora as fused_lora_mod
import halo.kernels.muse_glimmer as muse_kernels_mod
import halo.kernels.sm120_dense_lowp as lowp_mod
import halo.kernels.sm120_wt_stream as wt_stream_mod
import halo.models.families.muse_glimmer as muse_family_mod
import halo.models.upstream.muse_glimmer as muse_upstream_mod
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
)
from halo.env import (
    coat_sibling_dedup_enabled,
    muse_1pass_norm_enabled,
    muse_fused_triton_ce_enabled,
    muse_loss_chunk_rows,
    muse_persistent_bwd_amax_enabled,
    muse_residual_add_norm_enabled,
    muse_single_pass_lm_head_enabled,
    muse_stream_wt_auto_min_ckpt,
    muse_stream_wt_min_host_free_gb,
    muse_stream_wt_pcie_mode,
)
from halo.kernels.coat_actcomp import CoatActCompStats, coat_actcomp_context
from halo.kernels.fused_lora import (
    discover_sm120_dense_lora_modules,
    discover_sm120_dense_plain_linear_modules,
    fused_lora_linear,
    install_sm120_plain_linear_forward,
)
from halo.kernels.lora_dropout import (
    _lora_dropout_seed_counters,
    philox_dropout_lora_a_fwd,
    preserve_lora_dropout_seed_counter,
    reset_lora_dropout_seed_counter,
)
from halo.kernels.muse_glimmer_ce import MUSE_CE_SPLIT_TOP_K
from halo.kernels.sm120_dense_lowp import (
    _get_sr_seed_counter,
    _SM120FrozenLinearFunction,
    _sr_seed_counters,
    is_sm120_eligible_weight_shape,
    preserve_sm120_sr_seed_counter,
    resolve_sm120_dense_formats,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing_plan import (
    SINGLE_GPU_DENSE_BUDGET_FRACTION,
    STEP3_LAZY_NORM_COAT_SCALE_MIN,
    InvocationCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_invocation_plan,
    resolve_invocation_plan,
    resolve_layer_passes,
    resolve_step3_refinement,
)
from halo.models.head_transform import HeadTransform
from halo.models.introspection.module_tree import media_module_names
from halo.models.peft_adapters import patch_peft_lora_linear
from halo.models.upstream.muse_glimmer import (
    install_frozen_vision_residency,
    install_muse_chunked_loss,
    muse_single_pass_lm_head_scale,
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
    plain_discovered = discover_sm120_dense_plain_linear_modules(
        model,
        respect_min_params=False,
        exclude_weight_ids={id(base.weight) for _, _, base in discovered},
    )
    assert len(plain_discovered) == 4  # 4 layers x self_attn.gate_proj (0 vision, 0 lm_head)
    assert all("self_attn.gate_proj" in path for path, _, _ in plain_discovered)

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

    # Before Step 2: 4/4 text layers are checkpointed with lora_dropout=0.05.
    # With WS6 Philox LoRA dropout active (default), checkpointed PEFT LoRA dropout is capture-safe;
    # disabling HALO_FUSED_LORA_DROPOUT restores the strict dropout-in-GC rejection while checkpointing_plan_pending=True
    # keeps WS5 armed until WS4 settles.
    assert _dropout_checkpointing_conflict(model) is None
    with monkeypatch.context() as mp:
        mp.setenv("HALO_FUSED_LORA_DROPOUT", "0")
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


def test_ws7_plain_frozen_linear_forward_preserves_owner_id_under_coat_bypass(monkeypatch):
    """A wrapped plain frozen nn.Linear (e.g. Muse self_attn.gate_proj) preserves exact weight identity across COAT
    saved_tensors_hooks in backward when routed through _SM120FrozenLinearFunction."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    linear = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    linear.weight.requires_grad_(False)
    install_sm120_plain_linear_forward(linear)

    seen_ids: list[int] = []

    def _spy_bwd(grad_out, weight):
        seen_ids.append(id(weight))
        assert weight is linear.weight, "COAT detach() changed plain frozen nn.Linear weight identity"
        return torch.mm(grad_out, weight)

    monkeypatch.setattr(fused_lora_mod, "is_sm120_dense_lowp_active", lambda _dev: True)
    monkeypatch.setattr(lowp_mod, "supports_sm120_dense_lowp", lambda x, w, b=None: True)
    monkeypatch.setattr(lowp_mod, "sm120_dense_linear_fwd", lambda x, w, b=None: torch.nn.functional.linear(x, w, b))
    monkeypatch.setattr(lowp_mod, "sm120_dense_linear_bwd_dx", _spy_bwd)

    with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16):
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16, requires_grad=True)
        linear(x).sum().backward()

    assert seen_ids == [id(linear.weight)]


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


def test_ws6_ws7_ws5_combined_312proj_philox_swiglu_down_proj_and_graph_capture_hooks(monkeypatch):
    """End-to-end stack-muse-v2 integration: WS7 312-proj geometry (incl. plain frozen self_attn.gate_proj and
    NVFP4-SR down_proj backward) + WS6 Philox LoRA dropout under active checkpointing & fused SwiGLU down_proj +
    WS1 static zero-sync CE + WS4 COAT owner preservation + WS5 capture context & dual seed-counter preservation."""
    for var in (
        "HALO_SM120_DENSE_LOWP",
        "HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS",
        "HALO_SM120_DENSE_LOWP_MIN_PARAMS",
        "HALO_SM120_DENSE_LOWP_PLAIN_LINEAR",
        "HALO_FUSED_LORA_DROPOUT",
        "HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1) Verify real Muse Glimmer 30B 312-projection geometry: 6 projections/layer >= 8M params (q, o, attn.gate,
    #    mlp.gate, up, down -> all MXFP8 fwd + NVFP4-SR bwd by default), while 4.19M k_proj/v_proj stay BF16.
    muse_30b_shapes = {
        "q_proj": (4096, 6656),
        "k_proj": (1024, 6656),
        "v_proj": (1024, 6656),
        "o_proj": (6656, 4096),
        "self_attn.gate_proj": (4096, 6656),
        "mlp.gate_proj": (19968, 6656),
        "up_proj": (19968, 6656),
        "down_proj": (6656, 19968),
    }
    eligible_per_layer = [name for name, (n, k) in muse_30b_shapes.items() if is_sm120_eligible_weight_shape(n, k)]
    assert eligible_per_layer == ["q_proj", "o_proj", "self_attn.gate_proj", "mlp.gate_proj", "up_proj", "down_proj"]
    assert len(eligible_per_layer) * 52 == 312
    for leaf in ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        assert resolve_sm120_dense_formats(proj_names=(leaf,)) == ("mxfp8", "nvfp4")

    # 2) Build live tiny Muse Glimmer composite with all 5+2 modules active on checkpointed layers with lora_dropout.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    base = _tiny_muse_model(num_layers=4).to(torch.bfloat16)
    apply_muse_glimmer_pointwise(base)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=_LORA_TEXT_REGEX),
    ).train()
    patch_peft_lora_linear()
    install_muse_chunked_loss(base)

    lora_mods = discover_sm120_dense_lora_modules(model, respect_min_params=False)
    lora_wids = {id(lin.weight) for _, _, lin in lora_mods}
    plain_mods = discover_sm120_dense_plain_linear_modules(
        model, respect_min_params=False, exclude_weight_ids=lora_wids
    )
    assert len(lora_mods) == 4 * 7
    assert len(plain_mods) == 4
    plain_wids = {id(lin.weight) for _, _, lin in plain_mods}
    down_wids = {id(lin.weight) for path, _, lin in lora_mods if path.endswith(".mlp.down_proj")}
    assert len(down_wids) == 4
    for _, _, plain_lin in plain_mods:
        install_sm120_plain_linear_forward(plain_lin)

    # Checkpointed layers with Philox LoRA dropout are capture-safe even before WS4 drops checkpointing.
    assert _dropout_checkpointing_conflict(model) is None

    # Spy on SM120 forward/backward across fused_lora, plain_linear, and fused_swiglu_down_proj under COAT + capture.
    expected_wids = lora_wids | plain_wids
    bwd_seen_wids: set[int] = set()
    fwd_seen_wids: set[int] = set()

    def _spy_fwd(x_2d, weight, bias=None):
        fwd_seen_wids.add(id(weight))
        return torch.nn.functional.linear(x_2d, weight, bias)

    def _spy_bwd(grad_out, weight):
        assert id(weight) in expected_wids, "COAT detach() broke registered SM120 weight owner identity in backward"
        bwd_seen_wids.add(id(weight))
        return torch.mm(grad_out, weight)

    monkeypatch.setattr(fused_lora_mod, "is_sm120_dense_lowp_active", lambda _dev: True)
    monkeypatch.setattr(lowp_mod, "supports_sm120_dense_lowp", lambda x, w, b=None: True)
    for mod in (fused_lora_mod, lowp_mod, muse_kernels_mod):
        monkeypatch.setattr(mod, "sm120_dense_linear_fwd", _spy_fwd)
        monkeypatch.setattr(mod, "sm120_dense_linear_bwd_dx", _spy_bwd)

    orig_where = torch.where

    def _no_nonzero_where(*args, **kwargs):
        if len(args) == 1 and not kwargs:
            raise AssertionError("1-arg torch.where sync is forbidden inside _graph_capture_context")
        return orig_where(*args, **kwargs)

    monkeypatch.setattr(torch, "where", _no_nonzero_where)

    vocab = base.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(19))
    labels = ids.clone()
    labels[:, :4] = -100

    # Preserve both SR and Philox dropout counters around warmup-style execution.
    fake_cuda = SimpleNamespace(type="cuda", index=9)
    _sr_seed_counters[9] = torch.tensor([17], dtype=torch.int32)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 31)
    try:
        with (
            _graph_capture_context(model),
            coat_actcomp_context(model, enabled=True, min_numel=1, min_last_dim=16),
            preserve_sm120_sr_seed_counter(fake_cuda),  # type: ignore[arg-type]
            preserve_lora_dropout_seed_counter(torch.device("cpu")),
        ):
            _sr_seed_counters[9].add_(5)
            out = model(input_ids=ids, labels=labels, use_cache=False)
            out.loss.backward()

        assert int(_sr_seed_counters[9].item()) == 17
        assert int(_lora_dropout_seed_counters[("cpu", -1)].item()) == 31
    finally:
        _sr_seed_counters.pop(9, None)

    # Every wrapped projection class (LoRA, plain self_attn.gate_proj, and WS6 fused SwiGLU down_proj) hit SM120
    # forward & backward with exact owner identity preserved under COAT + checkpoint recompute.
    assert plain_wids <= fwd_seen_wids and plain_wids <= bwd_seen_wids
    assert down_wids <= fwd_seen_wids and down_wids <= bwd_seen_wids
    assert lora_wids <= fwd_seen_wids and lora_wids <= bwd_seen_wids

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    assert lora_params and all(p.grad is not None and torch.isfinite(p.grad).all() for p in lora_params)


def test_plain_down_proj_respects_ws7_plain_linear_opt_out_and_wrapping(monkeypatch):
    """Fused plain down_proj only routes to SM120 when approved/wrapped by WS7 and HALO_SM120_DENSE_LOWP_PLAIN_LINEAR
    is enabled; an unwrapped plain down_proj or opt-out stays exact BF16 with zero lazy SM120 packing."""
    base = _tiny_muse_model(num_layers=1).to(torch.bfloat16).train()
    apply_muse_glimmer_pointwise(base)
    mlp = base.model.language_model.layers[0].mlp
    mlp.down_proj.weight.requires_grad_(False)

    sm120_calls = 0

    def _spy_fwd(x_2d, weight, bias=None):
        nonlocal sm120_calls
        sm120_calls += 1
        return torch.nn.functional.linear(x_2d, weight, bias)

    def _spy_bwd(grad_out, weight):
        nonlocal sm120_calls
        sm120_calls += 1
        return torch.mm(grad_out, weight)

    monkeypatch.setattr(muse_kernels_mod, "sm120_dense_linear_fwd", _spy_fwd)
    monkeypatch.setattr(muse_kernels_mod, "sm120_dense_linear_bwd_dx", _spy_bwd)

    hidden_size = base.config.text_config.hidden_size
    x = torch.randn(2, 8, hidden_size, dtype=torch.bfloat16, requires_grad=True)

    # 1) Unwrapped plain down_proj (not approved by WS7): zero SM120 calls.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_PLAIN_LINEAR", "1")
    mlp(x).sum().backward()
    assert sm120_calls == 0

    # 2) Wrapped by WS7 with plain linear enabled: SM120 fwd + bwd both run.
    install_sm120_plain_linear_forward(mlp.down_proj)
    x2 = x.detach().clone().requires_grad_(True)
    mlp(x2).sum().backward()
    assert sm120_calls == 2

    # 3) Wrapped by WS7, then opted out via HALO_SM120_DENSE_LOWP_PLAIN_LINEAR=0: zero SM120 calls.
    sm120_calls = 0
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_PLAIN_LINEAR", "0")
    x3 = x.detach().clone().requires_grad_(True)
    mlp(x3).sum().backward()
    assert sm120_calls == 0


def test_lora_dropout_rng_state_persists_and_restores_across_trainer_checkpoint(tmp_path):
    """Trainer._save_rng_state / _load_rng_state persist and restore the LoRA dropout Philox counter sidecar so a
    resumed run continues the exact uninterrupted dropout mask stream."""
    dev = torch.device("cpu")
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    w_a = torch.randn(4, 16, dtype=torch.bfloat16)

    # Uninterrupted reference: seed=123, draw 2 steps, snapshot at step 1, continue to step 2.
    torch.manual_seed(123)
    reset_lora_dropout_seed_counter(dev, 777)
    _h1, _ = philox_dropout_lora_a_fwd(x, w_a, 0.25, lora_dtype=torch.bfloat16, grad_enabled=True)

    fake_trainer = SimpleNamespace(args=SimpleNamespace(world_size=1, process_index=0, parallel_mode=None))
    ckpt_dir = str(tmp_path / "checkpoint-1")
    Trainer._save_rng_state(fake_trainer, ckpt_dir)
    assert (tmp_path / "checkpoint-1" / "rng_state_lora_dropout.pth").is_file()

    h2_ref, snap_ref = philox_dropout_lora_a_fwd(x, w_a, 0.25, lora_dtype=torch.bfloat16, grad_enabled=True)

    # Simulate fresh resumed process with a different seed, then restore RNG state from checkpoint-1.
    torch.manual_seed(9999)
    reset_lora_dropout_seed_counter(dev, 11)
    Trainer._load_rng_state(fake_trainer, ckpt_dir)

    h2_resumed, snap_resumed = philox_dropout_lora_a_fwd(x, w_a, 0.25, lora_dtype=torch.bfloat16, grad_enabled=True)
    torch.testing.assert_close(snap_resumed, snap_ref, atol=0, rtol=0)
    torch.testing.assert_close(h2_resumed, h2_ref, atol=0, rtol=0)


def test_sft_trainer_preserves_mixin_training_step_for_benchmark_recording():
    """DistributedSFTTrainer delegates COAT + CUDA Graph dispatch inside _run_training_step so
    DistributedTrainerMixin.training_step remains the outermost training_step seam for reference recording."""
    assert DistributedSFTTrainer.training_step is DistributedTrainerMixin.training_step
    assert DistributedSFTTrainer.SUPPORTS_COAT_ACTCOMP is True
    assert DistributedSFTTrainer.SUPPORTS_CUDA_GRAPH_SFT is True


def test_ws8_ws9_combined_direct_coat_mxfp8_and_bwd_amax_parity_cpu(monkeypatch):
    """End-to-end Muse-WS8 (direct-COAT FP8) + Muse-WS9 (norm->MXFP8 sibling dedup + backward NVFP4 amax fusion)
    compose simultaneously on a 2-layer MuseGlimmer LoRA + plain-gate decoder with bit-exact logits and grads."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "hybrid")
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_PLAIN_LINEAR", "1")
    monkeypatch.setenv("HALO_FUSED_LORA_DROPOUT", "1")

    def _build_aligned_model():
        text_cfg = {
            **TINY_MUSE_GLIMMER_TEXT_CONFIG,
            "num_hidden_layers": 2,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [10000.0, 0],
        }
        cfg = MuseGlimmerConfig(
            text_config=text_cfg,
            vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
            **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
        )
        cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
        torch.manual_seed(41)
        base = MuseGlimmerForConditionalGeneration(cfg).to(torch.bfloat16)
        apply_muse_glimmer_pointwise(base)
        model = get_peft_model(
            base,
            LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=_LORA_TEXT_REGEX),
        ).train()
        patch_peft_lora_linear()
        lora_mods = discover_sm120_dense_lora_modules(model, respect_min_params=False)
        lora_wids = {id(b.weight) for _, _, b in lora_mods}
        plain_mods = discover_sm120_dense_plain_linear_modules(
            model, respect_min_params=False, exclude_weight_ids=lora_wids
        )
        for _, _, lin in plain_mods:
            install_sm120_plain_linear_forward(lin)
        return model

    def _run(*, direct_coat: bool, ws9_fusion: bool):
        monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "1" if direct_coat else "0")
        monkeypatch.setenv("HALO_SM120_NORM_QUANT_FUSION", "1" if ws9_fusion else "0")
        monkeypatch.setenv("HALO_SM120_BWD_AMAX_FUSION", "1" if ws9_fusion else "0")

        model = _build_aligned_model()
        torch.manual_seed(99)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 1234)
        ids = torch.randint(0, model.config.text_config.vocab_size, (2, 8))

        mxfp8_hits = 0
        mxfp8_misses = 0
        bwd_amax_hits: list[tuple[str, ...]] = []
        direct_pack_calls = 0
        direct_dequant_calls = 0

        orig_pack = muse_kernels_mod._pack_coat_fp8_cpu
        orig_dequant = muse_kernels_mod._dequant_coat_fp8_cpu

        def _spy_pack(tensor, group_size):
            nonlocal direct_pack_calls
            direct_pack_calls += 1
            return orig_pack(tensor, group_size)

        def _spy_dequant(q_data, scales, orig_shape, group_size):
            nonlocal direct_dequant_calls
            direct_dequant_calls += 1
            return orig_dequant(q_data, scales, orig_shape, group_size)

        def _spy_fwd(x_2d, weight, bias=None):
            nonlocal mxfp8_hits, mxfp8_misses
            proj = lowp_mod.get_sm120_weight_proj_names(weight)
            formats = resolve_sm120_dense_formats(proj_names=proj)
            if formats is not None and formats[0] == "mxfp8" and x_2d.shape[-1] % 128 == 0:
                hit = lowp_mod.find_prequantized_mxfp8(x_2d)
                if hit is not None:
                    mxfp8_hits += 1
                    q_ref, sf_ref = lowp_mod.quantize_mxfp8_blocked_ref(x_2d)
                    torch.testing.assert_close(hit.qdata.view(torch.uint8), q_ref.view(torch.uint8), atol=0, rtol=0)
                    torch.testing.assert_close(hit.scale.view(torch.uint8), sf_ref, atol=0, rtol=0)
                else:
                    mxfp8_misses += 1
                    q_ref, sf_ref = lowp_mod.quantize_mxfp8_blocked_ref(x_2d)
                    lowp_mod._store_shared_mxfp8(
                        x_2d,
                        lowp_mod._QuantizedMatrix(
                            qdata=q_ref, scale=sf_ref.view(torch.float8_e8m0fnu), quant_format="mxfp8"
                        ),
                    )
            return torch.nn.functional.linear(x_2d, weight, bias)

        def _spy_bwd(grad_out_2d, weight, *, amax_bits=None):
            if amax_bits is not None:
                expected_bits = lowp_mod.encode_nvfp4_amax_bits_ref(grad_out_2d)
                torch.testing.assert_close(amax_bits, expected_bits, atol=0, rtol=0)
                bwd_amax_hits.append(lowp_mod.get_sm120_weight_proj_names(weight))
            return torch.mm(grad_out_2d, weight)

        stats = CoatActCompStats()
        with monkeypatch.context() as mp:
            mp.setattr(muse_kernels_mod, "_pack_coat_fp8_cpu", _spy_pack)
            mp.setattr(muse_kernels_mod, "_dequant_coat_fp8_cpu", _spy_dequant)
            mp.setattr(lowp_mod, "sm120_dense_linear_fwd", _spy_fwd)
            mp.setattr(lowp_mod, "sm120_dense_linear_bwd_dx", _spy_bwd)
            mp.setattr(fused_lora_mod, "sm120_dense_linear_fwd", _spy_fwd)
            mp.setattr(fused_lora_mod, "sm120_dense_linear_bwd_dx", _spy_bwd)
            mp.setattr(muse_kernels_mod, "sm120_dense_linear_fwd", _spy_fwd)
            mp.setattr(muse_kernels_mod, "sm120_dense_linear_bwd_dx", _spy_bwd)
            mp.setattr(lowp_mod, "supports_sm120_dense_lowp", lambda *a, **kw: True)
            mp.setattr(fused_lora_mod, "is_sm120_dense_lowp_active", lambda _dev: True)
            mp.setattr("halo.models.families.muse_glimmer.is_sm120_dense_lowp_active", lambda _dev: True)
            with coat_actcomp_context(model, enabled=True, min_numel=1, min_last_dim=16, stats=stats):
                out = model(input_ids=ids, use_cache=False)
                assert getattr(lowp_mod._prequant_mxfp8_local, "slot", None) is None
                loss = out.logits.float().pow(2).mean()
                loss.backward()

        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        return (
            out.logits.detach().clone(),
            grads,
            stats,
            direct_pack_calls,
            direct_dequant_calls,
            mxfp8_hits,
            mxfp8_misses,
            bwd_amax_hits,
        )

    ref_logits, ref_grads, _, ref_pack, ref_deq, ref_mx_hits, _, ref_amax = _run(direct_coat=False, ws9_fusion=False)
    comb_logits, comb_grads, comb_stats, comb_pack, comb_deq, comb_mx_hits, comb_mx_misses, comb_amax = _run(
        direct_coat=True, ws9_fusion=True
    )

    # Baseline had neither WS8 direct-COAT nor WS9 fusion active.
    assert ref_pack == 0 and ref_deq == 0 and ref_mx_hits == 0 and ref_amax == []

    # Combined WS8 + WS9 fired BOTH direct-COAT AND Norm->MXFP8 sibling dedup AND all 5/layer backward amax edges!
    assert comb_pack > 0 and comb_deq > 0 and comb_stats.packed_count >= comb_pack
    # 2 layers x (q_proj, k_proj, v_proj, self_attn.gate_proj, mlp.gate_proj, mlp.up_proj) all hit pre-quantized MXFP8.
    assert comb_mx_hits >= 12
    # Only o_proj and down_proj (not norm-preceded) miss the norm MXFP8 cache -> 2 layers x 2 = 4 misses.
    assert comb_mx_misses == 4
    # Layer 1 fires all 5 backward NVFP4 amax edges (o_proj, down_proj, self_attn.gate_proj, mlp.gate_proj,
    # mlp.up_proj); layer 0 fires 4 (frozen embedding input means layer-0 plain self_attn.gate_proj has need_x=False).
    assert len(comb_amax) == 9

    # Bit-exact parity across logits and every trainable LoRA gradient!
    torch.testing.assert_close(comb_logits, ref_logits, atol=0, rtol=0)
    assert comb_grads.keys() == ref_grads.keys()
    for name in sorted(ref_grads):
        torch.testing.assert_close(comb_grads[name], ref_grads[name], atol=0, rtol=0, msg=f"grad mismatch on {name}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("group_size", [16, 32])
def test_ws8_ws9_combined_cuda_composed_kernels_bit_exact(monkeypatch, group_size: int):
    """CUDA-conditional check verifying all 4 composed WS8+WS9 Triton kernels (centered_rms_norm fwd COAT+MXFP8,
    centered_rms_norm bwd COAT+amax, sigmoid_gate bwd COAT+amax, swiglu/fused_swiglu_down_proj bwd COAT+amax)
    match generic COAT + reference MXFP8/amax bit-for-bit."""
    monkeypatch.setenv("HALO_SM120_NORM_QUANT_FUSION", "1")
    monkeypatch.setenv("HALO_SM120_BWD_AMAX_FUSION", "1")
    device = torch.device("cuda")
    torch.manual_seed(77 + group_size)

    # 1) CenteredRMSNorm: forward COAT+MXFP8 AND backward COAT+amax simultaneously.
    x = torch.randn(130, 256, device=device, dtype=torch.bfloat16)
    w = torch.randn(256, device=device, dtype=torch.bfloat16)
    gy = torch.randn_like(x)

    x_ref = x.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True)
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "0")
    with coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16):
        y_ref = muse_kernels_mod.centered_rms_norm(x_ref, w_ref, 1e-6)
        y_ref.backward(gy)

    x_comb = x.clone().requires_grad_(True)
    w_comb = w.clone().requires_grad_(True)
    captured_dx: list[torch.Tensor] = []
    x_comb.register_hook(lambda g: captured_dx.append(g))
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "1")
    with coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16):
        y_comb = muse_kernels_mod.centered_rms_norm(x_comb, w_comb, 1e-6, emit_mxfp8=True, emit_bwd_amax=True)
        hit = lowp_mod.find_prequantized_mxfp8(y_comb)
        assert hit is not None
        q_ref, sf_ref = lowp_mod.quantize_mxfp8_blocked_ref(y_comb)
        torch.testing.assert_close(hit.qdata.view(torch.uint8), q_ref.view(torch.uint8), atol=0, rtol=0)
        torch.testing.assert_close(hit.scale.view(torch.uint8), sf_ref, atol=0, rtol=0)
        lowp_mod.clear_prequantized_mxfp8()
        y_comb.backward(gy)

    torch.testing.assert_close(y_comb, y_ref, atol=0, rtol=0)
    torch.testing.assert_close(x_comb.grad, x_ref.grad, atol=0, rtol=0)
    torch.testing.assert_close(w_comb.grad, w_ref.grad, atol=0, rtol=0)
    dx_bits = lowp_mod.find_verified_nvfp4_amax_bits(captured_dx[0], expected_dtype=torch.bfloat16)
    assert dx_bits is not None
    torch.testing.assert_close(dx_bits, lowp_mod.encode_nvfp4_amax_bits_ref(captured_dx[0]), atol=0, rtol=0)

    # 2) SigmoidGate: direct-COAT + backward dgate amax simultaneously.
    a = torch.randn(3, 7, 128, device=device, dtype=torch.bfloat16)
    g = torch.randn(3, 7, 128, device=device, dtype=torch.bfloat16)
    go = torch.randn_like(a)

    a_ref, g_ref = a.clone().requires_grad_(True), g.clone().requires_grad_(True)
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "0")
    with coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16):
        o_ref = muse_kernels_mod.sigmoid_gate(a_ref, g_ref)
        o_ref.backward(go)

    a_comb, g_comb = a.clone().requires_grad_(True), g.clone().requires_grad_(True)
    captured_dg: list[torch.Tensor] = []
    g_comb.register_hook(lambda grad: captured_dg.append(grad))
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "1")
    with coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16):
        o_comb = muse_kernels_mod.sigmoid_gate(a_comb, g_comb, emit_gate_bwd_amax=True)
        o_comb.backward(go)

    torch.testing.assert_close(o_comb, o_ref, atol=0, rtol=0)
    torch.testing.assert_close(a_comb.grad, a_ref.grad, atol=0, rtol=0)
    torch.testing.assert_close(g_comb.grad, g_ref.grad, atol=0, rtol=0)
    dg_bits = lowp_mod.find_verified_nvfp4_amax_bits(captured_dg[0], expected_dtype=torch.bfloat16)
    assert dg_bits is not None
    torch.testing.assert_close(dg_bits, lowp_mod.encode_nvfp4_amax_bits_ref(captured_dg[0]), atol=0, rtol=0)

    # 3) SwiGLU & FusedSwiGLUDownProj (LoRA): direct-COAT + backward dgate/dup amax simultaneously.
    gate = torch.randn(2, 5, 256, device=device, dtype=torch.bfloat16)
    up = torch.randn(2, 5, 256, device=device, dtype=torch.bfloat16)
    w_down = torch.randn(128, 256, device=device, dtype=torch.bfloat16)
    w_a = torch.randn(4, 256, device=device, dtype=torch.bfloat16)
    w_b = torch.randn(128, 4, device=device, dtype=torch.bfloat16)
    g_out = torch.randn(2, 5, 128, device=device, dtype=torch.bfloat16)

    gt_ref, up_ref = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    wa_ref, wb_ref = w_a.clone().requires_grad_(True), w_b.clone().requires_grad_(True)
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "0")
    with coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16):
        dp_ref = muse_kernels_mod.fused_swiglu_down_proj(gt_ref, up_ref, w_down, None, wa_ref, wb_ref, None, 2.0, 0.0)
        dp_ref.backward(g_out)

    gt_comb, up_comb = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    wa_comb, wb_comb = w_a.clone().requires_grad_(True), w_b.clone().requires_grad_(True)
    cap_gt, cap_up = [], []
    gt_comb.register_hook(lambda grad: cap_gt.append(grad))
    up_comb.register_hook(lambda grad: cap_up.append(grad))
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "1")
    with coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16):
        dp_comb = muse_kernels_mod.fused_swiglu_down_proj(
            gt_comb, up_comb, w_down, None, wa_comb, wb_comb, None, 2.0, 0.0, emit_bwd_amax=True
        )
        dp_comb.backward(g_out)

    torch.testing.assert_close(dp_comb, dp_ref, atol=0, rtol=0)
    torch.testing.assert_close(gt_comb.grad, gt_ref.grad, atol=0, rtol=0)
    torch.testing.assert_close(up_comb.grad, up_ref.grad, atol=0, rtol=0)
    torch.testing.assert_close(wa_comb.grad, wa_ref.grad, atol=0, rtol=0)
    torch.testing.assert_close(wb_comb.grad, wb_ref.grad, atol=0, rtol=0)
    gt_bits = lowp_mod.find_verified_nvfp4_amax_bits(cap_gt[0], expected_dtype=torch.bfloat16)
    up_bits = lowp_mod.find_verified_nvfp4_amax_bits(cap_up[0], expected_dtype=torch.bfloat16)
    assert gt_bits is not None and up_bits is not None
    assert up_bits.storage_offset() == 1
    torch.testing.assert_close(gt_bits, lowp_mod.encode_nvfp4_amax_bits_ref(cap_gt[0]), atol=0, rtol=0)
    torch.testing.assert_close(up_bits, lowp_mod.encode_nvfp4_amax_bits_ref(cap_up[0]), atol=0, rtol=0)

    # 4) Standalone SwiGLU (WRITE_ACT=False): direct-COAT + backward dgate/dup amax simultaneously.
    sg_ref, su_ref = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    g_sw = torch.randn_like(gate)
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "0")
    with coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16):
        sw_ref = muse_kernels_mod.swiglu(sg_ref, su_ref)
        sw_ref.backward(g_sw)

    sg_comb, su_comb = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    cap_sg, cap_su = [], []
    sg_comb.register_hook(lambda grad: cap_sg.append(grad))
    su_comb.register_hook(lambda grad: cap_su.append(grad))
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "1")
    with coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16):
        sw_comb = muse_kernels_mod.swiglu(sg_comb, su_comb, emit_bwd_amax=True)
        sw_comb.backward(g_sw)

    torch.testing.assert_close(sw_comb, sw_ref, atol=0, rtol=0)
    torch.testing.assert_close(sg_comb.grad, sg_ref.grad, atol=0, rtol=0)
    torch.testing.assert_close(su_comb.grad, su_ref.grad, atol=0, rtol=0)
    sg_bits = lowp_mod.find_verified_nvfp4_amax_bits(cap_sg[0], expected_dtype=torch.bfloat16)
    su_bits = lowp_mod.find_verified_nvfp4_amax_bits(cap_su[0], expected_dtype=torch.bfloat16)
    assert sg_bits is not None and su_bits is not None
    torch.testing.assert_close(sg_bits, lowp_mod.encode_nvfp4_amax_bits_ref(cap_sg[0]), atol=0, rtol=0)
    torch.testing.assert_close(su_bits, lowp_mod.encode_nvfp4_amax_bits_ref(cap_su[0]), atol=0, rtol=0)


def test_nvfp4_amax_finalizer_records_consuming_cuda_stream(monkeypatch):
    """CUDA NVFP4 amax finalizer records the consuming stream on amax_bits/amax_base outside graph capture."""
    sentinel_stream = object()
    recorded: list[tuple[str, object]] = []
    launched: list[int] = []

    class _FakeCudaTensor:
        def __init__(self, label: str, shape=(1,), dtype=torch.int32, device="cuda:0"):
            self.label = label
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self.is_cuda = True

        def numel(self) -> int:
            return 16

        def record_stream(self, stream) -> None:
            recorded.append((self.label, stream))

    x_fake = _FakeCudaTensor("x", shape=(4, 4), dtype=torch.bfloat16)
    amax_slice = _FakeCudaTensor("amax_slice")
    amax_base = _FakeCudaTensor("amax_base")
    seed_fake = _FakeCudaTensor("seed")

    monkeypatch.setattr(lowp_mod, "_HAS_TRITON", True)
    monkeypatch.setattr(lowp_mod, "_aligned_amax_bits_base_and_offset", lambda _t: (amax_base, 1))
    monkeypatch.setattr(
        lowp_mod, "_finalize_nvfp4_amax_bits_pts_kernel", {(1,): lambda *a, **kw: launched.append(a[1])}
    )
    monkeypatch.setattr(torch, "empty", lambda shape, dtype, device: _FakeCudaTensor("pts", shape, dtype, device))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: sentinel_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    lowp_mod.compute_nvfp4_per_tensor_scale(x_fake, e4m3_cap=448.0, seed_counter=seed_fake, amax_bits=amax_slice)
    assert recorded == [("amax_slice", sentinel_stream), ("amax_base", sentinel_stream)]
    assert launched == [1]

    recorded.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    lowp_mod.compute_nvfp4_per_tensor_scale(x_fake, e4m3_cap=448.0, seed_counter=seed_fake, amax_bits=amax_slice)
    assert recorded == []


def test_generic_cpu_backward_inside_active_coat_matches_direct_coat_and_preserves_custom_and_disabled_hooks(
    monkeypatch,
):
    """Generic and direct CPU recompute backward both bypass active innermost COAT hooks without masking custom
    hooks or calling saved_tensors_hooks under disable_saved_tensors_hooks."""
    torch.manual_seed(131)
    a0 = torch.randn(2, 6, 128, dtype=torch.bfloat16)
    g0 = torch.randn(2, 6, 128, dtype=torch.bfloat16)
    go = torch.randn_like(a0)

    def _run_sigmoid(direct_flag: str, *, bwd_inside_coat: bool):
        monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", direct_flag)
        a = a0.clone().requires_grad_(True)
        g = g0.clone().requires_grad_(True)
        stats = CoatActCompStats()
        with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16, stats=stats):
            out = muse_kernels_mod.sigmoid_gate(a, g)
            if bwd_inside_coat:
                out.backward(go)
        if not bwd_inside_coat:
            out.backward(go)
        return a.grad.detach().clone(), g.grad.detach().clone(), stats.packed_count

    da_gen_in, dg_gen_in, n_gen_in = _run_sigmoid("0", bwd_inside_coat=True)
    da_gen_out, dg_gen_out, n_gen_out = _run_sigmoid("0", bwd_inside_coat=False)
    da_dir_in, dg_dir_in, n_dir_in = _run_sigmoid("1", bwd_inside_coat=True)

    # Generic CPU backward inside COAT does not re-pack internal sigmoid(gate) and matches direct-COAT bit-for-bit.
    assert n_gen_in == n_gen_out == n_dir_in == 2
    torch.testing.assert_close(da_gen_in, da_gen_out, atol=0, rtol=0)
    torch.testing.assert_close(dg_gen_in, dg_gen_out, atol=0, rtol=0)
    torch.testing.assert_close(da_gen_in, da_dir_in, atol=0, rtol=0)
    torch.testing.assert_close(dg_gen_in, dg_dir_in, atol=0, rtol=0)

    # Custom hook nested inside COAT stays active; disable_saved_tensors_hooks nested inside COAT never raises.
    monkeypatch.setenv("HALO_MUSE_DIRECT_COAT", "0")
    custom_seen = 0

    def _custom_pack(t: torch.Tensor):
        nonlocal custom_seen
        custom_seen += 1
        return t

    a1, g1 = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        out1 = muse_kernels_mod.sigmoid_gate(a1, g1)
        with torch.autograd.graph.saved_tensors_hooks(_custom_pack, lambda t: t):
            out1.backward(go)
    assert custom_seen > 0

    a2, g2 = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        out2 = muse_kernels_mod.sigmoid_gate(a2, g2)
    with torch.autograd.graph.disable_saved_tensors_hooks("disabled during backward"):
        out2.backward(go)
    assert a2.grad is not None and g2.grad is not None


def test_stack_muse_v4_default_switches_and_full_composition_parity(monkeypatch):
    """Verify all stack-muse-v4 default switches (WS10B fused Triton CE + single-pass LM-head, WS13 sibling COAT
    dedup, WS12 v3 1-pass centered RMSNorm + fused post-norm residual add with HALO_MUSE_PERSISTENT_BWD_AMAX=0)
    are active together by default and compose with exact parity on Muse Glimmer LoRA."""
    for env_var in (
        "HALO_MUSE_SINGLE_PASS_LM_HEAD",
        "HALO_MUSE_FUSED_TRITON_CE",
        "HALO_MUSE_LOSS_CHUNK_ROWS",
        "HALO_COAT_SIBLING_DEDUP",
        "HALO_MUSE_1PASS_NORM",
        "HALO_MUSE_RESIDUAL_ADD_NORM",
        "HALO_MUSE_PERSISTENT_BWD_AMAX",
        "HALO_MUSE_DIRECT_COAT",
    ):
        monkeypatch.delenv(env_var, raising=False)

    # 1) Default-on switches and explicit non-persistent backward amax default.
    assert muse_single_pass_lm_head_enabled() is True
    assert muse_fused_triton_ce_enabled() is True
    assert muse_loss_chunk_rows() is None
    assert coat_sibling_dedup_enabled() is True
    assert muse_1pass_norm_enabled() is True
    assert muse_residual_add_norm_enabled() is True
    assert muse_persistent_bwd_amax_enabled() is False

    # 2) WS12 v3 kernel policy defaults (1-pass up to 8192 width, non-persistent bwd amax grid).
    assert muse_kernels_mod._resolve_norm_1pass_block(5120) == 8192
    assert muse_kernels_mod._norm_1pass_num_warps(8192) == 32
    assert muse_kernels_mod._bwd_amax_grid_size(4096, torch.device("cpu")) == 4096

    # 3) WS10B aligned chunk-row policy for BF16 V=202048 under fused Triton CE.
    fake_head_weight = SimpleNamespace(shape=(202_048, 5120))
    assert muse_upstream_mod._resolve_chunk_rows(fake_head_weight, torch.bfloat16, use_fused_triton=True) == 1024

    # 4) End-to-end 2-layer Muse Glimmer LoRA composition: WS10B single-pass LM-head + WS13 sibling COAT dedup
    #    + WS12 v3 patched decoder layer + post-norm residual fusion all active simultaneously under static loss.
    def _build_model():
        base = _tiny_muse_model(num_layers=2)
        apply_muse_glimmer_pointwise(base)
        base.lm_head.weight.requires_grad_(False)
        model = (
            get_peft_model(
                base,
                LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=_LORA_TEXT_REGEX),
            )
            .to(torch.bfloat16)
            .train()
        )
        patch_peft_lora_linear()
        install_muse_chunked_loss(base)
        return base, model

    base_on, model_on = _build_model()
    base_nodedup, model_nodedup = _build_model()
    base_off, model_off = _build_model()
    model_nodedup.load_state_dict(model_on.state_dict())
    model_off.load_state_dict(model_on.state_dict())

    # Decoder layer class carries WS12 v3 fused residual-add-norm patch.
    layer0 = base_on.model.language_model.layers[0]
    assert getattr(type(layer0).forward, muse_family_mod._DECODER_CLASS_PATCHED_ATTR, False) is True

    vocab = base_on.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(42))
    labels = ids.clone()
    labels[:, :4] = -100
    valid_tokens = int((labels[:, 1:] != -100).sum().item())
    num_items = torch.tensor(float(valid_tokens), dtype=torch.float32)

    single_pass_calls = 0
    orig_single_pass_fwd = muse_upstream_mod._SinglePassChunkedMuseLoss.forward

    def _counting_single_pass_fwd(*args, **kwargs):
        nonlocal single_pass_calls
        single_pass_calls += 1
        return orig_single_pass_fwd(*args, **kwargs)

    monkeypatch.setattr(
        muse_upstream_mod._SinglePassChunkedMuseLoss, "forward", staticmethod(_counting_single_pass_fwd)
    )

    # Run with v4 features enabled (pinning lazy-norm COAT off here to exercise sibling-dedup hits directly).
    stats_on = CoatActCompStats()
    with monkeypatch.context() as mp:
        mp.setenv("HALO_COAT_LAZY_NORM", "0")
        with (
            static_muse_chunked_loss(True),
            coat_actcomp_context(model_on, enabled=True, group_size=16, min_numel=1, min_last_dim=64, stats=stats_on),
            muse_single_pass_lm_head_scale(0.5, guaranteed=True),
        ):
            out_on = model_on(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
            (out_on.loss * 0.5).backward()

    assert single_pass_calls == 1
    assert stats_on.packed_count > 0
    assert stats_on.dedup_hit_count > 0
    assert stats_on.dedup_saved_bytes > 0

    # Disabling only WS13 sibling COAT dedup keeps WS10B + WS12 active and must be bit-exact (atol=0, rtol=0).
    stats_nodedup = CoatActCompStats()
    with monkeypatch.context() as mp:
        mp.setenv("HALO_COAT_LAZY_NORM", "0")
        mp.setenv("HALO_COAT_SIBLING_DEDUP", "0")
        with (
            static_muse_chunked_loss(True),
            coat_actcomp_context(
                model_nodedup, enabled=True, group_size=16, min_numel=1, min_last_dim=64, stats=stats_nodedup
            ),
            muse_single_pass_lm_head_scale(0.5, guaranteed=True),
        ):
            out_nodedup = model_nodedup(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
            (out_nodedup.loss * 0.5).backward()

    assert single_pass_calls == 2
    assert stats_nodedup.dedup_hit_count == 0
    assert stats_nodedup.packed_count == stats_on.packed_count + stats_on.dedup_hit_count
    torch.testing.assert_close(out_on.loss, out_nodedup.loss, atol=0, rtol=0)
    for name, p_on in model_on.named_parameters():
        if p_on.requires_grad:
            torch.testing.assert_close(
                p_on.grad, model_nodedup.get_parameter(name).grad, atol=0, rtol=0, msg=f"dedup mismatch: {name}"
            )

    # Run with all v4 kill switches OFF -> zero sibling dedup hits, two-pass CE, separate norm+residual.
    stats_off = CoatActCompStats()
    with monkeypatch.context() as mp:
        mp.setenv("HALO_COAT_LAZY_NORM", "0")
        mp.setenv("HALO_MUSE_SINGLE_PASS_LM_HEAD", "0")
        mp.setenv("HALO_MUSE_FUSED_TRITON_CE", "0")
        mp.setenv("HALO_COAT_SIBLING_DEDUP", "0")
        mp.setenv("HALO_MUSE_1PASS_NORM", "0")
        mp.setenv("HALO_MUSE_RESIDUAL_ADD_NORM", "0")
        with (
            static_muse_chunked_loss(True),
            coat_actcomp_context(
                model_off, enabled=True, group_size=16, min_numel=1, min_last_dim=64, stats=stats_off
            ),
            muse_single_pass_lm_head_scale(0.5, guaranteed=True),
        ):
            out_off = model_off(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
            (out_off.loss * 0.5).backward()

    assert single_pass_calls == 2  # off run did not enter single-pass LM-head
    assert stats_off.dedup_hit_count == 0
    assert stats_off.packed_count > stats_on.packed_count

    # Exact parity on loss & chunked metrics; BF16 grad parity (two-pass CE packs lm_head hidden through COAT FP8).
    torch.testing.assert_close(out_on.loss, out_off.loss, atol=0, rtol=0)
    hits_on, ent_on, tok_on = out_on.chunked_loss_metrics
    hits_off, ent_off, tok_off = out_off.chunked_loss_metrics
    assert int(hits_on.item()) == int(hits_off.item())
    assert int(tok_on.item()) == int(tok_off.item()) == valid_tokens
    torch.testing.assert_close(ent_on, ent_off, atol=0, rtol=0)

    grads_on = {n: p.grad for n, p in model_on.named_parameters() if p.requires_grad}
    grads_off = {n: p.grad for n, p in model_off.named_parameters() if p.requires_grad}
    assert grads_on.keys() == grads_off.keys() and len(grads_on) > 0
    for name in sorted(grads_on):
        assert grads_on[name] is not None and grads_off[name] is not None
        assert torch.isfinite(grads_on[name]).all() and torch.isfinite(grads_off[name]).all()
        torch.testing.assert_close(grads_on[name], grads_off[name], atol=5e-4, rtol=5e-2, msg=f"grad mismatch: {name}")


def test_stack_muse_v4_cuda_graph_runner_composes_ws10b_scale_and_ws13_cache_flush():
    """CudaGraphSftRunner wires both WS10B single-pass LM-head scale and WS13 pre-capture empty_cache cleanly."""
    trainer = SimpleNamespace(
        args=_make_args(),
        accelerator=SimpleNamespace(num_processes=1, scaler=None),
        label_smoother=None,
        compute_loss_func=None,
        model=None,
        parallelism_config=_make_parallelism(),
        callback_handler=SimpleNamespace(callbacks=[]),
        optimizer=SimpleNamespace(),
        current_gradient_accumulation_steps=1,
        loss_is_scaled_for_ga=False,
    )
    runner = CudaGraphSftRunner(trainer, warmup_steps=2)
    scale = torch.tensor(0.25, dtype=torch.float32)
    assert runner._resolve_single_pass_lm_head_scale(scale) is scale

    # Disabling single-pass via fp16/scaler returns None cleanly.
    trainer.args.fp16 = True
    assert runner._resolve_single_pass_lm_head_scale(scale) is None


def test_stack_muse_v5_full_composition_ws10b_ws12v3_ws13_ws15_prefetch_and_mem_guard(monkeypatch):
    """Verify full stack-muse-v5 composition (WS10B + WS12 v3 + WS13 + WS15):
    1. WS15 default switches (HALO_MUSE_STREAM_WT_PCIE=auto, AUTO_MIN_CKPT=12, MIN_HOST_FREE_GB=12.0).
    2. WS10B single-pass LM-head backward (guaranteed=True AND guaranteed=False mismatch fallback) AND two-pass
       _ChunkedMuseLoss backward (both fused Triton CE and PyTorch fallback) all trigger WS15 layer-(K-1) async
       H2D prefetch at LM-head backward entry BEFORE final_norm and decoder backward, with zero double-fork.
    3. Full WS10B + WS12 v3 + WS13 + WS15 backward matches resident W^T bit-for-bit on loss & LoRA grads.
    4. Low host MemAvailable guard cleanly skips pinning without touching resident W^T or crashing.
    """
    for env_var in (
        "HALO_MUSE_SINGLE_PASS_LM_HEAD",
        "HALO_MUSE_FUSED_TRITON_CE",
        "HALO_MUSE_LOSS_CHUNK_ROWS",
        "HALO_COAT_SIBLING_DEDUP",
        "HALO_MUSE_1PASS_NORM",
        "HALO_MUSE_RESIDUAL_ADD_NORM",
        "HALO_MUSE_PERSISTENT_BWD_AMAX",
        "HALO_MUSE_DIRECT_COAT",
        "HALO_MUSE_STREAM_WT_PCIE",
        "HALO_MUSE_STREAM_WT_AUTO_MIN_CKPT",
        "HALO_MUSE_STREAM_WT_MIN_HOST_FREE_GB",
    ):
        monkeypatch.delenv(env_var, raising=False)

    assert muse_stream_wt_pcie_mode() == "auto"
    assert muse_stream_wt_auto_min_ckpt() == 12
    assert muse_stream_wt_min_host_free_gb() == 12.0

    lowp_mod.clear_sm120_dense_weight_cache()
    try:

        def _build_v5_model():
            base = _tiny_muse_model(num_layers=4)
            apply_muse_glimmer_pointwise(base)
            base.lm_head.weight.requires_grad_(False)
            model = (
                get_peft_model(
                    base,
                    LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=_LORA_TEXT_REGEX),
                )
                .to(torch.bfloat16)
                .train()
            )
            patch_peft_lora_linear()
            install_muse_chunked_loss(base)
            return base, model

        base_res, model_res = _build_v5_model()
        base_str, model_str = _build_v5_model()
        model_str.load_state_dict(model_res.state_dict())

        # Populate synthetic cached bwd_t on all 4 decoder layers of model_str so WS15 activates over 4 layers.
        resolved = wt_stream_mod.resolve_text_decoder_backbone_and_layers(model_str)
        assert resolved is not None
        backbone, layers = resolved
        assert len(layers) == 4
        for layer in layers:
            for param in layer.parameters():
                if param.requires_grad or param.ndim != 2:
                    continue
                q_dummy = torch.zeros((128, 64), dtype=torch.uint8)
                s_dummy = torch.ones((128, 8), dtype=torch.float8_e4m3fn)
                pts_dummy = torch.ones((1,), dtype=torch.float32)
                mat = wt_stream_mod.QuantizedMatrix(
                    qdata=q_dummy, scale=s_dummy, quant_format="nvfp4", per_tensor_scale=pts_dummy
                )
                fp = (id(param), param.shape, param.dtype, "mxfp8", "nvfp4")
                lowp_mod._dense_weight_cache[id(param)] = (
                    fp,
                    lowp_mod._CachedDenseWeight(fingerprint=fp, fwd=mat, bwd_t=mat),
                )

        # Verify MemAvailable safety guard skips activation cleanly when host RAM is below pinned + 6 GB headroom.
        collected = lowp_mod._collect_streamable_layer_bwd_entries(model_str, allow_cpu=True)
        assert collected is not None
        _bb, _ls, _le, _dev = collected
        with monkeypatch.context() as mp:
            mp.setattr(wt_stream_mod, "find_host_mem_available_bytes", lambda: 4_000_000_000)
            skipped_streamer, skipped_saved = wt_stream_mod.build_sm120_wt_streamer(
                model_str,
                layer_cached_entries=_le,
                backbone=_bb,
                layer_modules=_ls,
                device=_dev,
                use_pinned=True,
            )
        assert skipped_streamer is None and skipped_saved == 0
        assert not wt_stream_mod.is_sm120_wt_streaming_active(model_str)

        # Activate WS15 streaming on model_str (allow_cpu=True for deterministic CPU composition test).
        saved_bytes = lowp_mod.activate_sm120_wt_pcie_streaming(model_str, allow_cpu=True)
        assert saved_bytes > 0
        streamer = wt_stream_mod.find_sm120_wt_streamer(model_str)
        assert streamer is not None and streamer.num_layers == 4

        vocab = base_str.config.text_config.vocab_size
        ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(77))
        labels = ids.clone()
        labels[:, :4] = -100
        valid_tokens = int((labels[:, 1:] != -100).sum().item())
        num_items = torch.tensor(float(valid_tokens), dtype=torch.float32)

        # Track exact ordering: LM-head notify_sm120_wt_backward_start MUST fire before final_norm backward!
        order_log: list[str] = []
        orig_notify = muse_upstream_mod.notify_sm120_wt_backward_start

        def _traced_notify(device=None):
            order_log.append("lm_head_notify")
            return orig_notify(device)

        monkeypatch.setattr(muse_upstream_mod, "notify_sm120_wt_backward_start", _traced_notify)

        def _norm_fwd_hook(_mod, _args, out):
            if isinstance(out, torch.Tensor) and out.requires_grad:
                out.register_hook(lambda _g: order_log.append("final_norm_bwd"))

        norm_handle = backbone.norm.register_forward_hook(_norm_fwd_hook)
        try:
            # --- Case A: WS10B single-pass guaranteed=True + WS13 sibling COAT dedup + WS12 v3 + WS15 ---
            order_log.clear()
            trace_a = streamer.enable_trace(clear=True)
            stats_str = CoatActCompStats()
            with (
                static_muse_chunked_loss(True),
                coat_actcomp_context(
                    model_str, enabled=True, group_size=16, min_numel=1, min_last_dim=64, stats=stats_str
                ),
                muse_single_pass_lm_head_scale(0.5, guaranteed=True),
            ):
                out_str = model_str(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
                (out_str.loss * 0.5).backward()

            assert order_log[:2] == ["lm_head_notify", "final_norm_bwd"], f"unexpected order: {order_log}"
            assert trace_a[:2] == [("fork", -1, -1), ("copy_h2d", 3, 1)], f"layer-3 prefetch missed: {trace_a[:4]}"
            assert sum(1 for op, _, _ in trace_a if op == "fork") == 1
            assert wt_stream_mod.join_sm120_wt_copy_streams(torch.device("cpu")) == 0
            assert stats_str.dedup_hit_count + stats_str.lazy_norm_hit_count > 0

            # Parity check vs resident model_res under identical WS10B + WS12 v3 + WS13 setup.
            stats_res = CoatActCompStats()
            with (
                static_muse_chunked_loss(True),
                coat_actcomp_context(
                    model_res, enabled=True, group_size=16, min_numel=1, min_last_dim=64, stats=stats_res
                ),
                muse_single_pass_lm_head_scale(0.5, guaranteed=True),
            ):
                out_res = model_res(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
                (out_res.loss * 0.5).backward()

            torch.testing.assert_close(out_str.loss, out_res.loss, atol=0, rtol=0)
            for name, p_str in model_str.named_parameters():
                if p_str.requires_grad:
                    torch.testing.assert_close(
                        p_str.grad, model_res.get_parameter(name).grad, atol=0, rtol=0, msg=f"v5 mismatch: {name}"
                    )

            # --- Case B: WS10B single-pass guaranteed=False with grad_loss mismatch fallback ---
            model_str.zero_grad(set_to_none=True)
            order_log.clear()
            trace_b = streamer.enable_trace(clear=True)
            with (
                static_muse_chunked_loss(True),
                muse_single_pass_lm_head_scale(0.5, guaranteed=False),
            ):
                out_b = model_str(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
                (out_b.loss * 0.25).backward()  # mismatches 0.5 -> triggers fallback _chunked_muse_loss_backward

            assert order_log[:2] == ["lm_head_notify", "final_norm_bwd"], f"fallback order wrong: {order_log}"
            assert trace_b[:2] == [("fork", -1, -1), ("copy_h2d", 3, 1)]
            assert sum(1 for op, _, _ in trace_b if op == "fork") == 1

            # --- Case C: Two-pass _ChunkedMuseLoss backward (PyTorch fallback AND mocked fused Triton CE) ---
            model_str.zero_grad(set_to_none=True)
            order_log.clear()
            trace_c = streamer.enable_trace(clear=True)
            with monkeypatch.context() as mp:
                mp.setenv("HALO_MUSE_SINGLE_PASS_LM_HEAD", "0")
                mp.setenv("HALO_MUSE_FUSED_TRITON_CE", "0")
                out_c = model_str(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
                out_c.loss.backward()

            assert order_log[:2] == ["lm_head_notify", "final_norm_bwd"], f"two-pass order wrong: {order_log}"
            assert trace_c[:2] == [("fork", -1, -1), ("copy_h2d", 3, 1)]
            assert sum(1 for op, _, _ in trace_c if op == "fork") == 1

            # Mocked fused Triton CE inside _SinglePassChunkedMuseLoss + _ChunkedMuseLoss verifies prefetch fires
            # BEFORE _run_fused_triton_ce_chunks backward executes.
            model_str.zero_grad(set_to_none=True)
            order_log.clear()
            trace_d = streamer.enable_trace(clear=True)
            orig_run_fused = muse_upstream_mod._run_fused_triton_ce_chunks

            def _fake_fused_chunks(
                hidden,
                weight,
                targets,
                transform,
                chunk_rows,
                *,
                out_dtype,
                grad_scale=None,
                need_metrics=False,
                need_hidden_grad=False,
                need_weight_grad=False,
            ):
                if need_hidden_grad and not need_metrics:
                    order_log.append("fused_triton_ce_bwd")
                total = hidden.new_zeros((), dtype=torch.float32) if need_metrics else None
                hits = targets.new_zeros(()) if need_metrics else None
                entropy = hidden.new_zeros((targets.numel(),), dtype=torch.float32) if need_metrics else None
                gh = torch.ones_like(hidden) if need_hidden_grad else None
                gw = torch.zeros_like(weight) if need_weight_grad else None
                return total, hits, entropy, gh, gw

            with monkeypatch.context() as mp:
                mp.setenv("HALO_MUSE_SINGLE_PASS_LM_HEAD", "0")
                mp.setenv("HALO_MUSE_FUSED_TRITON_CE", "1")
                mp.setattr(muse_upstream_mod, "supports_muse_fused_triton_ce", lambda *_a, **_kw: True)
                mp.setattr(muse_upstream_mod, "_run_fused_triton_ce_chunks", _fake_fused_chunks)
                assert orig_run_fused is not None
                out_d = model_str(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
                out_d.loss.backward()

            assert order_log[:3] == ["lm_head_notify", "fused_triton_ce_bwd", "final_norm_bwd"], (
                f"fused Triton CE backward must see WS15 prefetch first: {order_log}"
            )
            assert trace_d[:2] == [("fork", -1, -1), ("copy_h2d", 3, 1)]
        finally:
            norm_handle.remove()
    finally:
        lowp_mod.clear_sm120_dense_weight_cache()


def test_stack_muse_v6_full_composition_cross_feature_interactions(monkeypatch):
    """Verify full v6 composition: lazy-norm COAT + backward residual-add norm + packed KV inside grouped
    LoRA forward/backward + fused sigmoid-gate o_proj pack-cache dedup + dynamic COAT-off switch + planner
    Step-3 lazy-norm scale floor + default switches."""
    for var in (
        "HALO_SM120_PREFER_FA2",
        "HALO_MUSE_LM_HEAD_NVFP4_BWD",
        "HALO_COAT_LAZY_NORM",
        "HALO_LORA_MULTIBRANCH_DROPOUT",
        "HALO_MUSE_MLP_MIDPASS_FUSION",
        "HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ",
        "HALO_MUSE_BWD_RESIDUAL_ADD_NORM",
        "HALO_MUSE_PACK_KV_BASE",
        "HALO_MUSE_LORAFUSION_BWD",
        "HALO_MUSE_GROUPED_PHILOX_FANIN",
    ):
        monkeypatch.delenv(var, raising=False)

    assert env_mod.sm120_prefer_fa2_enabled() is True
    assert env_mod.muse_lm_head_nvfp4_bwd_enabled() is True
    assert env_mod.coat_lazy_norm_enabled() is True
    assert env_mod.lora_multibranch_dropout_enabled() is False
    assert env_mod.muse_mlp_midpass_fusion_enabled() is True
    assert env_mod.muse_sigmoid_gate_fuse_oproj_enabled() is True
    assert env_mod.muse_bwd_residual_add_norm_enabled() is True
    assert env_mod.muse_pack_kv_base_enabled() is True
    assert env_mod.muse_lorafusion_bwd_enabled() is True
    assert env_mod.muse_grouped_philox_fanin_enabled() is True
    assert SINGLE_GPU_DENSE_BUDGET_FRACTION == 0.94
    assert STEP3_LAZY_NORM_COAT_SCALE_MIN == 0.40

    torch.manual_seed(606)
    base = _tiny_muse_model(num_layers=2).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model_v6 = get_peft_model(base, lora_cfg)
    with torch.no_grad():
        for name, param in model_v6.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.02)
    model_ref = copy.deepcopy(model_v6)
    patch_peft_lora_linear()
    apply_muse_glimmer_pointwise(model_v6)
    apply_muse_glimmer_pointwise(model_ref)
    assert fused_lora_mod.pack_model_frozen_kv_base_weights(model_v6) == 2

    grouped_packed_kv_calls = 0
    orig_grouped = fused_lora_mod.fused_grouped_lora_linear

    def _spy_grouped(x, specs, *, packed_kv_pair=None):
        nonlocal grouped_packed_kv_calls
        if packed_kv_pair is not None:
            grouped_packed_kv_calls += 1
        return orig_grouped(x, specs, packed_kv_pair=packed_kv_pair)

    monkeypatch.setattr(muse_family_mod, "fused_grouped_lora_linear", _spy_grouped)

    vocab_size = int(base.config.text_config.vocab_size)
    ids = torch.randint(0, vocab_size, (2, 8), generator=torch.Generator().manual_seed(607))
    labels = ids.clone()
    num_items = torch.tensor(int((labels[:, 1:] != -100).sum().item()))

    # 1. COAT=ON pass: bwd residual-add norm + lazy-norm COAT + packed-KV inside grouped LoRA + fused o_proj.
    coat_mod._reset_observed_lazy_centered_norm()
    stats_coat = CoatActCompStats()
    torch.manual_seed(901)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 901)
    with (
        static_muse_chunked_loss(True),
        coat_actcomp_context(model_v6, enabled=True, group_size=16, min_numel=1, min_last_dim=64, stats=stats_coat),
        muse_single_pass_lm_head_scale(1.0, guaranteed=True),
    ):
        out_coat = model_v6(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
        out_coat.loss.backward()

    assert grouped_packed_kv_calls == 2, (
        f"expected packed KV inside 4-way grouped LoRA for 2 layers, got {grouped_packed_kv_calls}"
    )
    assert stats_coat.lazy_norm_hit_count > 0, "centered_rms_norm_with_residual must feed LazyCenteredNormCoatRef"
    assert coat_mod.has_observed_lazy_centered_norm() is True

    # Parity vs kill-switched reference under the same COAT=ON + Philox seed.
    torch.manual_seed(901)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 901)
    with monkeypatch.context() as mp:
        mp.setenv("HALO_MUSE_BWD_RESIDUAL_ADD_NORM", "0")
        mp.setenv("HALO_MUSE_PACK_KV_BASE", "0")
        mp.setenv("HALO_MUSE_GROUPED_PHILOX_FANIN", "0")
        mp.setenv("HALO_MUSE_LORAFUSION_BWD", "0")
        mp.setenv("HALO_MUSE_MLP_MIDPASS_FUSION", "0")
        mp.setenv("HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ", "0")
        with (
            static_muse_chunked_loss(True),
            coat_actcomp_context(model_ref, enabled=True, group_size=16, min_numel=1, min_last_dim=64),
            muse_single_pass_lm_head_scale(1.0, guaranteed=True),
        ):
            out_ref = model_ref(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
            out_ref.loss.backward()

    torch.testing.assert_close(out_coat.loss, out_ref.loss, atol=2e-2, rtol=1e-2)
    checked_grads = 0
    for name, p_v6 in model_v6.named_parameters():
        if not p_v6.requires_grad:
            continue
        p_ref = model_ref.get_parameter(name)
        if p_ref.grad is None:
            assert p_v6.grad is None, f"unexpected grad on unused param: {name}"
            continue
        assert p_v6.grad is not None and torch.isfinite(p_v6.grad).all(), f"non-finite grad: {name}"
        cos = torch.nn.functional.cosine_similarity(p_v6.grad.float().flatten(), p_ref.grad.float().flatten(), dim=0)
        assert float(cos.item()) > 0.999, f"grad mismatch for {name}: cos={cos.item()}"
        checked_grads += 1
    assert checked_grads > 0

    # 2. Verify fused_sigmoid_gate_o_proj reuses cached COAT-packed attention when COAT=ON and switches cleanly to COAT=OFF.
    attn_t = torch.randn(2, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    gate_t = torch.randn(2, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    o_w = torch.randn(128, 128, dtype=torch.bfloat16)
    stats_oproj = CoatActCompStats()
    with coat_actcomp_context(None, enabled=True, group_size=16, min_numel=1, min_last_dim=16, stats=stats_oproj):
        packed_a = coat_mod.pack_bf16_to_coat_fp8(attn_t, group_size=16)
        coat_mod.register_active_coat_packed(attn_t, packed_a)
        y_on = muse_kernels_mod.fused_sigmoid_gate_o_proj(attn_t, gate_t, o_w, None, allow_sm120_base=False)
        y_on.float().sum().backward()
    assert stats_oproj.dedup_hit_count == 1, "fused_sigmoid_gate_o_proj must reuse cached COAT-packed attention"

    # Dynamic switch to COAT=OFF (matching Step-3 disable_coat) activates the COAT=OFF o_proj path cleanly.
    attn_off = attn_t.detach().clone().requires_grad_(True)
    gate_off = gate_t.detach().clone().requires_grad_(True)
    with coat_actcomp_context(None, enabled=False):
        y_off = muse_kernels_mod.fused_sigmoid_gate_o_proj(attn_off, gate_off, o_w, None, allow_sm120_base=False)
        y_off.float().sum().backward()
    assert attn_off.grad is not None and gate_off.grad is not None

    # 3. Verify planner composition: 0.94 single-GPU budget + lazy-norm 0.40 scale floor relaxes to 0/52.
    gb = 10**9
    step2_step = StepMemory(
        peak=52 * gb,
        reserved_peak=54 * gb,
        non_torch_bytes=1 * gb,
        layer_recompute_bytes=1_000_000_000,
        layer_input_bytes=100_000_000,
        head_phase_peak=50 * gb,
        backward_peak=52 * gb,
    )
    step2_plan = InvocationCheckpointingPlan(
        layer_passes=(1,) * 52,
        invocation_checkpoints=(True,) * 15 + (False,) * 37,
        predicted_peak_bytes=86 * gb,
        budget_bytes=87 * gb,
    )
    res = resolve_step3_refinement(
        step2_step,
        step2_plan,
        step3_allocated_peak=64 * gb,
        step3_reserved_peak=65 * gb,
        total_device_bytes=102 * gb,
        non_torch_bytes=1 * gb,
        coat_active=True,
        lazy_norm_coat_active=True,
    )
    assert STEP3_LAZY_NORM_COAT_SCALE_MIN <= res.scale < 0.55
    assert res.plan.checkpointed_invocations == 0
    assert res.action == "relax"
    res_nolazy = resolve_step3_refinement(
        step2_step,
        step2_plan,
        step3_allocated_peak=64 * gb,
        step3_reserved_peak=65 * gb,
        total_device_bytes=102 * gb,
        non_torch_bytes=1 * gb,
        coat_active=True,
        lazy_norm_coat_active=False,
    )
    assert res_nolazy.scale == pytest.approx(0.55)


def test_muse_glimmer_lowp_lmhead_and_w6a8_defaults_and_text_decoder_scope(monkeypatch):
    """Verify Muse Glimmer's SM120 low-precision defaults are active together and W6A8 forward packing stays strictly
    scoped to frozen text-decoder dense projections without touching lm_head or vision adapters."""
    for var in (
        "HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES",
        "HALO_MUSE_LM_HEAD_NVFP4_BWD",
        "HALO_SM120_DENSE_W6A8_FWD",
        "HALO_MUSE_LM_HEAD_FWD_LOWP",
        "HALO_MUSE_FUSED_QK_ROPE",
        "HALO_SM120_DENSE_LOWP",
        "HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert env_mod.muse_lorafusion_bwd_min_dy_bytes() == 64_000_000
    assert env_mod.muse_lm_head_nvfp4_bwd_enabled() is True
    assert env_mod.sm120_dense_w6a8_fwd_enabled() is True
    assert env_mod.muse_lm_head_fwd_lowp_mode() == "mxfp8"
    assert env_mod.muse_fused_qk_rope_enabled() is True

    base = _tiny_muse_model(num_layers=2).to(torch.bfloat16)
    base.lm_head.weight.requires_grad_(False)
    model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=_LORA_TEXT_REGEX),
    ).train()
    discovered = discover_sm120_dense_lora_modules(model, respect_min_params=False)
    plain = discover_sm120_dense_plain_linear_modules(
        model,
        respect_min_params=False,
        exclude_weight_ids={id(lin.weight) for _, _, lin in discovered},
    )
    assert len(discovered) == 2 * 7
    assert len(plain) == 2

    monkeypatch.setattr(lowp_mod, "_has_quack_mxfp6_e2m3_packed", lambda: True)
    for _, leaf, lin in [*discovered, *plain]:
        assert lowp_mod.is_sm120_w6a8_fwd_weight(lin.weight) is True
        assert resolve_sm120_dense_formats(proj_names=(leaf,), weight=lin.weight) == ("mxfp6_e2m3_packed", "nvfp4")

    # lm_head and vision adapters must never be opted into W6A8 even when respect_min_params=False.
    assert lowp_mod.is_sm120_w6a8_fwd_weight(base.lm_head.weight) is False
    assert resolve_sm120_dense_formats(proj_names=("lm_head",), weight=base.lm_head.weight) == ("mxfp8", "nvfp4")
    vis_base = _tiny_muse_model(num_layers=2).to(torch.bfloat16)
    vis_model = get_peft_model(
        vis_base,
        LoraConfig(r=4, lora_alpha=8, target_modules=r".*vision_tower\..*(q_proj|k_proj|v_proj|out_proj)"),
    ).train()
    vis_discovered = discover_sm120_dense_lora_modules(vis_model, respect_min_params=False)
    assert len(vis_discovered) > 0
    for _, _, lin in vis_discovered:
        assert lowp_mod.is_sm120_w6a8_fwd_weight(lin.weight) is False


def test_muse_glimmer_combined_mxfp8_fwd_and_nvfp4_topk8_bwd_composition(monkeypatch):
    """Verify unpadded MXFP8 LM-head forward and exact target + top-8 NVFP4-SR backward execute together cleanly
    in both single-pass and two-pass chunked CE, keep two-pass saved hidden lossless under COAT, check extra_bytes
    headroom on cache hits as well as misses, and evict fresh NVFP4 packs if scratch allocation fails."""
    monkeypatch.delenv("HALO_MUSE_LM_HEAD_FWD_LOWP", raising=False)
    monkeypatch.delenv("HALO_MUSE_LM_HEAD_NVFP4_BWD", raising=False)
    monkeypatch.delenv("HALO_MUSE_FUSED_TRITON_CE", raising=False)
    monkeypatch.delenv("HALO_MUSE_SINGLE_PASS_LM_HEAD", raising=False)
    muse_upstream_mod._clear_mxfp8_fwd_chunk_scratch()
    muse_upstream_mod._clear_nvfp4_chunk_scratch()

    torch.manual_seed(707)
    rows, hidden_dim, vocab_size = 16, 128, 128
    hidden_sp = torch.randn((rows, hidden_dim), dtype=torch.bfloat16, requires_grad=True)
    hidden_tp = hidden_sp.detach().clone().requires_grad_(True)
    weight = torch.randn((vocab_size, hidden_dim), dtype=torch.bfloat16) * 0.1
    targets = torch.randint(0, vocab_size, (rows,), dtype=torch.int64)
    targets[0] = -100
    targets[7] = -100
    transform = HeadTransform(logit_scale=0.5, softcap=20.0)
    denominator = float((targets != -100).sum().item())

    w_q_ref, w_sf_ref = lowp_mod.quantize_mxfp8_blocked_ref(weight)
    fake_w_fwd = lowp_mod._QuantizedMatrix(qdata=w_q_ref, scale=w_sf_ref, quant_format="mxfp8")
    fake_w_bwd = object()
    w_deq_fwd = lowp_mod.dequantize_mxfp8_blocked_ref(w_q_ref, w_sf_ref)

    calls: list[str] = []
    nvfp4_extra_bytes_seen: list[int] = []
    evicted_nvfp4: list[int] = []

    def _fake_quantize_mxfp8(x_2d, *, q_out=None, sf_out=None):
        calls.append("mxfp8_quant")
        q_x, sf_x = lowp_mod.quantize_mxfp8_blocked_ref(x_2d)
        if q_out is not None:
            q_out.copy_(q_x)
            q_x = q_out
        if sf_out is not None:
            sf_out.copy_(sf_x)
            sf_x = sf_out
        return q_x, sf_x

    def _fake_quack_mxfp8_mm(a_qdata, a_scale, b_q, *, out_dtype=torch.bfloat16, out=None):
        calls.append("mxfp8_mm")
        a_deq = lowp_mod.dequantize_mxfp8_blocked_ref(a_qdata, a_scale)
        res = torch.mm(a_deq, w_deq_fwd.t()).to(out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _fake_split_nvfp4_ce(
        raw,
        chunk_targets,
        *,
        grad_scale,
        logit_scale,
        softcap,
        ignore_index,
        return_entropy,
        return_hits,
        loss_out,
        entropy_out,
        hits_out,
        q_out,
        sf_out,
        pts_out,
        row_m_out,
        row_log_d_out,
        row_amax_out,
        target_coeff_out,
        topk_idx_out,
        topk_coeff_out,
    ):
        calls.append("split_nvfp4_ce")
        assert topk_idx_out.shape == (raw.shape[0], MUSE_CE_SPLIT_TOP_K)
        assert topk_coeff_out.shape == (raw.shape[0], MUSE_CE_SPLIT_TOP_K)
        with torch.enable_grad(), muse_upstream_mod._bypass_coat_saved_tensors_hooks():
            raw_leaf = raw.detach().requires_grad_()
            logits = transform.scale_logits(raw_leaf)
            losses = torch.nn.functional.cross_entropy(
                logits.float(), chunk_targets, ignore_index=ignore_index, reduction="none"
            )
            (grad_raw,) = torch.autograd.grad(losses.sum(), raw_leaf, grad_scale)
        loss_out.copy_(losses.detach())
        valid = chunk_targets != ignore_index
        if hits_out is not None:
            hits_out.copy_(((logits.detach().argmax(dim=-1) == chunk_targets) & valid).to(hits_out.dtype))
        if entropy_out is not None:
            probs = torch.softmax(logits.detach().float(), dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-30))).sum(dim=-1)
            entropy_out.copy_(torch.where(valid, ent, torch.zeros_like(ent)))
        # Carry exact grad_raw through topk_idx/target_coeff zero-split surrogate so quack_nvfp4_mm + add_target_rows
        # verify full wiring end-to-end on CPU.
        q_out.zero_()
        sf_out.zero_()
        pts_out.fill_(1.0)
        row_m_out.zero_()
        row_log_d_out.zero_()
        row_amax_out.zero_()
        target_coeff_out.zero_()
        topk_idx_out.fill_(-1)
        topk_coeff_out.zero_()
        _fake_split_nvfp4_ce._last_grad_raw = grad_raw.detach()  # type: ignore[attr-defined]

    def _fake_quack_nvfp4_mm(q_buf, sf_buf, pts_buf, w_bwd, *, out_dtype=torch.bfloat16, out=None):
        calls.append("nvfp4_bwd_mm")
        assert w_bwd is fake_w_bwd
        res = torch.mm(_fake_split_nvfp4_ce._last_grad_raw.to(out_dtype), weight.to(out_dtype))  # type: ignore[attr-defined]
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _fake_add_target_rows(dh_smooth, w, chunk_targets, target_coeff, *, topk_idx, topk_coeff, out, ignore_index):
        calls.append("add_target_rows")
        assert topk_idx.shape[1] == MUSE_CE_SPLIT_TOP_K
        assert topk_coeff.shape[1] == MUSE_CE_SPLIT_TOP_K
        out.copy_(dh_smooth)
        return out

    def _fake_inplace_ce(
        raw,
        chunk_targets,
        *,
        grad_scale,
        logit_scale,
        softcap,
        ignore_index,
        compute_grad,
        return_entropy,
        return_hits,
        loss_out,
        entropy_out,
        hits_out,
    ):
        calls.append("inplace_ce_fwd" if not compute_grad else "inplace_ce_bwd")
        with torch.enable_grad(), muse_upstream_mod._bypass_coat_saved_tensors_hooks():
            raw_leaf = raw.detach().requires_grad_()
            logits = transform.scale_logits(raw_leaf)
            losses = torch.nn.functional.cross_entropy(
                logits.float(), chunk_targets, ignore_index=ignore_index, reduction="none"
            )
            grad_raw = torch.autograd.grad(losses.sum(), raw_leaf, grad_scale)[0] if compute_grad else None
        loss_out.copy_(losses.detach())
        valid = chunk_targets != ignore_index
        if hits_out is not None:
            hits_out.copy_(((logits.detach().argmax(dim=-1) == chunk_targets) & valid).to(hits_out.dtype))
        if entropy_out is not None:
            probs = torch.softmax(logits.detach().float(), dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-30))).sum(dim=-1)
            entropy_out.copy_(torch.where(valid, ent, torch.zeros_like(ent)))
        if grad_raw is not None:
            raw.copy_(grad_raw.to(raw.dtype))

    def _fake_get_nvfp4_bwd(w, *, extra_bytes=0):
        nvfp4_extra_bytes_seen.append(int(extra_bytes))
        return fake_w_bwd

    monkeypatch.setattr(muse_upstream_mod, "supports_muse_fused_triton_ce", lambda *_a, **_kw: True)
    monkeypatch.setattr(muse_upstream_mod, "supports_sm120_mxfp8_fwd_only_weight", lambda _w: True)
    monkeypatch.setattr(muse_upstream_mod, "supports_sm120_nvfp4_bwd_only_weight", lambda _w: True)
    monkeypatch.setattr(muse_upstream_mod, "has_sm120_mxfp8_fwd_weight", lambda _w: False)
    monkeypatch.setattr(muse_upstream_mod, "get_or_build_sm120_mxfp8_fwd_weight", lambda *_a, **_kw: fake_w_fwd)
    monkeypatch.setattr(muse_upstream_mod, "has_sm120_nvfp4_bwd_weight", lambda _w: False)
    monkeypatch.setattr(muse_upstream_mod, "get_or_build_sm120_nvfp4_bwd_weight", _fake_get_nvfp4_bwd)
    monkeypatch.setattr(
        muse_upstream_mod,
        "evict_sm120_nvfp4_bwd_weight",
        lambda w: (evicted_nvfp4.append(id(w)) or True),
    )
    monkeypatch.setattr(muse_upstream_mod, "quantize_2d_mxfp8_cuda", _fake_quantize_mxfp8)
    monkeypatch.setattr(muse_upstream_mod, "quack_mxfp8_mm", _fake_quack_mxfp8_mm)
    monkeypatch.setattr(muse_upstream_mod, "muse_fused_softcap_ce_split_nvfp4_sr", _fake_split_nvfp4_ce)
    monkeypatch.setattr(muse_upstream_mod, "quack_nvfp4_mm", _fake_quack_nvfp4_mm)
    monkeypatch.setattr(muse_upstream_mod, "muse_lm_head_add_target_rows", _fake_add_target_rows)
    monkeypatch.setattr(muse_upstream_mod, "muse_fused_softcap_ce_inplace", _fake_inplace_ce)

    try:
        # 1. Single-pass combined MXFP8 fwd + top-8 NVFP4-SR bwd (2 chunks of 8 rows).
        with muse_single_pass_lm_head_scale(1.0, guaranteed=True):
            loss_sp, hits_sp, ent_sp = muse_upstream_mod._apply_chunked_muse_loss(
                hidden_sp, weight, targets, denominator, transform, chunk_rows=8
            )
            loss_sp.backward()

        assert calls == [
            "mxfp8_quant",
            "mxfp8_mm",
            "split_nvfp4_ce",
            "nvfp4_bwd_mm",
            "add_target_rows",
            "mxfp8_quant",
            "mxfp8_mm",
            "split_nvfp4_ce",
            "nvfp4_bwd_mm",
            "add_target_rows",
        ]
        # First call must pass scratch + logits-tile headroom bytes into NVFP4 admission.
        logits_tile_bytes = 8 * vocab_size * torch.bfloat16.itemsize
        assert len(nvfp4_extra_bytes_seen) == 1 and nvfp4_extra_bytes_seen[0] > logits_tile_bytes

        # 2. Two-pass combined MXFP8 fwd + top-8 NVFP4-SR bwd under active COAT, opting out of MXFP8 between fwd and
        # bwd: saved hidden must stay lossless (uncompressed by COAT) and ctx.mxfp8_fwd_plan must lock backward logits.
        calls.clear()
        coat_stats_tp = CoatActCompStats()
        with coat_actcomp_context(
            None,
            enabled=True,
            group_size=16,
            min_numel=1,
            min_last_dim=16,
            protected_storage_ptrs={weight.untyped_storage().data_ptr()},
            stats=coat_stats_tp,
        ):
            loss_tp, hits_tp, ent_tp = muse_upstream_mod._ChunkedMuseLoss.apply(
                hidden_tp, weight, targets, denominator, transform, 8
            )
            assert coat_stats_tp.packed_count == 0
            assert calls == [
                "mxfp8_quant",
                "mxfp8_mm",
                "inplace_ce_fwd",
                "mxfp8_quant",
                "mxfp8_mm",
                "inplace_ce_fwd",
            ]
            calls.clear()
            with monkeypatch.context() as mp:
                mp.setenv("HALO_MUSE_LM_HEAD_FWD_LOWP", "off")
                loss_tp.backward()
        assert calls == [
            "mxfp8_quant",
            "mxfp8_mm",
            "split_nvfp4_ce",
            "nvfp4_bwd_mm",
            "add_target_rows",
            "mxfp8_quant",
            "mxfp8_mm",
            "split_nvfp4_ce",
            "nvfp4_bwd_mm",
            "add_target_rows",
        ]
        # Second call reused cached NVFP4 scratch -> extra_bytes equals the live logits tile only.
        assert nvfp4_extra_bytes_seen[-1] == logits_tile_bytes

        # Cache-hit extra_bytes headroom check must reject both cached MXFP8 and NVFP4 head packs when VRAM is tight.
        with monkeypatch.context() as mp:
            lowp_mod.clear_sm120_dense_weight_cache(weight)
            mp.setattr(lowp_mod, "supports_sm120_mxfp8_fwd_only_weight", lambda _w: True)
            mp.setattr(lowp_mod, "supports_sm120_nvfp4_bwd_only_weight", lambda _w: True)
            mp.setattr(lowp_mod, "_quantize_mxfp8_fwd_weight_cuda", lambda _w: fake_w_fwd)
            mp.setattr(lowp_mod, "_quantize_transposed_nvfp4_stripped_cuda", lambda _w, **_kw: fake_w_bwd)
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
            mp.setenv("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "0")
            mp.setattr(torch.cuda, "mem_get_info", lambda _dev: (40_000_000_000, 80_000_000_000))
            assert lowp_mod.get_or_build_sm120_mxfp8_fwd_weight(weight) is fake_w_fwd
            assert lowp_mod.get_or_build_sm120_nvfp4_bwd_weight(weight) is fake_w_bwd
            mp.setattr(torch.cuda, "mem_get_info", lambda _dev: (1_024, 80_000_000_000))
            assert lowp_mod.get_or_build_sm120_mxfp8_fwd_weight(weight, extra_bytes=2_048) is None
            assert lowp_mod.get_or_build_sm120_nvfp4_bwd_weight(weight, extra_bytes=2_048) is None
            mp.setattr(torch.cuda, "mem_get_info", lambda _dev: (40_000_000_000, 80_000_000_000))
            assert lowp_mod.get_or_build_sm120_mxfp8_fwd_weight(weight, extra_bytes=2_048) is fake_w_fwd
            assert lowp_mod.get_or_build_sm120_nvfp4_bwd_weight(weight, extra_bytes=2_048) is fake_w_bwd
            lowp_mod.clear_sm120_dense_weight_cache(weight)

        torch.testing.assert_close(loss_sp, loss_tp, atol=0.0, rtol=0.0)
        assert int(hits_sp.item()) == int(hits_tp.item())
        torch.testing.assert_close(ent_sp, ent_tp, atol=0.0, rtol=0.0)
        assert hidden_sp.grad is not None and hidden_tp.grad is not None
        torch.testing.assert_close(hidden_sp.grad, hidden_tp.grad, atol=0.0, rtol=0.0)

        # 3. Scratch OOM rollback: if NVFP4 chunk scratch allocation fails after fresh pack build, evict the fresh
        # NVFP4 pack cleanly and fall back to BF16 backward while keeping MXFP8 forward active.
        muse_upstream_mod._clear_nvfp4_chunk_scratch()
        calls.clear()
        evicted_nvfp4.clear()
        hidden_oom = hidden_sp.detach().clone().requires_grad_(True)
        with monkeypatch.context() as mp:
            mp.setattr(muse_upstream_mod, "_get_or_alloc_nvfp4_chunk_scratch", lambda *_a, **_kw: None)
            with muse_single_pass_lm_head_scale(1.0, guaranteed=True):
                loss_oom, _, _ = muse_upstream_mod._apply_chunked_muse_loss(
                    hidden_oom, weight, targets, denominator, transform, chunk_rows=8
                )
                loss_oom.backward()
        assert evicted_nvfp4 == [id(weight)], "fresh NVFP4 pack must be evicted if scratch allocation fails"
        assert calls == [
            "mxfp8_quant",
            "mxfp8_mm",
            "inplace_ce_bwd",
            "mxfp8_quant",
            "mxfp8_mm",
            "inplace_ce_bwd",
        ]
        assert hidden_oom.grad is not None
        torch.testing.assert_close(hidden_oom.grad, hidden_sp.grad, atol=0.0, rtol=0.0)
    finally:
        muse_upstream_mod._clear_mxfp8_fwd_chunk_scratch()
        muse_upstream_mod._clear_nvfp4_chunk_scratch()


def test_muse_glimmer_packed_kv_nocopy_and_fused_qk_rope_bhsd_composition(monkeypatch):
    """Verify zero-copy packed KV slices feed directly into fused BHSD qk_norm_rope with head-dim-aligned strides
    and compose cleanly with default Muse Glimmer optimizations in a full LoRA forward+backward step."""
    for var in (
        "HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES",
        "HALO_MUSE_LM_HEAD_NVFP4_BWD",
        "HALO_SM120_DENSE_W6A8_FWD",
        "HALO_MUSE_LM_HEAD_FWD_LOWP",
        "HALO_MUSE_FUSED_QK_ROPE",
        "HALO_MUSE_PACK_KV_BASE",
        "HALO_MUSE_GROUPED_PHILOX_FANIN",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Verify packed KV zero-copy slice stride alignment for fused BHSD qk_norm_rope.
    batch, seq_len, num_q_heads, num_kv_heads, head_dim = 2, 8, 4, 2, 16
    dk = num_kv_heads * head_dim
    dv = num_kv_heads * head_dim
    kv_base = torch.randn((batch * seq_len, dk + dv), dtype=torch.bfloat16)
    k_slice = kv_base[:, :dk].view(batch, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    row_aligned, sb, sh, ss, sd = muse_kernels_mod._pack_qk_bhsd_strides(k_slice, head_dim)
    assert row_aligned is True and sd == 1
    assert (sb, sh, ss) == (seq_len * (dk + dv) // head_dim, 1, (dk + dv) // head_dim)

    q_bhsd = (
        torch.randn((batch, seq_len, num_q_heads, head_dim), dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    )
    k_bhsd = k_slice.detach().requires_grad_(True)
    cos = torch.randn((batch, seq_len, head_dim), dtype=torch.bfloat16)
    sin = torch.randn((batch, seq_len, head_dim), dtype=torch.bfloat16)
    q_out, k_out = muse_kernels_mod.qk_norm_rope(q_bhsd, k_bhsd, cos, sin, scale=head_dim**-0.5, eps=1e-6)
    (q_out.float().sum() + k_out.float().sum()).backward()
    assert q_bhsd.grad is not None and k_bhsd.grad is not None
    assert torch.isfinite(q_bhsd.grad).all() and torch.isfinite(k_bhsd.grad).all()

    # 2. Full Muse Glimmer LoRA forward+backward parity with default optimizations enabled vs kill-switched reference.
    torch.manual_seed(709)
    base = _tiny_muse_model(num_layers=2).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model_opt = get_peft_model(base, lora_cfg)
    with torch.no_grad():
        for name, param in model_opt.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.02)
    model_ref = copy.deepcopy(model_opt)
    patch_peft_lora_linear()
    apply_muse_glimmer_pointwise(model_opt)
    apply_muse_glimmer_pointwise(model_ref)
    assert fused_lora_mod.pack_model_frozen_kv_base_weights(model_opt) == 2

    vocab_size = int(base.config.text_config.vocab_size)
    ids = torch.randint(0, vocab_size, (2, 8), generator=torch.Generator().manual_seed(711))
    labels = ids.clone()
    num_items = torch.tensor(int((labels[:, 1:] != -100).sum().item()))

    torch.manual_seed(909)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 909)
    with (
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(1.0, guaranteed=True),
    ):
        out_opt = model_opt(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
        out_opt.loss.backward()

    torch.manual_seed(909)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 909)
    with monkeypatch.context() as mp:
        mp.setenv("HALO_MUSE_FUSED_QK_ROPE", "0")
        mp.setenv("HALO_MUSE_PACK_KV_BASE", "0")
        mp.setenv("HALO_MUSE_LORAFUSION_BWD", "0")
        mp.setenv("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", "0")
        mp.setenv("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0")
        mp.setenv("HALO_MUSE_LM_HEAD_FWD_LOWP", "off")
        mp.setenv("HALO_SM120_DENSE_W6A8_FWD", "0")
        with (
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(1.0, guaranteed=True),
        ):
            out_ref = model_ref(input_ids=ids, labels=labels, num_items_in_batch=num_items, use_cache=False)
            out_ref.loss.backward()

    torch.testing.assert_close(out_opt.loss, out_ref.loss, atol=1e-2, rtol=1e-2)
    checked = 0
    for name, p_opt in model_opt.named_parameters():
        if not p_opt.requires_grad:
            continue
        p_ref = model_ref.get_parameter(name)
        if p_ref.grad is None:
            assert p_opt.grad is None, f"unexpected grad on unused param: {name}"
            continue
        assert p_opt.grad is not None and torch.isfinite(p_opt.grad).all(), f"non-finite grad: {name}"
        cos_sim = torch.nn.functional.cosine_similarity(
            p_opt.grad.float().flatten(), p_ref.grad.float().flatten(), dim=0
        )
        assert float(cos_sim.item()) > 0.999, f"grad mismatch for {name}: cos={cos_sim.item()}"
        checked += 1
    assert checked > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
