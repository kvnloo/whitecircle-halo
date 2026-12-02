"""Per-invocation gradient-checkpointing planning for looped decoders and unpacked SFT rows: numerical parity,
exact replay counts, per-invocation memory pricing, live-byte bounds, and unpacked 1k-32k budget scaling."""

from __future__ import annotations

import dataclasses
import functools
import json
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
    build_plan_context,
    build_plan_fingerprint,
    maybe_build_gradient_checkpointing_plan_callback,
    restore_invocation_recompute_floor,
)
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing, install_recompute_scopes
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    DENSE_BUDGET_FRACTION,
    EP_BUDGET_FRACTION,
    SINGLE_GPU_DENSE_BUDGET_FRACTION,
    SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION,
    UNPACKED_DENSE_BUDGET_FRACTION,
    UNPACKED_EP_BUDGET_FRACTION,
    GradientCheckpointingPlan,
    InvocationCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    apply_invocation_plan,
    build_invocation_order,
    build_per_layer_schedules,
    invocation_recompute_floor,
    plan_budget_bytes,
    plan_layers,
    predict_invocation_peak,
    predict_peak,
    refusal_reasons,
    reject_unplannable_run,
    resolve_invocation_plan,
    resolve_layer_passes,
    scale_step_memory_for_tokens,
)

GB = 1_000_000_000
INKLING2_MINI_PASSES = (1,) * 6 + (3,) * 12 + (1,) * 6
FINGERPRINT = {"model_type": "inkling2_loop_text", "max_length": 4096, "world_size": 1}


class _LiveBytes(TorchDispatchMode):
    """Exact live tensor bytes tracked via storage weakrefs, used as a CPU stand-in for CUDA allocator stats."""

    def __init__(self) -> None:
        super().__init__()
        self.live: dict[int, int] = {}
        self.cur = 0
        self.peak = 0

    def _add(self, tensor) -> None:
        if isinstance(tensor, torch.Tensor):
            storage = tensor.untyped_storage()
            key = storage.data_ptr()
            if key not in self.live and storage.nbytes():
                self.live[key] = storage.nbytes()
                self.cur += storage.nbytes()
                self.peak = max(self.peak, self.cur)
                weakref.finalize(storage, self._free, key)

    def _free(self, key: int) -> None:
        self.cur -= self.live.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tree_map(self._add, out)
        return out

    def reset_peak(self) -> None:
        self.peak = self.cur


class _ToyLoopLayer(GradientCheckpointingLayer):
    """Minimal nonlinear decoder block subclassing transformers' ``GradientCheckpointingLayer``."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.up = nn.Linear(hidden, intermediate)
        self.down = nn.Linear(intermediate, hidden)
        self.call_count = 0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        h = self.norm(hidden_states)
        h = torch.nn.functional.silu(self.up(h))
        return hidden_states + self.down(h)


class _ToyLoopedBackbone(nn.Module):
    """Runs ``num_layers`` unique decoder layers for ``num_passes`` full loops (total ``num_layers * num_passes``
    invocations), with an optional mid-forward failure trigger to test cursor reset on exception recovery."""

    def __init__(self, num_layers: int, num_passes: int, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyLoopLayer(hidden, intermediate) for _ in range(num_layers)])
        self.num_passes = num_passes
        self.fail_on_invocation: int | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        invocation = 0
        for _ in range(self.num_passes):
            for layer in self.layers:
                if self.fail_on_invocation is not None and invocation == self.fail_on_invocation:
                    raise RuntimeError("injected mid-forward failure")
                hidden_states = layer(hidden_states)
                invocation += 1
        return hidden_states


class _ToyLoopedModel(nn.Module):
    """Minimal looped causal model compatible with ``plan_layers`` and ``resolve_layer_passes``."""

    def __init__(
        self,
        *,
        num_layers: int = 3,
        num_passes: int = 4,
        vocab: int = 64,
        hidden: int = 32,
        intermediate: int = 64,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers,
            loop_num_passes=num_passes,
            loop_layer_index_start=0,
            loop_layer_index_end=num_layers,
        )
        self.embed = nn.Embedding(vocab, hidden)
        self.model = _ToyLoopedBackbone(num_layers, num_passes, hidden, intermediate)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def enable_checkpointing(self, *, use_reentrant: bool) -> None:
        ckpt_fn = functools.partial(checkpoint, use_reentrant=use_reentrant)
        for layer in self.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = ckpt_fn
        install_recompute_scopes(self)

    def reset_call_counts(self) -> None:
        for layer in self.model.layers:
            layer.call_count = 0

    def total_call_count(self) -> int:
        return sum(layer.call_count for layer in self.model.layers)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(input_ids)
        hidden = self.model(hidden)
        return self.head(hidden)


def _step_loss_and_grads(model: _ToyLoopedModel, input_ids: torch.Tensor) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    model.reset_call_counts()
    logits = model(input_ids)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1)
    )
    loss.backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.requires_grad}
    return loss.item(), grads


def _base_context(**overrides) -> PlanContext:
    defaults = {
        "num_layers": 24,
        "gradient_checkpointing": True,
        "every_n_layers_configured": False,
        "offload": False,
        "pp_size": 1,
        "torch_compile": False,
        "trains_on_generated_rollouts": False,
        "auto_find_batch_size": False,
        "packed_rows": True,
        "multimodal_rows": False,
        "ep_group_size": 1,
        "looped_layers": False,
        "fingerprint": FINGERPRINT,
    }
    return PlanContext(**{**defaults, **overrides})


def _step_memory(**overrides) -> StepMemory:
    defaults = {
        "peak": 100,
        "head_phase_peak": 90,
        "backward_peak": 100,
        "layer_recompute_bytes": 11,
        "layer_input_bytes": 1,
        "reserved_peak": 100,
        "non_torch_bytes": 0,
    }
    return StepMemory(**{**defaults, **overrides})


def _tiny_inkling2_loop() -> Inkling2LoopForCausalLM:
    """Tiny 6-layer Inkling-2-Mini topology: 2 pre-loop + 2 looped x 3 passes + 2 post-loop = 10 invocations."""
    torch.manual_seed(0)
    config = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        n_layers_per_attn_res_block=2,
        loop_message_gate_rank=8,
        relative_bias_dim=8,
        relative_max_distance=16,
        swa_relative_max_distance=8,
        sliding_window=8,
        max_position_embeddings=64,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        attn_implementation="eager",
    )
    return Inkling2LoopForCausalLM(config).train()


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_looped_toy_model_partial_invocation_loss_and_grad_parity(use_reentrant):
    """3 unique layers x 4 loops = 12 invocations: every partial checkpoint count matches full checkpointing in
    loss and every parameter gradient, while executing exactly ``12 + checkpointed`` total layer calls."""
    torch.manual_seed(42)
    ref = _ToyLoopedModel(num_layers=3, num_passes=4).train()
    ref.enable_checkpointing(use_reentrant=use_reentrant)
    model = _ToyLoopedModel(num_layers=3, num_passes=4).train()
    model.load_state_dict(ref.state_dict())
    model.enable_checkpointing(use_reentrant=use_reentrant)

    assert resolve_layer_passes(model) == (4, 4, 4)
    input_ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(7))
    ref_loss, ref_grads = _step_loss_and_grads(ref, input_ids)
    assert ref.total_call_count() == 24  # 12 forward + 12 backward recomputes

    max_grad_diff = 0.0
    max_loss_diff = 0.0
    for checkpointed in (0, 1, 3, 5, 7, 9, 11, 12):
        plan = InvocationCheckpointingPlan(
            layer_passes=(4, 4, 4),
            invocation_checkpoints=(True,) * checkpointed + (False,) * (12 - checkpointed),
            predicted_peak_bytes=0,
            budget_bytes=0,
        )
        applied = apply_invocation_plan(model, plan)
        assert applied == checkpointed
        # Scoped checkpoint marker must remain intact across every switch.
        for layer in plan_layers(model):
            assert getattr(layer._gradient_checkpointing_func, "_ep_scoped", False)
        loss, grads = _step_loss_and_grads(model, input_ids)
        assert model.total_call_count() == 12 + checkpointed, checkpointed
        max_loss_diff = max(max_loss_diff, abs(loss - ref_loss))
        assert abs(loss - ref_loss) <= 1e-6, (checkpointed, loss, ref_loss)
        for name, ref_grad in ref_grads.items():
            diff = (grads[name] - ref_grad).abs().max().item()
            max_grad_diff = max(max_grad_diff, diff)
            assert torch.allclose(grads[name], ref_grad, atol=1e-6, rtol=1e-5), (checkpointed, name, diff)
    assert max_loss_diff <= 1e-6 and max_grad_diff <= 1e-6


def test_looped_toy_model_frozen_embeddings_lora_style_parity():
    """With frozen embeddings and frozen outer projections (LoRA-style), partial invocation checkpointing under
    reentrant mode still propagates exact gradients to trainable parameters."""
    torch.manual_seed(11)
    ref = _ToyLoopedModel(num_layers=3, num_passes=4).train()
    for name, param in ref.named_parameters():
        if name.startswith(("embed.", "head.")):
            param.requires_grad_(False)
    ref.enable_checkpointing(use_reentrant=True)

    model = _ToyLoopedModel(num_layers=3, num_passes=4).train()
    model.load_state_dict(ref.state_dict())
    for name, param in model.named_parameters():
        if name.startswith(("embed.", "head.")):
            param.requires_grad_(False)
    model.enable_checkpointing(use_reentrant=True)

    input_ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(3))
    ref_loss, ref_grads = _step_loss_and_grads(ref, input_ids)
    assert ref_grads and all(g.abs().sum() > 0 for g in ref_grads.values())

    for checkpointed in (0, 4, 7, 10):
        plan = InvocationCheckpointingPlan(
            layer_passes=(4, 4, 4),
            invocation_checkpoints=(True,) * checkpointed + (False,) * (12 - checkpointed),
            predicted_peak_bytes=0,
            budget_bytes=0,
        )
        apply_invocation_plan(model, plan)
        loss, grads = _step_loss_and_grads(model, input_ids)
        assert model.total_call_count() == 12 + checkpointed
        assert abs(loss - ref_loss) <= 1e-6
        for name, ref_grad in ref_grads.items():
            assert torch.allclose(grads[name], ref_grad, atol=1e-6, rtol=1e-5), (checkpointed, name)


def test_cursor_resets_after_mid_forward_exception_and_policy_switch_is_idempotent():
    """A mid-forward exception must not leave mixed-schedule pass cursors misaligned on the next forward, and
    switching back to ``apply_checkpointing_policy`` cleanly unwraps every per-invocation wrapper."""
    torch.manual_seed(5)
    ref = _ToyLoopedModel(num_layers=3, num_passes=4).train()
    ref.enable_checkpointing(use_reentrant=True)
    model = _ToyLoopedModel(num_layers=3, num_passes=4).train()
    model.load_state_dict(ref.state_dict())
    model.enable_checkpointing(use_reentrant=True)
    input_ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(9))
    ref_loss, ref_grads = _step_loss_and_grads(ref, input_ids)

    plan = InvocationCheckpointingPlan(
        layer_passes=(4, 4, 4),
        invocation_checkpoints=(True,) * 7 + (False,) * 5,
        predicted_peak_bytes=0,
        budget_bytes=0,
    )
    apply_invocation_plan(model, plan)
    model.model.fail_on_invocation = 4
    with pytest.raises(RuntimeError, match="injected mid-forward failure"):
        model(input_ids)
    model.model.fail_on_invocation = None

    loss, grads = _step_loss_and_grads(model, input_ids)
    assert model.total_call_count() == 12 + 7
    assert abs(loss - ref_loss) <= 1e-6
    for name, ref_grad in ref_grads.items():
        assert torch.allclose(grads[name], ref_grad, atol=1e-6, rtol=1e-5), name

    # Idempotent re-application and clean unwrap back to legacy every_n_layers policy.
    apply_invocation_plan(model, plan)
    assert apply_checkpointing_policy(model, 1) == 3
    loss_full, grads_full = _step_loss_and_grads(model, input_ids)
    assert model.total_call_count() == 24
    assert abs(loss_full - ref_loss) <= 1e-6
    for name, ref_grad in ref_grads.items():
        assert torch.allclose(grads_full[name], ref_grad, atol=1e-6, rtol=1e-5), name


def test_real_inkling2_loop_model_partial_invocation_parity_and_replay_counts():
    """On a real tiny ``Inkling2LoopForCausalLM`` (2 pre + 2 looped x 3 passes + 2 post = 10 invocations), partial
    invocation checkpointing preserves exact loss and gradients and skips the exact number of recomputes."""
    ref = _tiny_inkling2_loop()
    enable_scoped_gradient_checkpointing(ref, gradient_checkpointing_kwargs={"use_reentrant": True})
    ref.enable_input_require_grads()

    model = _tiny_inkling2_loop()
    model.load_state_dict(ref.state_dict())
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()

    passes = resolve_layer_passes(model)
    assert passes == (1, 1, 3, 3, 1, 1)
    assert sum(passes) == 10

    calls = [0]
    for layer in plan_layers(model):
        layer.mlp.register_forward_hook(lambda *_args: calls.__setitem__(0, calls[0] + 1))

    ids = torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(13))
    ref.zero_grad(set_to_none=True)
    ref_loss = ref(input_ids=ids, labels=ids).loss
    ref_loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref.named_parameters() if p.grad is not None}

    for checkpointed in (0, 3, 5, 7, 10):
        plan = InvocationCheckpointingPlan(
            layer_passes=passes,
            invocation_checkpoints=(True,) * checkpointed + (False,) * (10 - checkpointed),
            predicted_peak_bytes=0,
            budget_bytes=0,
        )
        assert apply_invocation_plan(model, plan) == checkpointed
        calls[0] = 0
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        assert calls[0] == 10 + checkpointed, checkpointed
        assert abs(loss.item() - ref_loss.item()) <= 1e-6, checkpointed
        for name, ref_grad in ref_grads.items():
            grad = dict(model.named_parameters())[name].grad
            assert grad is not None and torch.allclose(grad, ref_grad, atol=1e-5, rtol=1e-4), (checkpointed, name)


def test_per_invocation_pricing_is_4x_unique_layers_for_48_vs_12_invocations():
    """12 unique layers looped 4 times (48 invocations) must price retained activation memory 4x higher than 12
    unique single-pass layers, and partial budgets skip only the exact number of invocations that fit."""
    step = _step_memory(
        peak=50 * GB,
        head_phase_peak=50 * GB,
        backward_peak=50 * GB,
        layer_recompute_bytes=1 * GB + 100_000_000,
        layer_input_bytes=100_000_000,
        reserved_peak=50 * GB,
    )
    delta = step.layer_recompute_bytes - step.layer_input_bytes
    assert delta == 1 * GB

    # 12 unique single-pass layers vs 12 unique layers x 4 loops (48 invocations)
    unique_passes = (1,) * 12
    looped_passes = (4,) * 12
    peak_12 = predict_peak(step, 12, CHECKPOINTING_OFF, layer_passes=unique_passes)
    peak_48 = predict_peak(step, 12, CHECKPOINTING_OFF, layer_passes=looped_passes)
    extra_12 = peak_12 - step.head_phase_peak
    extra_48 = peak_48 - step.head_phase_peak
    assert extra_12 == 12 * delta
    assert extra_48 == 48 * delta == 4 * extra_12

    # Partial budgets on 48 invocations: verify exact invocation count skipped at every boundary.
    for target_skipped in (0, 1, 7, 12, 23, 24, 35, 47, 48):
        budget = step.head_phase_peak + target_skipped * delta
        plan = resolve_invocation_plan(step, looped_passes, budget)
        assert plan.total_invocations == 48
        assert plan.skipped_invocations == target_skipped, (target_skipped, plan)
        assert plan.checkpointed_invocations == 48 - target_skipped
        assert plan.predicted_peak_bytes <= budget

    # Tight budget below full-checkpointed peak: safely falls back to 48/48 checkpointed (0 skipped).
    tight_plan = resolve_invocation_plan(step, looped_passes, step.peak - 1)
    assert tight_plan.checkpointed_invocations == 48
    assert tight_plan.skipped_invocations == 0


def test_inkling2_mini_invocation_order_and_partial_loop_schedules():
    """Inkling-2-Mini (6 pre + 12 looped x 3 + 6 post = 48 invocations) orders loop passes pass-major and assigns
    mixed per-pass schedules only to looped layers straddling the checkpoint boundary."""
    order = build_invocation_order(INKLING2_MINI_PASSES)
    assert len(order) == 48
    # Pre-loop 0..5, then loop pass 0 (6..17), pass 1 (6..17), pass 2 (6..17), then post-loop 18..23.
    assert order[:6] == tuple((i, 0) for i in range(6))
    assert order[6:18] == tuple((i, 0) for i in range(6, 18))
    assert order[18:30] == tuple((i, 1) for i in range(6, 18))
    assert order[30:42] == tuple((i, 2) for i in range(6, 18))
    assert order[42:48] == tuple((i, 0) for i in range(18, 24))

    # Checkpoint first 28 invocations, skip last 20 (2 from pass 1, 12 from pass 2, 6 post-loop).
    mask = (True,) * 28 + (False,) * 20
    schedules = build_per_layer_schedules(INKLING2_MINI_PASSES, mask)
    assert len(schedules) == 24
    assert all(schedules[i] == (True,) for i in range(6))
    assert all(schedules[i] == (True, True, False) for i in range(6, 16))
    assert all(schedules[i] == (True, False, False) for i in range(16, 18))
    assert all(schedules[i] == (False,) for i in range(18, 24))
    assert sum(sum(s) for s in schedules) == 28


def test_live_bytes_under_partial_invocation_checkpointing_stay_within_prediction():
    """Using an exact live-bytes ledger on the 3x4 looped model, predicted peaks bound measured peaks across partial
    invocation counts and grow proportionally with skipped invocations."""
    torch.manual_seed(0)
    model = _ToyLoopedModel(num_layers=3, num_passes=4, hidden=64, intermediate=256).train()
    model.enable_checkpointing(use_reentrant=True)
    input_ids = torch.randint(0, 64, (2, 32), generator=torch.Generator().manual_seed(1))

    # Measure fully checkpointed peak and single-invocation recompute bytes.
    tracker = _LiveBytes()
    recompute_deltas: list[int] = []
    layer_inputs: list[int] = []
    head_phase_peak = 0
    in_recompute = False

    orig_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
    for layer, orig in orig_funcs.items():

        def _make_probe(base):
            def _probe(fn, *args, **kwargs):
                def _wrapped(*inner_args, **inner_kwargs):
                    nonlocal head_phase_peak, in_recompute
                    if torch._C._current_graph_task_id() == -1:
                        in_recompute = False
                        if inner_args and isinstance(inner_args[0], torch.Tensor):
                            layer_inputs.append(inner_args[0].untyped_storage().nbytes())
                        return fn(*inner_args, **inner_kwargs)
                    if not in_recompute:
                        head_phase_peak = max(head_phase_peak, tracker.peak)
                        in_recompute = True
                    start = tracker.cur
                    out = fn(*inner_args, **inner_kwargs)
                    recompute_deltas.append(tracker.cur - start)
                    return out

                return base(_wrapped, *args, **kwargs)

            return _probe

        layer._gradient_checkpointing_func = _make_probe(orig)

    tracker.reset_peak()
    with tracker:
        _step_loss_and_grads(model, input_ids)
        full_peak = tracker.peak
    for layer, orig in orig_funcs.items():
        layer._gradient_checkpointing_func = orig

    assert len(recompute_deltas) == 12
    step = StepMemory(
        peak=full_peak,
        head_phase_peak=head_phase_peak,
        backward_peak=full_peak,
        layer_recompute_bytes=max(recompute_deltas),
        layer_input_bytes=min(layer_inputs),
        reserved_peak=full_peak,
        non_torch_bytes=0,
    )
    peaks: dict[int, int] = {}
    for checkpointed in (12, 8, 4, 0):
        plan = InvocationCheckpointingPlan(
            layer_passes=(4, 4, 4),
            invocation_checkpoints=(True,) * checkpointed + (False,) * (12 - checkpointed),
            predicted_peak_bytes=predict_invocation_peak(step, 12, checkpointed),
            budget_bytes=10**12,
        )
        apply_invocation_plan(model, plan)
        tracker.reset_peak()
        with tracker:
            _step_loss_and_grads(model, input_ids)
            measured = tracker.peak
        peaks[checkpointed] = measured
        assert measured <= plan.predicted_peak_bytes, (checkpointed, measured, plan.predicted_peak_bytes)
    assert peaks[12] < peaks[4] < peaks[0]


def test_refusal_rules_keep_legacy_guards_and_admit_unpacked_and_looped_with_metadata():
    """Legacy contexts without ``max_tokens_per_micro_batch`` or ``layer_passes`` keep their refusals; supplying
    those bounds admits unpacked SFT and looped models cleanly, while invalid inputs fail loud."""
    assert len(refusal_reasons(_base_context(packed_rows=False))) == 1
    assert len(refusal_reasons(_base_context(looped_layers=True))) == 1

    # Unpacked SFT + Inkling-2-Mini looped layers with explicit bounds: admitted cleanly.
    unpacked_looped = _base_context(
        num_layers=24,
        packed_rows=False,
        max_tokens_per_micro_batch=8192,
        looped_layers=True,
        layer_passes=INKLING2_MINI_PASSES,
    )
    assert refusal_reasons(unpacked_looped) == []
    reject_unplannable_run(unpacked_looped)

    # Malformed bounds fail loud.
    assert refusal_reasons(_base_context(packed_rows=False, max_tokens_per_micro_batch=0))
    assert refusal_reasons(_base_context(num_layers=24, looped_layers=True, layer_passes=(3,) * 12))
    assert refusal_reasons(_base_context(num_layers=3, looped_layers=True, layer_passes=(1, 0, 1)))


def test_refusal_rules_reject_eager_unpacked_and_disabled_rng_preservation():
    """Eager attention's quadratic activation memory breaks the token-linear extrapolation unpacked budgeting relies
    on, and ``preserve_rng_state=False`` would let skipped recomputation drift dropout RNG from the fully
    checkpointed run; both are refused, while fixed-shape packed rows and linear-memory attention backends stay
    admitted."""
    unpacked = {"packed_rows": False, "max_tokens_per_micro_batch": 8192}
    eager_unpacked = _base_context(**unpacked, attn_implementation="eager")
    reasons = refusal_reasons(eager_unpacked)
    assert len(reasons) == 1 and "eager" in reasons[0]
    with pytest.raises(ValueError, match="eager attention"):
        reject_unplannable_run(eager_unpacked)
    # Packed rows hold one fixed shape, so the measured step prices eager attention exactly: admitted.
    assert refusal_reasons(_base_context(attn_implementation="eager")) == []
    # Flash, SDPA, flex and Inkling's relative flex attention scale linearly in tokens: unpacked stays admitted.
    for impl in ("flash_attention_2", "sdpa", "flex_attention", "inkling2_relative_flex"):
        assert refusal_reasons(_base_context(**unpacked, attn_implementation=impl)) == [], impl

    drift = _base_context(preserve_rng_state=False)
    reasons = refusal_reasons(drift)
    assert len(reasons) == 1 and "preserve_rng_state" in reasons[0]
    with pytest.raises(ValueError, match="preserve_rng_state"):
        reject_unplannable_run(drift)
    assert refusal_reasons(_base_context(preserve_rng_state=True)) == []


def test_unpacked_token_scaling_and_budget_safety_across_1k_to_32k_sweep():
    """Test unpacked SFT budget accounting across all 12 judged SFT points (1k-32k, batch=1 and max-batch) on a
    96 GB GPU: conservative safety margin, linear activation scaling on shorter measured batches, monotonic skipping,
    and zero budget overruns."""
    gpu_bytes = 96 * GB
    static_bytes = 53 * GB
    non_torch_bytes = 2 * GB
    # Synthetic Inkling-2-Mini post-fused-head footprint: ~160 MB/invocation delta per 1k tokens, ~1.5 GB base
    # dynamic overhead per 1k tokens, 5% allocator fragmentation.
    delta_per_1k = 160_000_000
    input_per_1k = 20_000_000
    base_dynamic_per_1k = 1_500_000_000

    assert UNPACKED_DENSE_BUDGET_FRACTION < DENSE_BUDGET_FRACTION
    assert UNPACKED_EP_BUDGET_FRACTION < EP_BUDGET_FRACTION

    def _measure_point(batch_size: int, seq_len: int) -> StepMemory:
        k_tokens = (batch_size * seq_len) // 1024
        peak = static_bytes + k_tokens * base_dynamic_per_1k
        reserved = int(peak * 1.05)
        return StepMemory(
            peak=peak,
            head_phase_peak=peak,
            backward_peak=peak,
            layer_recompute_bytes=k_tokens * (delta_per_1k + input_per_1k),
            layer_input_bytes=k_tokens * input_per_1k,
            reserved_peak=reserved,
            non_torch_bytes=non_torch_bytes,
        )

    # Batch=1 sweep across 1k..32k: checkpointed invocations must increase monotonically as sequence grows.
    b1_checkpointed: list[int] = []
    for seq_len in (1024, 2048, 4096, 8192, 16384, 32768):
        step = _measure_point(batch_size=1, seq_len=seq_len)
        budget = plan_budget_bytes(step, gpu_bytes, ep_group_size=1, packed_rows=False)
        packed_budget = plan_budget_bytes(step, gpu_bytes, ep_group_size=1, packed_rows=True)
        assert budget < packed_budget  # unpacked holds extra safety margin
        plan = resolve_invocation_plan(
            step,
            INKLING2_MINI_PASSES,
            budget,
            measured_tokens=seq_len,
            max_tokens=seq_len,
            static_bytes=static_bytes,
        )
        if plan.checkpointed_invocations < 48:
            assert plan.predicted_peak_bytes <= budget
        b1_checkpointed.append(plan.checkpointed_invocations)

    assert b1_checkpointed == sorted(b1_checkpointed)
    assert b1_checkpointed[0] == 0  # 1k x 1 skips all 48 invocations
    assert b1_checkpointed[-1] == 48  # 32k x 1 stays safely at full checkpointing
    assert any(0 < c < 48 for c in b1_checkpointed)  # mid lengths use partial-loop skipping

    # Max-batch points across 1k..32k (total tokens near the card ceiling): never exceed budget or skip unsafely.
    for seq_len, max_batch in ((1024, 16), (2048, 8), (4096, 4), (8192, 2), (16384, 1), (32768, 1)):
        step = _measure_point(batch_size=max_batch, seq_len=seq_len)
        budget = plan_budget_bytes(step, gpu_bytes, ep_group_size=1, packed_rows=False)
        plan = resolve_invocation_plan(
            step,
            INKLING2_MINI_PASSES,
            budget,
            measured_tokens=max_batch * seq_len,
            max_tokens=max_batch * seq_len,
            static_bytes=static_bytes,
        )
        assert plan.checkpointed_invocations == 48 or plan.predicted_peak_bytes <= budget

    # Variable-length unpacked step measured on 2k tokens when max_tokens=8k must scale activations 4x conservatively.
    short_step = _measure_point(batch_size=1, seq_len=2048)
    scaled_with_static = scale_step_memory_for_tokens(
        short_step, measured_tokens=2048, max_tokens=8192, static_bytes=static_bytes
    )
    full_8k = _measure_point(batch_size=1, seq_len=8192)
    assert scaled_with_static.peak == full_8k.peak
    assert scaled_with_static.layer_recompute_bytes == full_8k.layer_recompute_bytes
    assert scaled_with_static.layer_input_bytes == full_8k.layer_input_bytes
    assert scaled_with_static.reserved_peak >= full_8k.reserved_peak

    # Without static_bytes, scaling is strictly more conservative (never under-predicts).
    scaled_no_static = scale_step_memory_for_tokens(short_step, measured_tokens=2048, max_tokens=8192)
    assert scaled_no_static.peak >= scaled_with_static.peak

    # Never scales down if measured_tokens > max_tokens.
    assert scale_step_memory_for_tokens(full_8k, measured_tokens=8192, max_tokens=2048) == full_8k


def test_single_gpu_rtx_pro_6000_budget_calibration_and_multi_gpu_conservation():
    """On a single 102.6 GB non-EP GPU (no NCCL/FSDP2/DeepEP overhead), unpacked planning reaches an ~88-90 GB
    allocated budget while keeping >=10 GB unreserved headroom: 1024x1 skips 45-48/48 invocations, 1024x4 skips
    5-7/48, and 8192x1 stays 48/48 checkpointed (0 skipped). Multi-GPU and EP keep their conservative caps."""
    assert (
        UNPACKED_EP_BUDGET_FRACTION
        < EP_BUDGET_FRACTION
        < UNPACKED_DENSE_BUDGET_FRACTION
        < DENSE_BUDGET_FRACTION
        < SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION
        < SINGLE_GPU_DENSE_BUDGET_FRACTION
    )

    total_vram = int(102.6 * GB)
    non_torch = int(1.2 * GB)
    # Inkling-2-Mini hidden_size=2304 in bf16 -> 4.72 MB per 1k tokens.
    inp_per_1k = 1024 * 2304 * 2

    # Measured RTX PRO 6000 footprints: 1024x1 (57.53 GB base, 0.714 GB/invoc),
    # 1024x4 (71.61 GB base, 2.852 GB/invoc), and 8192x1 (90.37 GB base, 94.1 GB reserved).
    step_1024x1 = StepMemory(
        peak=int(57.53 * GB),
        head_phase_peak=int(57.53 * GB),
        backward_peak=int(57.53 * GB),
        layer_recompute_bytes=int(0.714 * GB),
        layer_input_bytes=inp_per_1k,
        reserved_peak=int(58.35 * GB),
        non_torch_bytes=non_torch,
    )
    step_1024x4 = StepMemory(
        peak=int(71.61 * GB),
        head_phase_peak=int(71.61 * GB),
        backward_peak=int(71.61 * GB),
        layer_recompute_bytes=int(2.852 * GB),
        layer_input_bytes=4 * inp_per_1k,
        reserved_peak=int(73.63 * GB),
        non_torch_bytes=non_torch,
    )
    step_8192x1 = StepMemory(
        peak=int(90.37 * GB),
        head_phase_peak=int(90.37 * GB),
        backward_peak=int(90.37 * GB),
        layer_recompute_bytes=int(5.712 * GB),
        layer_input_bytes=8 * inp_per_1k,
        reserved_peak=int(94.10 * GB),
        non_torch_bytes=non_torch,
    )

    # Unreserved headroom below total device VRAM stays >= 10 GB on single-GPU unpacked runs.
    assert total_vram - int(total_vram * SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION) >= 10 * GB

    b_1024x1 = plan_budget_bytes(step_1024x1, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    b_1024x4 = plan_budget_bytes(step_1024x4, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    b_8192x1 = plan_budget_bytes(step_8192x1, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    assert 88 * GB <= b_1024x1 <= 90 * GB
    assert 88 * GB <= b_1024x4 <= 90 * GB
    assert b_8192x1 < step_8192x1.peak

    plan_1024x1 = resolve_invocation_plan(step_1024x1, INKLING2_MINI_PASSES, b_1024x1)
    plan_1024x4 = resolve_invocation_plan(step_1024x4, INKLING2_MINI_PASSES, b_1024x4)
    plan_8192x1 = resolve_invocation_plan(step_8192x1, INKLING2_MINI_PASSES, b_8192x1)

    assert 45 <= plan_1024x1.skipped_invocations <= 48
    assert plan_1024x1.predicted_peak_bytes <= b_1024x1
    assert 5 <= plan_1024x4.skipped_invocations <= 7
    assert plan_1024x4.predicted_peak_bytes <= b_1024x4
    assert plan_8192x1.skipped_invocations == 0
    assert plan_8192x1.checkpointed_invocations == 48

    # Packed single-GPU non-EP allows slightly more than unpacked single-GPU non-EP.
    assert plan_budget_bytes(step_1024x1, total_vram, ep_group_size=1, packed_rows=True, world_size=1) > b_1024x1

    # Multi-GPU non-EP and EP stay on their conservative fractions (never inherit single-GPU relaxation).
    b_multi_1024x1 = plan_budget_bytes(step_1024x1, total_vram, ep_group_size=1, packed_rows=False, world_size=8)
    b_default_1024x1 = plan_budget_bytes(step_1024x1, total_vram, ep_group_size=1, packed_rows=False)
    assert b_multi_1024x1 == b_default_1024x1 < b_1024x1
    b_ep_unpacked = plan_budget_bytes(step_1024x1, total_vram, ep_group_size=8, packed_rows=False, world_size=8)
    b_ep_packed = plan_budget_bytes(step_1024x1, total_vram, ep_group_size=8, packed_rows=True, world_size=8)
    assert b_ep_unpacked < b_ep_packed < b_multi_1024x1
    # EP fraction takes precedence even if world_size=1 were passed alongside ep_group_size > 1.
    assert (
        plan_budget_bytes(step_1024x1, total_vram, ep_group_size=2, packed_rows=False, world_size=1) == b_ep_unpacked
    )


def test_invocation_recompute_floor_ratchets_unfinished_runs_and_resets_when_finished():
    """An unfinished invocation plan tightens the floor by at least 1/8 of total invocations; a finished plan or
    mismatched fingerprint resets the floor to 0."""
    total = 48
    assert invocation_recompute_floor(None, FINGERPRINT, total) == 0
    unfinished = GradientCheckpointingPlan(
        every_n_layers=CHECKPOINTING_OFF,
        fingerprint=FINGERPRINT,
        finished=False,
        checkpointed_invocations=12,
    )
    assert invocation_recompute_floor(unfinished, FINGERPRINT, total) == 18
    assert (
        invocation_recompute_floor(dataclasses.replace(unfinished, checkpointed_invocations=45), FINGERPRINT, total)
        == 48
    )
    assert invocation_recompute_floor(dataclasses.replace(unfinished, finished=True), FINGERPRINT, total) == 0
    assert invocation_recompute_floor(unfinished, {**FINGERPRINT, "max_length": 8192}, total) == 0
    with pytest.raises(ValueError, match="checkpointed_invocations=49"):
        invocation_recompute_floor(dataclasses.replace(unfinished, checkpointed_invocations=49), FINGERPRINT, total)


class _SFTTrainerStub:
    SYNCS_TO_EXTERNAL_GENERATOR = False
    POLICY_GRADIENT_LOSS = False
    LOSS_READS_LOGITS = False


class _SelfDistillTrainerStub:
    SYNCS_TO_EXTERNAL_GENERATOR = False
    POLICY_GRADIENT_LOSS = False
    LOSS_READS_LOGITS = True


class _GRPOTrainerStub:
    SYNCS_TO_EXTERNAL_GENERATOR = True
    POLICY_GRADIENT_LOSS = True


def _sft_config_stub(output_dir: str, **overrides) -> SimpleNamespace:
    defaults = {
        "output_dir": output_dir,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "torch_compile": False,
        "auto_find_batch_size": False,
        "max_length": 16,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 1,
    }
    return SimpleNamespace(**{**defaults, **overrides})


def _memory_reader(tracker: _LiveBytes) -> MemoryReader:
    return MemoryReader(lambda: tracker.cur, lambda: tracker.peak, lambda: tracker.peak, tracker.reset_peak, lambda: 0)


def test_build_plan_context_and_fingerprint_include_looped_layer_passes(tmp_path):
    """``build_plan_context`` admits bounded unpacked SFT on ``Inkling2LoopForCausalLM`` and ``build_plan_fingerprint``
    records ``layer_passes`` so a changed loop schedule invalidates stale floors."""
    model = _tiny_inkling2_loop()
    # The CPU toy runs eager attention (flex is CUDA-only); a real Inkling run plans under its relative flex
    # attention, whose memory scales linearly in tokens.
    model.config._attn_implementation = "inkling2_relative_flex"
    cfg = _sft_config_stub(str(tmp_path), max_length=16, per_device_train_batch_size=2)
    ctx = build_plan_context(
        cfg, model, ParallelismConfig(), _SFTTrainerStub, packed_rows=False, multimodal_rows=False
    )
    assert refusal_reasons(ctx) == []
    assert ctx.looped_layers is True
    assert ctx.layer_passes == (1, 1, 3, 3, 1, 1)
    assert ctx.max_tokens_per_micro_batch == 32
    assert ctx.world_size == 1

    with mock.patch.object(plan_callback, "detect_gpu_model", return_value="RTX 6000 PRO"):
        fp = build_plan_fingerprint(
            cfg, model, ParallelismConfig(), num_layers=ctx.num_layers, total_device_bytes=96 * GB
        )
    assert fp["layer_passes"] == [1, 1, 3, 3, 1, 1]


def test_callback_end_to_end_drives_looped_model_through_probe_apply_and_oom_ratchet(tmp_path):
    """Full callback lifecycle on ``Inkling2LoopForCausalLM`` (unpacked, 10 invocations): step 1 warms up fully
    checkpointed, step 2 measures and relaxes to 0 recomputes on a roomy budget, an unfinished record ratchets the
    relaunch floor up, and ``on_train_end`` lifts the floor back to 0."""
    model = _tiny_inkling2_loop()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()

    calls = [0]
    for layer in plan_layers(model):
        layer.mlp.register_forward_hook(lambda *_args: calls.__setitem__(0, calls[0] + 1))

    cfg = _sft_config_stub(str(tmp_path), max_length=16, per_device_train_batch_size=1)
    ctx = build_plan_context(
        cfg, model, ParallelismConfig(), _SFTTrainerStub, packed_rows=False, multimodal_rows=False
    )
    ctx = dataclasses.replace(ctx, fingerprint=FINGERPRINT)
    tracker = _LiveBytes()
    callback = GradientCheckpointingPlanCallback(ctx, total_device_bytes=16 * GB, reader=_memory_reader(tracker))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(21))
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=0)

    step_calls: list[int] = []
    for _ in range(3):
        calls[0] = 0
        callback.on_step_begin(args, state, None, model=model)
        with tracker:
            model(input_ids=ids, labels=ids).loss.backward()
            callback.on_pre_optimizer_step(args, state, None)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        state.global_step += 1
        callback.on_step_end(args, state, None, model=model)
        step_calls.append(calls[0])

    # Steps 1 & 2 ran fully checkpointed (10 forward + 10 recompute = 20); step 3 skipped all 10 recomputes!
    assert step_calls == [20, 20, 10]
    assert callback.plan is not None
    assert callback.plan.checkpointed_invocations == 0
    assert callback.plan.every_n_layers == CHECKPOINTING_OFF

    # Unfinished record ratchets relaunch floor up from 0 -> 1.
    saved = json.loads((tmp_path / RUN_PLAN_FILE).read_text())
    assert saved["finished"] is False and saved["checkpointed_invocations"] == 0
    assert restore_invocation_recompute_floor(str(tmp_path), FINGERPRINT, 10) == 1

    # Finishing the run lifts the floor back to 0.
    callback.on_train_end(args, state, None)
    assert json.loads((tmp_path / RUN_PLAN_FILE).read_text())["finished"] is True
    assert restore_invocation_recompute_floor(str(tmp_path), FINGERPRINT, 10) == 0


def test_callback_unpacked_short_measured_step_scales_conservatively(tmp_path):
    """When step 2 measures a shorter unpacked batch than ``max_tokens_per_micro_batch``, the callback scales
    activation deltas conservatively before resolving the invocation plan."""
    torch.manual_seed(3)
    model = _ToyLoopedModel(num_layers=3, num_passes=4, hidden=32, intermediate=64).train()
    model.enable_checkpointing(use_reentrant=True)
    # 12 invocations; max_tokens is 4x larger than the 16-token measured micro-batch.
    ctx = _base_context(
        num_layers=3,
        packed_rows=False,
        looped_layers=True,
        layer_passes=(4, 4, 4),
        max_tokens_per_micro_batch=64,
    )
    tracker = _LiveBytes()
    # Tight enough that 4x scaled activations cannot skip all 12 invocations, while unscaled 16-token activations would.
    short_ids = torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # First measure unscaled step 2 peak to pick a discriminating device budget.
    probe_cb = GradientCheckpointingPlanCallback(ctx, total_device_bytes=64 * GB, reader=_memory_reader(tracker))
    args = SimpleNamespace(output_dir=str(tmp_path / "probe"))
    state = SimpleNamespace(global_step=0)
    for _ in range(2):
        probe_cb.on_step_begin(args, state, None, model=model)
        with tracker:
            logits = model(short_ids)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), short_ids[:, 1:].reshape(-1)
            )
            loss.backward()
            probe_cb.on_pre_optimizer_step(args, state, None)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        state.global_step += 1
        probe_cb.on_step_end(args, state, None, model=model)
    assert probe_cb.plan is not None and probe_cb.plan.checkpointed_invocations == 0

    # With budget = 1.5x the 16-token peak, unscaled would skip all 12, but 4x token scaling forces checkpointing!
    tight_device = int(tracker.peak * 1.5 / UNPACKED_DENSE_BUDGET_FRACTION)
    tight_model = _ToyLoopedModel(num_layers=3, num_passes=4, hidden=32, intermediate=64).train()
    tight_model.load_state_dict(model.state_dict())
    tight_model.enable_checkpointing(use_reentrant=True)
    tight_opt = torch.optim.AdamW(tight_model.parameters(), lr=1e-4)
    tight_tracker = _LiveBytes()
    tight_cb = GradientCheckpointingPlanCallback(
        ctx, total_device_bytes=tight_device, reader=_memory_reader(tight_tracker)
    )
    tight_args = SimpleNamespace(output_dir=str(tmp_path / "tight"))
    tight_state = SimpleNamespace(global_step=0)
    for _ in range(2):
        tight_cb.on_step_begin(tight_args, tight_state, None, model=tight_model)
        with tight_tracker:
            logits = tight_model(short_ids)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), short_ids[:, 1:].reshape(-1)
            )
            loss.backward()
            tight_cb.on_pre_optimizer_step(tight_args, tight_state, None)
            tight_opt.step()
            tight_opt.zero_grad(set_to_none=True)
        tight_state.global_step += 1
        tight_cb.on_step_end(tight_args, tight_state, None, model=tight_model)
    assert tight_cb.plan is not None and tight_cb.plan.checkpointed_invocations > 0


def test_maybe_build_callback_activates_on_eligible_cuda_sft_and_honors_env_override(tmp_path, monkeypatch):
    """Unmodified SFT configs with ``gradient_checkpointing: true`` activate the planner automatically on CUDA when
    ``HALO_GRADIENT_CHECKPOINTING_PLAN`` is unset (default on), disable cleanly with ``0``, and skip ineligible runs
    without raising."""
    monkeypatch.delenv("HALO_GRADIENT_CHECKPOINTING_PLAN", raising=False)
    model = _tiny_inkling2_loop()
    # The CPU toy runs eager attention, which unpacked planning refuses; stand in the relative flex attention a
    # real Inkling run plans under.
    model.config._attn_implementation = "inkling2_relative_flex"
    cfg = _sft_config_stub(str(tmp_path), max_length=16, per_device_train_batch_size=1)
    pc = ParallelismConfig()

    def _call(config=cfg, target_model=model, parallelism=pc, trainer_cls=_SFTTrainerStub, **kwargs):
        return maybe_build_gradient_checkpointing_plan_callback(
            config,
            target_model,
            parallelism,
            trainer_cls,
            packed_rows=kwargs.get("packed_rows", False),
            multimodal_rows=kwargs.get("multimodal_rows", False),
        )

    # CPU-only: never activates.
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        assert _call() is None

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=96 * GB)),
        mock.patch.object(plan_callback, "detect_gpu_model", return_value="RTX 6000 PRO"),
    ):
        # Eligible unpacked looped SFT activates automatically with default env.
        cb = _call()
        assert isinstance(cb, GradientCheckpointingPlanCallback)
        assert cb.context.layer_passes == (1, 1, 3, 3, 1, 1)
        assert cb.context.max_tokens_per_micro_batch == 16

        # Explicit env disable turns implicit activation off.
        monkeypatch.setenv("HALO_GRADIENT_CHECKPOINTING_PLAN", "0")
        assert _call() is None
        monkeypatch.setenv("HALO_GRADIENT_CHECKPOINTING_PLAN", "1")
        assert isinstance(_call(), GradientCheckpointingPlanCallback)

        # Ineligible runs skip silently instead of raising.
        assert _call(target_model="not-a-module") is None
        assert _call(trainer_cls=_SelfDistillTrainerStub) is None
        assert _call(trainer_cls=_GRPOTrainerStub) is None
        assert _call(config=_sft_config_stub(str(tmp_path), gradient_checkpointing=False)) is None
        assert (
            _call(config=_sft_config_stub(str(tmp_path), gradient_checkpointing_kwargs={"every_n_layers": 2})) is None
        )
        assert _call(config=_sft_config_stub(str(tmp_path), torch_compile=True)) is None
        assert _call(config=_sft_config_stub(str(tmp_path), max_length=None)) is None
        assert _call(multimodal_rows=True) is None
        assert _call(parallelism=ParallelismConfig(pp_size=2, world_size=4, gpus_per_node=2)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
