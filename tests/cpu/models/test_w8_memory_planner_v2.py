"""CPU tests for Wave 8 additive budget, global-first pass mask, Step-3 calibration, and expert-replay Pareto planner."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.models.activation_compression as ac
from halo.callbacks.gradient_checkpointing_plan import (
    MEASURE_STEP,
    DynamicCheckpointingControllerCallback,
    MemoryReader,
)
from halo.kernels.moe_expert_replay import (
    get_runtime_moe_expert_replay_override,
    set_runtime_moe_expert_replay_override,
    should_use_moe_expert_replay,
)
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    calibrate_step3_activation_scale,
    dynamic_budget_bytes,
    full_attention_layer_indices,
    plan_budget_bytes,
    predict_peak_for_pass_mask,
    resolve_pass_mask,
    resolve_step3_zero_ckpt_pareto,
)

_GIB = 2**30
# The Step-2 plan the Step-3 relaxation tests start from.
_STEP2_OVERRIDE = f"bf16_skip:{int(9.62 * _GIB)}"


class _MockLayer(GradientCheckpointingLayer):
    def __init__(self, *, layer_type: str | None = None, sliding_window: int | None = None, has_attn: bool = False):
        super().__init__()
        if layer_type is not None:
            self.layer_type = layer_type
        if has_attn:
            self.self_attn = SimpleNamespace(sliding_window=sliding_window)
        self._gradient_checkpointing_func = scoped_checkpoint_func(
            functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _MockBackbone(nn.Module):
    def __init__(self, layers: list[_MockLayer], layer_types: list[str] | None = None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        if layer_types is not None:
            self.config = SimpleNamespace(layer_types=layer_types)


def test_dynamic_budget_bytes_additive_fragmentation() -> None:
    total_dev = int(94.97 * _GIB)
    step = StepMemory(
        peak=int(57.33 * _GIB),
        head_phase_peak=int(57.33 * _GIB),
        backward_peak=int(57.33 * _GIB),
        layer_recompute_bytes=int(1.2 * _GIB),
        layer_input_bytes=int(0.08 * _GIB),
        reserved_peak=int(60.23 * _GIB),
        non_torch_bytes=int(0.75 * _GIB),
    )
    budget = dynamic_budget_bytes(step, total_dev, ep_group_size=1)
    # Additive gap (2.90 GiB) recovers ~2.3 GiB vs multiplicative ratio while staying strictly <= 94% / >= 5.5 GiB free.
    expected = (
        min(int(total_dev * 0.94), total_dev - int(5.5 * _GIB))
        - step.non_torch_bytes
        - (step.reserved_peak - step.peak)
    )
    assert budget == expected
    assert budget + (step.reserved_peak - step.peak) + step.non_torch_bytes <= int(total_dev * 0.94)
    # Multi-GPU EP stays strictly on conservative plan_budget_bytes.
    assert dynamic_budget_bytes(step, total_dev, ep_group_size=4) == plan_budget_bytes(step, total_dev, 4)


def test_full_attention_layer_indices_hybrid_and_uniform() -> None:
    # 1. Hybrid via per-layer layer_type attribute
    hybrid_attr = _MockBackbone(
        [_MockLayer(layer_type="full_attention" if i in (5, 11) else "sliding_attention") for i in range(12)]
    )
    assert full_attention_layer_indices(hybrid_attr) == frozenset({5, 11})

    # 2. Hybrid via self_attn.sliding_window (None vs int)
    hybrid_sw = _MockBackbone([_MockLayer(has_attn=True, sliding_window=None if i == 3 else 1024) for i in range(6)])
    assert full_attention_layer_indices(hybrid_sw) == frozenset({3})

    # 3. Hybrid via config.layer_types fallback
    hybrid_cfg = _MockBackbone(
        [_MockLayer() for _ in range(4)],
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    )
    assert full_attention_layer_indices(hybrid_cfg) == frozenset({1, 3})

    # 4. Uniform full-attention or uniform sliding-attention returns empty set (100% neutral)
    uniform_full = _MockBackbone([_MockLayer(layer_type="full_attention") for _ in range(4)])
    assert full_attention_layer_indices(uniform_full) == frozenset()
    uniform_sliding = _MockBackbone([_MockLayer(layer_type="sliding_attention") for _ in range(4)])
    assert full_attention_layer_indices(uniform_sliding) == frozenset()


def test_resolve_pass_mask_prioritizes_full_attention_layers() -> None:
    passes = (1,) * 6 + (3,) * 12 + (1,) * 6
    per_call = tuple(
        (int(1.20 * _GIB),) if p == 1 else (int(1.15 * _GIB), int(1.90 * _GIB), int(1.90 * _GIB)) for p in passes
    )
    step = StepMemory(
        peak=int(57.33 * _GIB),
        head_phase_peak=int(57.33 * _GIB),
        backward_peak=int(57.33 * _GIB),
        layer_recompute_bytes=int(1.90 * _GIB),
        layer_input_bytes=int(0.08 * _GIB),
        reserved_peak=int(60.23 * _GIB),
        non_torch_bytes=int(0.75 * _GIB),
        per_layer_recompute_bytes=tuple(sum(r) for r in per_call),
        per_call_recompute_bytes=per_call,
    )
    budget = int(85.0 * _GIB)
    full_layers = frozenset({5, 11, 17, 23})
    pm, pred = resolve_pass_mask(step, 24, budget, passes_per_layer=passes, full_attn_layers=full_layers, scale=0.72)
    assert pred == predict_peak_for_pass_mask(step, pm, scale=0.72)
    assert pred <= budget
    # All 8 global full-attention calls (L5, L11x3, L17x3, L23) must be uncheckpointed before sliding layers!
    for idx in full_layers:
        assert all(not flag for flag in pm[idx]), f"Global layer {idx} stayed checkpointed: {pm[idx]}"


def test_step3_closed_loop_calibration_and_pareto_knapsack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_ACT_COMPRESS", raising=False)
    monkeypatch.delenv("HALO_MOE_EXPERT_REPLAY", raising=False)
    set_runtime_moe_expert_replay_override(None)
    try:
        total_dev = int(94.97 * _GIB)

        # 1. Empirical Step-3 scale calibration (one long-sequence plan: predicted 82.98G, measured 74.54G -> ~0.721)
        scale_32k = calibrate_step3_activation_scale(
            full_ckpt_peak=int(57.33 * _GIB),
            step2_predicted_peak=int(82.98 * _GIB),
            step3_actual_alloc_peak=int(74.54 * _GIB),
        )
        assert 0.70 < scale_32k < 0.75
        # Accurate Step-2 prediction (ratio >= 0.92) stays neutral at 1.0.
        assert (
            calibrate_step3_activation_scale(
                full_ckpt_peak=50 * _GIB, step2_predicted_peak=80 * _GIB, step3_actual_alloc_peak=79 * _GIB
            )
            == 1.0
        )

        # 2. 0/48 ckpt with fp32_only COAT: a measured Step-3 allocated peak of 72.60 GiB allows COAT "off".
        step_2k5 = StepMemory(
            peak=int(43.44 * _GIB),
            head_phase_peak=int(43.44 * _GIB),
            backward_peak=int(43.44 * _GIB),
            layer_recompute_bytes=int(0.62 * _GIB),
            layer_input_bytes=int(0.05 * _GIB),
            reserved_peak=int(44.69 * _GIB),
            non_torch_bytes=int(0.75 * _GIB),
            coat_bf16_saved_bytes=int(15.98 * _GIB),
            coat_fp32_saved_bytes=int(13.20 * _GIB),
        )
        rep_ov, comp_ov = resolve_step3_zero_ckpt_pareto(
            step_2k5,
            step3_allocated_peak=int(72.60 * _GIB),
            total_device_bytes=total_dev,
            current_comp_override="fp32_only",
            compress_mode="fp8",
            num_tokens=10240,
            total_calls=48,
            replay_active=False,
            replay_auto=True,
        )
        assert rep_ov is None and comp_ov == "off"

        # 3. 0/48 ckpt, bf16_skip(9.62G) + expert_replay=True -> replay is disabled and bf16_skip adjusted.
        step_16k = StepMemory(
            peak=int(47.23 * _GIB),
            head_phase_peak=int(47.23 * _GIB),
            backward_peak=int(47.23 * _GIB),
            layer_recompute_bytes=int(0.75 * _GIB),
            layer_input_bytes=int(0.04 * _GIB),
            reserved_peak=int(48.78 * _GIB),
            non_torch_bytes=int(0.75 * _GIB),
            coat_bf16_saved_bytes=int(25.39 * _GIB),
            coat_fp32_saved_bytes=int(21.12 * _GIB),
        )
        rep_16k, comp_16k = resolve_step3_zero_ckpt_pareto(
            step_16k,
            step3_allocated_peak=int(80.90 * _GIB),
            total_device_bytes=total_dev,
            current_comp_override=f"bf16_skip:{int(9.62 * _GIB)}",
            compress_mode="fp8",
            num_tokens=16384,
            total_calls=48,
            replay_active=True,
            replay_auto=True,
        )
        assert rep_16k is False
        skip_16k = ac.parse_bf16_skip_override(comp_16k)
        assert skip_16k is not None and int(2.0 * _GIB) <= skip_16k < int(9.62 * _GIB)

        # Explicit user HALO_MOE_EXPERT_REPLAY=1 is never overridden by runtime override.
        set_runtime_moe_expert_replay_override(False)
        assert not should_use_moe_expert_replay(16384)
        monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", "1")
        assert should_use_moe_expert_replay(16384)
        monkeypatch.delenv("HALO_MOE_EXPERT_REPLAY", raising=False)

        # 4. End-to-end callback Step-3 calibration + Step-4/5 safety tightening + on_train_end cleanup.
        model = _MockBackbone(
            [_MockLayer(layer_type="full_attention" if i == 1 else "sliding_attention") for i in range(4)]
        )
        for layer in model.layers:
            layer.gradient_checkpointing = True
        peak_now = [int(78.25 * _GIB)]
        res_now = [int(79.90 * _GIB)]
        reset_calls = [0]
        reader = MemoryReader(
            allocated=lambda: peak_now[0],
            peak=lambda: peak_now[0],
            reserved_peak=lambda: res_now[0],
            reset_peak=lambda: reset_calls.__setitem__(0, reset_calls[0] + 1),
            non_torch=lambda: int(0.75 * _GIB),
        )
        cb = DynamicCheckpointingControllerCallback(
            num_layers=4,
            layer_passes_tuple=(1, 3, 3, 1),
            total_device_bytes=total_dev,
            reader=reader,
        )
        cb._steps_begun = MEASURE_STEP
        cb._measured_tokens = 16384
        cb._reading = step_16k
        cb._budget_bytes = dynamic_budget_bytes(step_16k, total_dev, 1)
        cb._pass_mask = ((False,), (False, False, False), (False, False, False), (False,))
        cb._mask = (False, False, False, False)
        ac.set_runtime_compression_override(model, f"bf16_skip:{int(9.62 * _GIB)}")
        set_runtime_moe_expert_replay_override(None)

        # Step 3 begin resets peak stats; Step 3 end relaxes expert_replay -> False.
        cb.on_step_begin(SimpleNamespace(), SimpleNamespace(global_step=3), SimpleNamespace(), model=model)
        assert reset_calls[0] == 1
        cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=3), SimpleNamespace(), model=model)
        assert get_runtime_moe_expert_replay_override() is False

        # Step 4 reserved spikes above 95.5% -> Stage 1 reverts COAT override first.
        res_now[0] = int(92.0 * _GIB)
        cb.on_step_begin(SimpleNamespace(), SimpleNamespace(global_step=4), SimpleNamespace(), model=model)
        cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=4), SimpleNamespace(), model=model)
        assert getattr(model, "_halo_act_compress_override", None) is None
        assert get_runtime_moe_expert_replay_override() is False

        # Step 5 still spikes -> Stage 2 re-enables expert_replay.
        cb.on_step_begin(SimpleNamespace(), SimpleNamespace(global_step=5), SimpleNamespace(), model=model)
        cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=5), SimpleNamespace(), model=model)
        assert get_runtime_moe_expert_replay_override() is None

        # on_train_end always clears runtime override.
        set_runtime_moe_expert_replay_override(False)
        cb.on_train_end(SimpleNamespace(), SimpleNamespace(global_step=6), SimpleNamespace(), model=model)
        assert get_runtime_moe_expert_replay_override() is None
    finally:
        set_runtime_moe_expert_replay_override(None)


def _step3_relaxation(allocated_peak: int, reserved_peak: int) -> tuple[bool | None, str | None]:
    """``(expert_replay_override, act_compress_override)`` the Step-3 calibration leaves on a run that checkpoints
    nothing and started on ``_STEP2_OVERRIDE``, after a step that allocated and reserved the given peaks."""
    set_runtime_moe_expert_replay_override(None)
    # Only the reserved peak, the bytes outside the allocator and the COAT savings price the Step-3 budget.
    reading = StepMemory(
        peak=0,
        head_phase_peak=0,
        backward_peak=0,
        layer_recompute_bytes=0,
        layer_input_bytes=0,
        reserved_peak=int(48.78 * _GIB),
        non_torch_bytes=int(0.75 * _GIB),
        coat_bf16_saved_bytes=int(25.39 * _GIB),
        coat_fp32_saved_bytes=int(21.12 * _GIB),
    )
    model = _MockBackbone([_MockLayer() for _ in range(4)])
    reader = MemoryReader(
        allocated=lambda: allocated_peak,
        peak=lambda: allocated_peak,
        reserved_peak=lambda: reserved_peak,
        reset_peak=lambda: None,
        non_torch=lambda: int(0.75 * _GIB),
    )
    cb = DynamicCheckpointingControllerCallback(
        num_layers=4,
        layer_passes_tuple=(1, 3, 3, 1),
        total_device_bytes=int(94.97 * _GIB),
        reader=reader,
    )
    cb._steps_begun = MEASURE_STEP
    cb._measured_tokens = 16384
    cb._reading = reading
    cb._pass_mask = ((False,), (False, False, False), (False, False, False), (False,))
    cb._mask = (False, False, False, False)
    ac.set_runtime_compression_override(model, _STEP2_OVERRIDE)
    cb.on_step_begin(SimpleNamespace(), SimpleNamespace(global_step=3), SimpleNamespace(), model=model)
    cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=3), SimpleNamespace(), model=model)
    return get_runtime_moe_expert_replay_override(), getattr(model, "_halo_act_compress_override", None)


def test_step3_pareto_budget_ignores_the_reserved_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two Step-3 readings with one allocated peak and different reserved peaks (the allocator's cached free blocks
    depend on allocation timing) relax to the same ``bf16_skip`` budget, so both runs compress alike."""
    monkeypatch.delenv("HALO_ACT_COMPRESS", raising=False)
    monkeypatch.delenv("HALO_MOE_EXPERT_REPLAY", raising=False)
    try:
        first = _step3_relaxation(int(79.47 * _GIB), int(79.95 * _GIB))
        second = _step3_relaxation(int(79.47 * _GIB), int(80.22 * _GIB))
        assert first[0] is False and ac.parse_bf16_skip_override(first[1]) is not None
        assert first[1] != _STEP2_OVERRIDE and first == second
    finally:
        set_runtime_moe_expert_replay_override(None)


def test_step3_relaxation_is_vetoed_when_the_reserved_peak_exceeds_the_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reserved peak further above the allocated peak than ``_COAT_BF16_SKIP_HEADROOM_BYTES`` shows an allocator
    overhead the allowance does not cover, so a budget sized from the allocated peak would overshoot the ceiling:
    nothing is relaxed."""
    monkeypatch.delenv("HALO_ACT_COMPRESS", raising=False)
    monkeypatch.delenv("HALO_MOE_EXPERT_REPLAY", raising=False)
    try:
        relaxed = _step3_relaxation(int(78.25 * _GIB), int(79.90 * _GIB))
        assert relaxed[0] is False and ac.parse_bf16_skip_override(relaxed[1]) is not None
        assert _step3_relaxation(int(78.25 * _GIB), int(82.90 * _GIB)) == (None, _STEP2_OVERRIDE)
    finally:
        set_runtime_moe_expert_replay_override(None)


def test_cuda_graph_decoder_tracks_replay_override_in_state_and_key() -> None:
    import inspect  # noqa: PLC0415

    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    src = inspect.getsource(cgd.install_inkling2_decoder_cuda_graphs)
    assert "replay_override = get_runtime_moe_expert_replay_override()" in src
    assert "ckpt_state = (ckpt_mask, comp_override, replay_override)" in src
    assert "comp_override,\n            replay_override," in src


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
