"""CPU unit tests for exact Step-3 gradient-checkpointing planner calibration, the 0.94 single-GPU dense budget,
the ``disable_coat`` release path, safety vetoes, and coexistence with post-offload ``baseline_reserve_gap_bytes``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
)
from halo.env import env_pinned, single_gpu_budget_fraction
from halo.kernels.coat_actcomp import record_active_coat_lazy_norm_hit, reset_lazy_centered_norm_hit_count
from halo.models.gradient_checkpointing_plan import (
    ALLOCATOR_HEADROOM_BYTES,
    DENSE_BUDGET_FRACTION,
    EP_BUDGET_FRACTION,
    RUNTIME_TIGHTEN_RESERVED_FRACTION,
    SINGLE_GPU_DENSE_BUDGET_FRACTION,
    SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION,
    STEP3_SCALE_BUFFER,
    UNPACKED_DENSE_BUDGET_FRACTION,
    UNPACKED_EP_BUDGET_FRACTION,
    InvocationCheckpointingPlan,
    PlanContext,
    StepMemory,
    adjust_step_memory_for_freed_static_bytes,
    calibrate_step3_activation_scale,
    plan_budget_bytes,
    predict_invocation_peak,
    resolve_invocation_plan,
    resolve_step3_refinement,
    safe_reserved_ceiling_bytes,
)

GB = 1_000_000_000
GIB = 2**30
NUM_LAYERS = 52
PASSES = (1,) * NUM_LAYERS


class _DummyDecoderLayer(GradientCheckpointingLayer):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states)


class _DummyDecoderModel(nn.Module):
    def __init__(self, num_layers: int = NUM_LAYERS) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyDecoderLayer() for _ in range(num_layers)])
        for layer in self.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)


def test_single_gpu_budget_fraction_defaults_and_env_override():
    """Single-GPU dense budget defaults to 0.94 while keeping 2 GiB allocator headroom and 0.97 tighten ceiling;
    multi-GPU/EP fractions stay unchanged; ``HALO_SINGLE_GPU_BUDGET_FRACTION`` overrides single-GPU runs only."""
    assert SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION == 0.94
    assert SINGLE_GPU_DENSE_BUDGET_FRACTION == 0.94
    assert RUNTIME_TIGHTEN_RESERVED_FRACTION == 0.97
    assert ALLOCATOR_HEADROOM_BYTES == 2 * GIB
    assert STEP3_SCALE_BUFFER == 0.01

    total_vram = int(102.04 * GB)
    non_torch = int(1.44 * GB)
    usable = total_vram - non_torch
    step = StepMemory(
        peak=int(45.0 * GB),
        head_phase_peak=int(43.5 * GB),
        backward_peak=int(45.0 * GB),
        layer_recompute_bytes=int(1.5 * GB),
        layer_input_bytes=int(0.1 * GB),
        reserved_peak=int(46.0 * GB),
        non_torch_bytes=non_torch,
    )

    with env_pinned("HALO_SINGLE_GPU_BUDGET_FRACTION", ""):
        assert single_gpu_budget_fraction() is None
        safe_unpacked = safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=1
        )
        safe_packed = safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=1, packed_rows=True, world_size=1
        )
        assert safe_unpacked == int(usable * 0.94)
        assert safe_packed == int(usable * 0.94)
        assert safe_unpacked <= int(95.0 * GB)
        budget = plan_budget_bytes(step, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
        assert budget == safe_unpacked - ALLOCATOR_HEADROOM_BYTES

        # Multi-GPU and EP fractions are untouched.
        assert safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=1, packed_rows=True, world_size=8
        ) == int(usable * DENSE_BUDGET_FRACTION)
        assert safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=8
        ) == int(usable * UNPACKED_DENSE_BUDGET_FRACTION)
        assert safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=8, packed_rows=True, world_size=8
        ) == int(usable * EP_BUDGET_FRACTION)
        assert safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=8, packed_rows=False, world_size=8
        ) == int(usable * UNPACKED_EP_BUDGET_FRACTION)

    # Valid override changes single-GPU non-EP budget only.
    with env_pinned("HALO_SINGLE_GPU_BUDGET_FRACTION", "0.90"):
        assert single_gpu_budget_fraction() == 0.90
        assert safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=1
        ) == int(usable * 0.90)
        assert safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=8
        ) == int(usable * UNPACKED_DENSE_BUDGET_FRACTION)
        assert safe_reserved_ceiling_bytes(
            total_vram, non_torch, ep_group_size=4, packed_rows=False, world_size=1
        ) == int(usable * UNPACKED_EP_BUDGET_FRACTION)

    # Invalid / out-of-range env values fall back cleanly to default.
    for bad in ("0", "-0.5", "0.99", "1.0", "nan", "not_a_float"):
        with env_pinned("HALO_SINGLE_GPU_BUDGET_FRACTION", bad):
            assert single_gpu_budget_fraction() is None
            assert safe_reserved_ceiling_bytes(
                total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=1
            ) == int(usable * 0.94)


def test_step3_calibration_eliminates_phantom_overprediction_and_collapses_zero_ckpt():
    """Exact Step-3 calibration anchors on ``backward_peak - layer_recompute_bytes``, subtracts dropped uncompressed
    recompute spikes from ``calibrated_step.backward_peak``, and uses a 1% buffer so dropping remaining checkpointed
    layers to 0/52 is never falsely blocked while higher-memory loads still stop safely inside budget."""
    total_vram = int(102.04 * GB)
    non_torch = int(1.44 * GB)
    safe_reserved = safe_reserved_ceiling_bytes(
        total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=1
    )
    r_uncomp = int(1.666 * GB)
    l_in = int(0.107 * GB)
    # 39.65 GB base + 52 * (1.016 - 0.107) GB = 86.92 GB actual 0/52 peak (fits under both 0.90 and 0.94 budgets,
    # whereas a +5% scale buffer plus unadjusted backward_peak over-predicts to >91.5 GB and stalls at 3-4/52).
    head_base = int(39.65 * GB)
    bwd_base = head_base + r_uncomp

    step2 = StepMemory(
        peak=bwd_base,
        head_phase_peak=head_base,
        backward_peak=bwd_base,
        layer_recompute_bytes=r_uncomp,
        layer_input_bytes=l_in,
        reserved_peak=bwd_base + int(1.2 * GB),
        non_torch_bytes=non_torch,
    )
    budget = plan_budget_bytes(step2, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    step2_plan = resolve_invocation_plan(step2, PASSES, budget)
    assert 15 < step2_plan.checkpointed_invocations < 30

    # True Step-3 COAT activation size (~0.61x uncompressed): exact physics peak for s2 uncheckpointed + 1 recompute.
    true_alpha = 0.61
    r_coat = int(r_uncomp * true_alpha)
    s2 = step2_plan.skipped_invocations
    step3_alloc = head_base + s2 * (r_coat - l_in) + r_coat
    step3_reserved = step3_alloc + int(1.2 * GB)

    # 1. Even under 0.90 override (where old +5% buffer + unadjusted backward_peak stalled at 3/52), exact calibration
    #    reaches 0/52 cleanly with peak strictly inside budget.
    with env_pinned("HALO_SINGLE_GPU_BUDGET_FRACTION", "0.90"):
        budget_90 = plan_budget_bytes(step2, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
        plan_90 = resolve_invocation_plan(step2, PASSES, budget_90)
        s2_90 = plan_90.skipped_invocations
        alloc_90 = head_base + s2_90 * (r_coat - l_in) + r_coat
        res_90 = resolve_step3_refinement(
            step2,
            plan_90,
            step3_allocated_peak=alloc_90,
            step3_reserved_peak=alloc_90 + int(1.1 * GB),
            total_device_bytes=total_vram,
            non_torch_bytes=non_torch,
            packed_rows=False,
            world_size=1,
            coat_active=True,
            coat_mode="auto",
            uncompressed_layer_recompute_bytes=r_uncomp,
        )
        assert res_90.action == "relax"
        assert res_90.plan.checkpointed_invocations == 0
        assert res_90.disable_coat is False
        assert true_alpha <= res_90.scale <= true_alpha + STEP3_SCALE_BUFFER + 0.005
        assert res_90.plan.predicted_peak_bytes <= res_90.allocated_budget_bytes

    # 2. Under default 0.94 budget, collapses cleanly to 0/52 with COAT still ON (uncompressed ~122 GB >> 92.4 GB).
    res_94 = resolve_step3_refinement(
        step2,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_reserved,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_uncomp,
    )
    assert res_94.action == "relax"
    assert res_94.plan.checkpointed_invocations == 0
    assert res_94.disable_coat is False
    assert res_94.plan.predicted_peak_bytes + ALLOCATOR_HEADROOM_BYTES <= safe_reserved

    # 3. Higher per-layer activation load (~1.25x larger): relaxes aggressively (<=9/52) without over-relaxing to 0/52.
    r_heavy = int(2.08 * GB)
    in_heavy = int(0.134 * GB)
    head_heavy = int(40.30 * GB)
    bwd_heavy = head_heavy + r_heavy
    step2_heavy = StepMemory(
        peak=bwd_heavy,
        head_phase_peak=head_heavy,
        backward_peak=bwd_heavy,
        layer_recompute_bytes=r_heavy,
        layer_input_bytes=in_heavy,
        reserved_peak=bwd_heavy + int(1.2 * GB),
        non_torch_bytes=non_torch,
    )
    budget_heavy = plan_budget_bytes(step2_heavy, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    plan_heavy = resolve_invocation_plan(step2_heavy, PASSES, budget_heavy)
    r_heavy_coat = int(r_heavy * 0.61)
    alloc_heavy = head_heavy + plan_heavy.skipped_invocations * (r_heavy_coat - in_heavy) + r_heavy_coat
    res_heavy = resolve_step3_refinement(
        step2_heavy,
        plan_heavy,
        step3_allocated_peak=alloc_heavy,
        step3_reserved_peak=alloc_heavy + int(1.2 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_heavy,
    )
    assert res_heavy.action == "relax"
    assert 0 < res_heavy.plan.checkpointed_invocations <= 9
    assert res_heavy.disable_coat is False
    assert res_heavy.plan.predicted_peak_bytes <= res_heavy.allocated_budget_bytes

    # 4. Zero COAT compression (actual Step-3 matches uncompressed Step-2 prediction): scale stays 1.0, action == "keep".
    uncompressed_step3 = head_base + s2 * (r_uncomp - l_in) + r_uncomp
    res_nocomp = resolve_step3_refinement(
        step2,
        step2_plan,
        step3_allocated_peak=uncompressed_step3,
        step3_reserved_peak=uncompressed_step3 + int(1.0 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=False,
    )
    assert res_nocomp.scale == 1.0
    assert res_nocomp.action in ("keep", "veto")
    assert res_nocomp.plan.checkpointed_invocations == step2_plan.checkpointed_invocations


def test_step3_calibration_guards_masked_peaks_and_zero_skipped_invocations():
    """Large non-layer backward spikes, optimizer peaks without pre-opt marks, and fully-checkpointed Step-2 plans
    (skipped_invocations == 0) cannot depress the calibrated activation scale."""
    total_vram = int(102.04 * GB)
    non_torch = int(1.44 * GB)

    # 1. Non-layer backward peak (62 GB) far above head_phase_peak (45 GB) + recompute (1.25 GB).
    step2_masked = StepMemory(
        peak=62 * GB,
        head_phase_peak=45 * GB,
        backward_peak=62 * GB,
        layer_recompute_bytes=int(1.25 * GB),
        layer_input_bytes=int(0.05 * GB),
        reserved_peak=63 * GB,
        non_torch_bytes=non_torch,
    )
    budget = plan_budget_bytes(step2_masked, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    plan_masked = resolve_invocation_plan(step2_masked, PASSES, budget)
    res_masked = resolve_step3_refinement(
        step2_masked,
        plan_masked,
        step3_allocated_peak=int(75 * GB),
        step3_reserved_peak=int(76 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        uncompressed_layer_recompute_bytes=step2_masked.layer_recompute_bytes,
    )
    # 75 - 45 = 30 GB over ~25 skipped layers -> head_phase_peak anchor keeps scale conservative.
    assert res_masked.scale >= 0.90

    # 2. Optimizer peak (72 GB) hides activations when step3_backward_peak is None.
    step2_opt = StepMemory(
        peak=72 * GB,
        head_phase_peak=45 * GB,
        backward_peak=48 * GB,
        layer_recompute_bytes=int(1.25 * GB),
        layer_input_bytes=int(0.05 * GB),
        reserved_peak=73 * GB,
        non_torch_bytes=non_torch,
    )
    plan_opt = resolve_invocation_plan(step2_opt, PASSES, budget)
    res_opt = resolve_step3_refinement(
        step2_opt,
        plan_opt,
        step3_allocated_peak=72 * GB,
        step3_reserved_peak=73 * GB,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        uncompressed_layer_recompute_bytes=step2_opt.layer_recompute_bytes,
    )
    assert res_opt.scale == 1.0 and res_opt.plan == plan_opt and res_opt.disable_coat is False

    # 3. All 52/52 layers checkpointed in Step 2 (skipped_invocations == 0) -> refuses to extrapolate scale from 1 layer.
    step2_full = StepMemory(
        peak=int(91 * GB),
        head_phase_peak=int(88 * GB),
        backward_peak=int(91 * GB),
        layer_recompute_bytes=int(3.0 * GB),
        layer_input_bytes=int(0.2 * GB),
        reserved_peak=int(92 * GB),
        non_torch_bytes=non_torch,
    )
    plan_full = resolve_invocation_plan(step2_full, PASSES, budget)
    assert plan_full.skipped_invocations == 0
    res_full = resolve_step3_refinement(
        step2_full,
        plan_full,
        step3_allocated_peak=int(90 * GB),
        step3_reserved_peak=int(91 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        uncompressed_layer_recompute_bytes=step2_full.layer_recompute_bytes,
    )
    assert res_full.scale == 1.0 and res_full.plan.checkpointed_invocations == NUM_LAYERS

    # 4. Direct calibrate_step3_activation_scale retains full backward compatibility.
    assert calibrate_step3_activation_scale(
        full_ckpt_peak=50 * GB,
        step2_predicted_peak=80 * GB,
        step3_actual_alloc_peak=79 * GB,
        activation_base_peak=50 * GB,
        head_phase_peak=50 * GB,
        expected_activation_delta=30 * GB,
    ) == pytest.approx(29 / 30 + STEP3_SCALE_BUFFER)


def test_step3_disable_coat_fires_on_relaxed_zero_ckpt_and_updates_live_model(tmp_path):
    """When Step-3 relaxes remaining checkpointed layers to 0/52 (or starts at 0/52) and uncompressed activations fit
    safely inside ``allocated_budget`` (leaving full ``ALLOCATOR_HEADROOM_BYTES`` below ``safe_reserved``),
    ``disable_coat`` fires and the callback both clears ``coat_actcomp_active`` and applies the 0/52 plan to the
    live decoder layers."""
    total_vram = int(102.04 * GB)
    non_torch = int(1.00 * GB)
    safe_reserved = safe_reserved_ceiling_bytes(
        total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=1
    )
    r_uncomp = int(0.830 * GB)
    l_in = int(0.054 * GB)
    head_base = int(51.85 * GB)
    bwd_base = head_base + r_uncomp
    # Step 2 had a transient 3.4 GB reserve gap that trimmed Step-2 budget below uncompressed 0/52 (~92.20 GB),
    # forcing 2/52 checkpointed + COAT=ON at Step 2.
    step2_reading = StepMemory(
        peak=bwd_base,
        head_phase_peak=head_base,
        backward_peak=bwd_base,
        layer_recompute_bytes=r_uncomp,
        layer_input_bytes=l_in,
        reserved_peak=bwd_base + int(3.4 * GB),
        non_torch_bytes=non_torch,
    )
    step2_budget = plan_budget_bytes(step2_reading, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    uncomp_0_peak = predict_invocation_peak(step2_reading, NUM_LAYERS, 0)
    assert uncomp_0_peak > step2_budget
    assert uncomp_0_peak <= safe_reserved - ALLOCATOR_HEADROOM_BYTES

    step2_plan = resolve_invocation_plan(step2_reading, PASSES, step2_budget)
    assert step2_plan.checkpointed_invocations > 0

    # At Step 3 with COAT=ON (~0.60x) and normalized reserve gap (1.3 GB <= 2.15 GB), relaxation hits 0/52 AND
    # uncompressed 0/52 fits inside allocated_budget -> disable_coat fires!
    r_coat = int(r_uncomp * 0.60)
    step3_alloc = head_base + step2_plan.skipped_invocations * (r_coat - l_in) + r_coat
    step3_reserved = step3_alloc + int(1.3 * GB)

    res = resolve_step3_refinement(
        step2_reading,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_reserved,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_uncomp,
    )
    assert res.action == "disable_coat"
    assert res.disable_coat is True
    assert res.plan.checkpointed_invocations == 0
    assert res.plan.predicted_peak_bytes <= res.allocated_budget_bytes
    assert res.plan.predicted_peak_bytes + ALLOCATOR_HEADROOM_BYTES <= safe_reserved

    # Also verify direct 0/52 Step-2 plan with COAT=ON (same step2_step uncompressed recompute) triggers disable_coat.
    plan_already_zero = resolve_invocation_plan(step2_reading, PASSES, safe_reserved - ALLOCATOR_HEADROOM_BYTES)
    assert plan_already_zero.checkpointed_invocations == 0
    step3_zero_alloc = head_base + NUM_LAYERS * (r_coat - l_in)
    res_zero = resolve_step3_refinement(
        step2_reading,
        plan_already_zero,
        step3_allocated_peak=step3_zero_alloc,
        step3_reserved_peak=step3_zero_alloc + int(1.3 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_uncomp,
    )
    assert res_zero.action == "disable_coat"
    assert res_zero.disable_coat is True
    assert res_zero.plan.predicted_peak_bytes + ALLOCATOR_HEADROOM_BYTES <= safe_reserved

    # End-to-end callback test: Step 2 enables COAT with >0 ckpt, Step 3 relaxes to 0/52 + COAT=OFF and updates
    # every live decoder layer's ``gradient_checkpointing`` flag to False.
    model = _DummyDecoderModel(NUM_LAYERS)
    ctx = PlanContext(
        num_layers=NUM_LAYERS,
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
        fingerprint={"model_type": "test_dense", "num_layers": NUM_LAYERS, "world_size": 1},
        layer_passes=PASSES,
        max_tokens_per_micro_batch=4096,
        attn_implementation="sdpa",
        preserve_rng_state=True,
        world_size=1,
    )
    mem_state = {"alloc": int(49 * GB), "peak": step3_alloc, "reserved": step3_reserved}
    reader = MemoryReader(
        allocated=lambda: mem_state["alloc"],
        peak=lambda: mem_state["peak"],
        reserved_peak=lambda: mem_state["reserved"],
        reset_peak=lambda: None,
        non_torch=lambda: non_torch,
    )
    with (
        env_pinned("HALO_COAT_ACTCOMP", "auto"),
        env_pinned("HALO_GRADIENT_CHECKPOINTING_STEP3_REFINE", "1"),
        env_pinned("HALO_MUSE_STREAM_WT_PCIE", "off"),
    ):
        cb = GradientCheckpointingPlanCallback(
            ctx, total_device_bytes=total_vram, reader=reader, allow_coat_actcomp=True
        )
        cb._probe = SimpleNamespace(close=lambda: step2_reading, measured_tokens=4096, static_bytes=int(49 * GB))
        args = SimpleNamespace(output_dir=str(tmp_path))
        with mock.patch.object(plan_callback, "save_gradient_checkpointing_plan"):
            cb.on_step_end(args, SimpleNamespace(global_step=2), None, model=model)
            assert cb.coat_actcomp_active is True
            assert cb.plan is not None and cb.plan.checkpointed_invocations == step2_plan.checkpointed_invocations
            assert sum(layer.gradient_checkpointing for layer in model.model.layers) == (
                step2_plan.checkpointed_invocations
            )

            cb._steps_begun = 2
            cb.on_step_begin(args, SimpleNamespace(global_step=2), None, model=model)
            cb._step3_measured_tokens = 4096
            cb.on_pre_optimizer_step(args, SimpleNamespace(global_step=3), None)
            cb.on_step_end(args, SimpleNamespace(global_step=3), None, model=model)

        assert cb.coat_actcomp_active is False
        assert cb.plan.checkpointed_invocations == 0
        assert cb.invocation_plan is not None and cb.invocation_plan.checkpointed_invocations == 0
        assert all(not layer.gradient_checkpointing for layer in model.model.layers)


def test_step3_disable_coat_safety_blocks_tight_forced_vetoed_and_masked_runs():
    """``disable_coat`` never fires when uncompressed peak breaches ``safe_reserved - ALLOCATOR_HEADROOM_BYTES``,
    when COAT is forced ``on``, when the safety veto or tighten guard fires, or when an optimizer peak masks COAT."""
    total_vram = int(102.04 * GB)
    non_torch = int(1.00 * GB)
    safe_reserved = safe_reserved_ceiling_bytes(
        total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=1
    )
    alloc_budget = safe_reserved - ALLOCATOR_HEADROOM_BYTES

    # 1. Marginally tight: uncompressed 0/52 (93.5 GB) is below safe_reserved (~94.98 GB) but breaches
    #    alloc_budget (~92.83 GB) -> must keep COAT ON to protect full 2.15 GB ALLOCATOR_HEADROOM_BYTES!
    r_tight = int(0.855 * GB)
    l_in = int(0.054 * GB)
    head_base = int(51.85 * GB)
    step2_tight = StepMemory(
        peak=head_base + r_tight,
        head_phase_peak=head_base,
        backward_peak=head_base + r_tight,
        layer_recompute_bytes=r_tight,
        layer_input_bytes=l_in,
        reserved_peak=head_base + r_tight + int(1.2 * GB),
        non_torch_bytes=non_torch,
    )
    uncomp_tight = predict_invocation_peak(step2_tight, NUM_LAYERS, 0)
    assert alloc_budget < uncomp_tight < safe_reserved
    plan_tight = resolve_invocation_plan(step2_tight, PASSES, alloc_budget)
    assert plan_tight.checkpointed_invocations > 0
    r_coat = int(r_tight * 0.60)
    s3_alloc = head_base + plan_tight.skipped_invocations * (r_coat - l_in) + r_coat
    res_tight = resolve_step3_refinement(
        step2_tight,
        plan_tight,
        step3_allocated_peak=s3_alloc,
        step3_reserved_peak=s3_alloc + int(1.2 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_tight,
    )
    assert res_tight.action == "relax"
    assert res_tight.plan.checkpointed_invocations == 0
    assert res_tight.disable_coat is False

    # 2. Forced coat_mode="on" never disables COAT even when uncompressed fits with plenty of room.
    r_roomy = int(0.60 * GB)
    step2_roomy = StepMemory(
        peak=head_base + r_roomy,
        head_phase_peak=head_base,
        backward_peak=head_base + r_roomy,
        layer_recompute_bytes=r_roomy,
        layer_input_bytes=l_in,
        reserved_peak=head_base + r_roomy + int(1.0 * GB),
        non_torch_bytes=non_torch,
    )
    plan_roomy = resolve_invocation_plan(step2_roomy, PASSES, alloc_budget)
    assert plan_roomy.checkpointed_invocations == 0
    s3_roomy = head_base + NUM_LAYERS * (int(r_roomy * 0.60) - l_in)
    res_forced = resolve_step3_refinement(
        step2_roomy,
        plan_roomy,
        step3_allocated_peak=s3_roomy,
        step3_reserved_peak=s3_roomy + int(1.0 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="on",
        uncompressed_layer_recompute_bytes=r_roomy,
    )
    assert res_forced.disable_coat is False and res_forced.action == "keep"

    # 3. Reserved-peak veto blocks disable_coat even on a roomy shape.
    res_veto = resolve_step3_refinement(
        step2_roomy,
        plan_roomy,
        step3_allocated_peak=s3_roomy,
        step3_reserved_peak=s3_roomy + ALLOCATOR_HEADROOM_BYTES + int(0.5 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_roomy,
    )
    assert res_veto.action == "veto" and res_veto.disable_coat is False

    # 4. Optimizer peak hides COAT savings on a 0/52 plan whose uncompressed activations exceed budget -> must NOT
    #    disable COAT.
    step2_opt_mask = StepMemory(
        peak=int(75 * GB),
        head_phase_peak=int(48 * GB),
        backward_peak=int(49 * GB),
        layer_recompute_bytes=int(1.0 * GB),
        layer_input_bytes=int(0.05 * GB),
        reserved_peak=int(76 * GB),
        non_torch_bytes=non_torch,
    )
    assert predict_invocation_peak(step2_opt_mask, NUM_LAYERS, 0) > alloc_budget
    fake_zero_plan = resolve_invocation_plan(step2_opt_mask, PASSES, int(120 * GB))
    assert fake_zero_plan.checkpointed_invocations == 0
    res_opt_mask = resolve_step3_refinement(
        step2_opt_mask,
        fake_zero_plan,
        step3_allocated_peak=int(75 * GB),
        step3_reserved_peak=int(76 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=int(1.0 * GB),
    )
    assert res_opt_mask.disable_coat is False and res_opt_mask.action == "keep"

    # 5. Emergency reserved-VRAM tightening (> 0.97 usable) re-checkpoints layers and keeps COAT ON.
    usable = total_vram - non_torch
    res_tighten = resolve_step3_refinement(
        step2_tight,
        plan_tight,
        step3_allocated_peak=s3_alloc,
        step3_reserved_peak=int(usable * 0.975),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_tight,
    )
    assert res_tighten.action == "tighten"
    assert res_tighten.disable_coat is False
    assert res_tighten.plan.checkpointed_invocations > plan_tight.checkpointed_invocations


def test_step3_coexistence_with_ws15_baseline_reserve_gap_bytes():
    """Verify exact coexistence with WS15 post-offload ``baseline_reserve_gap_bytes``: inherited reserve gap permits
    Step-3 relaxation while shrinking ``allocated_budget`` by ``max(headroom, measured_gap)``, blocks ``disable_coat``
    if uncompressed + ``measured_gap`` exceeds ``safe_reserved``, and still vetoes new fragmentation."""
    total_vram = int(102.04 * GB)
    non_torch = int(1.44 * GB)
    safe_reserved = safe_reserved_ceiling_bytes(
        total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=1
    )
    wt_saved = int(13.51 * GB)
    r_uncomp = int(1.666 * GB)
    l_in = int(0.107 * GB)
    step2_raw = StepMemory(
        peak=int(56.86 * GB),
        head_phase_peak=int(56.86 * GB) - r_uncomp,
        backward_peak=int(56.86 * GB),
        layer_recompute_bytes=r_uncomp,
        layer_input_bytes=l_in,
        reserved_peak=int(58.49 * GB),
        non_torch_bytes=non_torch,
    )
    step2_adj = adjust_step_memory_for_freed_static_bytes(step2_raw, wt_saved)
    budget = plan_budget_bytes(step2_adj, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    step2_plan = resolve_invocation_plan(step2_adj, PASSES, budget)

    r_coat = int(r_uncomp * 0.61)
    step3_alloc = step2_adj.head_phase_peak + step2_plan.skipped_invocations * (r_coat - l_in) + r_coat
    measured_gap = int(3.74 * GB)
    inherited_gap = int(5.74 * GB)

    # 1. Default baseline_reserve_gap_bytes=0 vetoes the 3.74 GB gap.
    res_veto = resolve_step3_refinement(
        step2_adj,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_alloc + measured_gap,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        uncompressed_layer_recompute_bytes=r_uncomp,
    )
    assert res_veto.action == "veto"

    # 2. With inherited post-offload baseline_reserve_gap_bytes, relaxes to 0/52 while honoring the full 3.74 GB gap.
    res_ok = resolve_step3_refinement(
        step2_adj,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_alloc + measured_gap,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        uncompressed_layer_recompute_bytes=r_uncomp,
        baseline_reserve_gap_bytes=inherited_gap,
    )
    assert res_ok.action == "relax"
    assert res_ok.plan.checkpointed_invocations == 0
    assert res_ok.allocated_budget_bytes == safe_reserved - measured_gap
    assert res_ok.plan.predicted_peak_bytes + measured_gap <= safe_reserved
    assert res_ok.disable_coat is False

    # 3. disable_coat also respects effective_headroom = max(headroom, measured_gap) under inherited_gap > 0.
    r_mid = int(0.83 * GB)
    l_mid = int(0.054 * GB)
    head_mid = int(51.85 * GB)
    step2_mid = StepMemory(
        peak=head_mid + r_mid,
        head_phase_peak=head_mid,
        backward_peak=head_mid + r_mid,
        layer_recompute_bytes=r_mid,
        layer_input_bytes=l_mid,
        reserved_peak=head_mid + r_mid + int(1.0 * GB),
        non_torch_bytes=non_torch,
    )
    # Uncompressed 0/52 (~92.20 GB) fits under safe_reserved - 2.15 GB (~92.42 GB) but NOT under
    # safe_reserved - 3.74 GB (~90.82 GB) -> disable_coat must stay blocked!
    plan_mid = resolve_invocation_plan(step2_mid, PASSES, int(90.0 * GB))
    r_mid_coat = int(r_mid * 0.60)
    s3_mid = head_mid + plan_mid.skipped_invocations * (r_mid_coat - l_mid) + r_mid_coat
    res_mid = resolve_step3_refinement(
        step2_mid,
        plan_mid,
        step3_allocated_peak=s3_mid,
        step3_reserved_peak=s3_mid + measured_gap,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_mid,
        baseline_reserve_gap_bytes=inherited_gap,
    )
    assert res_mid.action == "relax"
    assert res_mid.plan.checkpointed_invocations == 0
    assert res_mid.disable_coat is False

    # 4. New fragmentation (> 2 GiB above inherited baseline) still triggers veto.
    res_new_frag = resolve_step3_refinement(
        step2_adj,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_alloc + inherited_gap + ALLOCATOR_HEADROOM_BYTES + int(0.4 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        uncompressed_layer_recompute_bytes=r_uncomp,
        baseline_reserve_gap_bytes=inherited_gap,
    )
    assert res_new_frag.action == "veto"


def test_step3_head_dominated_peak_never_underestimates_or_admits_oom_on_100gb_card():
    """When Step 3 is head/forward-dominated (no recompute spike contributing to the measured peak), calibration
    must not divide by an extra recompute slot or subtract recompute from backward_peak, and never admits a plan
    whose true peak exceeds 100 GB on a 100 GB device."""
    total_vram = 100 * GB
    non_torch = 1 * GB
    r_uncomp = int(2.0 * GB)
    l_in = int(0.1 * GB)

    # 1. Non-layer backward spike (65 GB) above head_phase_peak (60 GB) with uncompressed head-dominated Step-3 peak:
    #    dividing by (s2 + 1) against head_phase_peak would falsely depress scale below 1.0 and over-relax.
    step2_non_recomp_bwd = StepMemory(
        peak=65 * GB,
        head_phase_peak=60 * GB,
        backward_peak=65 * GB,
        layer_recompute_bytes=r_uncomp,
        layer_input_bytes=l_in,
        reserved_peak=66 * GB,
        non_torch_bytes=non_torch,
    )
    budget = plan_budget_bytes(step2_non_recomp_bwd, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    plan = resolve_invocation_plan(step2_non_recomp_bwd, PASSES, budget)
    assert plan.skipped_invocations > 0 and plan.checkpointed_invocations > 0
    step3_head_peak = 60 * GB + plan.skipped_invocations * (r_uncomp - l_in)
    res_uncomp = resolve_step3_refinement(
        step2_non_recomp_bwd,
        plan,
        step3_allocated_peak=step3_head_peak,
        step3_reserved_peak=step3_head_peak + int(1.0 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_uncomp,
    )
    assert res_uncomp.scale == 1.0
    assert res_uncomp.action == "keep"
    assert res_uncomp.plan == plan
    true_peak = 60 * GB + res_uncomp.plan.skipped_invocations * (r_uncomp - l_in)
    assert true_peak < total_vram

    # 2. Pure head-dominated Step 2 (head_phase_peak=60 GB > backward_peak=55 GB) with genuine 0.70x COAT savings:
    #    anchors on head_phase_peak over s2 slots (not s2 + 1) and keeps actual refined forward peak strictly < 100 GB.
    step2_head = StepMemory(
        peak=60 * GB,
        head_phase_peak=60 * GB,
        backward_peak=55 * GB,
        layer_recompute_bytes=r_uncomp,
        layer_input_bytes=l_in,
        reserved_peak=61 * GB,
        non_torch_bytes=non_torch,
    )
    budget_head = plan_budget_bytes(step2_head, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    plan_head = resolve_invocation_plan(step2_head, PASSES, budget_head)
    true_alpha = 0.70
    r_coat = int(r_uncomp * true_alpha)
    s3_head_coat = 60 * GB + plan_head.skipped_invocations * (r_coat - l_in)
    res_head = resolve_step3_refinement(
        step2_head,
        plan_head,
        step3_allocated_peak=s3_head_coat,
        step3_reserved_peak=s3_head_coat + int(1.0 * GB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        coat_mode="auto",
        uncompressed_layer_recompute_bytes=r_uncomp,
    )
    assert res_head.action == "relax"
    assert true_alpha <= res_head.scale <= true_alpha + STEP3_SCALE_BUFFER + 0.005
    true_refined_peak = 60 * GB + res_head.plan.skipped_invocations * (r_coat - l_in)
    assert true_refined_peak <= res_head.allocated_budget_bytes < total_vram


def test_step3_callback_lazy_coat_requires_step3_hits_and_rank_consensus(monkeypatch, tmp_path):
    """Warmup lazy-norm hits before Step 3 must not trip the 0.40 floor, and multi-rank rank_min disagreement
    must keep every rank on the conservative 0.55 floor."""
    reset_lazy_centered_norm_hit_count()
    dummy = torch.empty((1, 32), dtype=torch.bfloat16)
    record_active_coat_lazy_norm_hit(dummy, group_size=32)  # pre-Step-3 warmup hit
    step2 = StepMemory(
        peak=45 * GB,
        head_phase_peak=45 * GB,
        backward_peak=45 * GB,
        layer_recompute_bytes=int(1.85 * GB),
        layer_input_bytes=int(0.136 * GB),
        reserved_peak=46 * GB,
        non_torch_bytes=1 * GB,
    )
    step2_plan = InvocationCheckpointingPlan(
        layer_passes=PASSES,
        invocation_checkpoints=(True,) * 20 + (False,) * 32,
        predicted_peak_bytes=99_848_000_000,
        budget_bytes=92 * GB,
    )
    ctx = PlanContext(
        num_layers=NUM_LAYERS,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=True,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        fingerprint={"model": "muse"},
        layer_passes=PASSES,
        world_size=2,
    )
    reader = MemoryReader(
        reset_peak=lambda: None,
        allocated=lambda: 45 * GB,
        peak=lambda: 68 * GB,
        reserved_peak=lambda: 69 * GB,
        non_torch=lambda: 1 * GB,
        reserved=lambda: 46 * GB,
    )
    monkeypatch.setattr(plan_callback, "agree_plan", lambda _p: None)
    monkeypatch.setattr(plan_callback, "apply_invocation_plan", lambda _m, _p: None)
    monkeypatch.setattr(plan_callback, "save_gradient_checkpointing_plan", lambda _d, _p: None)
    orig_resolve = plan_callback.resolve_step3_refinement

    def _run(*, emit_step3_hit: bool, peer_has_hit: bool) -> float:
        seen: list[tuple[bool, float]] = []

        def _spy(*args, **kwargs):
            res = orig_resolve(*args, **kwargs)
            seen.append((bool(kwargs.get("lazy_norm_coat_active", False)), res.scale))
            return res

        monkeypatch.setattr(plan_callback, "resolve_step3_refinement", _spy)
        monkeypatch.setattr(
            plan_callback,
            "rank_min",
            lambda vals: [min(vals[0], 1), min(vals[1], int(peer_has_hit))] if len(vals) == 2 else vals,
        )
        cb = GradientCheckpointingPlanCallback(
            ctx, total_device_bytes=102 * GB, reader=reader, allow_coat_actcomp=True
        )
        cb.coat_actcomp_active = True
        cb.invocation_plan, cb._step2_effective_step, cb._awaiting_step3_refine = step2_plan, step2, True
        args, state = SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=3)
        cb.on_step_begin(args, state, None, model=None)
        if emit_step3_hit:
            record_active_coat_lazy_norm_hit(dummy, group_size=32)
        cb.on_step_end(args, state, None, model=None)
        assert len(seen) == 1 and seen[0][0] is (emit_step3_hit and peer_has_hit)
        return seen[0][1]

    assert _run(emit_step3_hit=False, peer_has_hit=True) == pytest.approx(0.55)
    assert _run(emit_step3_hit=True, peer_has_hit=False) == pytest.approx(0.55)
    assert _run(emit_step3_hit=True, peer_has_hit=True) < 0.50


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
