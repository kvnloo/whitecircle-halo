"""CPU unit tests for Muse Glimmer selective gradient checkpointing + COAT activation compression:
52-layer discovery (plain + PEFT), hybrid full-attention prioritization, deterministic allocated-peak planning,
independent reserved-peak safety veto, unpacked Step-3 scaling, and SFT trainer COAT wiring."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import yaml
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.kernels.coat_actcomp as coat_mod
from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
    StepMemoryProbe,
    is_coat_actcomp_active,
)
from halo.env import (
    coat_actcomp_mode,
    env_pinned,
    gradient_checkpointing_plan_auto,
    gradient_checkpointing_step3_refine,
)
from halo.kernels.coat_actcomp import CoatActCompStats, coat_actcomp_context
from halo.models.gradient_checkpointing_plan import (
    ALLOCATOR_HEADROOM_BYTES,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    apply_invocation_plan,
    calibrate_step3_activation_scale,
    full_attention_layer_indices,
    plan_budget_bytes,
    plan_layers,
    resolve_invocation_plan,
    resolve_layer_passes,
    resolve_step3_refinement,
    single_gpu_allocated_budget_bytes,
)
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.repo import REPO_ROOT

GIB = 2**30
RELEASE_CONFIG = MuseGlimmerConfig(
    **json.loads((REPO_ROOT / "tests" / "common" / "muse_glimmer_release_config.json").read_text())
)
LORA_TARGET_REGEX = yaml.safe_load(
    (
        REPO_ROOT / "scripts" / "benchmarks" / "reference" / "configs" / "muse-glimmer-30b-sft-lora-1gpu.yaml"
    ).read_text()
)["lora_target_modules"]


def _tiny_muse_glimmer(num_layers: int = 8) -> MuseGlimmerForConditionalGeneration:
    """Tiny MuseGlimmerForConditionalGeneration preserving the release's 3-sliding + 1-full hybrid layout."""
    layer_types = [
        "full_attention" if (num_layers - 1 - i) % 4 == 0 else "sliding_attention" for i in range(num_layers)
    ]
    layer_rope_theta = [0 if kind == "full_attention" else 500000.0 for kind in layer_types]
    cfg = MuseGlimmerConfig(
        text_config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "sliding_window": 16,
            "tie_word_embeddings": False,
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
            "attn_implementation": "sdpa",
        },
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
        },
        projector_hidden_size=64,
        out_hidden_size=128,
    )
    torch.manual_seed(0)
    return MuseGlimmerForConditionalGeneration(cfg).train()


def test_52_layer_discovery_on_muse_glimmer_plain_and_peft_leaves_vision_untouched():
    """Verify exact 52-layer discovery under ``model.language_model.layers`` on full release config (plain + PEFT),
    and confirm the 50 vision tower GradientCheckpointingLayer blocks are excluded and untouched."""
    with torch.device("meta"):
        plain = MuseGlimmerForConditionalGeneration(RELEASE_CONFIG)

    plain_layers = plan_layers(plain)
    assert len(plain_layers) == 52
    assert all(isinstance(layer, GradientCheckpointingLayer) for layer in plain_layers)
    assert resolve_layer_passes(plain) == (1,) * 52

    vision_gc = [m for m in plain.model.vision_tower.modules() if isinstance(m, GradientCheckpointingLayer)]
    assert len(vision_gc) == 50

    expected_full = frozenset(i for i in range(52) if (51 - i) % 4 == 0)
    assert len(expected_full) == 13
    assert full_attention_layer_indices(plain) == expected_full

    lora_cfg = LoraConfig(r=64, lora_alpha=128, target_modules=LORA_TARGET_REGEX)
    with torch.device("meta"):
        peft_model = get_peft_model(plain, lora_cfg)

    peft_layers = plan_layers(peft_model)
    assert len(peft_layers) == 52
    assert resolve_layer_passes(peft_model) == (1,) * 52
    assert full_attention_layer_indices(peft_model) == expected_full

    # Applying an invocation plan updates only the 52 text decoder layers; all 50 vision layers keep their flag.
    for layer in vision_gc:
        layer.gradient_checkpointing = True
    step = StepMemory(
        peak=40 * GIB,
        head_phase_peak=40 * GIB,
        backward_peak=40 * GIB,
        layer_recompute_bytes=1 * GIB,
        layer_input_bytes=64 * 2**20,
        reserved_peak=41 * GIB,
        non_torch_bytes=1 * GIB,
    )
    # Budget allows ~20 uncheckpointed layers -> all 13 full_attention layers must be uncheckpointed first.
    plan = resolve_invocation_plan(step, (1,) * 52, budget_bytes=60 * GIB, full_attn_layers=expected_full)
    assert plan.skipped_invocations > 13 and plan.checkpointed_invocations > 0
    for idx in expected_full:
        assert not plan.invocation_checkpoints[idx], f"full_attention layer {idx} should be uncheckpointed first"

    ckpt_count = apply_invocation_plan(peft_model, plan)
    assert ckpt_count == plan.checkpointed_invocations
    assert [layer.gradient_checkpointing for layer in peft_layers] == list(plan.invocation_checkpoints)
    assert all(layer.gradient_checkpointing for layer in vision_gc)


def test_tiny_peft_muse_glimmer_selective_gc_and_coat_parity():
    """End-to-end forward/backward on PEFT-wrapped MuseGlimmerForConditionalGeneration under selective GC and COAT."""
    base = _tiny_muse_glimmer(num_layers=8).to(torch.bfloat16)
    lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=LORA_TARGET_REGEX)
    ref = get_peft_model(copy.deepcopy(base), lora_cfg)
    # Give lora_B a small non-zero init (step 2+ state) so both lora_A and lora_B carry non-zero gradients.
    with torch.no_grad():
        gen = torch.Generator().manual_seed(17)
        for name, param in ref.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.02)
    cand = get_peft_model(copy.deepcopy(base), lora_cfg)
    cand.load_state_dict(ref.state_dict())

    for model in (ref, cand):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Uncheckpoint the 2 full_attention layers (3, 7) + 2 tail sliding layers (5, 6) on candidate.
    full_attn = full_attention_layer_indices(cand)
    assert full_attn == frozenset({3, 7})
    mask = tuple(idx not in {3, 5, 6, 7} for idx in range(8))
    step = StepMemory(100, 100, 100, 20, 2, 100, 0)
    plan = resolve_invocation_plan(step, (1,) * 8, budget_bytes=100 + 4 * 18, full_attn_layers=full_attn)
    assert plan.invocation_checkpoints == mask
    assert apply_invocation_plan(cand, plan) == 4

    ids = torch.randint(0, 256, (2, 32), generator=torch.Generator().manual_seed(9))
    loss_ref = ref(input_ids=ids, labels=ids, use_cache=False).loss
    loss_ref.backward()

    # 1. Exact bitwise match without COAT (selective GC replays the identical forward).
    loss_sel = cand(input_ids=ids, labels=ids, use_cache=False).loss
    loss_sel.backward()
    assert torch.equal(loss_ref.detach(), loss_sel.detach())
    for (name, p_ref), (_, p_cand) in zip(ref.named_parameters(), cand.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert torch.equal(p_ref.grad, p_cand.grad), name

    # 2. High-cosine parity with COAT FP8 activation compression active on the uncheckpointed layers.
    cand.zero_grad(set_to_none=True)
    stats = CoatActCompStats()
    with coat_actcomp_context(cand, enabled=True, min_numel=1024, stats=stats):
        loss_coat = cand(input_ids=ids, labels=ids, use_cache=False).loss
        loss_coat.backward()
    assert stats.packed_count > 0
    assert torch.equal(loss_ref.detach(), loss_coat.detach())
    ref_grads: list[torch.Tensor] = []
    cand_grads: list[torch.Tensor] = []
    for (name, p_ref), (_, p_cand) in zip(ref.named_parameters(), cand.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_ref.grad is not None and p_cand.grad is not None, name
            assert p_ref.grad.float().norm().item() > 0, name
            ref_flat = p_ref.grad.float().flatten()
            cand_flat = p_cand.grad.float().flatten()
            ref_grads.append(ref_flat)
            cand_grads.append(cand_flat)
            cos = F.cosine_similarity(ref_flat, cand_flat, dim=0)
            assert cos.item() > 0.98, (name, cos.item())
    global_cos = F.cosine_similarity(torch.cat(ref_grads), torch.cat(cand_grads), dim=0)
    assert global_cos.item() > 0.995, global_cos.item()


def test_single_gpu_step2_budget_is_invariant_to_normal_reserved_jitter_and_clamps_fragmentation():
    """Normal caching-allocator reserve jitter (<= 2 GiB) produces the exact same single-GPU budget; excess
    fragmentation (> 2 GiB) clamps the budget downward to prevent OOM."""
    total_vram = int(95.0 * GIB)
    base = StepMemory(
        peak=46 * GIB,
        head_phase_peak=46 * GIB,
        backward_peak=46 * GIB,
        layer_recompute_bytes=int(1.1 * GIB),
        layer_input_bytes=int(0.05 * GIB),
        reserved_peak=int(46.4 * GIB),
        non_torch_bytes=int(0.8 * GIB),
    )
    noisy = StepMemory(
        peak=base.peak,
        head_phase_peak=base.head_phase_peak,
        backward_peak=base.backward_peak,
        layer_recompute_bytes=base.layer_recompute_bytes,
        layer_input_bytes=base.layer_input_bytes,
        reserved_peak=int(47.6 * GIB),
        non_torch_bytes=base.non_torch_bytes,
    )
    fragmented = StepMemory(
        peak=base.peak,
        head_phase_peak=base.head_phase_peak,
        backward_peak=base.backward_peak,
        layer_recompute_bytes=base.layer_recompute_bytes,
        layer_input_bytes=base.layer_input_bytes,
        reserved_peak=int(51.5 * GIB),
        non_torch_bytes=base.non_torch_bytes,
    )

    b_base = plan_budget_bytes(base, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    b_noisy = plan_budget_bytes(noisy, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    b_frag = plan_budget_bytes(fragmented, total_vram, ep_group_size=1, packed_rows=False, world_size=1)

    assert b_base == b_noisy == single_gpu_allocated_budget_bytes(base, total_vram, packed_rows=False)
    assert b_frag < b_base
    assert b_base - b_frag == int(51.5 * GIB) - base.peak - ALLOCATOR_HEADROOM_BYTES


def test_step3_refinement_is_deterministic_from_allocated_peak_with_reserved_safety_veto():
    """Two repeats with identical Step-3 ``allocated_peak`` and different noisy ``reserved_peak`` readings inside
    the 2 GiB allowance pick the exact same relaxed layer count; a fragmented ``reserved_peak`` vetoes relaxation;
    and a near-ceiling ``reserved_peak`` triggers emergency tightening."""
    total_vram = int(95.0 * GIB)
    non_torch = int(0.8 * GIB)
    passes = (1,) * 52
    full_attn = frozenset(i for i in range(52) if (51 - i) % 4 == 0)

    step2 = StepMemory(
        peak=48 * GIB,
        head_phase_peak=48 * GIB,
        backward_peak=48 * GIB,
        layer_recompute_bytes=int(1.25 * GIB),
        layer_input_bytes=int(0.05 * GIB),
        reserved_peak=49 * GIB,
        non_torch_bytes=non_torch,
    )
    step2_budget = plan_budget_bytes(step2, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    step2_plan = resolve_invocation_plan(step2, passes, step2_budget, full_attn_layers=full_attn)
    assert 0 < step2_plan.checkpointed_invocations < 52

    # Actual Step-3 allocated peak is ~25% lighter than conservative Step-2 prediction.
    step3_alloc = step2.peak + int((step2_plan.predicted_peak_bytes - step2.peak) * 0.72)

    # 1. Identical allocated peak with two different normal reserved peaks -> bit-identical refined plan.
    r1 = resolve_step3_refinement(
        step2,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_alloc + int(0.45 * GIB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        full_attn_layers=full_attn,
    )
    r2 = resolve_step3_refinement(
        step2,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_alloc + int(1.65 * GIB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        full_attn_layers=full_attn,
    )
    assert r1.action == "relax" and r2.action == "relax"
    assert r1 == r2
    assert r1.plan.checkpointed_invocations < step2_plan.checkpointed_invocations
    assert r1.plan.predicted_peak_bytes <= r1.allocated_budget_bytes

    # 2. Reserved peak above allocated + 2 GiB allowance -> independent safety veto blocks relaxation.
    vetoed = resolve_step3_refinement(
        step2,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_alloc + int(3.10 * GIB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        full_attn_layers=full_attn,
    )
    assert vetoed.action == "veto"
    assert vetoed.plan == step2_plan

    # 3. Reserved peak above emergency tighten ceiling (95.5% usable) -> tightens checkpointing.
    tightened = resolve_step3_refinement(
        step2,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=int(91.5 * GIB),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        full_attn_layers=full_attn,
    )
    assert tightened.action == "tighten"
    assert tightened.plan.checkpointed_invocations > step2_plan.checkpointed_invocations
    # Highest-priority full_attention layers still remain uncheckpointed ahead of sliding layers.
    unckpt_indices = {i for i, flag in enumerate(tightened.plan.invocation_checkpoints) if not flag}
    assert unckpt_indices <= full_attn or full_attn <= unckpt_indices


def test_step3_calibration_never_scales_down_when_head_or_optimizer_peak_masks_activations():
    """Larger LM-head/backward or optimizer peaks cannot hide activation growth and depress Step-3 scale to 0.55."""
    total_vram = int(95.0 * GIB)
    non_torch = int(0.8 * GIB)
    passes = (1,) * 52

    # Optimizer peak (66 GiB) sits far above head_phase_peak (45 GiB) and backward_peak (48 GiB).
    step2_opt = StepMemory(
        peak=66 * GIB,
        head_phase_peak=45 * GIB,
        backward_peak=48 * GIB,
        layer_recompute_bytes=int(1.25 * GIB),
        layer_input_bytes=int(0.05 * GIB),
        reserved_peak=67 * GIB,
        non_torch_bytes=non_torch,
    )
    budget = plan_budget_bytes(step2_opt, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    plan_opt = resolve_invocation_plan(step2_opt, passes, budget)
    assert 0 < plan_opt.checkpointed_invocations < 52

    # Whole-step peak stays at 66 GiB (optimizer-dominated) without pre-opt reading -> scale stays 1.0 (no 0.55 drop).
    res_masked = resolve_step3_refinement(
        step2_opt,
        plan_opt,
        step3_allocated_peak=66 * GIB,
        step3_reserved_peak=67 * GIB,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
    )
    assert res_masked.scale == 1.0 and res_masked.plan == plan_opt

    # Even if whole-step peak pokes to 68 GiB (still below head_phase 45 + extra), head_phase upper bound blocks drop.
    assert (
        calibrate_step3_activation_scale(
            full_ckpt_peak=66 * GIB,
            step2_predicted_peak=70 * GIB,
            step3_actual_alloc_peak=68 * GIB,
            activation_base_peak=66 * GIB,
            head_phase_peak=45 * GIB,
            expected_activation_delta=22 * GIB,
        )
        == 1.0
    )

    # LM-head / backward peak (58 GiB) above head_phase (45 GiB): pre-opt peak at 60 GiB cannot drive scale down.
    assert (
        calibrate_step3_activation_scale(
            full_ckpt_peak=58 * GIB,
            step2_predicted_peak=68 * GIB,
            step3_actual_alloc_peak=60 * GIB,
            activation_base_peak=58 * GIB,
            head_phase_peak=45 * GIB,
            expected_activation_delta=10 * GIB,
        )
        == 1.0
    )

    # With a clean pre-opt backward peak measuring genuine COAT savings (62 GiB vs 48 + 34 = 82 GiB), it relaxes!
    res_bwd = resolve_step3_refinement(
        step2_opt,
        plan_opt,
        step3_allocated_peak=66 * GIB,
        step3_reserved_peak=67 * GIB,
        step3_backward_peak=62 * GIB,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
    )
    assert res_bwd.action == "relax" and res_bwd.plan.checkpointed_invocations < plan_opt.checkpointed_invocations


def test_shared_checkpoint_boundary_protects_bf16_inputs_under_packed_and_forced_coat(monkeypatch):
    """BF16 checkpoint inputs stay lossless even under packed ``apply_checkpointing_policy`` or forced COAT with the
    planner off (zero checkpointed decoder layer inputs packed on forward)."""
    base = _tiny_muse_glimmer(num_layers=4).to(torch.bfloat16)
    peft_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGET_REGEX))
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.randint(0, 256, (2, 32), generator=torch.Generator().manual_seed(5))

    packed_ptrs: set[int] = set()
    # Pin recorded storages across each forward so CUDA's caching allocator cannot recycle freed temporary addresses.
    packed_storages: list[torch.UntypedStorage] = []
    orig_pack = coat_mod.pack_bf16_to_coat_fp8

    def _spy_pack(tensor: torch.Tensor, **kwargs):
        storage = tensor.untyped_storage()
        packed_storages.append(storage)
        packed_ptrs.add(storage.data_ptr())
        return orig_pack(tensor, **kwargs)

    monkeypatch.setattr(coat_mod, "pack_bf16_to_coat_fp8", _spy_pack)

    ckpt_in_ptrs: set[int] = set()
    ckpt_in_storages: list[torch.UntypedStorage] = []

    def _record_ckpt_input(module, args):
        if module.gradient_checkpointing:
            storage = args[0].untyped_storage()
            ckpt_in_storages.append(storage)
            ckpt_in_ptrs.add(storage.data_ptr())

    handles = [layer.register_forward_pre_hook(_record_ckpt_input) for layer in plan_layers(peft_model)]
    try:
        # 1. Forced COAT with planner never called: all 4 decoder layers checkpointed -> zero layer inputs packed.
        with coat_actcomp_context(peft_model, enabled=True, min_numel=1024):
            out = peft_model(input_ids=ids, labels=ids, use_cache=False)
            assert len(ckpt_in_ptrs) == 4 and not (packed_ptrs & ckpt_in_ptrs)
            out.loss.backward()

        # 2. Packed ``apply_checkpointing_policy(..., every_n_layers=2)``: checkpointed layers keep lossless inputs.
        peft_model.zero_grad(set_to_none=True)
        packed_ptrs.clear()
        packed_storages.clear()
        ckpt_in_ptrs.clear()
        ckpt_in_storages.clear()
        assert apply_checkpointing_policy(peft_model, every_n_layers=2) == 2
        with coat_actcomp_context(peft_model, enabled=True, min_numel=1024):
            out2 = peft_model(input_ids=ids, labels=ids, use_cache=False)
            assert len(ckpt_in_ptrs) == 2 and not (packed_ptrs & ckpt_in_ptrs)
            out2.loss.backward()
        assert packed_ptrs  # Uncheckpointed layers still packed.
    finally:
        packed_storages.clear()
        ckpt_in_storages.clear()
        for handle in handles:
            handle.remove()


def test_step3_callback_lifecycle_caps_step2_at_uncompressed_and_relaxes_after_coat_measurement(tmp_path):
    """Step 2 enables COAT without crediting unmeasured 92% savings; Step 3 scales short unpacked micro-batches
    conservatively and relaxes additional layers only after measuring actual COAT savings."""
    total_vram = int(95.0 * GIB)
    non_torch = int(0.8 * GIB)
    passes = (1,) * 52
    full_attn = frozenset(i for i in range(52) if (51 - i) % 4 == 0)

    # Uncompressed budget (~82.8 GiB) fits 23/52 uncheckpointed layers (29/52 checkpointed); COAT turns on at Step 2
    # while keeping Step-2 plan capped at the uncompressed count (29/52) until Step 3 measures COAT live.
    layer_recomp = int(1.25 * GIB)
    layer_in = int(0.05 * GIB)
    step2_reading = StepMemory(
        peak=55 * GIB,
        head_phase_peak=55 * GIB,
        backward_peak=55 * GIB,
        layer_recompute_bytes=layer_recomp,
        layer_input_bytes=layer_in,
        reserved_peak=56 * GIB,
        non_torch_bytes=non_torch,
    )
    uncompressed_budget = plan_budget_bytes(
        step2_reading, total_vram, ep_group_size=1, packed_rows=False, world_size=1
    )
    expected_step2 = resolve_invocation_plan(step2_reading, passes, uncompressed_budget, full_attn_layers=full_attn)
    assert 0 < expected_step2.checkpointed_invocations < 52

    ctx = PlanContext(
        num_layers=52,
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
        fingerprint={"model_type": "muse_glimmer_text", "num_layers": 52, "world_size": 1},
        layer_passes=passes,
        max_tokens_per_micro_batch=4096,
        attn_implementation="sdpa",
        preserve_rng_state=True,
        world_size=1,
    )

    state_mem = {"alloc": 45 * GIB, "peak": 71 * GIB, "reserved": 71 * GIB + int(0.8 * GIB)}
    reader = MemoryReader(
        allocated=lambda: state_mem["alloc"],
        peak=lambda: state_mem["peak"],
        reserved_peak=lambda: state_mem["reserved"],
        reset_peak=lambda: None,
        non_torch=lambda: non_torch,
    )

    with (
        env_pinned("HALO_COAT_ACTCOMP", "auto"),
        env_pinned("HALO_GRADIENT_CHECKPOINTING_STEP3_REFINE", "1"),
    ):
        cb = GradientCheckpointingPlanCallback(
            ctx, total_device_bytes=total_vram, reader=reader, allow_coat_actcomp=True
        )
        fake_probe = SimpleNamespace(close=lambda: step2_reading, measured_tokens=4096, static_bytes=45 * GIB)
        cb._probe = fake_probe
        with (
            mock.patch.object(plan_callback, "full_attention_layer_indices", return_value=full_attn),
            mock.patch.object(
                plan_callback, "apply_invocation_plan", return_value=expected_step2.checkpointed_invocations
            ),
        ):
            cb.on_step_end(
                SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2), None, model=mock.Mock()
            )
        # Step 2 enabled COAT but stayed strictly at the measured uncompressed checkpoint count!
        assert cb.coat_actcomp_active is True
        assert cb.plan is not None and cb.plan.checkpointed_invocations == expected_step2.checkpointed_invocations
        assert cb._awaiting_step3_refine is True

        # Short unpacked Step-3 batch (2048/4096): conservative scaling predicts >82.8 GiB -> no over-relaxation!
        dummy_model = torch.nn.Linear(1, 1)
        cb._steps_begun = 2
        cb.on_step_begin(
            SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2), None, model=dummy_model
        )
        cb._step3_measured_tokens = 2048
        cb.on_pre_optimizer_step(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=3), None)
        cb.on_step_end(
            SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=3), None, model=dummy_model
        )
        assert cb.plan.checkpointed_invocations == expected_step2.checkpointed_invocations

        # Full-length Step-3 reading with live COAT (71 GiB actual vs 82.6 GiB uncompressed predicted) -> relaxes safely!
        cb._awaiting_step3_refine = True
        cb.on_step_begin(
            SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2), None, model=dummy_model
        )
        cb._step3_measured_tokens = 4096
        cb.on_pre_optimizer_step(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=3), None)
        with mock.patch.object(plan_callback, "apply_invocation_plan", return_value=0):
            cb.on_step_end(
                SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=3), None, model=dummy_model
            )
        assert cb.plan.checkpointed_invocations < expected_step2.checkpointed_invocations
        assert cb.coat_actcomp_active is True


def test_env_toggles_default_on_and_sft_trainer_coat_wiring():
    with (
        env_pinned("HALO_GRADIENT_CHECKPOINTING_PLAN", ""),
        env_pinned("HALO_GRADIENT_CHECKPOINTING_STEP3_REFINE", ""),
        env_pinned("HALO_COAT_ACTCOMP", ""),
    ):
        assert gradient_checkpointing_plan_auto() is True
        assert gradient_checkpointing_step3_refine() is True
        assert coat_actcomp_mode() == "auto"

    with env_pinned("HALO_GRADIENT_CHECKPOINTING_PLAN", "0"):
        assert gradient_checkpointing_plan_auto() is False
    with env_pinned("HALO_GRADIENT_CHECKPOINTING_STEP3_REFINE", "0"):
        assert gradient_checkpointing_step3_refine() is False

    assert DistributedSFTTrainer.SUPPORTS_COAT_ACTCOMP is True

    # Verify is_coat_actcomp_active honors trainer opt-in + callback state + env overrides.
    ctx = PlanContext(
        num_layers=4,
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
    )
    cb = GradientCheckpointingPlanCallback(ctx, total_device_bytes=80 * GIB, allow_coat_actcomp=True)
    trainer = SimpleNamespace(callback_handler=SimpleNamespace(callbacks=[cb]))
    # Plain SimpleNamespace does not declare SUPPORTS_COAT_ACTCOMP -> False.
    assert is_coat_actcomp_active(trainer) is False

    class _FakeSFT:
        SUPPORTS_COAT_ACTCOMP = True

        def __init__(self, callbacks):
            self.callback_handler = SimpleNamespace(callbacks=callbacks)

    fake_sft = _FakeSFT([cb])
    with env_pinned("HALO_COAT_ACTCOMP", "auto"):
        assert is_coat_actcomp_active(fake_sft) is False
        cb.coat_actcomp_active = True
        assert is_coat_actcomp_active(fake_sft) is True
    with env_pinned("HALO_COAT_ACTCOMP", "off"):
        assert is_coat_actcomp_active(fake_sft) is False
    with env_pinned("HALO_COAT_ACTCOMP", "on"):
        cb.coat_actcomp_active = False
        assert is_coat_actcomp_active(fake_sft) is True

    # Verify StepMemoryProbe captures measured_tokens on PEFT-wrapped Muse Glimmer.
    model = _tiny_muse_glimmer(num_layers=4)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGET_REGEX))
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    probe = StepMemoryProbe(
        peft_model,
        MemoryReader(lambda: 1024, lambda: 2048, lambda: 2048, lambda: None, lambda: 0),
    )
    ids = torch.randint(0, 256, (2, 24), generator=torch.Generator().manual_seed(1))
    peft_model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    reading = probe.close()
    assert reading is not None
    assert probe.measured_tokens == 48


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
