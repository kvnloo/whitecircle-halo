#!/usr/bin/env python
"""CPU and CUDA-conditional tests for Muse-WS6:
1. Checkpointed LoRA dropout inside CUDA Graphs via stateless Philox4x32-7 + RecomputeScope GPU seed replay.
2. Fused SwiGLU + down_proj with WS103 zero-save dead-replay skip (and Muse Glimmer sandwich-norm verification)."""

from __future__ import annotations

import copy
import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

import halo.kernels.lora_dropout as ld_mod
import halo.kernels.muse_glimmer as muse_kernels
import halo.kernels.sm120_dense_lowp as lowp_mod
from halo.env import env_pinned, fused_lora_dropout_enabled, skip_checkpoint_down_proj_recompute
from halo.kernels.coat_actcomp import CoatActCompStats, coat_actcomp_context
from halo.kernels.fused_lora import (
    fused_lora_linear,
    is_capture_safe_lora_dropout_module,
)
from halo.kernels.lora_dropout import (
    _cpu_philox_mask,
    _get_lora_dropout_seed_counter,
    _lora_dropout_seed_counters,
    _lora_dropout_seed_origins,
    philox_dropout_fwd,
    philox_dropout_lora_bwd_dx_add,
    preserve_lora_dropout_seed_counter,
    reset_lora_dropout_seed_counter,
)
from halo.kernels.muse_glimmer import fused_swiglu_down_proj
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy
from halo.models.peft_adapters import patch_peft_lora_linear
from halo.trainers.cuda_graph_runner import (
    _dropout_checkpointing_conflict,
    _graph_capture_context,
    resolve_cuda_graph_eligibility,
)
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)

_LORA_TEXT_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def _tiny_muse(*, num_layers: int = 2, dtype: torch.dtype = torch.float32) -> MuseGlimmerForConditionalGeneration:
    cfg = MuseGlimmerConfig(
        text_config={**TINY_MUSE_GLIMMER_TEXT_CONFIG, "num_hidden_layers": num_layers},
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return MuseGlimmerForConditionalGeneration(cfg).to(dtype)


def _init_nonzero_lora_b(model: nn.Module, *, seed: int = 11) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32).to(param.dtype) * 0.05)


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


def _assert_exact_or_close(actual: torch.Tensor, expected: torch.Tensor, *, dtype: torch.dtype, label: str) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if dtype == torch.bfloat16:
        assert torch.equal(actual, expected), f"BF16 mismatch on {label}"
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6, msg=f"FP32 mismatch on {label}")


def test_ws6_env_toggles_default_on():
    with env_pinned("HALO_FUSED_LORA_DROPOUT", ""):
        assert fused_lora_dropout_enabled() is True
    with env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", ""):
        assert skip_checkpoint_down_proj_recompute() is True
    for falsy in ("0", "false", "no", "off"):
        with env_pinned("HALO_FUSED_LORA_DROPOUT", falsy):
            assert fused_lora_dropout_enabled() is False
        with env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", falsy):
            assert skip_checkpoint_down_proj_recompute() is False
    for truthy in ("1", "true", "yes", "on"):
        with env_pinned("HALO_FUSED_LORA_DROPOUT", truthy):
            assert fused_lora_dropout_enabled() is True
        with env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", truthy):
            assert skip_checkpoint_down_proj_recompute() is True


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_bias", [False, True])
def test_fused_lora_philox_dropout_matches_autograd_oracle(dtype, use_bias):
    """Fused Philox LoRA forward/backward matches explicit masked autograd for exact seed."""
    torch.manual_seed(7)
    m_rows, k_dim, n_out, rank = 12, 64, 48, 8
    scaling = 2.0
    dropout_p = 0.25

    x_init = torch.randn((2, m_rows // 2, k_dim), dtype=dtype)
    w_base = torch.randn((n_out, k_dim), dtype=dtype) * 0.05
    b_base = torch.randn((n_out,), dtype=dtype) * 0.05 if use_bias else None
    w_a_init = torch.randn((rank, k_dim), dtype=dtype) * 0.05
    w_b_init = torch.randn((n_out, rank), dtype=dtype) * 0.05
    b_b_init = torch.randn((n_out,), dtype=dtype) * 0.05 if use_bias else None
    grad_out = torch.randn((2, m_rows // 2, n_out), dtype=dtype)

    # Run inside a RecomputeScope so CPU uses the deterministic counter seed=17.
    reset_lora_dropout_seed_counter(torch.device("cpu"), 17)
    x_opt = x_init.clone().requires_grad_(True)
    w_a_opt = w_a_init.clone().requires_grad_(True)
    w_b_opt = w_b_init.clone().requires_grad_(True)
    b_b_opt = b_b_init.clone().requires_grad_(True) if b_b_init is not None else None

    scoped_noop = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))
    y_opt = scoped_noop(
        lambda x: fused_lora_linear(x, w_base, b_base, w_a_opt, w_b_opt, b_b_opt, scaling, dropout_p),
        x_opt,
    )
    y_opt.backward(grad_out)
    assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == 18

    # Oracle with exact same Philox4x32-7 mask for seed=17.
    x_ref = x_init.clone().requires_grad_(True)
    w_a_ref = w_a_init.clone().requires_grad_(True)
    w_b_ref = w_b_init.clone().requires_grad_(True)
    b_b_ref = b_b_init.clone().requires_grad_(True) if b_b_init is not None else None
    mask = _cpu_philox_mask(17, m_rows, k_dim, dropout_p, torch.device("cpu")).view_as(x_ref)
    x_drop = (x_ref.float() * mask).to(dtype)
    y_ref = F.linear(x_ref, w_base, b_base) + F.linear(F.linear(x_drop, w_a_ref), w_b_ref, b_b_ref) * scaling
    y_ref.backward(grad_out)

    tol = {"rtol": 1e-5, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(y_opt, y_ref, **tol)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, **tol)
    torch.testing.assert_close(w_a_opt.grad, w_a_ref.grad, **tol)
    torch.testing.assert_close(w_b_opt.grad, w_b_ref.grad, **tol)
    if b_b_opt is not None:
        torch.testing.assert_close(b_b_opt.grad, b_b_ref.grad, **tol)


def test_graph_capture_context_replays_exact_lora_dropout_masks_and_advances_across_steps():
    """Inside _graph_capture_context (preserve_rng_state=False + RecomputeScope):
    - Checkpointed Muse Glimmer LoRA(dropout=0.05) matches uncheckpointed forward & gradients identically at fixed seed.
    - Consecutive steps advance the seed counter and draw distinct dropout masks.
    - preserve_lora_dropout_seed_counter restores the counter cleanly across warmup passes."""
    patch_peft_lora_linear()
    base_ckpt = _tiny_muse(num_layers=2, dtype=torch.bfloat16)
    apply_muse_glimmer_pointwise(base_ckpt)
    model_ckpt = get_peft_model(
        base_ckpt, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.2, target_modules=_LORA_TEXT_REGEX)
    ).train()
    _init_nonzero_lora_b(model_ckpt, seed=19)

    model_eager = copy.deepcopy(model_ckpt).train()
    model_ckpt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ids = torch.randint(0, 1024, (2, 16), generator=torch.Generator().manual_seed(3))
    labels = ids.clone()
    labels[:, :4] = -100

    # Warmup seed preservation check.
    reset_lora_dropout_seed_counter(torch.device("cpu"), 100)
    with _graph_capture_context(model_ckpt), preserve_lora_dropout_seed_counter(torch.device("cpu")):
        out_warm = model_ckpt(input_ids=ids, labels=labels, use_cache=False)
        out_warm.loss.backward()
        model_ckpt.zero_grad(set_to_none=True)
        assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) > 100
    assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == 100

    # Step 1: checkpointed inside _graph_capture_context (preserve_rng_state=False) vs uncheckpointed inside scope.
    reset_lora_dropout_seed_counter(torch.device("cpu"), 100)
    with _graph_capture_context(model_ckpt):
        out_ckpt_1 = model_ckpt(input_ids=ids, labels=labels, use_cache=False)
        out_ckpt_1.loss.backward()
    counter_after_step1 = int(_get_lora_dropout_seed_counter(torch.device("cpu")).item())
    # 2 layers * 7 adapted projections = 14 counter increments (pass-2 recompute must NOT advance the counter!).
    assert counter_after_step1 == 100 + 2 * 7

    # Run uncheckpointed twin inside a matching single-pass RecomputeScope from the same starting seed=100.
    reset_lora_dropout_seed_counter(torch.device("cpu"), 100)
    scoped_once = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))
    out_eager_1 = scoped_once(lambda: model_eager(input_ids=ids, labels=labels, use_cache=False))
    out_eager_1.loss.backward()
    assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == counter_after_step1

    assert torch.equal(out_ckpt_1.loss, out_eager_1.loss)
    ckpt_grads = {n: p.grad.detach().clone() for n, p in model_ckpt.named_parameters() if p.grad is not None}
    eager_grads = {n: p.grad.detach().clone() for n, p in model_eager.named_parameters() if p.grad is not None}
    assert ckpt_grads.keys() == eager_grads.keys() and len(ckpt_grads) == 2 * 7 * 2
    for name in ckpt_grads:
        assert torch.equal(ckpt_grads[name], eager_grads[name]), f"grad mismatch on {name}"

    # Step 2 (counter continues from counter_after_step1) must advance and produce a distinct loss/mask!
    model_ckpt.zero_grad(set_to_none=True)
    with _graph_capture_context(model_ckpt):
        out_ckpt_2 = model_ckpt(input_ids=ids, labels=labels, use_cache=False)
        out_ckpt_2.loss.backward()
    assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == counter_after_step1 + 2 * 7
    assert not torch.equal(out_ckpt_2.loss, out_ckpt_1.loss), "consecutive steps reused identical dropout masks"


def test_dropout_checkpointing_conflict_exempts_only_capture_safe_peft_lora(monkeypatch):
    """Only patched vanilla PeftLoraLinear dropout is exempted under HALO_FUSED_LORA_DROPOUT=1; config dropout,
    non-LoRA dropout, hooked LoRA dropout, and HALO_FUSED_LORA_DROPOUT=0 are all rejected."""
    patch_peft_lora_linear()
    base = _tiny_muse(num_layers=2)
    model = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=_LORA_TEXT_REGEX)
    ).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Partial WS4 checkpointing (1/2 layers) + patched PeftLoraLinear + default env -> capture-safe!
    apply_checkpointing_policy(model, every_n_layers=2)
    assert _dropout_checkpointing_conflict(model) is None
    verdict = resolve_cuda_graph_eligibility(model, _make_args(), _make_parallelism(), require_cuda=False)
    assert verdict.eligible, verdict.reason

    # Verify helper directly on one adapted projection.
    q_proj = model.base_model.model.model.language_model.layers[0].self_attn.q_proj
    assert is_capture_safe_lora_dropout_module(q_proj, q_proj.lora_dropout["default"])

    # Kill-switch HALO_FUSED_LORA_DROPOUT=0 rejects immediately.
    with env_pinned("HALO_FUSED_LORA_DROPOUT", "0"):
        assert not is_capture_safe_lora_dropout_module(q_proj, q_proj.lora_dropout["default"])
        assert _dropout_checkpointing_conflict(model) is not None

    # A forward hook on lora_dropout disqualifies the fast path and triggers conflict rejection.
    hook = q_proj.lora_dropout["default"].register_forward_hook(lambda _m, _i, o: o)
    try:
        assert not is_capture_safe_lora_dropout_module(q_proj, q_proj.lora_dropout["default"])
        assert _dropout_checkpointing_conflict(model) is not None
    finally:
        hook.remove()
    assert _dropout_checkpointing_conflict(model) is None

    # A non-LoRA nn.Dropout inside a checkpointed layer is still rejected.
    layer0 = model.base_model.model.model.language_model.layers[0]
    layer0.extra_dropout = nn.Dropout(0.1)
    try:
        conflict = _dropout_checkpointing_conflict(model)
        assert conflict is not None and "extra_dropout" in conflict
    finally:
        delattr(layer0, "extra_dropout")


@pytest.mark.parametrize("mode", ["full_ft", "lora_no_dropout", "lora_dropout"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("coat", [False, True])
def test_ws103_fused_swiglu_down_proj_skips_dead_gemm_in_checkpoint_replay(monkeypatch, mode, dtype, coat):
    """Under non-reentrant checkpointing on a standard dense MLP+residual block (no post-MLP norm), WS103 drops
    down_proj base GEMM calls from 2 to 1 (0 replay GEMMs), frees transient act immediately, adds zero COAT bytes,
    and matches non-checkpointed gradients identically."""
    torch.manual_seed(42)
    b_sz, seq_len, inter, hidden, rank = 2, 16, 128, 64, 8
    scaling = 2.0
    dropout_p = 0.05 if mode == "lora_dropout" else 0.0
    use_lora = mode != "full_ft"

    gate_init = torch.randn((b_sz, seq_len, inter), dtype=dtype)
    up_init = torch.randn((b_sz, seq_len, inter), dtype=dtype)
    residual_init = torch.randn((b_sz, seq_len, hidden), dtype=dtype)
    w_down_init = torch.randn((hidden, inter), dtype=dtype) * 0.05
    w_a_init = torch.randn((rank, inter), dtype=dtype) * 0.05 if use_lora else None
    w_b_init = torch.randn((hidden, rank), dtype=dtype) * 0.05 if use_lora else None
    grad_out = torch.randn((b_sz, seq_len, hidden), dtype=dtype)

    def _run(*, use_checkpoint: bool, skip_flag: str):
        base_gemm_calls = 0
        swiglu_fwd_calls = 0
        act_refs: list[weakref.ReferenceType[torch.Tensor]] = []

        orig_sm120 = muse_kernels.sm120_dense_linear_fwd
        orig_linear = F.linear
        orig_swiglu = muse_kernels._swiglu_forward_2d

        def _count_sm120(*args, **kwargs):
            nonlocal base_gemm_calls
            base_gemm_calls += 1
            return orig_sm120(*args, **kwargs)

        def _count_linear(*args, **kwargs):
            nonlocal base_gemm_calls
            base_gemm_calls += 1
            return orig_linear(*args, **kwargs)

        def _track_swiglu(*args, **kwargs):
            nonlocal swiglu_fwd_calls
            swiglu_fwd_calls += 1
            act = orig_swiglu(*args, **kwargs)
            act_refs.append(weakref.ref(act))
            return act

        w_down = w_down_init.clone().requires_grad_(not use_lora)
        w_a = w_a_init.clone().requires_grad_(True) if w_a_init is not None else None
        w_b = w_b_init.clone().requires_grad_(True) if w_b_init is not None else None
        gate = gate_init.clone().requires_grad_(True)
        up = up_init.clone().requires_grad_(True)
        residual = residual_init.clone().requires_grad_(True)

        def _block(inp_g, inp_u, inp_res):
            out = fused_swiglu_down_proj(inp_g, inp_u, w_down, None, w_a, w_b, None, scaling, dropout_p)
            return inp_res + out

        stats = CoatActCompStats()
        coat_ctx = (
            coat_actcomp_context(enabled=True, min_numel=1, min_last_dim=16, stats=stats) if coat else nullcontext()
        )
        with (
            monkeypatch.context() as mp,
            env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", skip_flag),
        ):
            if use_lora:
                mp.setattr(muse_kernels, "sm120_dense_linear_fwd", _count_sm120)
            else:
                mp.setattr(muse_kernels.F, "linear", _count_linear)
            mp.setattr(muse_kernels, "_swiglu_forward_2d", _track_swiglu)
            torch.manual_seed(1234)
            with coat_ctx:
                if use_checkpoint:
                    y = checkpoint(_block, gate, up, residual, use_reentrant=False, preserve_rng_state=True)
                else:
                    y = _block(gate, up, residual)
            gc.collect()
            assert all(ref() is None for ref in act_refs), "transient SwiGLU activation leaked after forward"
            y.backward(grad_out)
            gc.collect()
            assert all(ref() is None for ref in act_refs), "transient SwiGLU activation leaked after backward"

        grads = {
            "residual": residual.grad.detach().clone(),
            "gate": gate.grad.detach().clone(),
            "up": up.grad.detach().clone(),
            "w_down": None if w_down.grad is None else w_down.grad.detach().clone(),
            "w_a": None if w_a is None or w_a.grad is None else w_a.grad.detach().clone(),
            "w_b": None if w_b is None or w_b.grad is None else w_b.grad.detach().clone(),
        }
        return y.detach().clone(), grads, base_gemm_calls, swiglu_fwd_calls, stats

    out_ckpt_on, grads_ckpt_on, gemms_on, swiglu_on, stats_ckpt_on = _run(use_checkpoint=True, skip_flag="1")
    out_ckpt_off, grads_ckpt_off, gemms_off, swiglu_off, stats_ckpt_off = _run(use_checkpoint=True, skip_flag="0")
    out_nc_on, grads_nc_on, gemms_nc_on, _, stats_nc_on = _run(use_checkpoint=False, skip_flag="1")
    out_nc_off, grads_nc_off, gemms_nc_off, _, stats_nc_off = _run(use_checkpoint=False, skip_flag="0")

    # WS103 early-stop drops dead down_proj replay count from 1 to 0 (total calls 1 vs 2).
    assert gemms_on == 1, f"expected 1 down_proj GEMM with early-stop, got {gemms_on}"
    assert gemms_off == 2, f"expected 2 down_proj GEMMs without split, got {gemms_off}"
    assert gemms_nc_on == 1 and gemms_nc_off == 1
    if mode == "full_ft":
        assert swiglu_on == 1 and swiglu_off == 2

    # Zero extra COAT-packed tensors across the split boundary.
    assert stats_ckpt_on.packed_count == stats_ckpt_off.packed_count
    assert stats_ckpt_on.compressed_bytes == stats_ckpt_off.compressed_bytes
    assert stats_nc_on.packed_count == stats_nc_off.packed_count
    assert stats_nc_on.compressed_bytes == stats_nc_off.compressed_bytes

    _assert_exact_or_close(out_ckpt_on, out_ckpt_off, dtype=dtype, label="ckpt_on_vs_off_out")
    _assert_exact_or_close(out_nc_on, out_nc_off, dtype=dtype, label="nc_on_vs_off_out")
    for name in grads_ckpt_on:
        g_on, g_off = grads_ckpt_on[name], grads_ckpt_off[name]
        g_nc_on, g_nc_off = grads_nc_on[name], grads_nc_off[name]
        if g_off is None:
            assert g_on is None and g_nc_on is None and g_nc_off is None
            continue
        _assert_exact_or_close(g_on, g_off, dtype=dtype, label=f"ckpt_on_vs_off_{name}")
        _assert_exact_or_close(g_nc_on, g_nc_off, dtype=dtype, label=f"nc_on_vs_off_{name}")
        if not coat or dtype == torch.float32:
            _assert_exact_or_close(g_on, g_nc_on, dtype=dtype, label=f"ckpt_vs_nc_{name}")


def test_muse_glimmer_decoder_layer_preserves_sm120_weight_owner_under_coat_and_sandwich_norm_parity(monkeypatch):
    """On real MuseGlimmerForConditionalGeneration (whose decoder layer has post_feedforward_layernorm after mlp):
    - Frozen down_proj base weight keeps its exact id(weight) in backward under active COAT hooks (Sol 7e38aee6 fix).
    - WS103 split on vs off produces bit-exact BF16 loss and gradients under checkpointing + COAT + lora_dropout=0.05."""
    patch_peft_lora_linear()
    base = _tiny_muse(num_layers=2, dtype=torch.bfloat16)
    apply_muse_glimmer_pointwise(base)
    model_on = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=_LORA_TEXT_REGEX)
    ).train()
    _init_nonzero_lora_b(model_on, seed=23)
    model_off = copy.deepcopy(model_on).train()

    for m in (model_on, model_off):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        apply_checkpointing_policy(m, every_n_layers=2)  # layer 0 checkpointed, layer 1 uncheckpointed

    expected_down_ids = {
        id(model_on.base_model.model.model.language_model.layers[i].mlp.down_proj.base_layer.weight) for i in range(2)
    }
    seen_bwd_ids: list[int] = []
    orig_bwd_dx = muse_kernels.sm120_dense_linear_bwd_dx

    def _spy_bwd_dx(grad_out, weight, *args, **kwargs):
        seen_bwd_ids.append(id(weight))
        return orig_bwd_dx(grad_out, weight, *args, **kwargs)

    ids = torch.randint(0, 1024, (2, 16), generator=torch.Generator().manual_seed(9))
    labels = ids.clone()
    labels[:, :3] = -100

    with (
        monkeypatch.context() as mp,
        env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", "1"),
    ):
        mp.setattr(muse_kernels, "sm120_dense_linear_bwd_dx", _spy_bwd_dx)
        torch.manual_seed(99)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 50)
        with (
            _graph_capture_context(model_on),
            coat_actcomp_context(model_on, enabled=True, min_numel=1, min_last_dim=16),
        ):
            out_on = model_on(input_ids=ids, labels=labels, use_cache=False)
            out_on.loss.backward()

    # Both checkpointed (layer 0) and uncheckpointed (layer 1) down_proj backward must receive exact original weight IDs.
    assert set(seen_bwd_ids) == expected_down_ids

    with env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", "0"):
        torch.manual_seed(99)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 50)
        with (
            _graph_capture_context(model_off),
            coat_actcomp_context(model_off, enabled=True, min_numel=1, min_last_dim=16),
        ):
            out_off = model_off(input_ids=ids, labels=labels, use_cache=False)
            out_off.loss.backward()

    assert torch.equal(out_on.loss, out_off.loss)
    grads_on = {n: p.grad for n, p in model_on.named_parameters() if p.grad is not None}
    grads_off = {n: p.grad for n, p in model_off.named_parameters() if p.grad is not None}
    assert grads_on.keys() == grads_off.keys()
    for name in grads_on:
        assert torch.equal(grads_on[name], grads_off[name]), f"grad mismatch on {name}"

    # Silence unused import lint while ensuring sm120 module stays importable with WS6.
    assert lowp_mod is not None


def test_lora_dropout_seed_counter_follows_torch_rng_and_resume_state(monkeypatch):
    """Philox seed counter initializes from PyTorch's active RNG (never hardcoded to 1), distinguishes resumed RNG
    states at the same seed, reseeds in place on manual_seed changes outside capture, and stays static in capture."""
    dev = torch.device("cpu")
    key = ("cpu", -1)
    try:
        # 1) Distinct manual_seed values produce distinct initial Philox seeds (and never stay stuck at 1).
        _lora_dropout_seed_counters.pop(key, None)
        _lora_dropout_seed_origins.pop(key, None)
        torch.manual_seed(42)
        c_seed42 = int(_get_lora_dropout_seed_counter(dev).item())
        tensor_ref = _get_lora_dropout_seed_counter(dev)

        # Same-process reseed to a new seed updates in place (preserving static tensor address).
        torch.manual_seed(99)
        c_seed99_tensor = _get_lora_dropout_seed_counter(dev)
        assert c_seed99_tensor is tensor_ref
        assert int(c_seed99_tensor.item()) != c_seed42

        # 2) Simulated checkpoint resume: same manual_seed(42), advanced RNG state restored in a fresh counter init.
        torch.manual_seed(42)
        _ = torch.randn(1024)  # advance RNG as earlier training steps would before saving a checkpoint
        resumed_state = torch.get_rng_state()

        _lora_dropout_seed_counters.pop(key, None)
        _lora_dropout_seed_origins.pop(key, None)
        torch.set_rng_state(resumed_state)
        c_resume_a = int(_get_lora_dropout_seed_counter(dev).item())
        assert c_resume_a != c_seed42

        # Deterministic resume from the exact same saved RNG state reproduces the exact same initial seed.
        _lora_dropout_seed_counters.pop(key, None)
        _lora_dropout_seed_origins.pop(key, None)
        torch.set_rng_state(resumed_state)
        c_resume_b = int(_get_lora_dropout_seed_counter(dev).item())
        assert c_resume_b == c_resume_a

        # 3) Active stream capture never reseeds or calls torch.randint even if initial_seed differs.
        monkeypatch.setattr(ld_mod, "_is_stream_capturing", lambda _d: True)
        _lora_dropout_seed_origins[key] = -1
        with monkeypatch.context() as mp:
            mp.setattr(torch, "randint", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("randint in capture")))
            assert int(_get_lora_dropout_seed_counter(dev).item()) == c_resume_b
    finally:
        reset_lora_dropout_seed_counter(dev, 1)


def test_bf16_base_fp32_adapter_preserves_exact_peft_input_dtype_order():
    """With BF16 frozen base weights and FP32 LoRA adapters on FP32 inputs (containing sub-BF16 signal), both
    fused_lora_linear and fused_swiglu_down_proj feed FP32 activations directly to dropout/lora_A with zero BF16
    truncation drift."""
    dev = torch.device("cpu")
    torch.manual_seed(13)
    b_sz, seq_len, k_dim, n_out, rank = 2, 8, 64, 48, 8
    scaling, dropout_p = 2.0, 0.25

    # Include 1e-4 perturbations on top of 1.0 (completely erased by BF16 rounding, preserved in FP32).
    x_init = torch.ones((b_sz, seq_len, k_dim), dtype=torch.float32) + torch.randn((b_sz, seq_len, k_dim)) * 1e-4
    w_base = (torch.randn((n_out, k_dim), dtype=torch.bfloat16) * 0.05).requires_grad_(False)
    w_a_init = torch.randn((rank, k_dim), dtype=torch.float32) * 0.1
    w_b_init = torch.randn((n_out, rank), dtype=torch.float32) * 0.1
    grad_out = torch.randn((b_sz, seq_len, n_out), dtype=torch.bfloat16)

    # 1) fused_lora_linear parity vs FP32-adapter PEFT oracle.
    reset_lora_dropout_seed_counter(dev, 61)
    x_opt = x_init.clone().requires_grad_(True)
    w_a_opt = w_a_init.clone().requires_grad_(True)
    w_b_opt = w_b_init.clone().requires_grad_(True)
    scoped_once = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))
    y_opt = scoped_once(
        lambda x: fused_lora_linear(x, w_base, None, w_a_opt, w_b_opt, None, scaling, dropout_p), x_opt
    )
    y_opt.backward(grad_out)

    x_ref = x_init.clone().requires_grad_(True)
    w_a_ref = w_a_init.clone().requires_grad_(True)
    w_b_ref = w_b_init.clone().requires_grad_(True)
    mask = _cpu_philox_mask(61, b_sz * seq_len, k_dim, dropout_p, dev).view_as(x_ref)
    y_base_ref = F.linear(x_ref.to(torch.bfloat16), w_base)
    y_lora_ref = F.linear(F.linear(x_ref * mask, w_a_ref), w_b_ref) * scaling
    y_ref = (y_base_ref.float() + y_lora_ref).to(torch.bfloat16)
    y_ref.backward(grad_out)

    torch.testing.assert_close(y_opt, y_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(w_a_opt.grad, w_a_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_b_opt.grad, w_b_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-5, atol=1e-5)

    # Verify buggy BF16-rounded adapter input would measurably drift w_a.grad (confirms test sensitivity).
    w_a_bf16_bug = torch.mm(
        (grad_out.float().reshape(-1, n_out) @ w_b_ref * scaling).t(),
        (x_init.bfloat16().float() * mask).reshape(-1, k_dim),
    )
    assert (w_a_opt.grad - w_a_bf16_bug).abs().max().item() > 1e-4

    # 2) fused_swiglu_down_proj parity vs FP32-adapter PEFT oracle.
    gate_init = torch.ones((b_sz, seq_len, k_dim), dtype=torch.float32) + torch.randn((b_sz, seq_len, k_dim)) * 1e-4
    up_init = torch.ones((b_sz, seq_len, k_dim), dtype=torch.float32) + torch.randn((b_sz, seq_len, k_dim)) * 1e-4
    reset_lora_dropout_seed_counter(dev, 73)
    g_opt = gate_init.clone().requires_grad_(True)
    u_opt = up_init.clone().requires_grad_(True)
    w_a_opt2 = w_a_init.clone().requires_grad_(True)
    w_b_opt2 = w_b_init.clone().requires_grad_(True)
    y2_opt = scoped_once(
        lambda g, u: fused_swiglu_down_proj(g, u, w_base, None, w_a_opt2, w_b_opt2, None, scaling, dropout_p),
        g_opt,
        u_opt,
    )
    y2_opt.backward(grad_out)

    g_ref = gate_init.clone().requires_grad_(True)
    u_ref = up_init.clone().requires_grad_(True)
    w_a_ref2 = w_a_init.clone().requires_grad_(True)
    w_b_ref2 = w_b_init.clone().requires_grad_(True)
    act_ref = F.silu(g_ref) * u_ref
    mask2 = _cpu_philox_mask(73, b_sz * seq_len, k_dim, dropout_p, dev).view_as(act_ref)
    y2_base = F.linear(act_ref.to(torch.bfloat16), w_base)
    y2_lora = F.linear(F.linear(act_ref * mask2, w_a_ref2), w_b_ref2) * scaling
    y2_ref = (y2_base.float() + y2_lora).to(torch.bfloat16)
    y2_ref.backward(grad_out)

    torch.testing.assert_close(y2_opt, y2_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(w_a_opt2.grad, w_a_ref2.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_b_opt2.grad, w_b_ref2.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_opt.grad, g_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(u_opt.grad, u_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k_dim", [256, 384])
def test_cuda_philox_dropout_triton_matches_cpu_reference_and_fused_dx(k_dim):
    """On CUDA, Triton forward Philox dropout and backward dx_add (fused Tensor Core at k%256==0 and 1D fallback
    otherwise) match the pure-PyTorch Philox4x32-7 CPU reference."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    m_rows, rank = 64, 16
    p = 0.15
    x = torch.randn((m_rows, k_dim), device=device, dtype=torch.bfloat16)
    w_a = torch.randn((rank, k_dim), device=device, dtype=torch.bfloat16) * 0.05
    dh = torch.randn((m_rows, rank), device=device, dtype=torch.bfloat16)
    dx_init = torch.randn((m_rows, k_dim), device=device, dtype=torch.bfloat16)
    seed_src = torch.tensor([37], dtype=torch.int32, device=device)

    y_cuda, snap = philox_dropout_fwd(x, p, out_dtype=torch.bfloat16, seed_source=seed_src, save_seed_snap=True)
    assert int(snap.item()) == 37
    mask_ref = _cpu_philox_mask(37, m_rows, k_dim, p, torch.device("cpu")).to(device)
    y_ref = (x.float() * mask_ref).to(torch.bfloat16)
    assert torch.equal(y_cuda, y_ref)

    dx_cuda = philox_dropout_lora_bwd_dx_add(dx_init.clone(), dh, w_a, p, lora_dtype=torch.bfloat16, seed_snap=snap)
    dx_ref = (dx_init.float() + torch.mm(dh, w_a).float() * mask_ref).to(torch.bfloat16)
    torch.testing.assert_close(dx_cuda, dx_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("every_n_layers", [1, 2])
def test_cuda_graph_capture_and_replay_checkpointed_muse_glimmer_lora_dropout_with_coat(every_n_layers):
    """End-to-end CUDA Graph capture + replay of full (every_n_layers=1) and partial WS4 (every_n_layers=2)
    checkpointed Muse Glimmer with lora_dropout=0.2 + COAT FP8:
    - Replay 1 matches eager gradients at the same starting Philox seed counter.
    - Replay 2 advances the GPU seed counter and draws a distinct dropout mask."""
    device = torch.device("cuda")
    patch_peft_lora_linear()
    base = _tiny_muse(num_layers=2, dtype=torch.bfloat16).to(device)
    apply_muse_glimmer_pointwise(base)
    model_graph = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.2, target_modules=_LORA_TEXT_REGEX)
    ).train()
    _init_nonzero_lora_b(model_graph, seed=31)
    model_eager = copy.deepcopy(model_graph).train()

    for m in (model_graph, model_eager):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        apply_checkpointing_policy(m, every_n_layers=every_n_layers)

    ids = torch.randint(0, 1024, (2, 32), device=device, generator=torch.Generator(device=device).manual_seed(5))
    labels = ids.clone()
    labels[:, :4] = -100

    # Eager baseline from seed counter = 77 (with RecomputeScope + COAT).
    reset_lora_dropout_seed_counter(device, 77)
    with _graph_capture_context(model_eager), coat_actcomp_context(model_eager, enabled=True, min_numel=1):
        out_eager = model_eager(input_ids=ids, labels=labels, use_cache=False)
        out_eager.loss.backward()
    eager_grads = {n: p.grad.detach().clone() for n, p in model_eager.named_parameters() if p.grad is not None}

    # Capture + replay CUDA Graph from same starting seed counter = 77.
    reset_lora_dropout_seed_counter(device, 77)
    static_ids = ids.clone()
    static_labels = labels.clone()
    trainable = [p for p in model_graph.parameters() if p.requires_grad]
    grad_bufs = [torch.zeros_like(p) for p in trainable]
    for p, b in zip(trainable, grad_bufs, strict=True):
        p.grad = b

    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    stream.wait_stream(torch.cuda.current_stream(device))
    with _graph_capture_context(model_graph), coat_actcomp_context(model_graph, enabled=True, min_numel=1):
        with torch.cuda.stream(stream), preserve_lora_dropout_seed_counter(device):
            for _ in range(2):
                torch._foreach_zero_(grad_bufs)
                warm_out = model_graph(input_ids=static_ids, labels=static_labels, use_cache=False)
                warm_out.loss.backward()
        stream.synchronize()
        torch.cuda.empty_cache()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, pool=pool, stream=stream):
            torch._foreach_zero_(grad_bufs)
            cap_out = model_graph(input_ids=static_ids, labels=static_labels, use_cache=False)
            cap_out.loss.backward()

    torch.cuda.current_stream(device).wait_stream(stream)
    assert int(_get_lora_dropout_seed_counter(device).item()) == 77

    # Replay 1: must match eager loss and gradients from seed 77.
    graph.replay()
    torch.cuda.synchronize(device)
    loss_r1 = cap_out.loss.detach().clone()
    torch.testing.assert_close(loss_r1, out_eager.loss.detach(), rtol=1e-4, atol=1e-4)
    for name, param in model_graph.named_parameters():
        if name in eager_grads:
            torch.testing.assert_close(param.grad, eager_grads[name], rtol=1e-3, atol=1e-3)
    counter_r1 = int(_get_lora_dropout_seed_counter(device).item())
    assert counter_r1 == 77 + 2 * 7

    # Replay 2: counter advances and draws fresh independent dropout masks.
    graph.replay()
    torch.cuda.synchronize(device)
    loss_r2 = cap_out.loss.detach().clone()
    assert int(_get_lora_dropout_seed_counter(device).item()) == counter_r1 + 2 * 7
    assert not torch.equal(loss_r2, loss_r1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
