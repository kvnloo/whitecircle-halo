#!/usr/bin/env python
"""CPU unit tests for skipping dead final ``down_proj`` GEMMs during non-reentrant activation-checkpoint replay."""

from __future__ import annotations

import copy
import gc
import weakref
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from transformers import Qwen3Config, Qwen3ForCausalLM

import halo.kernels.fused_lora as fused_lora
import halo.kernels.fused_transformer as ft_mod
import halo.models.gradient_checkpointing_plan as gc_plan_mod
from halo.env import env_pinned, skip_checkpoint_down_proj_recompute
from halo.kernels.coat_actcomp import CoatActCompStats, coat_actcomp_context
from halo.kernels.fused_transformer import fused_packed_swiglu_down_proj, fused_swiglu_down_proj
from halo.models.families.qwen3 import apply_qwen3_patches
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.models.gradient_checkpointing_plan import apply_selective_sdpa_checkpointing
from halo.models.peft_adapters import patch_peft_lora_linear

_TINY_QWEN3_KWARGS = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 192,
    "attn_implementation": "sdpa",
}


def _tiny_qwen3(seed: int = 0, **overrides) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(**{**_TINY_QWEN3_KWARGS, **overrides})
    return Qwen3ForCausalLM(cfg)


def _assert_exact_or_close(actual: torch.Tensor, expected: torch.Tensor, *, dtype: torch.dtype, label: str) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if dtype == torch.bfloat16:
        assert torch.equal(actual, expected), f"BF16 mismatch on {label}"
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6, msg=f"FP32 mismatch on {label}")


def _build_qwen3_variant(
    seed: int,
    *,
    mode: str,
    dtype: torch.dtype,
    num_hidden_layers: int = 2,
) -> torch.nn.Module:
    base = _tiny_qwen3(seed=seed, num_hidden_layers=num_hidden_layers).to(dtype)
    if mode == "full_ft":
        return base.train()
    dropout_p = 0.05 if mode == "lora_dropout" else 0.0
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=dropout_p,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg).train()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    return model


def test_skip_checkpoint_down_proj_recompute_env_toggle():
    with env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", ""):
        assert skip_checkpoint_down_proj_recompute() is True
    for falsy in ("0", "false", "no", "off"):
        with env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", falsy):
            assert skip_checkpoint_down_proj_recompute() is False
    for truthy in ("1", "true", "yes", "on"):
        with env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", truthy):
            assert skip_checkpoint_down_proj_recompute() is True


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("mode", ["full_ft", "lora_no_dropout", "lora_dropout"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("coat", [False, True])
def test_fused_swiglu_down_proj_skips_dead_gemm_in_checkpoint_replay(monkeypatch, packed, mode, dtype, coat):
    """Under non-reentrant checkpointing, final ``down_proj`` base (and LoRA-B) GEMMs run once (forward only),
    release transient ``act`` immediately, and match non-checkpointed gradients at fixed RNG."""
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
        lora_b_calls = 0
        swiglu_fwd_calls = 0
        act_refs: list[weakref.ReferenceType[torch.Tensor]] = []

        orig_sm120 = ft_mod.sm120_dense_linear_fwd
        orig_linear = F.linear
        orig_lora_b = ft_mod.fused_grouped_lora_b_add
        orig_swiglu = ft_mod._swiglu_forward_2d

        def _count_sm120(*args, **kwargs):
            nonlocal base_gemm_calls
            base_gemm_calls += 1
            return orig_sm120(*args, **kwargs)

        def _count_linear(*args, **kwargs):
            nonlocal base_gemm_calls
            base_gemm_calls += 1
            return orig_linear(*args, **kwargs)

        def _count_lora_b(*args, **kwargs):
            nonlocal lora_b_calls
            lora_b_calls += 1
            return orig_lora_b(*args, **kwargs)

        def _track_swiglu(*args, **kwargs):
            nonlocal swiglu_fwd_calls
            swiglu_fwd_calls += 1
            act = orig_swiglu(*args, **kwargs)
            act_refs.append(weakref.ref(act))
            return act

        w_down = w_down_init.clone().requires_grad_(not use_lora)
        w_a = w_a_init.clone().requires_grad_(True) if w_a_init is not None else None
        w_b = w_b_init.clone().requires_grad_(True) if w_b_init is not None else None
        residual = residual_init.clone().requires_grad_(True)
        if packed:
            gu = torch.cat([gate_init, up_init], dim=-1).requires_grad_(True)
            inputs = (gu, residual)
        else:
            gate = gate_init.clone().requires_grad_(True)
            up = up_init.clone().requires_grad_(True)
            inputs = (gate, up, residual)

        def _block(*args):
            if packed:
                inp_gu, inp_res = args
                out = fused_packed_swiglu_down_proj(inp_gu, w_down, None, w_a, w_b, None, scaling, dropout_p)
            else:
                inp_g, inp_u, inp_res = args
                out = fused_swiglu_down_proj(inp_g, inp_u, w_down, None, w_a, w_b, None, scaling, dropout_p)
            return inp_res + out

        stats = CoatActCompStats()
        coat_ctx = (
            coat_actcomp_context(enabled=True, min_numel=1, min_last_dim=16, stats=stats) if coat else nullcontext()
        )
        with (
            monkeypatch.context() as mp,
            env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", skip_flag),
            env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", "0"),
        ):
            if use_lora:
                mp.setattr(ft_mod, "sm120_dense_linear_fwd", _count_sm120)
            else:
                mp.setattr(ft_mod.F, "linear", _count_linear)
            mp.setattr(ft_mod, "fused_grouped_lora_b_add", _count_lora_b)
            mp.setattr(ft_mod, "_swiglu_forward_2d", _track_swiglu)
            torch.manual_seed(1234)
            with coat_ctx:
                if use_checkpoint:
                    y = checkpoint(_block, *inputs, use_reentrant=False, preserve_rng_state=True)
                else:
                    y = _block(*inputs)
            gc.collect()
            assert all(ref() is None for ref in act_refs), "transient SwiGLU activation leaked after forward"
            y.backward(grad_out)
            gc.collect()
            assert all(ref() is None for ref in act_refs), "transient SwiGLU activation leaked after backward"

        grads = {
            "residual": residual.grad.detach().clone(),
            "gate_up": gu.grad.detach().clone()
            if packed
            else torch.cat([gate.grad.detach(), up.grad.detach()], dim=-1),
            "w_down": None if w_down.grad is None else w_down.grad.detach().clone(),
            "w_a": None if w_a is None or w_a.grad is None else w_a.grad.detach().clone(),
            "w_b": None if w_b is None or w_b.grad is None else w_b.grad.detach().clone(),
        }
        return y.detach().clone(), grads, base_gemm_calls, lora_b_calls, swiglu_fwd_calls, stats

    out_ckpt_on, grads_ckpt_on, gemms_on, lorab_on, swiglu_on, stats_ckpt_on = _run(use_checkpoint=True, skip_flag="1")
    out_ckpt_off, grads_ckpt_off, gemms_off, lorab_off, swiglu_off, stats_ckpt_off = _run(
        use_checkpoint=True, skip_flag="0"
    )
    out_nockpt_on, grads_nockpt_on, gemms_nc_on, _, _, stats_nc_on = _run(use_checkpoint=False, skip_flag="1")
    out_nockpt_off, grads_nockpt_off, gemms_nc_off, _, _, stats_nc_off = _run(use_checkpoint=False, skip_flag="0")

    # Call counts: early-stop eliminates the dead replay GEMM (1 call vs 2 calls).
    assert gemms_on == 1, f"expected 1 down_proj GEMM with early-stop, got {gemms_on}"
    assert gemms_off == 2, f"expected 2 down_proj GEMMs without split, got {gemms_off}"
    assert gemms_nc_on == 1 and gemms_nc_off == 1
    if mode == "lora_dropout":
        assert lorab_on == 1 and lorab_off == 2
    if mode == "full_ft":
        assert swiglu_on == 1 and swiglu_off == 2

    # Zero extra COAT-packed tensors across the split boundary.
    assert stats_ckpt_on.packed_count == stats_ckpt_off.packed_count
    assert stats_ckpt_on.compressed_bytes == stats_ckpt_off.compressed_bytes
    assert stats_nc_on.packed_count == stats_nc_off.packed_count
    assert stats_nc_on.compressed_bytes == stats_nc_off.compressed_bytes

    # Exact parity between checkpointed-with-early-stop and checkpointed-without-split.
    _assert_exact_or_close(out_ckpt_on, out_ckpt_off, dtype=dtype, label="ckpt_on_vs_off_out")
    _assert_exact_or_close(out_nockpt_on, out_nockpt_off, dtype=dtype, label="nockpt_on_vs_off_out")
    for name in grads_ckpt_on:
        g_on, g_off = grads_ckpt_on[name], grads_ckpt_off[name]
        g_nc_on, g_nc_off = grads_nockpt_on[name], grads_nockpt_off[name]
        if g_off is None:
            assert g_on is None and g_nc_on is None and g_nc_off is None
            continue
        _assert_exact_or_close(g_on, g_off, dtype=dtype, label=f"ckpt_on_vs_off_{name}")
        _assert_exact_or_close(g_nc_on, g_nc_off, dtype=dtype, label=f"nockpt_on_vs_off_{name}")
        # Without COAT (or in FP32 where COAT bypasses), checkpointed and non-checkpointed match identically.
        if not coat or dtype == torch.float32:
            _assert_exact_or_close(g_on, g_nc_on, dtype=dtype, label=f"ckpt_vs_nockpt_{name}")


@pytest.mark.parametrize("mode", ["lora", "lora_dropout", "full_ft"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("coat", [False, True])
@pytest.mark.parametrize("gradient_checkpointing", [True, False])
def test_qwen3_decoder_layer_skips_dead_down_proj_replay(monkeypatch, mode, dtype, coat, gradient_checkpointing):
    """End-to-end ``Qwen3ForCausalLM`` skips every checkpointed layer's dead replay ``down_proj`` GEMM with exact
    loss/gradient parity across COAT ON/OFF and ``gradient_checkpointing`` ON/OFF."""
    patch_peft_lora_linear()
    apply_qwen3_patches()

    num_layers = 2
    base_model = _build_qwen3_variant(seed=71, mode=mode, dtype=dtype, num_hidden_layers=num_layers)
    input_ids = torch.randint(0, 192, (2, 16))
    labels = input_ids.clone()
    labels[:, :3] = -100

    def _run(skip_flag: str, *, use_gc: bool):
        model = copy.deepcopy(base_model)
        if use_gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            install_recompute_scopes(model)

        # Prime packed frozen weights before COAT snapshots protected weight storages (mirrors production warmup).
        with (
            torch.no_grad(),
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        ):
            _ = model(input_ids=input_ids)

        down_proj_calls = 0
        orig_compute = ft_mod._down_proj_compute_output

        def _count_down_output(plan):
            nonlocal down_proj_calls
            down_proj_calls += 1
            return orig_compute(plan)

        stats = CoatActCompStats()
        with (
            monkeypatch.context() as mp,
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", skip_flag),
            env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", "0"),
        ):
            mp.setattr(ft_mod, "_down_proj_compute_output", _count_down_output)
            if mode == "lora_dropout":
                mp.setattr(fused_lora, "supports_fused_lora_triton", lambda *a, **kw: True)
            torch.manual_seed(909)
            with coat_actcomp_context(model, enabled=coat, min_numel=1, min_last_dim=16, stats=stats):
                out = model(input_ids=input_ids, labels=labels)
            out.loss.backward()

        grads = {
            name: param.grad.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad and param.grad is not None
        }
        return out.loss.detach().clone(), grads, down_proj_calls, stats

    loss_on, grads_on, calls_on, stats_on = _run("1", use_gc=gradient_checkpointing)
    loss_off, grads_off, calls_off, stats_off = _run("0", use_gc=gradient_checkpointing)

    if gradient_checkpointing:
        assert calls_on == num_layers, f"expected {num_layers} down_proj calls with early-stop, got {calls_on}"
        assert calls_off == 2 * num_layers, f"expected {2 * num_layers} down_proj calls without split, got {calls_off}"
    else:
        assert calls_on == num_layers and calls_off == num_layers

    assert stats_on.packed_count == stats_off.packed_count
    assert stats_on.compressed_bytes == stats_off.compressed_bytes
    _assert_exact_or_close(loss_on, loss_off, dtype=dtype, label="loss_on_vs_off")
    assert grads_on.keys() == grads_off.keys() and grads_on
    for name in grads_on:
        _assert_exact_or_close(grads_on[name], grads_off[name], dtype=dtype, label=f"grad_{name}")

    # When GC is on without COAT (or FP32), verify exact gradient parity against non-checkpointed execution too.
    if gradient_checkpointing and (not coat or dtype == torch.float32):
        loss_nc, grads_nc, calls_nc, _ = _run("1", use_gc=False)
        assert calls_nc == num_layers
        _assert_exact_or_close(loss_on, loss_nc, dtype=dtype, label="gc_vs_nogc_loss")
        for name in grads_on:
            _assert_exact_or_close(grads_on[name], grads_nc[name], dtype=dtype, label=f"gc_vs_nogc_{name}")


def test_skip_dead_down_proj_edge_cases(monkeypatch):
    """Covers StepMemoryProbe (``early_stop=False``), reentrant checkpointing, multi-layer single checkpoints,
    selective SDPA checkpointing, empty batches, ``no_grad``, and submodule hooks."""
    patch_peft_lora_linear()
    apply_qwen3_patches()

    base_model = _build_qwen3_variant(seed=83, mode="lora", dtype=torch.bfloat16, num_hidden_layers=2)
    input_ids = torch.randint(0, 192, (2, 16))
    labels = input_ids.clone()

    # Reference non-checkpointed gradients.
    m_ref = copy.deepcopy(base_model)
    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"):
        ref_loss = m_ref(input_ids=input_ids, labels=labels).loss
        ref_loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in m_ref.named_parameters() if p.requires_grad}

    # 1. StepMemoryProbe disables early_stop: recompute completes cleanly with 2 calls/layer and exact grads.
    m_probe = copy.deepcopy(base_model)
    m_probe.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    install_recompute_scopes(m_probe)
    probe_calls = 0
    orig_compute = ft_mod._down_proj_compute_output

    def _count_probe(plan):
        nonlocal probe_calls
        probe_calls += 1
        return orig_compute(plan)

    with (
        monkeypatch.context() as mp,
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", "1"),
        set_checkpoint_early_stop(False),
    ):
        mp.setattr(ft_mod, "_down_proj_compute_output", _count_probe)
        loss_probe = m_probe(input_ids=input_ids, labels=labels).loss
        loss_probe.backward()
    assert probe_calls == 4
    assert torch.equal(loss_probe, ref_loss)
    for name, ref_g in ref_grads.items():
        assert torch.equal(dict(m_probe.named_parameters())[name].grad, ref_g)

    # 2. Reentrant checkpointing matches exactly.
    m_re = copy.deepcopy(base_model)
    m_re.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    install_recompute_scopes(m_re)
    with (
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", "1"),
    ):
        loss_re = m_re(input_ids=input_ids, labels=labels).loss
        loss_re.backward()
    assert torch.equal(loss_re, ref_loss)
    for name, ref_g in ref_grads.items():
        assert torch.equal(dict(m_re.named_parameters())[name].grad, ref_g)

    # 3. Multi-layer single checkpoint: first layer's down_proj runs twice (feeds second layer), second runs once!
    torch.manual_seed(91)
    x = torch.randn(2, 8, 64, dtype=torch.float32, requires_grad=True)
    w_up0 = torch.randn(128, 64, dtype=torch.float32, requires_grad=True)
    w_dn0 = torch.randn(64, 64, dtype=torch.float32, requires_grad=True)
    w_up1 = torch.randn(128, 64, dtype=torch.float32, requires_grad=True)
    w_dn1 = torch.randn(64, 64, dtype=torch.float32, requires_grad=True)
    per_weight_calls = {id(w_dn0): 0, id(w_dn1): 0}

    def _count_by_weight(plan):
        per_weight_calls[id(plan.down_weight)] += 1
        return orig_compute(plan)

    def _two_layer_block(h):
        h = h + fused_packed_swiglu_down_proj(F.linear(h, w_up0), w_dn0)
        return h + fused_packed_swiglu_down_proj(F.linear(h, w_up1), w_dn1)

    with monkeypatch.context() as mp, env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", "1"):
        mp.setattr(ft_mod, "_down_proj_compute_output", _count_by_weight)
        y_two = checkpoint(_two_layer_block, x, use_reentrant=False)
        y_two.sum().backward()
    assert per_weight_calls[id(w_dn0)] == 2, "intermediate layer down_proj must run on replay to feed next layer"
    assert per_weight_calls[id(w_dn1)] == 1, "final layer down_proj in multi-layer checkpoint must skip replay"

    # 4. Selective SDPA checkpointing (WS100) + COAT preserves 1 down_proj call per layer.
    m_sac = copy.deepcopy(base_model)
    m_sac.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    install_recompute_scopes(m_sac)
    layers = list(m_sac.base_model.model.model.layers)
    apply_selective_sdpa_checkpointing(layers, max_batch_size=4, max_length=32)
    sac_calls = 0

    def _count_sac(plan):
        nonlocal sac_calls
        sac_calls += 1
        return orig_compute(plan)

    with (
        monkeypatch.context() as mp,
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", "1"),
    ):
        mp.setattr(gc_plan_mod, "SELECTIVE_SDPA_MIN_SEQUENCE_LENGTH", 8)
        mp.setattr(ft_mod, "_down_proj_compute_output", _count_sac)
        with coat_actcomp_context(m_sac, enabled=True, min_numel=1, min_last_dim=16):
            loss_sac = m_sac(input_ids=input_ids, labels=labels).loss
        loss_sac.backward()
    assert sac_calls == 2
    assert torch.equal(loss_sac, ref_loss)
    for name, ref_g in ref_grads.items():
        assert torch.equal(dict(m_sac.named_parameters())[name].grad, ref_g)

    # 5. Empty batch (0 rows) and torch.no_grad().
    gu_empty = torch.empty((0, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    w_empty = torch.randn((64, 64), dtype=torch.bfloat16, requires_grad=True)
    out_empty = checkpoint(lambda inp: fused_packed_swiglu_down_proj(inp, w_empty), gu_empty, use_reentrant=False)
    out_empty.sum().backward()
    assert out_empty.shape == (0, 4, 64) and gu_empty.grad.shape == (0, 4, 128)
    with torch.no_grad():
        out_ng = fused_packed_swiglu_down_proj(torch.randn(2, 4, 128, dtype=torch.bfloat16), w_empty)
        assert not out_ng.requires_grad and out_ng.shape == (2, 4, 64)

    # 6. Submodule forward hook on down_proj still fires (falls back out of fused path).
    hook_hits = 0

    def _inc(*_args):
        nonlocal hook_hits
        hook_hits += 1

    handle = m_ref.base_model.model.model.layers[0].mlp.down_proj.register_forward_hook(_inc)
    try:
        with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", "1"):
            m_ref(input_ids=input_ids)
    finally:
        handle.remove()
    assert hook_hits == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
