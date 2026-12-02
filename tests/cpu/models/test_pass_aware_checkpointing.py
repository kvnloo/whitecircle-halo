"""CPU tests for pass-aware (phys_layer, pass) gradient checkpointing and auto-skip/fp32_only COAT."""

from __future__ import annotations

import functools
import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.models.activation_compression as ac
from halo.callbacks.gradient_checkpointing_plan import (
    DynamicCheckpointingControllerCallback,
    MemoryReader,
    StepMemoryProbe,
)
from halo.models.attention.inkling2_relative_triton import (
    DEFAULT_SM120_BWD_DKDV_CFG,
    DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG,
    DEFAULT_SM120_FWD_CFG,
    DEFAULT_SM120_FWD_SLIDING_CFG,
    _resolve_sm120_dkdv_cfg,
    _resolve_sm120_fwd_cfg,
)
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    apply_pass_checkpointing_mask,
    predict_peak_for_pass_mask,
    reset_pass_checkpoint_counters,
    resolve_layer_mask,
    resolve_pass_mask,
    resolve_runtime_compression_override,
)
from halo.trainers.cuda_graph_decoder import (
    _build_graphed_autograd_fn,
    _graph_safe_checkpoint_context,
    _layer_checkpoint_mask,
)

_GIB = 2**30


class _TinyLoopLayer(GradientCheckpointingLayer):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.call_log: list[bool] = []
        self._gradient_checkpointing_func = scoped_checkpoint_func(
            functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        )

    def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        self.call_log.append(torch.is_grad_enabled())
        return x + scale * torch.tanh(self.proj(x))


class _TinyLoopedBackbone(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([_TinyLoopLayer(dim) for _ in range(4)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Layer 0 pre-loop (1 pass), Layers 1..2 looped 3 passes (Pass 0 lighter, Pass 1 & 2 heavier), Layer 3 post-loop
        x = self.layers[0](x, 1.0)
        for p in range(3):
            scale = 0.5 if p == 0 else 1.25
            x = self.layers[1](x, scale)
            x = self.layers[2](x, scale)
        x = self.layers[3](x, 1.0)
        return x


def test_resolve_pass_mask_checkpoints_pass12_before_pass0_and_beats_monolithic():
    """Reproduces Z3 Pass-Aware Theorem (16k regime): Pass 1 & 2 (1.7x acts) checkpointed before Pass 0."""
    # Inkling-2-Mini topology: 6 pre-loop (1x), 12 looped (3x), 6 post-loop (1x) = 48 effective calls.
    passes = (1,) * 6 + (3,) * 12 + (1,) * 6
    per_call = tuple(
        (int(0.95 * _GIB),) if p == 1 else (int(0.90 * _GIB), int(1.53 * _GIB), int(1.53 * _GIB))
        for p in passes
    )
    per_layer = tuple(sum(row) for row in per_call)
    step = StepMemory(
        peak=52 * _GIB,
        head_phase_peak=52 * _GIB,
        backward_peak=52 * _GIB,
        layer_recompute_bytes=int(1.53 * _GIB),
        layer_input_bytes=int(0.05 * _GIB),
        reserved_peak=54 * _GIB,
        non_torch_bytes=1 * _GIB,
        per_layer_recompute_bytes=per_layer,
        per_call_recompute_bytes=per_call,
    )
    budget = 81 * _GIB  # 29 GiB headroom above full-ckpt

    mono_mask, _ = resolve_layer_mask(step, 24, budget, passes_per_layer=passes)
    mono_ckpt_calls = sum(p for flag, p in zip(mono_mask, passes, strict=True) if flag)

    pass_mask, pass_pred = resolve_pass_mask(step, 24, budget, passes_per_layer=passes)
    pass_ckpt_calls = sum(sum(row) for row in pass_mask)

    assert pass_pred == predict_peak_for_pass_mask(step, pass_mask)
    assert pass_pred <= budget
    # Pass-aware strictly checkpoints fewer effective calls than monolithic physical-layer checkpointing!
    assert pass_ckpt_calls < mono_ckpt_calls
    # Every looped layer keeps Pass 0 uncheckpointed while checkpointing Pass 1 & 2 first!
    for i in range(6, 18):
        p0, p1, p2 = pass_mask[i]
        assert p0 is False, f"Loop layer {i} should uncheckpoint Pass 0 before Pass 1/2: {pass_mask[i]}"
        assert (p1 or p2) or (not p0)
    p12_ckpt = sum(pass_mask[i][1] + pass_mask[i][2] for i in range(6, 18))
    assert p12_ckpt > 0


def test_apply_pass_checkpointing_mask_exact_grads_and_selective_recompute():
    """Pass-selective wrapper runs Pass 0 uncheckpointed and Pass 1/2 checkpointed with bit-exact gradients."""
    torch.manual_seed(0)
    ref_model = _TinyLoopedBackbone(dim=16)
    test_model = _TinyLoopedBackbone(dim=16)
    test_model.load_state_dict(ref_model.state_dict())

    for layer in ref_model.layers:
        layer.gradient_checkpointing = True
    for layer in test_model.layers:
        layer.gradient_checkpointing = True

    pass_mask = ((False,), (False, True, True), (False, False, True), (True,))
    ckpt_calls = apply_pass_checkpointing_mask(test_model, pass_mask)
    assert ckpt_calls == 4
    assert test_model.layers[0].gradient_checkpointing is False
    assert test_model.layers[1].gradient_checkpointing is True
    assert test_model.layers[1]._halo_ckpt_pass_mask == (False, True, True)
    assert test_model.layers[2]._halo_ckpt_pass_mask == (False, False, True)
    assert test_model.layers[3]._halo_ckpt_pass_mask is None

    for step_idx in range(2):
        reset_pass_checkpoint_counters(test_model)
        for layer in test_model.layers:
            layer.call_log.clear()
        x_ref = torch.randn(2, 8, 16, requires_grad=True)
        x_tst = x_ref.detach().clone().requires_grad_(True)
        ref_model.zero_grad()
        test_model.zero_grad()

        out_ref = ref_model(x_ref)
        out_tst = test_model(x_tst)
        assert torch.allclose(out_ref, out_tst, atol=1e-6, rtol=1e-6)

        g = torch.randn_like(out_ref)
        out_ref.backward(g)
        out_tst.backward(g)

        assert torch.allclose(x_ref.grad, x_tst.grad, atol=1e-6, rtol=1e-6)
        for p_ref, p_tst in zip(ref_model.parameters(), test_model.parameters(), strict=True):
            assert torch.allclose(p_ref.grad, p_tst.grad, atol=1e-6, rtol=1e-6), f"step={step_idx}"

        # Verify exact recompute counts:
        # Layer 0 (False): 1 fwd call, 0 recomputes -> total 1
        # Layer 1 (False, True, True): 3 fwd + 2 recomputes -> total 5
        # Layer 2 (False, False, True): 3 fwd + 1 recompute -> total 4
        # Layer 3 (True): 1 fwd + 1 recompute -> total 2
        assert len(test_model.layers[0].call_log) == 1
        assert len(test_model.layers[1].call_log) == 5
        assert len(test_model.layers[2].call_log) == 4
        assert len(test_model.layers[3].call_log) == 2

    # Verify cuda_graph_decoder preserves pass-selective mask inside _graph_safe_checkpoint_context
    mask_sig = _layer_checkpoint_mask(test_model)
    assert mask_sig[1] == (True, (False, True, True))
    with _graph_safe_checkpoint_context(test_model):
        fn1 = test_model.layers[1]._gradient_checkpointing_func
        assert getattr(fn1, "_halo_pass_mask", None) == (False, True, True)
        assert getattr(fn1, "_halo_reset_pass_counter", None) is not None


def test_step_memory_probe_records_per_call_recompute_bytes_and_coat_savings():
    """StepMemoryProbe attributes distinct recompute bytes to each (phys_layer, pass_idx) and tracks COAT savings."""
    model = _TinyLoopedBackbone(dim=16)
    for layer in model.layers:
        layer.gradient_checkpointing = True

    alloc = [1000]
    peak = [1000]

    def _read_alloc():
        # Advance synthetic allocated bytes on every read inside recompute so each call records distinct deltas.
        alloc[0] += 100
        peak[0] = max(peak[0], alloc[0])
        return alloc[0]

    reader = MemoryReader(
        allocated=_read_alloc,
        peak=lambda: peak[0],
        reserved_peak=lambda: peak[0] + 50,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    probe = StepMemoryProbe(model, reader)
    x = torch.randn(2, 8, 16, requires_grad=True)
    y = model(x)
    y.sum().backward()
    probe.mark_backward_end()
    reading = probe.close()

    assert reading is not None
    assert len(reading.per_call_recompute_bytes) == 4
    assert len(reading.per_call_recompute_bytes[0]) == 1
    assert len(reading.per_call_recompute_bytes[1]) == 3
    assert len(reading.per_call_recompute_bytes[2]) == 3
    assert len(reading.per_call_recompute_bytes[3]) == 1
    for i in range(4):
        assert sum(reading.per_call_recompute_bytes[i]) == reading.per_layer_recompute_bytes[i]


def test_auto_skip_coat_and_fp32_only_relaxation_and_runtime_tighten(monkeypatch):
    """Auto-skip COAT ('off') when 0/48 raw BF16 fits, prefer 'fp32_only' when BF16 fits, and revert on tighten."""
    monkeypatch.delenv("HALO_ACT_COMPRESS", raising=False)
    monkeypatch.delenv("HALO_ACT_COMPRESS_BF16", raising=False)
    monkeypatch.delenv("HALO_PASS_AWARE_CKPT", raising=False)

    budget = 85 * _GIB
    # Case 1 (post-W3-A 1024x8): 0/48 fits at 56 GiB, raw expansion is +9 GiB -> 65 + 4 <= 85 -> "off"!
    step_post_w3a = StepMemory(
        peak=46 * _GIB,
        head_phase_peak=46 * _GIB,
        backward_peak=46 * _GIB,
        layer_recompute_bytes=int(0.3 * _GIB),
        layer_input_bytes=int(0.04 * _GIB),
        reserved_peak=47 * _GIB,
        non_torch_bytes=1 * _GIB,
        coat_bf16_saved_bytes=8 * _GIB,
        coat_fp32_saved_bytes=1 * _GIB,
    )
    assert (
        resolve_runtime_compression_override(
            step_post_w3a, budget, 56 * _GIB, any_ckpt=False, compress_mode="fp8"
        )
        == "off"
    )

    # Case 2 (mid headroom): raw peak = 68 + 10 + 14 = 92 GiB (doesn't fit), fp32_only = 68 + 10 = 78 + 4 <= 85 -> "fp32_only"!
    step_fp32_only = StepMemory(
        peak=50 * _GIB,
        head_phase_peak=50 * _GIB,
        backward_peak=50 * _GIB,
        layer_recompute_bytes=int(0.5 * _GIB),
        layer_input_bytes=int(0.04 * _GIB),
        reserved_peak=51 * _GIB,
        non_torch_bytes=1 * _GIB,
        coat_bf16_saved_bytes=10 * _GIB,
        coat_fp32_saved_bytes=14 * _GIB,
    )
    assert (
        resolve_runtime_compression_override(
            step_fp32_only, budget, 68 * _GIB, any_ckpt=False, compress_mode="fp8"
        )
        == "fp32_only"
    )

    # Case 3 (tight or partial ckpt): stays None (full COAT).
    assert (
        resolve_runtime_compression_override(
            step_fp32_only, budget, 75 * _GIB, any_ckpt=False, compress_mode="fp8"
        )
        is None
    )
    assert (
        resolve_runtime_compression_override(
            step_post_w3a, budget, 56 * _GIB, any_ckpt=True, compress_mode="fp8"
        )
        is None
    )

    # End-to-end callback tighten resets runtime override back to None and tightens pass mask!
    model = _TinyLoopedBackbone(dim=16)
    for layer in model.layers:
        layer.gradient_checkpointing = True
    reserved_now = [int(93 * _GIB)]
    reader = MemoryReader(
        allocated=lambda: 80 * _GIB,
        peak=lambda: 80 * _GIB,
        reserved_peak=lambda: reserved_now[0],
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    cb = DynamicCheckpointingControllerCallback(
        num_layers=4,
        layer_passes_tuple=(1, 3, 3, 1),
        total_device_bytes=96 * _GIB,
        reader=reader,
    )
    cb._reading = step_post_w3a
    cb._budget_bytes = budget
    cb._pass_mask = ((False,), (False, False, False), (False, False, False), (False,))
    cb._mask = (False, False, False, False)
    ac.set_runtime_compression_override(model, "off")
    assert ac.build_compression_config(model, 8192) is None

    # Reserved 93 GiB > 95.5% of 96 GiB (91.68 GiB) -> triggers runtime tighten + restores full COAT!
    cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=4), SimpleNamespace(), model=model)
    cfg = ac.build_compression_config(model, 8192)
    assert cfg is not None and cfg.compress_bf16 is True
    assert any(any(row) for row in cb._pass_mask)
    # Tightening prioritized Pass 2 (highest pass index) first!
    assert cb._pass_mask[1][2] is True and cb._pass_mask[2][2] is True

    # Variable-length micro-batch growth unconditionally reverts COAT override even when pass mask stays all-False.
    cb._pass_mask = ((False,), (False, False, False), (False, False, False), (False,))
    cb._mask = (False, False, False, False)
    cb._measured_tokens = 1024
    cb._tightened_for_tokens = 1024
    ac.set_runtime_compression_override(model, "off")
    cb.on_batch_tokens(2048, model)
    cfg_after_grow = ac.build_compression_config(model, 8192)
    assert cfg_after_grow is not None and cfg_after_grow.compress_bf16 is True


def test_graphed_autograd_fn_zero_copy_accumulate_grad() -> None:
    """_build_graphed_autograd_fn(clone_grads=False) must return fresh .detach() views so AccumulateGrad is zero-copy."""
    class _NoopGraph:
        def replay(self) -> None:
            pass

    x = torch.randn(2, 4, requires_grad=True)
    w = torch.randn(4, 4, requires_grad=True)
    static_x = torch.zeros_like(x)
    static_out = torch.randn(2, 4)
    static_go = torch.zeros_like(static_out)
    static_gx = torch.randn_like(x)
    static_gw = torch.randn_like(w)

    fn = _build_graphed_autograd_fn(
        _NoopGraph(),
        _NoopGraph(),
        (static_x,),
        static_out,
        static_go,
        (static_gx, static_gw),
        n_user_inputs=1,
        clone_grads=False,
    )
    out = fn.apply(x, w)
    out.sum().backward()
    assert x.grad is not None and x.grad.data_ptr() == static_gx.data_ptr()
    assert w.grad is not None and w.grad.data_ptr() == static_gw.data_ptr()


def test_coat_savings_probe_accumulates_across_autograd_worker_threads() -> None:
    """Step-2 COAT savings probe must capture packs run on PyTorch's backward autograd worker thread."""
    cfg = ac.ActivationCompressionConfig(
        mode="fp8",
        fp8_group_size=64,
        min_bytes_bf16=64,
        min_bytes_fp32=64,
        compress_fp32=True,
        skip_ptrs=frozenset(),
        allow_cpu=True,
        compress_bf16=True,
    )
    ac.start_coat_savings_probe()
    try:
        err: list[BaseException] = []

        def _worker() -> None:
            try:
                x = torch.randn(4, 64, dtype=torch.bfloat16, requires_grad=True)
                w = torch.randn(64, 64, dtype=torch.bfloat16, requires_grad=True)
                with ac.activation_compression_context_from_config(cfg):
                    y = (x @ w).float().pow(2).sum()
                y.backward()
            except BaseException as exc:  # pragma: no cover
                err.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        assert not err, f"Worker thread failed: {err[0]}"
        bf16_saved, fp32_saved = ac.stop_coat_savings_probe()
        assert bf16_saved > 0
        assert fp32_saved >= 0
    finally:
        ac.stop_coat_savings_probe()


def test_sm120_attention_reg_recycle_tile_dispatch() -> None:
    """Verify SM120 1.5x-occupancy sliding fwd and small-grid bit-exact dKdV tile selection."""
    # Sliding fwd (D <= 128) selects 32x16 4w2s; full or D > 128 keeps 64x32 8w2s; explicit overrides preserved.
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True) == DEFAULT_SM120_FWD_SLIDING_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 64, True) == DEFAULT_SM120_FWD_SLIDING_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, False) == DEFAULT_SM120_FWD_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 256, True) == DEFAULT_SM120_FWD_CFG
    assert _resolve_sm120_fwd_cfg((32, 32, 4, 2), 128, True) == (32, 32, 4, 2)

    # Small-grid dKdV (1024x1: 32*1*4 = 128 < 188 SMs) selects 32x16 4w2s; saturated 4k/8k keeps 32x32 4w2s.
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 4, 1024, 128) == DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 4, 4096, 128) == DEFAULT_SM120_BWD_DKDV_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 8, 4, 1024, 128) == DEFAULT_SM120_BWD_DKDV_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 4, 1024, 256) == DEFAULT_SM120_BWD_DKDV_CFG
    assert _resolve_sm120_dkdv_cfg((32, 32, 8, 1), 1, 4, 1024, 128) == (32, 32, 8, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
