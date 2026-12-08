#!/usr/bin/env python
"""CPU and CUDA-gated tests for two-slot async PCIe ``W^T`` streaming (Muse WS15): bit-exact NVFP4 & MXFP8
bytes/scales, 256-byte slot alignment, strict race-free event ordering across 52 layers (uncheckpointed, mixed,
and full checkpointing), frozen-prefix unjoined-copy prevention, planner auto/on/off re-planning, pin_memory
fallback, pre-capture stream cache flush, and CUDA Graph 2-replay parity."""

from __future__ import annotations

import copy
import gc
import inspect
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint
from peft import LoraConfig, get_peft_model
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

from halo import env as halo_env
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
)
from halo.kernels import sm120_dense_lowp, sm120_wt_stream
from halo.models.gradient_checkpointing_plan import (
    PlanContext,
    StepMemory,
    adjust_step_memory_for_freed_static_bytes,
    plan_budget_bytes,
    resolve_invocation_plan,
    resolve_step3_refinement,
    safe_reserved_ceiling_bytes,
)
from halo.models.upstream.muse_glimmer import install_muse_chunked_loss
from halo.trainers.cuda_graph_runner import CudaGraphSftRunner, GraphShapeKey, _CapturedGraph, _StaticLossMetrics
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)

MUSE_30B_NUM_LAYERS = 52
MUSE_30B_CACHED_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("q_proj", 4096, 6656),
    ("attn_gate", 4096, 6656),
    ("o_proj", 6656, 4096),
    ("mlp_gate", 19968, 6656),
    ("mlp_up", 19968, 6656),
    ("mlp_down", 6656, 19968),
)


_nvfp4_lut_by_device: dict[torch.device, torch.Tensor] = {}


def _dequantize_nvfp4_capture_safe(
    q_u8: torch.Tensor,
    sf_blocked: torch.Tensor,
    pts: torch.Tensor,
    *,
    cols: int | None = None,
) -> torch.Tensor:
    """Bit-identical NVFP4 dequantizer using a pre-cached device LUT (zero CPU->CUDA copies inside graph capture)."""
    lut = _nvfp4_lut_by_device.get(q_u8.device)
    if lut is None:
        lut = torch.tensor(sm120_dense_lowp._NVFP4_MAG_LEVELS, dtype=torch.float32, device=q_u8.device)
        _nvfp4_lut_by_device[q_u8.device] = lut
    rows, half_cols = q_u8.shape
    cols_pad = half_cols * 2
    lo = q_u8 & 0x0F
    hi = (q_u8 >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(rows, cols_pad)
    mag = lut[(nibbles & 0x07).long()]
    vals = torch.where((nibbles & 0x08) != 0, -mag, mag)
    sc_2d = sm120_dense_lowp.unpack_blocked_scales_2d(sf_blocked, rows, cols_pad // 16).float()
    deq = (vals.reshape(rows, cols_pad // 16, 16) * (sc_2d * pts).unsqueeze(-1)).reshape(rows, cols_pad)
    return deq if cols is None else deq[:, :cols]


class _StreamedFrozenProjFn(torch.autograd.Function):
    """Differentiable frozen-base linear that consumes ``sm120_dense_lowp`` cached/streamed ``bwd_t`` in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.frozen_weight = weight
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        weight = ctx.frozen_weight
        if not ctx.needs_input_grad[0]:
            return None, None
        record = sm120_dense_lowp._dense_weight_cache.get(id(weight))
        assert record is not None and record[1] is not None
        cached = record[1]
        bwd_pack = cached.bwd_t
        if bwd_pack is None:
            bwd_pack = sm120_wt_stream.resolve_streamed_sm120_bwd_t(
                weight, grad_out.device, expected_fingerprint=cached.fingerprint
            )
        assert bwd_pack is not None, "streamed bwd_t pack unexpectedly missing"
        if bwd_pack.quant_format == "nvfp4":
            assert bwd_pack.per_tensor_scale is not None
            wt_deq = _dequantize_nvfp4_capture_safe(
                bwd_pack.qdata, bwd_pack.scale, bwd_pack.per_tensor_scale, cols=weight.shape[0]
            )
        else:
            wt_deq = sm120_dense_lowp.dequantize_mxfp8_blocked_ref(bwd_pack.qdata, bwd_pack.scale)
        g2d = grad_out.reshape(-1, grad_out.shape[-1]).float()
        dx = torch.mm(g2d, wt_deq.t()).to(grad_out.dtype).view(*grad_out.shape[:-1], weight.shape[1])
        return dx, None


class _SyntheticStreamDecoderLayer(GradientCheckpointingLayer):
    """Lightweight decoder layer with two frozen projections + trainable LoRA adapters for bit-exact CPU/CUDA tests."""

    def __init__(self, hidden: int, inter: int, *, trainable: bool = True) -> None:
        super().__init__()
        self.p1 = nn.Linear(hidden, inter, bias=False)
        self.p2 = nn.Linear(inter, hidden, bias=False)
        self.p1.weight.requires_grad_(False)
        self.p2.weight.requires_grad_(False)
        self.lora1_a = nn.Parameter(torch.randn(4, hidden) * 0.05, requires_grad=trainable)
        self.lora1_b = nn.Parameter(torch.randn(inter, 4) * 0.05, requires_grad=trainable)
        self.lora2_a = nn.Parameter(torch.randn(4, inter) * 0.05, requires_grad=trainable)
        self.lora2_b = nn.Parameter(torch.randn(hidden, 4) * 0.05, requires_grad=trainable)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = _StreamedFrozenProjFn.apply(hidden_states, self.p1.weight)
        h = h + (hidden_states @ self.lora1_a.t()) @ self.lora1_b.t()
        h = torch.nn.functional.silu(h)
        y = _StreamedFrozenProjFn.apply(h, self.p2.weight)
        y = y + (h @ self.lora2_a.t()) @ self.lora2_b.t()
        return hidden_states + y


class _SyntheticStreamModel(nn.Module):
    def __init__(
        self,
        num_layers: int,
        *,
        hidden: int = 128,
        inter: int = 128,
        frozen_prefix_layers: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        torch.manual_seed(42)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [
                _SyntheticStreamDecoderLayer(hidden, inter, trainable=(i >= frozen_prefix_layers))
                for i in range(num_layers)
            ]
        )
        self.model.norm = nn.LayerNorm(hidden)
        for p in self.model.norm.parameters():
            p.requires_grad_(False)
        self.lm_head = nn.Linear(hidden, hidden, bias=False)
        self.lm_head.weight.requires_grad_(False)
        self.to(device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)
        h = self.model.norm(h)
        return self.lm_head(h)


def _populate_ref_sm120_cache(
    model: nn.Module,
    *,
    bwd_fmt: str = "nvfp4",
    mixed_formats: bool = False,
) -> dict[int, sm120_wt_stream.QuantizedMatrix]:
    """Populate ``sm120_dense_lowp._dense_weight_cache`` with bit-accurate CPU/CUDA quantized packs."""
    expected_bwd: dict[int, sm120_wt_stream.QuantizedMatrix] = {}
    resolved = sm120_wt_stream.resolve_text_decoder_backbone_and_layers(model)
    assert resolved is not None
    _, layers = resolved
    for layer_idx, layer in enumerate(layers):
        for param_idx, param in enumerate(layer.parameters()):
            if param.requires_grad or param.ndim != 2:
                continue
            if param.shape[0] % 128 != 0 or param.shape[1] % 128 != 0:
                continue
            fmt = ("mxfp8" if (layer_idx + param_idx) % 2 == 0 else "nvfp4") if mixed_formats else bwd_fmt
            w_cpu = param.detach().to(torch.float32)
            wt_cpu = w_cpu.t().contiguous()
            qf, sf = sm120_dense_lowp.quantize_mxfp8_blocked_ref(w_cpu)
            fwd_mat = sm120_wt_stream.QuantizedMatrix(
                qdata=qf.to(param.device), scale=sf.view(torch.float8_e8m0fnu).to(param.device), quant_format="mxfp8"
            )
            if fmt == "nvfp4":
                qb, sb, pts = sm120_dense_lowp.quantize_nvfp4_blocked_ref(wt_cpu, use_sr=False, use_four_six=True)
                bwd_mat = sm120_wt_stream.QuantizedMatrix(
                    qdata=qb.to(param.device),
                    scale=sb.to(param.device),
                    quant_format="nvfp4",
                    per_tensor_scale=pts.to(param.device),
                )
            else:
                qb, sb = sm120_dense_lowp.quantize_mxfp8_blocked_ref(wt_cpu)
                bwd_mat = sm120_wt_stream.QuantizedMatrix(
                    qdata=qb.to(param.device),
                    scale=sb.view(torch.float8_e8m0fnu).to(param.device),
                    quant_format="mxfp8",
                )
            fp = sm120_dense_lowp._weight_fingerprint(param, "mxfp8", fmt, True)
            sm120_dense_lowp._dense_weight_cache[id(param)] = (
                fp,
                sm120_dense_lowp._CachedDenseWeight(fingerprint=fp, fwd=fwd_mat, bwd_t=bwd_mat),
            )
            expected_bwd[id(param)] = bwd_mat
    return expected_bwd


def _assert_race_free_trace(
    trace: list[tuple[str, int, int]],
    *,
    expected_layers_desc: list[int],
    expect_first_prefetch_before_first_wait: bool = True,
) -> None:
    """Assert strict zero-race, zero-external-event, zero-unjoined-copy invariants on a recorded stream trace."""
    assert trace and trace[0] == ("fork", -1, -1), f"expected copy_stream fork first, got {trace[:3]}"

    slot_owner: list[int | None] = [None, None]
    slot_ready: list[bool] = [False, False]
    slot_consumed: list[bool] = [False, False]
    slot_done_recorded: list[bool] = [False, False]
    slot_wait_done_satisfied: list[bool] = [True, True]
    unjoined_copies: set[tuple[int, int]] = set()
    read_layers_order: list[int] = []
    waited_layers_order: list[int] = []

    for op, layer_idx, slot in trace[1:]:
        if op == "fork":
            pytest.fail("copy_stream forked more than once in the same backward pass")
        elif op == "wait_done":
            assert slot_consumed[slot], (
                f"wait_done on slot {slot} for layer {layer_idx} before slot was consumed in this pass "
                "(would wait on an external event in CUDA Graph capture)"
            )
            assert slot_done_recorded[slot], f"wait_done on slot {slot} without prior record_done"
            slot_wait_done_satisfied[slot] = True
        elif op == "copy_h2d":
            assert slot == (layer_idx & 1)
            if slot_consumed[slot]:
                assert slot_wait_done_satisfied[slot], (
                    f"WRITE-AFTER-READ RACE: copy_h2d(layer={layer_idx}, slot={slot}) overwrote consumed slot "
                    "without copy_stream.wait_event(done_event)!"
                )
            assert (slot_owner[slot], slot) not in unjoined_copies, (
                f"overwrote unjoined copy in slot {slot} before consumer waited"
            )
            slot_owner[slot] = layer_idx
            slot_ready[slot] = False
            slot_wait_done_satisfied[slot] = False
            unjoined_copies.add((layer_idx, slot))
        elif op == "record_done":
            assert slot == (layer_idx & 1)
            assert slot_owner[slot] == layer_idx and slot_ready[slot]
            slot_consumed[slot] = True
            slot_done_recorded[slot] = True
        elif op == "wait_ready":
            assert slot == (layer_idx & 1)
            assert slot_owner[slot] == layer_idx, (
                f"wait_ready(layer={layer_idx}, slot={slot}) saw slot_owner={slot_owner[slot]}"
            )
            slot_ready[slot] = True
            unjoined_copies.discard((layer_idx, slot))
            waited_layers_order.append(layer_idx)
        elif op == "read":
            assert slot == (layer_idx & 1)
            assert slot_owner[slot] == layer_idx and slot_ready[slot], (
                f"READ-AFTER-WRITE RACE: read(layer={layer_idx}, slot={slot}) while "
                f"owner={slot_owner[slot]}, ready={slot_ready[slot]}"
            )
            if not read_layers_order or read_layers_order[-1] != layer_idx:
                read_layers_order.append(layer_idx)

    assert not unjoined_copies, (
        f"UNJOINED COPY_STREAM OPS at end of backward (fails CUDA Graph capture): {unjoined_copies}"
    )
    assert waited_layers_order == expected_layers_desc, (
        f"expected strict reverse wait order {expected_layers_desc[:6]}..{expected_layers_desc[-3:]}, "
        f"got {waited_layers_order[:6]}..{waited_layers_order[-3:]}"
    )
    assert read_layers_order == expected_layers_desc, (
        f"expected strict reverse read order, got {read_layers_order[:6]}..{read_layers_order[-3:]}"
    )
    if expect_first_prefetch_before_first_wait and expected_layers_desc:
        first_l = expected_layers_desc[0]
        assert trace[1] == ("copy_h2d", first_l, first_l & 1), (
            f"expected first layer {first_l} H2D prefetch immediately after fork, got {trace[:3]}"
        )


def test_env_muse_stream_wt_pcie_modes_and_auto_decision(monkeypatch):
    """HALO_MUSE_STREAM_WT_PCIE parses auto/on/off aliases cleanly and auto triggers only at >= auto_min_ckpt."""
    monkeypatch.delenv("HALO_MUSE_STREAM_WT_PCIE", raising=False)
    monkeypatch.delenv("HALO_MUSE_STREAM_WT_AUTO_MIN_CKPT", raising=False)
    assert halo_env.muse_stream_wt_pcie_mode() == "auto"
    assert halo_env.muse_stream_wt_auto_min_ckpt() == 12

    for raw, expected in [
        ("auto", "auto"),
        ("AUTO", "auto"),
        ("1", "on"),
        ("on", "on"),
        ("true", "on"),
        ("yes", "on"),
        ("0", "off"),
        ("off", "off"),
        ("false", "off"),
        ("no", "off"),
        ("none", "off"),
        ("bogus_mode", "auto"),
    ]:
        monkeypatch.setenv("HALO_MUSE_STREAM_WT_PCIE", raw)
        assert halo_env.muse_stream_wt_pcie_mode() == expected

    # auto: 0 ckpt and lightly checkpointed runs (< 12 ckpt) stay resident (0 bytes pinned, 0.00 ms transfer overhead).
    assert not sm120_wt_stream.should_enable_sm120_wt_streaming(
        "auto", need_ckpt=0, predicted_peak_bytes=70_000_000_000, budget_bytes=84_000_000_000
    )
    assert not sm120_wt_stream.should_enable_sm120_wt_streaming(
        "auto", need_ckpt=6, predicted_peak_bytes=80_000_000_000, budget_bytes=84_000_000_000
    )
    assert not sm120_wt_stream.should_enable_sm120_wt_streaming(
        "auto", need_ckpt=11, predicted_peak_bytes=81_000_000_000, budget_bytes=84_000_000_000
    )
    # auto: >= 12 ckpt (12, 24, 32 when checkpoint depth is high) activates streaming.
    assert sm120_wt_stream.should_enable_sm120_wt_streaming(
        "auto", need_ckpt=12, predicted_peak_bytes=82_000_000_000, budget_bytes=84_000_000_000
    )
    assert sm120_wt_stream.should_enable_sm120_wt_streaming(
        "auto", need_ckpt=32, predicted_peak_bytes=82_000_000_000, budget_bytes=84_000_000_000
    )
    # auto: custom HALO_MUSE_STREAM_WT_AUTO_MIN_CKPT override and invalid fallback.
    monkeypatch.setenv("HALO_MUSE_STREAM_WT_AUTO_MIN_CKPT", "4")
    assert halo_env.muse_stream_wt_auto_min_ckpt() == 4
    assert sm120_wt_stream.should_enable_sm120_wt_streaming(
        "auto", need_ckpt=6, predicted_peak_bytes=80_000_000_000, budget_bytes=84_000_000_000
    )
    monkeypatch.setenv("HALO_MUSE_STREAM_WT_AUTO_MIN_CKPT", "0")
    assert halo_env.muse_stream_wt_auto_min_ckpt() == 12
    monkeypatch.delenv("HALO_MUSE_STREAM_WT_AUTO_MIN_CKPT", raising=False)
    # auto: predicted peak exceeds budget -> activates streaming even at low ckpt.
    assert sm120_wt_stream.should_enable_sm120_wt_streaming(
        "auto", need_ckpt=0, predicted_peak_bytes=86_000_000_000, budget_bytes=84_000_000_000
    )
    # on / off overrides.
    assert sm120_wt_stream.should_enable_sm120_wt_streaming(
        "on", need_ckpt=0, predicted_peak_bytes=40_000_000_000, budget_bytes=84_000_000_000
    )
    assert not sm120_wt_stream.should_enable_sm120_wt_streaming(
        "off", need_ckpt=52, predicted_peak_bytes=95_000_000_000, budget_bytes=84_000_000_000
    )


def test_muse_30b_exact_vram_savings_math():
    """Verify exact Muse Glimmer 30B 52-layer NVFP4 W^T footprint (~14.06 GB -> ~540.6 MB slots -> ~13.51 GB saved)."""

    def _nvfp4_bwd_mat_bytes(out_features: int, in_features: int) -> int:
        # bwd_t is [in_features, out_features] quantized along out_features (block 16, K-align 64).
        rows, cols = in_features, out_features
        q_bytes = rows * (cols // 2)
        sf_bytes = ((rows + 127) // 128) * ((cols + 63) // 64) * 512
        pts_bytes = 4
        return q_bytes + sf_bytes + pts_bytes

    def _align256(x: int) -> int:
        return ((x + 255) // 256) * 256

    per_layer_raw = sum(_nvfp4_bwd_mat_bytes(n, k) for _, n, k in MUSE_30B_CACHED_SHAPES)
    per_layer_packed = 0
    for _, n, k in MUSE_30B_CACHED_SHAPES:
        rows, cols = k, n
        per_layer_packed = _align256(per_layer_packed) + rows * (cols // 2)
        per_layer_packed = _align256(per_layer_packed) + ((rows + 127) // 128) * ((cols + 63) // 64) * 512
        per_layer_packed = _align256(per_layer_packed) + 4
    per_layer_packed = _align256(per_layer_packed)

    total_52_raw = MUSE_30B_NUM_LAYERS * per_layer_raw
    two_slots = 2 * per_layer_packed
    net_saved = total_52_raw - two_slots

    assert 14.00e9 < total_52_raw < 14.10e9, f"expected ~14.06 GB, got {total_52_raw / 1e9:.4f} GB"
    assert 535e6 < two_slots < 545e6, f"expected ~540.6 MB, got {two_slots / 1e6:.2f} MB"
    assert 13.45e9 < net_saved < 13.55e9, f"expected ~13.51 GB net saved, got {net_saved / 1e9:.4f} GB"


def test_bit_exact_wt_bytes_alignment_and_lossless_restore():
    """Packed two-slot streamer preserves bit-exact NVFP4 + MXFP8 qdata, blocked scales, and pts with 256 B alignment."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model = _SyntheticStreamModel(num_layers=6, hidden=128, inter=128)
        expected_bwd = _populate_ref_sm120_cache(model, mixed_formats=True)

        est_saved = sm120_dense_lowp.estimate_sm120_wt_pcie_savings_bytes(model, allow_cpu=True)
        assert est_saved > 0

        saved = sm120_dense_lowp.activate_sm120_wt_pcie_streaming(model, allow_cpu=True)
        assert saved == est_saved
        assert sm120_wt_stream.is_sm120_wt_streaming_active(model)

        streamer = sm120_wt_stream.find_sm120_wt_streamer(model)
        assert streamer is not None
        assert streamer.num_layers == 6
        assert streamer.num_weights == 12
        ptrs_before = streamer.gpu_slot_data_ptrs

        # Resident bwd_t must be freed from _dense_weight_cache while fwd stays intact.
        for layer in model.model.layers:
            for lin in (layer.p1, layer.p2):
                _, entry = sm120_dense_lowp._dense_weight_cache[id(lin.weight)]
                assert entry is not None and entry.fwd is not None and entry.bwd_t is None

        # Resolve every layer in reverse order 5 -> 0 and assert bit-exact equality & 256-byte offset alignment.
        for layer_idx in range(5, -1, -1):
            streamer.on_layer_backward_enter(layer_idx)
            layer = model.model.layers[layer_idx]
            for lin in (layer.p1, layer.p2):
                wid = id(lin.weight)
                expected = expected_bwd[wid]
                got = sm120_wt_stream.resolve_streamed_sm120_bwd_t(lin.weight, torch.device("cpu"))
                assert got is not None
                assert got.quant_format == expected.quant_format
                assert got.qdata.shape == expected.qdata.shape and got.qdata.dtype == expected.qdata.dtype
                assert got.scale.shape == expected.scale.shape and got.scale.dtype == expected.scale.dtype
                assert torch.equal(
                    got.qdata.reshape(-1).view(torch.uint8), expected.qdata.reshape(-1).view(torch.uint8)
                )
                assert torch.equal(
                    got.scale.reshape(-1).view(torch.uint8), expected.scale.reshape(-1).view(torch.uint8)
                )
                # 256-byte aligned byte offsets inside the static slot buffer.
                slot_base = streamer.gpu_slot_data_ptrs[layer_idx & 1]
                assert (got.qdata.data_ptr() - slot_base) % 256 == 0
                assert (got.scale.data_ptr() - slot_base) % 256 == 0
                if expected.per_tensor_scale is not None:
                    assert got.per_tensor_scale is not None
                    assert (got.per_tensor_scale.data_ptr() - slot_base) % 256 == 0
                    assert torch.equal(
                        got.per_tensor_scale.view(torch.uint8), expected.per_tensor_scale.view(torch.uint8)
                    )
                else:
                    assert got.per_tensor_scale is None

        assert streamer.gpu_slot_data_ptrs == ptrs_before

        # Lossless deactivation restores exact bwd_t bytes back into _dense_weight_cache.
        assert sm120_dense_lowp.deactivate_sm120_wt_pcie_streaming(model, restore_to_gpu=True)
        assert not sm120_wt_stream.is_sm120_wt_streaming_active(model)
        for wid, expected in expected_bwd.items():
            _, entry = sm120_dense_lowp._dense_weight_cache[wid]
            assert entry is not None and entry.bwd_t is not None
            assert torch.equal(
                entry.bwd_t.qdata.reshape(-1).view(torch.uint8), expected.qdata.reshape(-1).view(torch.uint8)
            )
            assert torch.equal(
                entry.bwd_t.scale.reshape(-1).view(torch.uint8), expected.scale.reshape(-1).view(torch.uint8)
            )
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


@pytest.mark.parametrize("ckpt_mode", ["none", "mixed", "full"])
def test_52_layer_reverse_order_race_freedom_and_checkpoint_recompute(ckpt_mode: str):
    """52-layer backward (51 -> 0) verifies bit-exact gradients and strict zero-race event ordering across
    uncheckpointed, mixed selective checkpointed, and full 52/52 checkpointed recompute passes."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model_ref = _SyntheticStreamModel(num_layers=52, hidden=128, inter=128)
        model_stream = copy.deepcopy(model_ref)

        for model in (model_ref, model_stream):
            for idx, layer in enumerate(model.model.layers):
                should_ckpt = (ckpt_mode == "full") or (ckpt_mode == "mixed" and idx % 2 == 0)
                layer.gradient_checkpointing = should_ckpt
                if should_ckpt:
                    layer._gradient_checkpointing_func = lambda fn, *a, **kw: torch_checkpoint.checkpoint(
                        fn, *a, use_reentrant=False, **kw
                    )

        _populate_ref_sm120_cache(model_ref, bwd_fmt="nvfp4")
        _populate_ref_sm120_cache(model_stream, bwd_fmt="nvfp4")

        saved = sm120_dense_lowp.activate_sm120_wt_pcie_streaming(model_stream, allow_cpu=True)
        assert saved > 0
        streamer = sm120_wt_stream.find_sm120_wt_streamer(model_stream)
        assert streamer is not None
        assert streamer.num_layers == 52

        x1 = torch.randn(1, 4, 128, dtype=torch.bfloat16)
        x2 = torch.randn(1, 4, 128, dtype=torch.bfloat16)

        # Run TWO consecutive training steps to verify clean cross-step reset & static slot reuse.
        for step_x in (x1, x2):
            model_ref.zero_grad(set_to_none=True)
            model_stream.zero_grad(set_to_none=True)
            trace = streamer.enable_trace(clear=True)

            out_ref = model_ref(step_x)
            out_ref.float().pow(2).mean().backward()

            out_stream = model_stream(step_x)
            out_stream.float().pow(2).mean().backward()

            assert torch.equal(out_stream, out_ref), "forward outputs drifted"
            for (name, p_ref), (_, p_str) in zip(
                model_ref.named_parameters(), model_stream.named_parameters(), strict=True
            ):
                if p_ref.requires_grad:
                    assert p_ref.grad is not None and p_str.grad is not None
                    assert torch.equal(p_str.grad, p_ref.grad), f"bit-exact grad mismatch on {name}"

            _assert_race_free_trace(trace, expected_layers_desc=list(range(51, -1, -1)))
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_frozen_prefix_stops_prefetch_with_zero_unjoined_ops():
    """When prefix layers 0..2 are frozen (backward stops at layer 3), layer 3 must NOT prefetch layer 2, leaving
    zero unjoined copy_stream operations at the end of backward (required for CUDA Graph capture)."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model = _SyntheticStreamModel(num_layers=8, hidden=128, inter=128, frozen_prefix_layers=3)
        _populate_ref_sm120_cache(model, bwd_fmt="nvfp4")
        saved = sm120_dense_lowp.activate_sm120_wt_pcie_streaming(model, allow_cpu=True)
        assert saved > 0

        streamer = sm120_wt_stream.find_sm120_wt_streamer(model)
        assert streamer is not None
        trace = streamer.enable_trace(clear=True)

        x = torch.randn(1, 4, 128, dtype=torch.bfloat16, requires_grad=False)
        model(x).float().pow(2).mean().backward()

        _assert_race_free_trace(trace, expected_layers_desc=[7, 6, 5, 4, 3])
        assert not any(layer_idx < 3 for op, layer_idx, _ in trace if op == "copy_h2d")
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_real_tiny_muse_glimmer_chunked_ce_bit_exact_streaming_parity():
    """Real tiny MuseGlimmerForConditionalGeneration + chunked CE triggers prefetch via _ChunkedMuseLoss.backward
    and produces bit-identical forward loss and backward gradients vs resident W^T."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        cfg = MuseGlimmerConfig(
            text_config={
                **TINY_MUSE_GLIMMER_TEXT_CONFIG,
                "num_hidden_layers": 4,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
            },
            vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
            **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
        )
        cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
        torch.manual_seed(7)
        base = MuseGlimmerForConditionalGeneration(cfg).to(torch.bfloat16)
        install_muse_chunked_loss(base)
        lora_cfg = LoraConfig(
            r=4, lora_alpha=8, target_modules=["q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        peft_model = get_peft_model(base, lora_cfg)
        with torch.no_grad():
            for name, p in peft_model.named_parameters():
                if "lora_B" in name:
                    p.fill_(0.05)

        _populate_ref_sm120_cache(peft_model, bwd_fmt="nvfp4")
        saved = sm120_dense_lowp.activate_sm120_wt_pcie_streaming(peft_model, allow_cpu=True)
        assert saved > 0

        # Wrapper-agnostic lookup: PEFT wrapper and unwrapped base model resolve the exact same streamer.
        assert sm120_wt_stream.is_sm120_wt_streaming_active(peft_model)
        assert sm120_wt_stream.is_sm120_wt_streaming_active(peft_model.base_model.model)
        streamer = sm120_wt_stream.find_sm120_wt_streamer(peft_model)
        assert streamer is not None
        trace = streamer.enable_trace(clear=True)

        input_ids = torch.randint(0, cfg.text_config.vocab_size, (1, 16))
        labels = input_ids.clone()
        out = peft_model(input_ids=input_ids, labels=labels, use_cache=False)
        out.loss.backward()

        # Verify _ChunkedMuseLoss.backward kicked off layer 3 H2D before layer 3 backward entered, and all 4 layers ran.
        assert trace[0] == ("fork", -1, -1)
        assert trace[1] == ("copy_h2d", 3, 1)
        wait_layers = [layer_idx for op, layer_idx, _ in trace if op == "wait_ready"]
        assert wait_layers == [3, 2, 1, 0]
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_pin_memory_failure_graceful_fallback(caplog):
    """When pin_memory() raises RuntimeError/MemoryError on a low-RAM host, activation cleanly returns 0 and leaves
    all cached GPU bwd_t tensors untouched."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128)
        expected_bwd = _populate_ref_sm120_cache(model, bwd_fmt="nvfp4")

        orig_empty = torch.empty

        def _failing_pin_empty(*args, **kwargs):
            if kwargs.get("pin_memory"):
                raise RuntimeError("CUDA pin_memory exhausted on low-RAM host")
            return orig_empty(*args, **kwargs)

        with (
            patch.object(sm120_wt_stream.torch, "empty", side_effect=_failing_pin_empty),
            caplog.at_level("WARNING", logger="halo.kernels.sm120_wt_stream"),
        ):
            # Force use_pinned=True path directly via build_sm120_wt_streamer to test pin_memory failure on CPU hosts.
            resolved = sm120_wt_stream.resolve_text_decoder_backbone_and_layers(model)
            assert resolved is not None
            backbone, layers = resolved
            collected = sm120_dense_lowp._collect_streamable_layer_bwd_entries(model, allow_cpu=True)
            assert collected is not None
            _, _, layer_entries, dev = collected
            streamer, net_saved = sm120_wt_stream.build_sm120_wt_streamer(
                model,
                layer_cached_entries=layer_entries,
                backbone=backbone,
                layer_modules=layers,
                device=dev,
                use_pinned=True,
            )

        assert streamer is None and net_saved == 0
        assert not sm120_wt_stream.is_sm120_wt_streaming_active(model)
        assert any("pinned host allocation failed" in rec.message for rec in caplog.records)
        # All original bwd_t entries must remain intact.
        for wid, expected in expected_bwd.items():
            _, entry = sm120_dense_lowp._dense_weight_cache[wid]
            assert entry is not None and entry.bwd_t is expected
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_planner_auto_mode_relaxes_high_ckpt_and_skips_low_ckpt(monkeypatch, tmp_path):
    """Planner integration: low-checkpoint run (0/52 ckpt) leaves W^T resident; high-checkpoint run (28/52 ckpt)
    activates PCIe streaming, frees 13.5 GB, and collapses checkpointing straight to 0/52; HALO_MUSE_STREAM_WT_PCIE=0
    disables it."""
    gb = 1_000_000_000
    total_device = 96 * gb
    saved_13_5gb = int(13.51 * gb)
    num_layers = 52
    layer_act = int(0.45 * gb)  # 52 * 0.45 GB = 23.4 GB activation set

    def _run_plan(mode_env: str, base_peak_gb: float):
        monkeypatch.setenv("HALO_MUSE_STREAM_WT_PCIE", mode_env)
        monkeypatch.setenv("HALO_COAT_ACTCOMP", "off")
        monkeypatch.setenv("HALO_GRADIENT_CHECKPOINTING_STEP3_REFINE", "0")
        model = _SyntheticStreamModel(num_layers=num_layers, hidden=128, inter=128)
        for layer in model.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)
        ctx = PlanContext(
            num_layers=num_layers,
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
            fingerprint={"test": True},
            layer_passes=(1,) * num_layers,
            max_tokens_per_micro_batch=8192,
            attn_implementation="sdpa",
            preserve_rng_state=True,
            world_size=1,
        )
        reader = MemoryReader(
            allocated=lambda: int(base_peak_gb * gb),
            peak=lambda: int(base_peak_gb * gb),
            reserved_peak=lambda: int((base_peak_gb + 1.5) * gb),
            reset_peak=lambda: None,
            non_torch=lambda: int(1.0 * gb),
        )
        cb = GradientCheckpointingPlanCallback(ctx, total_device_bytes=total_device, reader=reader)
        world = StepMemory(
            peak=int(base_peak_gb * gb),
            head_phase_peak=int(base_peak_gb * gb),
            backward_peak=int(base_peak_gb * gb),
            layer_recompute_bytes=layer_act,
            layer_input_bytes=int(0.05 * gb),
            reserved_peak=int((base_peak_gb + 1.5) * gb),
            non_torch_bytes=int(1.0 * gb),
        )
        probe = SimpleNamespace(measured_tokens=8192, static_bytes=int(44 * gb))
        args = SimpleNamespace(output_dir=str(tmp_path / f"{mode_env}_{base_peak_gb}"))
        state = SimpleNamespace(global_step=2)

        calls = [0]

        def _fake_activate(_m):
            calls[0] += 1
            return saved_13_5gb

        with (
            patch(
                "halo.callbacks.gradient_checkpointing_plan.activate_sm120_wt_pcie_streaming",
                side_effect=_fake_activate,
            ),
            patch("halo.callbacks.gradient_checkpointing_plan.is_sm120_wt_streaming_active", return_value=False),
            patch("halo.callbacks.gradient_checkpointing_plan.save_gradient_checkpointing_plan"),
        ):
            cb._apply_invocation_step_plan(args, state, model, world, probe)
        assert cb.invocation_plan is not None
        return cb.invocation_plan.checkpointed_invocations, calls[0], cb._step2_effective_step

    # 1. Low-checkpoint run (58 GB base + 20.8 GB unckpt = 78.8 GB <= ~83.5 GB budget): 0/52 ckpt -> auto stays off!
    ckpt_light, calls_light, _ = _run_plan("auto", base_peak_gb=58.0)
    assert ckpt_light == 0 and calls_light == 0

    # 2. High-checkpoint run (72 GB base -> >=12/52 ckpt resident): auto activates streaming, frees 13.51 GB -> 0/52!
    ckpt_heavy_off, calls_off, _ = _run_plan("off", base_peak_gb=72.0)
    assert ckpt_heavy_off >= 12 and calls_off == 0

    ckpt_heavy_auto, calls_auto, eff_step = _run_plan("auto", base_peak_gb=72.0)
    assert calls_auto == 1
    assert ckpt_heavy_auto == 0, f"expected 0/52 ckpt after freeing 13.51 GB, got {ckpt_heavy_auto}/52"
    assert eff_step is not None and eff_step.peak == int(72.0 * gb) - saved_13_5gb

    # 3. Direct helper math check: adjust_step_memory_for_freed_static_bytes preserves reserve_gap for single-GPU budget.
    step_in = StepMemory(
        peak=72 * gb,
        head_phase_peak=70 * gb,
        backward_peak=71 * gb,
        layer_recompute_bytes=layer_act,
        layer_input_bytes=0,
        reserved_peak=75 * gb,
        non_torch_bytes=1 * gb,
    )
    step_adj = adjust_step_memory_for_freed_static_bytes(step_in, saved_13_5gb)
    assert step_adj.reserved_peak - step_adj.peak == step_in.reserved_peak - step_in.peak
    assert plan_budget_bytes(step_adj, total_device, 1, packed_rows=False, world_size=1) == plan_budget_bytes(
        step_in, total_device, 1, packed_rows=False, world_size=1
    )
    inv_before = resolve_invocation_plan(
        step_in, (1,) * 52, plan_budget_bytes(step_in, total_device, 1, packed_rows=False, world_size=1)
    )
    inv_after = resolve_invocation_plan(
        step_adj, (1,) * 52, plan_budget_bytes(step_adj, total_device, 1, packed_rows=False, world_size=1)
    )
    assert inv_before.checkpointed_invocations >= 12 and inv_after.checkpointed_invocations == 0


def test_cuda_graph_runner_invalidates_on_wt_stream_toggle_and_pre_capture_flush_sync():
    """CudaGraphSftRunner invalidates a cached graph if W^T streaming toggles, and _try_capture flushes current_stream
    + empty_cache() before allocating capture_stream (pre-capture cache flush)."""
    model = _SyntheticStreamModel(num_layers=2, hidden=128, inter=128)
    trainer = SimpleNamespace(
        model=model,
        args=SimpleNamespace(gradient_accumulation_steps=1, max_grad_norm=0.0),
        optimizer=None,
        accelerator=SimpleNamespace(sync_gradients=True),
        callback_handler=SimpleNamespace(callbacks=[]),
        current_gradient_accumulation_steps=1,
        loss_is_scaled_for_ga=True,
    )
    runner = CudaGraphSftRunner(trainer, warmup_steps=0)
    key = GraphShapeKey(
        batch_size=1,
        seq_len=8,
        has_mask=False,
        has_shift_labels=False,
        has_num_items=False,
        num_items_dtype=None,
        loss_is_scaled_for_ga=True,
    )
    dummy_entry = _CapturedGraph(
        key=key,
        pool=None,
        fwd_graph=SimpleNamespace(replay=lambda: None),
        bwd_graph=SimpleNamespace(replay=lambda: None),
        static_inputs={
            "input_ids": torch.zeros((1, 8), dtype=torch.long),
            "labels": torch.zeros((1, 8), dtype=torch.long),
        },
        static_num_items=None,
        static_loss_scale=torch.ones(()),
        static_ga_divisor=torch.ones(()),
        cached_ga_steps=1,
        checkpoint_signature=runner._fast_checkpointing_signature(model),
        static_loss=torch.zeros(()),
        static_metrics=_StaticLossMetrics(),
        grad_params=[],
        grad_buffers=[],
        coat_active=False,
        wt_stream_active=False,
    )
    runner._graphs[key] = dummy_entry
    inputs = {
        "input_ids": torch.zeros((1, 8), dtype=torch.long),
        "labels": torch.zeros((1, 8), dtype=torch.long),
    }

    # Toggle wt_stream_active True -> cached entry with wt_stream_active=False must be invalidated,
    # and _try_capture must keep its legacy signature (no wt_stream_active kwarg passed).
    eager_called = [0]
    legacy_capture_calls = [0]

    def _legacy_try_capture(key, m, inps, *, trainable, num_items_in_batch, drop_mask, coat_active=False):
        del key, m, inps, trainable, num_items_in_batch, drop_mask, coat_active
        legacy_capture_calls[0] += 1
        return None

    with (
        patch("halo.trainers.cuda_graph_runner.is_sm120_wt_streaming_active", return_value=True),
        patch("halo.trainers.cuda_graph_runner.is_coat_actcomp_active", return_value=False),
        patch.object(runner, "_try_capture", side_effect=_legacy_try_capture),
    ):
        runner.step(
            model,
            inputs,
            num_items_in_batch=None,
            eager_step=lambda: (eager_called.__setitem__(0, eager_called[0] + 1) or torch.zeros(())),
        )
    assert key not in runner._graphs and eager_called[0] == 1 and legacy_capture_calls[0] == 1

    # Verify _try_capture source drains current_stream and calls empty_cache() BEFORE creating capture_stream.
    src = inspect.getsource(CudaGraphSftRunner._try_capture)
    idx_sync = src.index("current_stream(device).synchronize()")
    idx_empty = src.index("torch.cuda.empty_cache()", idx_sync)
    idx_stream = src.index("capture_stream = torch.cuda.Stream(device=device)")
    assert idx_sync < idx_empty < idx_stream


def test_weight_eviction_and_rekey_invalidate_or_update_streamer():
    """Evicting a weight from _dense_weight_cache or rekeying after BF16 offload keeps streamer fingerprints exact."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128)
        _populate_ref_sm120_cache(model, bwd_fmt="nvfp4")
        assert sm120_dense_lowp.activate_sm120_wt_pcie_streaming(model, allow_cpu=True) > 0

        w0 = model.model.layers[0].p1.weight
        w1 = model.model.layers[1].p1.weight

        # Wrong fingerprint must refuse to serve stale pinned bytes.
        assert (
            sm120_wt_stream.resolve_streamed_sm120_bwd_t(w0, torch.device("cpu"), expected_fingerprint=("stale",))
            is None
        )

        # Rekey updates streamer fingerprint cleanly.
        new_fp = ("rekeyed", id(w0))
        sm120_wt_stream.rekey_streamed_sm120_weight(id(w0), new_fp)
        assert (
            sm120_wt_stream.resolve_streamed_sm120_bwd_t(w0, torch.device("cpu"), expected_fingerprint=new_fp)
            is not None
        )

        # Single-weight cache clear invalidates only that weight.
        sm120_dense_lowp.clear_sm120_dense_weight_cache(w1)
        assert sm120_wt_stream.resolve_streamed_sm120_bwd_t(w1, torch.device("cpu")) is None
        assert (
            sm120_wt_stream.resolve_streamed_sm120_bwd_t(w0, torch.device("cpu"), expected_fingerprint=new_fp)
            is not None
        )
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_sm120_dense_linear_bwd_dx_dispatches_streamed_bwd_t_bit_exact():
    """End-to-end dispatch through sm120_dense_linear_bwd_dx when cached.bwd_t is None resolves the streamed two-slot
    pack and produces bit-identical output vs resident cached.bwd_t."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model_res = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128)
        model_str = copy.deepcopy(model_res)
        _populate_ref_sm120_cache(model_res, bwd_fmt="nvfp4")
        _populate_ref_sm120_cache(model_str, bwd_fmt="nvfp4")
        assert sm120_dense_lowp.activate_sm120_wt_pcie_streaming(model_str, allow_cpu=True) > 0

        def _fake_quant(x_2d: torch.Tensor, fmt: str, **_kw):
            if fmt == "nvfp4":
                q, sf, pts = sm120_dense_lowp.quantize_nvfp4_blocked_ref(x_2d, use_sr=False, use_four_six=False)
                return sm120_wt_stream.QuantizedMatrix(qdata=q, scale=sf, quant_format="nvfp4", per_tensor_scale=pts)
            q, sf = sm120_dense_lowp.quantize_mxfp8_blocked_ref(x_2d)
            return sm120_wt_stream.QuantizedMatrix(qdata=q, scale=sf.view(torch.float8_e8m0fnu), quant_format="mxfp8")

        def _fake_quack(a_q, b_q, *, out_dtype, bias=None):
            if a_q.quant_format == "nvfp4":
                a_f = sm120_dense_lowp.dequantize_nvfp4_blocked_ref(a_q.qdata, a_q.scale, a_q.per_tensor_scale)
                b_f = sm120_dense_lowp.dequantize_nvfp4_blocked_ref(b_q.qdata, b_q.scale, b_q.per_tensor_scale)
            else:
                a_f = sm120_dense_lowp.dequantize_mxfp8_blocked_ref(a_q.qdata, a_q.scale)
                b_f = sm120_dense_lowp.dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale)
            out = torch.mm(a_f, b_f.t())
            if bias is not None:
                out = out + bias.float()
            return out.to(out_dtype)

        g_in = torch.randn(16, 128, dtype=torch.bfloat16)
        with (
            patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp", return_value=True),
            patch.object(sm120_dense_lowp, "sm120_dense_lowp_bwd_sr", return_value=False),
            patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_fake_quant),
            patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", side_effect=_fake_quack),
        ):
            for idx in range(3, -1, -1):
                w_res = model_res.model.layers[idx].p1.weight
                w_str = model_str.model.layers[idx].p1.weight
                dx_res = sm120_dense_lowp.sm120_dense_linear_bwd_dx(g_in, w_res)
                dx_str = sm120_dense_lowp.sm120_dense_linear_bwd_dx(g_in, w_str)
                assert torch.equal(dx_str, dx_res), f"layer {idx} sm120_dense_linear_bwd_dx mismatch"
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_planner_skips_wt_streaming_on_multirank_without_collective(monkeypatch):
    """Multi-rank planning (world_size > 1) never activates W^T streaming and never invokes a collective."""
    monkeypatch.setenv("HALO_MUSE_STREAM_WT_PCIE", "auto")
    model = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128)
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
        layer_passes=(1,) * 4,
        world_size=2,
    )
    cb = GradientCheckpointingPlanCallback(ctx, total_device_bytes=96_000_000_000)

    def _forbid(*_a, **_kw):
        raise AssertionError("multi-rank auto-plan must neither call rank_min nor activate W^T streaming")

    with (
        patch("halo.callbacks.gradient_checkpointing_plan.rank_min", side_effect=_forbid),
        patch("halo.callbacks.gradient_checkpointing_plan.activate_sm120_wt_pcie_streaming", side_effect=_forbid),
    ):
        assert cb._maybe_activate_wt_pcie_streaming(model, need_ckpt=4, predicted_peak_bytes=90, budget_bytes=80) == 0


def test_build_streamer_releases_final_layer_bwd_t_before_slot_alloc():
    """build_sm120_wt_streamer drops its loop reference to the final layer's bwd_t packs before slot allocation."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128)
        _populate_ref_sm120_cache(model, bwd_fmt="nvfp4")
        collected = sm120_dense_lowp._collect_streamable_layer_bwd_entries(model, allow_cpu=True)
        assert collected is not None
        backbone, layers, layer_entries, dev = collected
        streamed_wids = [id(weight) for _, entries in layer_entries for weight, _, _ in entries]
        last_mat = layer_entries[-1][1][-1][2]
        last_qdata_ref = weakref.ref(last_mat.qdata)
        del last_mat
        del collected

        observed_freed = [False]

        def _release_and_check() -> None:
            for wid in streamed_wids:
                rec = sm120_dense_lowp._dense_weight_cache[wid]
                sm120_dense_lowp._dense_weight_cache[wid] = (
                    rec[0],
                    sm120_dense_lowp._CachedDenseWeight(fingerprint=rec[0], fwd=rec[1].fwd, bwd_t=None),
                )
            rec = None
            layer_entries.clear()
            gc.collect()
            observed_freed[0] = last_qdata_ref() is None

        streamer, net_saved = sm120_wt_stream.build_sm120_wt_streamer(
            model,
            layer_cached_entries=layer_entries,
            backbone=backbone,
            layer_modules=layers,
            device=dev,
            use_pinned=False,
            on_packed_before_slot_alloc=_release_and_check,
        )
        assert streamer is not None and net_saved > 0
        assert observed_freed[0], "final layer bwd_t qdata was still referenced before slot allocation"
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_join_sm120_wt_copy_streams_joins_unwaited_slot_and_skips_clean_pass():
    """join_sm120_wt_copy_streams emits an explicit join when an in-flight prefetch was left unwaited, and is a
    zero-op no-op when layer 0 already joined copy_stream."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128)
        _populate_ref_sm120_cache(model, bwd_fmt="nvfp4")
        assert sm120_dense_lowp.activate_sm120_wt_pcie_streaming(model, allow_cpu=True) > 0
        streamer = sm120_wt_stream.find_sm120_wt_streamer(model)
        assert streamer is not None
        trace = streamer.enable_trace(clear=True)

        # Simulate an early-aborted backward that prefetched layer 3 without waiting on it.
        streamer.on_backward_start()
        assert sm120_wt_stream.join_sm120_wt_copy_streams(torch.device("cpu")) == 1
        assert trace[-1] == ("join_copy_stream", -1, -1)
        # Calling again once joined is a zero-op no-op.
        assert sm120_wt_stream.join_sm120_wt_copy_streams(torch.device("cpu")) == 0
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_step3_post_offload_reserve_gap_relaxes_safely_and_preserves_veto():
    """Verify Step-3 relaxation with post-offload reserve gap while preserving real safety veto:
    default baseline_reserve_gap=0 preserves the strict veto; passing the post-offload baseline gap relaxes 23/52 down
    safely inside safe_reserved while still vetoing new fragmentation (>2 GiB above baseline) or ceiling breaches."""
    gb = 1_000_000_000
    total_vram = int(102.6 * gb)
    non_torch = int(1.44 * gb)
    wt_saved = int(13.51 * gb)
    step2_raw = StepMemory(
        peak=int(56.86 * gb),
        head_phase_peak=int(56.86 * gb),
        backward_peak=int(56.86 * gb),
        layer_recompute_bytes=int(1.666 * gb),
        layer_input_bytes=int(0.107 * gb),
        reserved_peak=int(58.49 * gb),
        non_torch_bytes=non_torch,
    )
    step2_adj = adjust_step_memory_for_freed_static_bytes(step2_raw, wt_saved)
    budget = plan_budget_bytes(step2_adj, total_vram, ep_group_size=1, packed_rows=False, world_size=1)
    step2_plan = resolve_invocation_plan(step2_adj, (1,) * 52, budget)
    assert step2_plan.checkpointed_invocations == 21

    step3_alloc = int(72.45 * gb)
    step3_reserved = int(76.19 * gb)  # 3.74 GB gap vs 5.74 GB inherited post-offload baseline gap
    inherited_gap = int(5.74 * gb)

    # 1. Default baseline_reserve_gap_bytes=0 preserves strict veto contract.
    vetoed_default = resolve_step3_refinement(
        step2_adj,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_reserved,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
    )
    assert vetoed_default.action == "veto" and vetoed_default.plan.checkpointed_invocations == 21

    # 2. With inherited post-offload reserve gap, relaxes safely while reserving the full 3.74 GB measured gap.
    relaxed_b1 = resolve_step3_refinement(
        step2_adj,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_reserved,
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        baseline_reserve_gap_bytes=inherited_gap,
    )
    assert relaxed_b1.action == "relax"
    assert relaxed_b1.plan.checkpointed_invocations <= 12
    assert relaxed_b1.plan.predicted_peak_bytes + (step3_reserved - step3_alloc) <= safe_reserved_ceiling_bytes(
        total_vram, non_torch, ep_group_size=1, packed_rows=False, world_size=1
    )

    # 3. With clean disjoint bwd_alloc_stream gap (0.65 GB when no offload occurred), relaxes even further to <=10/52.
    relaxed_clean = resolve_step3_refinement(
        step2_adj,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_alloc + int(0.65 * gb),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        baseline_reserve_gap_bytes=int(0.8 * gb),
    )
    assert relaxed_clean.action == "relax"
    assert relaxed_clean.plan.checkpointed_invocations <= 10

    # 4. New fragmentation (>2 GiB above inherited baseline) or safe_reserved breach still vetoes cleanly.
    vetoed_new_frag = resolve_step3_refinement(
        step2_adj,
        step2_plan,
        step3_allocated_peak=step3_alloc,
        step3_reserved_peak=step3_alloc + inherited_gap + int(2.5 * gb),
        total_device_bytes=total_vram,
        non_torch_bytes=non_torch,
        packed_rows=False,
        world_size=1,
        coat_active=True,
        baseline_reserve_gap_bytes=inherited_gap,
    )
    assert vetoed_new_frag.action == "veto"


def test_host_mem_available_parser_proc_meminfo_and_cgroup_v2(tmp_path, monkeypatch):
    """find_host_mem_available_bytes parses /proc/meminfo MemAvailable and bounds it by any finite cgroup v2 cap."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       65536000 kB\nMemFree:        10000000 kB\nMemAvailable:   25000000 kB\n")
    cg_dir = tmp_path / "cgroup_unbounded"
    cg_dir.mkdir()
    (cg_dir / "memory.max").write_text("max\n")
    (cg_dir / "memory.current").write_text("10000000000\n")

    avail = sm120_wt_stream.find_host_mem_available_bytes(meminfo_path=str(meminfo), cgroup_v2_dir=str(cg_dir))
    assert avail == 25_000_000 * 1024

    # Finite cgroup v2 cap tighter than /proc/meminfo wins (accounting for reclaimable inactive_file).
    cg_tight = tmp_path / "cgroup_tight"
    cg_tight.mkdir()
    (cg_tight / "memory.max").write_text(f"{32 * 1024**3}\n")
    (cg_tight / "memory.current").write_text(f"{20 * 1024**3}\n")
    (cg_tight / "memory.stat").write_text("anon 18000000000\ninactive_file 1073741824\n")
    avail_cg = sm120_wt_stream.find_host_mem_available_bytes(
        meminfo_path=str(meminfo),
        cgroup_v2_dir=str(cg_tight),
        cgroup_v1_dir=str(tmp_path / "missing_v1"),
        proc_cgroup_path=str(tmp_path / "missing_proc_cgroup"),
    )
    assert avail_cg == 13 * 1024**3

    # Nested /proc/self/cgroup v2 ancestor walk: root=max, parent=18 GiB avail, leaf=max -> picks 18 GiB.
    v2_root = tmp_path / "v2_root"
    v2_pod = v2_root / "kubepods.slice" / "pod1"
    v2_leaf = v2_pod / "container1"
    v2_leaf.mkdir(parents=True)
    (v2_root / "memory.max").write_text("max\n")
    (v2_root / "kubepods.slice" / "memory.max").write_text(f"{64 * 1024**3}\n")
    (v2_root / "kubepods.slice" / "memory.current").write_text(f"{10 * 1024**3}\n")
    (v2_pod / "memory.max").write_text(f"{24 * 1024**3}\n")
    (v2_pod / "memory.current").write_text(f"{6 * 1024**3}\n")
    (v2_leaf / "memory.max").write_text("max\n")
    proc_cg_v2 = tmp_path / "proc_cgroup_v2"
    proc_cg_v2.write_text("0::/kubepods.slice/pod1/container1\n")
    avail_v2_nested = sm120_wt_stream.find_host_mem_available_bytes(
        meminfo_path=str(meminfo),
        cgroup_v2_dir=str(v2_root),
        cgroup_v1_dir=str(tmp_path / "missing_v1"),
        proc_cgroup_path=str(proc_cg_v2),
    )
    assert avail_v2_nested == 18 * 1024**3

    # Nested /proc/self/cgroup v1 fallback: root unbounded, leaf finite cap + total_inactive_file -> picks leaf cap.
    v1_root = tmp_path / "v1_root"
    v1_leaf = v1_root / "docker" / "abc123"
    v1_leaf.mkdir(parents=True)
    (v1_root / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    (v1_root / "memory.usage_in_bytes").write_text("1000000000\n")
    (v1_leaf / "memory.limit_in_bytes").write_text(f"{20 * 1024**3}\n")
    (v1_leaf / "memory.usage_in_bytes").write_text(f"{9 * 1024**3}\n")
    (v1_leaf / "memory.stat").write_text(f"total_inactive_file {1 * 1024**3}\ninactive_file 0\n")
    proc_cg_v1 = tmp_path / "proc_cgroup_v1"
    proc_cg_v1.write_text("8:memory:/docker/abc123\n")
    avail_v1_nested = sm120_wt_stream.find_host_mem_available_bytes(
        meminfo_path=str(meminfo),
        cgroup_v2_dir=str(tmp_path / "missing_v2"),
        cgroup_v1_dir=str(v1_root),
        proc_cgroup_path=str(proc_cg_v1),
    )
    assert avail_v1_nested == 12 * 1024**3

    # Missing files return None cleanly (e.g. non-Linux host).
    assert (
        sm120_wt_stream.find_host_mem_available_bytes(
            meminfo_path=str(tmp_path / "missing_meminfo"),
            cgroup_v2_dir=str(tmp_path / "missing_cgroup"),
            cgroup_v1_dir=str(tmp_path / "missing_v1"),
            proc_cgroup_path=str(tmp_path / "missing_proc_cgroup"),
        )
        is None
    )

    # Env knob parsing: default 12.0 GB, custom float, 0 disables, negative warns and falls back to 12.0.
    monkeypatch.delenv("HALO_MUSE_STREAM_WT_MIN_HOST_FREE_GB", raising=False)
    assert halo_env.muse_stream_wt_min_host_free_gb() == 12.0
    monkeypatch.setenv("HALO_MUSE_STREAM_WT_MIN_HOST_FREE_GB", "8.5")
    assert halo_env.muse_stream_wt_min_host_free_gb() == 8.5
    monkeypatch.setenv("HALO_MUSE_STREAM_WT_MIN_HOST_FREE_GB", "0")
    assert halo_env.muse_stream_wt_min_host_free_gb() == 0.0
    monkeypatch.setenv("HALO_MUSE_STREAM_WT_MIN_HOST_FREE_GB", "-2")
    assert halo_env.muse_stream_wt_min_host_free_gb() == 12.0


def test_build_streamer_mem_available_guard_skips_before_pin_and_copies_directly_without_double_copy(
    monkeypatch, caplog
):
    """When host MemAvailable < required_pinned_bytes + margin, build_sm120_wt_streamer skips before pinning a single
    byte and preserves resident GPU W^T; when allowed, it packs layer-by-layer straight into one host_blob per layer."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    monkeypatch.delenv("HALO_MUSE_STREAM_WT_MIN_HOST_FREE_GB", raising=False)
    try:
        model = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128)
        _populate_ref_sm120_cache(model, bwd_fmt="nvfp4")
        collected = sm120_dense_lowp._collect_streamable_layer_bwd_entries(model, allow_cpu=True)
        assert collected is not None
        backbone, layers, layer_entries, dev = collected
        required_pinned = sum(
            sm120_wt_stream.estimate_packed_layer_bytes([mat for _, _, mat in entries]) for _, entries in layer_entries
        )
        assert required_pinned > 0

        # 1) Insufficient MemAvailable (< required + 12 GB): runs gc+malloc_trim BEFORE checking MemAvailable, skips
        #    BEFORE touching torch.empty(..., pin_memory=True), and never invokes on_packed_before_slot_alloc.
        release_called = False

        def _forbid_release() -> None:
            nonlocal release_called
            release_called = True

        orig_empty = torch.empty
        pin_alloc_calls = 0
        call_order: list[str] = []

        def _spy_empty(*args, **kwargs):
            nonlocal pin_alloc_calls
            if kwargs.get("pin_memory"):
                pin_alloc_calls += 1
            return orig_empty(*args, **kwargs)

        def _spy_trim() -> bool:
            call_order.append("trim")
            return False

        def _spy_avail() -> int:
            call_order.append("mem_available")
            return 10_000_000_000

        with (
            caplog.at_level("WARNING", logger=sm120_wt_stream.logger.name),
            patch.object(sm120_wt_stream, "release_host_heap_to_os", side_effect=_spy_trim),
            patch.object(sm120_wt_stream, "find_host_mem_available_bytes", side_effect=_spy_avail),
            patch.object(torch, "empty", side_effect=_spy_empty),
        ):
            streamer, saved = sm120_wt_stream.build_sm120_wt_streamer(
                model,
                layer_cached_entries=layer_entries,
                backbone=backbone,
                layer_modules=layers,
                device=dev,
                use_pinned=True,
                on_packed_before_slot_alloc=_forbid_release,
            )
        assert call_order == ["trim", "mem_available"]
        assert streamer is None and saved == 0
        assert pin_alloc_calls == 0
        assert release_called is False
        assert any("MemAvailable" in rec.getMessage() for rec in caplog.records)
        # Resident cache entries remain intact.
        for _, entries in layer_entries:
            for weight, _, _ in entries:
                rec = sm120_dense_lowp._dense_weight_cache.get(id(weight))
                assert rec is not None and rec[1] is not None and rec[1].bwd_t is not None

        # 2) Sufficient MemAvailable (>= required + 12 GB): packs directly into 1 host_blob per layer (zero extra CPU
        #    staging buffer / double-copy) + 2 static slots.
        cpu_empty_sizes: list[int] = []

        def _track_empty(shape, *args, **kwargs):
            t = orig_empty(shape, *args, **kwargs)
            if t.device.type == "cpu":
                cpu_empty_sizes.append(t.numel() * t.element_size())
            return t

        with patch.object(torch, "empty", side_effect=_track_empty):
            streamer_ok, saved_ok = sm120_wt_stream.build_sm120_wt_streamer(
                model,
                layer_cached_entries=layer_entries,
                backbone=backbone,
                layer_modules=layers,
                device=dev,
                use_pinned=False,
                host_mem_available_bytes=required_pinned + 12_500_000_000,
            )
        assert streamer_ok is not None and saved_ok > 0
        # 4 layers (1 host_blob each) + 2 static slots (also on CPU because dev is CPU) = exactly 6 allocations;
        # the first 4 are the per-layer host_blobs summing to exactly required_pinned (no temporary double-copy).
        assert len(cpu_empty_sizes) == 4 + 2
        assert sum(cpu_empty_sizes[:4]) == required_pinned
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


def test_release_host_heap_to_os_graceful_non_linux_and_linux_glibc(monkeypatch):
    """release_host_heap_to_os runs gc.collect(), returns False cleanly on non-Linux or missing libc, and invokes
    glibc malloc_trim(0) on Linux."""
    gc_calls: list[int] = []
    monkeypatch.setattr(sm120_wt_stream.gc, "collect", lambda: gc_calls.append(1) or 0)

    # Non-Linux (e.g. macOS) fails gracefully without touching libc.
    monkeypatch.setattr(sm120_wt_stream.sys, "platform", "darwin")
    assert sm120_wt_stream.release_host_heap_to_os() is False
    assert len(gc_calls) == 1

    # Linux with missing libc.so.6 fails gracefully.
    monkeypatch.setattr(sm120_wt_stream.sys, "platform", "linux")
    monkeypatch.setattr(sm120_wt_stream.ctypes, "CDLL", lambda _name: (_ for _ in ()).throw(OSError("no libc")))
    assert sm120_wt_stream.release_host_heap_to_os() is False
    assert len(gc_calls) == 2

    # Linux with glibc malloc_trim(0) succeeds and passes pad=0.
    trim_args: list[int] = []

    class _FakeTrim:
        argtypes: list = []
        restype = None

        def __call__(self, pad: int) -> int:
            trim_args.append(pad)
            return 1

    monkeypatch.setattr(sm120_wt_stream.ctypes, "CDLL", lambda _name: SimpleNamespace(malloc_trim=_FakeTrim()))
    assert sm120_wt_stream.release_host_heap_to_os() is True
    assert trim_args == [0]
    assert len(gc_calls) == 3


def test_cgroup_v2_and_v1_reclaimable_file_cache_allows_streaming_while_anon_pressure_blocks(tmp_path):
    """Clean safetensors file page cache (inactive_file + active_file) must NOT falsely block WS15 streaming,
    while true anonymous/shmem/unreclaimable pressure inside a finite cgroup cap MUST still block safely."""
    gb = 1_000_000_000
    meminfo_120gb = tmp_path / "meminfo_120gb"
    meminfo_120gb.write_text(f"MemTotal:       256000000 kB\nMemAvailable:   {120 * gb // 1024} kB\n")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/workload.slice/job1\n")

    # 1) Clean file cache case: memory.max=120 GB, memory.current=110 GB, 60 GB clean file cache
    #    (active_file + inactive_file) and 35 GB anon -> 70 GB available -> ALLOWS 14.06 GB pinned + 12 GB headroom.
    cg_clean_root = tmp_path / "cg_clean"
    cg_clean_leaf = cg_clean_root / "workload.slice" / "job1"
    cg_clean_leaf.mkdir(parents=True)
    (cg_clean_leaf / "memory.max").write_text(f"{120 * gb}\n")
    (cg_clean_leaf / "memory.current").write_text(f"{110 * gb}\n")
    (cg_clean_leaf / "memory.stat").write_text(
        f"anon {35 * gb}\ninactive_file {10 * gb}\nactive_file {50 * gb}\n"
        f"file {62 * gb}\nshmem {2 * gb}\nfile_dirty 0\nfile_writeback 0\n"
    )
    avail_clean = sm120_wt_stream.find_host_mem_available_bytes(
        meminfo_path=str(meminfo_120gb),
        cgroup_v2_dir=str(cg_clean_root),
        cgroup_v1_dir=str(tmp_path / "missing_v1"),
        proc_cgroup_path=str(proc_cg),
    )
    assert avail_clean == 70 * gb
    assert avail_clean >= int(26.06 * gb)

    # Also verify inactive_file=60 GB / active_file=0 (cold cache) reports 70 GB available.
    (cg_clean_leaf / "memory.stat").write_text(f"anon {35 * gb}\ninactive_file {60 * gb}\nactive_file 0\n")
    avail_cold = sm120_wt_stream.find_host_mem_available_bytes(
        meminfo_path=str(meminfo_120gb),
        cgroup_v2_dir=str(cg_clean_root),
        cgroup_v1_dir=str(tmp_path / "missing_v1"),
        proc_cgroup_path=str(proc_cg),
    )
    assert avail_cold == 70 * gb

    # 2) True OOM risk: memory.max=120 GB, memory.current=110 GB, inactive_file=0, active_file=0, anon=108 GB
    #    -> only 10 GB available -> BLOCKS streaming cleanly before pinning!
    cg_anon_root = tmp_path / "cg_anon"
    cg_anon_leaf = cg_anon_root / "workload.slice" / "job1"
    cg_anon_leaf.mkdir(parents=True)
    (cg_anon_leaf / "memory.max").write_text(f"{120 * gb}\n")
    (cg_anon_leaf / "memory.current").write_text(f"{110 * gb}\n")
    (cg_anon_leaf / "memory.stat").write_text(f"anon {108 * gb}\ninactive_file 0\nactive_file 0\nfile 0\n")
    avail_anon = sm120_wt_stream.find_host_mem_available_bytes(
        meminfo_path=str(meminfo_120gb),
        cgroup_v2_dir=str(cg_anon_root),
        cgroup_v1_dir=str(tmp_path / "missing_v1"),
        proc_cgroup_path=str(proc_cg),
    )
    assert avail_anon == 10 * gb
    assert avail_anon < int(26.06 * gb)

    # 3) Non-evictable shmem (tmpfs) inside `file` without active/inactive LRU keys is NOT credited as reclaimable.
    (cg_anon_leaf / "memory.stat").write_text(f"anon {50 * gb}\nfile {60 * gb}\nshmem {60 * gb}\n")
    avail_shmem = sm120_wt_stream.find_host_mem_available_bytes(
        meminfo_path=str(meminfo_120gb),
        cgroup_v2_dir=str(cg_anon_root),
        cgroup_v1_dir=str(tmp_path / "missing_v1"),
        proc_cgroup_path=str(proc_cg),
    )
    assert avail_shmem == 10 * gb

    # 4) Matching cgroup v1 check: total_active_file + total_inactive_file credited, dirty excluded.
    proc_cg_v1 = tmp_path / "proc_cgroup_v1_clean"
    proc_cg_v1.write_text("8:memory:/docker/job1\n")
    v1_root = tmp_path / "v1_clean"
    v1_leaf = v1_root / "docker" / "job1"
    v1_leaf.mkdir(parents=True)
    (v1_leaf / "memory.limit_in_bytes").write_text(f"{120 * gb}\n")
    (v1_leaf / "memory.usage_in_bytes").write_text(f"{110 * gb}\n")
    (v1_leaf / "memory.stat").write_text(
        f"total_inactive_file {15 * gb}\ntotal_active_file {45 * gb}\ntotal_dirty {2 * gb}\n"
    )
    avail_v1 = sm120_wt_stream.find_host_mem_available_bytes(
        meminfo_path=str(meminfo_120gb),
        cgroup_v2_dir=str(tmp_path / "missing_v2"),
        cgroup_v1_dir=str(v1_root),
        proc_cgroup_path=str(proc_cg_v1),
    )
    assert avail_v1 == 68 * gb


def test_reentrant_checkpointing_preserves_prefetch_state_across_child_task_ids():
    """Reentrant checkpointing spawns a new autograd graph task ID inside each checkpointed decoder layer; WS15
    must preserve outer prefetch state across child task IDs (1 fork, zero double-uploads, bit-exact grads across
    multiple consecutive backward steps)."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    try:
        model_ref = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128)
        model_str = copy.deepcopy(model_ref)
        for m in (model_ref, model_str):
            for layer in m.model.layers:
                layer.gradient_checkpointing = True
                layer._gradient_checkpointing_func = lambda fn, *a, **kw: torch_checkpoint.checkpoint(
                    fn, *a, use_reentrant=True, **kw
                )

        _populate_ref_sm120_cache(model_ref, bwd_fmt="nvfp4")
        _populate_ref_sm120_cache(model_str, bwd_fmt="nvfp4")
        assert sm120_dense_lowp.activate_sm120_wt_pcie_streaming(model_str, allow_cpu=True) > 0
        streamer = sm120_wt_stream.find_sm120_wt_streamer(model_str)
        assert streamer is not None

        for step_seed in (11, 22):
            torch.manual_seed(step_seed)
            x = torch.randn(2, 8, 128, dtype=torch.bfloat16, requires_grad=True)
            model_ref.zero_grad(set_to_none=True)
            model_str.zero_grad(set_to_none=True)

            ref_loss = model_ref(x.detach().clone().requires_grad_(True)).float().pow(2).mean()
            ref_loss.backward()

            trace = streamer.enable_trace(clear=True)
            str_loss = model_str(x).float().pow(2).mean()
            str_loss.backward()

            _assert_race_free_trace(trace, expected_layers_desc=[3, 2, 1, 0])
            copy_layers = [layer_idx for op, layer_idx, _ in trace if op == "copy_h2d"]
            assert copy_layers == [3, 2, 1, 0], f"unexpected double-upload under reentrant GC: {copy_layers}"
            assert torch.equal(str_loss.detach(), ref_loss.detach())
            for p_ref, p_str in zip(
                [p for p in model_ref.parameters() if p.requires_grad],
                [p for p in model_str.parameters() if p.requires_grad],
                strict=True,
            ):
                assert p_ref.grad is not None and p_str.grad is not None
                assert torch.equal(p_str.grad, p_ref.grad)
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_two_slot_pcie_wt_stream_cuda_graph_two_replays_bit_exact():
    """CUDA-gated end-to-end verification: pinned host blobs, two static GPU slots, side-stream CUDA Graph capture,
    and 2 distinct-input replays match eager resident W^T bit-for-bit with zero address drift."""
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    device = torch.device("cuda")
    try:
        model_ref = _SyntheticStreamModel(num_layers=4, hidden=128, inter=128, device=device)
        model_stream = copy.deepcopy(model_ref)

        _populate_ref_sm120_cache(model_ref, bwd_fmt="nvfp4")
        _populate_ref_sm120_cache(model_stream, bwd_fmt="nvfp4")

        saved = sm120_dense_lowp.activate_sm120_wt_pcie_streaming(model_stream)
        assert saved > 0
        streamer = sm120_wt_stream.find_sm120_wt_streamer(model_stream)
        assert streamer is not None
        assert all(rec.host_blob.is_pinned() for rec in streamer._layers)
        slot_ptrs = streamer.gpu_slot_data_ptrs

        static_x = torch.randn(2, 16, 128, dtype=torch.bfloat16, device=device)
        grad_params = [p for p in model_stream.parameters() if p.requires_grad]
        grad_bufs = [torch.zeros_like(p) for p in grad_params]
        for p, g in zip(grad_params, grad_bufs, strict=True):
            p.grad = g

        # Warmup on capture stream before CUDA Graph capture.
        torch.cuda.current_stream(device).synchronize()
        torch.cuda.empty_cache()
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                torch._foreach_zero_(grad_bufs)
                loss = model_stream(static_x).float().pow(2).mean()
                loss.backward()
        capture_stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
            torch._foreach_zero_(grad_bufs)
            captured_loss = model_stream(static_x).float().pow(2).mean()
            captured_loss.backward()
            sm120_wt_stream.join_sm120_wt_copy_streams(device)
        torch.cuda.current_stream(device).wait_stream(capture_stream)

        # Replay TWICE on distinct inputs and verify bit-exact parity vs eager resident W^T.
        for seed in (101, 202):
            gen = torch.Generator(device=device).manual_seed(seed)
            x_in = torch.randn(2, 16, 128, dtype=torch.bfloat16, device=device, generator=gen)
            model_ref.zero_grad(set_to_none=True)
            ref_loss = model_ref(x_in).float().pow(2).mean()
            ref_loss.backward()

            static_x.copy_(x_in)
            graph.replay()
            torch.cuda.synchronize(device)

            assert torch.equal(captured_loss.detach(), ref_loss.detach())
            for p_ref, p_str in zip([p for p in model_ref.parameters() if p.requires_grad], grad_params, strict=True):
                assert p_ref.grad is not None and p_str.grad is not None
                assert torch.equal(p_str.grad, p_ref.grad)
        assert streamer.gpu_slot_data_ptrs == slot_ptrs
    finally:
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
