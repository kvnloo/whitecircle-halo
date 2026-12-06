"""CPU unit tests for dynamic VRAM-gated per-group FP8 saved-activation compression."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import halo.kernels.coat_actcomp as coat_mod
from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.env import coat_actcomp_mode, env_pinned
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    COAT_FP8_DTYPE,
    CoatActCompStats,
    coat_actcomp_context,
    coat_compressed_layer_bytes,
    coat_effective_memory_ratio,
    collect_protected_cast_weight_shapes,
    collect_protected_storage_ptrs,
    pack_bf16_to_coat_fp8,
    resolve_pack_group_size,
    should_enable_coat_actcomp,
    unpack_coat_fp8_to_bf16,
)
from halo.kernels.fused_lora import _cached_packed_weights, clear_packed_weight_cache
from halo.models.gradient_checkpointing_plan import PlanContext, StepMemory


class _MiniQwen3Block(nn.Module):
    """Minimal Qwen3-shaped BF16 LoRA block (frozen base + trainable rank-16 LoRA adapters)."""

    def __init__(self, hidden: int = 256, inter: int = 512, rank: int = 16):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
        self.qkv_a = nn.Linear(hidden, rank, bias=False)
        self.qkv_b = nn.Linear(rank, hidden * 3, bias=False)
        nn.init.zeros_(self.qkv_b.weight)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.o_a = nn.Linear(hidden, rank, bias=False)
        self.o_b = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.o_b.weight)
        self.norm2 = nn.RMSNorm(hidden)
        self.gu = nn.Linear(hidden, inter * 2, bias=False)
        self.gu_a = nn.Linear(hidden, rank, bias=False)
        self.gu_b = nn.Linear(rank, inter * 2, bias=False)
        nn.init.zeros_(self.gu_b.weight)
        self.down = nn.Linear(inter, hidden, bias=False)
        self.down_a = nn.Linear(inter, rank, bias=False)
        self.down_b = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.down_b.weight)
        for p in (
            self.qkv.weight,
            self.o.weight,
            self.gu.weight,
            self.down.weight,
            self.norm1.weight,
            self.norm2.weight,
        ):
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        qkv = self.qkv(h) + self.qkv_b(self.qkv_a(h))
        q, k, v = qkv.chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(
            1
        )
        x = x + self.o(attn) + self.o_b(self.o_a(attn))
        h2 = self.norm2(x)
        gu = self.gu(h2) + self.gu_b(self.gu_a(h2))
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        return x + self.down(act) + self.down_b(self.down_a(act))


class _MiniQwen3LM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 256, inter: int = 512, layers: int = 3, rank: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.embed.weight.requires_grad_(False)
        self.layers = nn.ModuleList([_MiniQwen3Block(hidden, inter, rank) for _ in range(layers)])
        self.norm = nn.RMSNorm(hidden)
        self.norm.weight.requires_grad_(False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


def test_pack_unpack_roundtrip_storage_and_per_token_isolation():
    torch.manual_seed(7)
    x = torch.randn(4, 32, 256, dtype=torch.bfloat16)
    # Inject a huge outlier in token 0 only; per-token last-axis grouping must keep token 1 unaffected.
    x_outlier = x.clone()
    x_outlier[0, 0, 0] = torch.tensor(1e4, dtype=torch.bfloat16)

    packed = pack_bf16_to_coat_fp8(x_outlier, group_size=COAT_DEFAULT_GROUP_SIZE)
    assert packed.q_data.dtype == COAT_FP8_DTYPE
    assert packed.scales.dtype == torch.float32
    assert packed.orig_shape == tuple(x.shape)
    assert packed.group_size == COAT_DEFAULT_GROUP_SIZE

    orig_bytes = x.numel() * x.element_size()
    comp_bytes = packed.q_data.numel() * packed.q_data.element_size() + packed.scales.numel() * 4
    assert comp_bytes / orig_bytes == pytest.approx(0.5625, rel=1e-6)

    unpacked = unpack_coat_fp8_to_bf16(packed)
    assert unpacked.dtype == torch.bfloat16
    assert unpacked.shape == x.shape
    assert unpacked.is_contiguous()

    # Token 1 must match exact pack/unpack of clean x (zero cross-token contamination).
    clean_unpacked = unpack_coat_fp8_to_bf16(pack_bf16_to_coat_fp8(x, group_size=COAT_DEFAULT_GROUP_SIZE))
    assert torch.equal(unpacked[:, 1:], clean_unpacked[:, 1:])

    # All-zero tensor roundtrips to exact zeros.
    zeros = torch.zeros(2, 16, 128, dtype=torch.bfloat16)
    z_out = unpack_coat_fp8_to_bf16(pack_bf16_to_coat_fp8(zeros, group_size=16))
    assert torch.equal(z_out, zeros)

    # Non-contiguous tensor roundtrips accurately.
    nc = x.transpose(1, 2).contiguous().transpose(1, 2)
    assert not nc.is_contiguous()
    nc_out = unpack_coat_fp8_to_bf16(pack_bf16_to_coat_fp8(nc, group_size=32))
    assert torch.equal(nc_out, clean_unpacked)


def test_pack_unpack_preserves_nan_and_inf():
    x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    x[0, 0, 5] = float("nan")
    x[1, 2, 10] = float("inf")
    out = unpack_coat_fp8_to_bf16(pack_bf16_to_coat_fp8(x, group_size=32))
    assert torch.isnan(out[0, 0, 5])
    assert not torch.isfinite(out[1, 2, 10])


def test_resolve_pack_group_size_excludes_weights_buffers_packed_bases_small_and_non_bf16():
    model = nn.Sequential(nn.Linear(256, 256, bias=False), nn.RMSNorm(256)).to(torch.bfloat16)
    model.register_buffer("cos_buf", torch.ones(1, 256, 256, dtype=torch.bfloat16))

    owner = nn.Module()
    w1 = torch.randn(128, 256, dtype=torch.bfloat16)
    w2 = torch.randn(128, 256, dtype=torch.bfloat16)
    packed_w, _ = _cached_packed_weights(owner, "qkv", (w1, w2), (None, None))
    try:
        protected = collect_protected_storage_ptrs(model)
        # Model parameter, view of parameter, buffer, and cached packed frozen base weight are all excluded.
        assert resolve_pack_group_size(model[0].weight, protected_storage_ptrs=protected, min_numel=1024) is None
        assert (
            resolve_pack_group_size(
                model[0].weight.detach().view(-1, 256), protected_storage_ptrs=protected, min_numel=1024
            )
            is None
        )
        assert resolve_pack_group_size(model.cos_buf, protected_storage_ptrs=protected, min_numel=1024) is None
        assert resolve_pack_group_size(packed_w, protected_storage_ptrs=protected, min_numel=1024) is None

        # Non-bf16, 1D, small numel, and low-rank LoRA h (last_dim=64 < 128) are excluded.
        assert (
            resolve_pack_group_size(
                torch.randn(512, 256, dtype=torch.float32), protected_storage_ptrs=protected, min_numel=1024
            )
            is None
        )
        assert (
            resolve_pack_group_size(
                torch.randn(65536, dtype=torch.bfloat16), protected_storage_ptrs=protected, min_numel=1024
            )
            is None
        )
        assert (
            resolve_pack_group_size(
                torch.randn(4, 128, dtype=torch.bfloat16), protected_storage_ptrs=protected, min_numel=1024
            )
            is None
        )
        assert (
            resolve_pack_group_size(
                torch.randn(2048, 64, dtype=torch.bfloat16), protected_storage_ptrs=protected, min_numel=1024
            )
            is None
        )

        # Large BF16 activation with last_dim divisible by 32 uses group_size=32; divisible by 16 only uses 16.
        act_32 = torch.randn(256, 256, dtype=torch.bfloat16)
        assert resolve_pack_group_size(act_32, protected_storage_ptrs=protected, min_numel=1024) == 32
        act_16 = torch.randn(256, 144, dtype=torch.bfloat16)
        assert (
            resolve_pack_group_size(act_16, protected_storage_ptrs=protected, min_numel=1024)
            == COAT_FALLBACK_GROUP_SIZE
        )
    finally:
        clear_packed_weight_cache(owner)


def test_four_step_qwen3_lora_loss_and_gradient_parity():
    def _run(enabled: bool):
        torch.manual_seed(123)
        model = _MiniQwen3LM(vocab=256, hidden=256, inter=512, layers=3, rank=16).to(torch.bfloat16)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.0)
        stats = CoatActCompStats()
        losses = []
        first_step_grads = None

        for step in range(4):
            torch.manual_seed(500 + step)
            # Structured correlated token sequences mimicking real SFT batches.
            base = torch.arange(64, dtype=torch.long).unsqueeze(0).repeat(2, 1)
            ids = (base + step * 7) % 256
            targets = (ids + 1) % 256
            opt.zero_grad()
            with coat_actcomp_context(model, enabled=enabled, min_numel=4096, stats=stats):
                logits = model(ids)
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, 256).float(), targets[:, 1:].reshape(-1))
            loss.backward()
            if step == 0:
                first_step_grads = torch.cat([p.grad.detach().float().reshape(-1) for p in params])
            opt.step()
            losses.append(float(loss.item()))
        return losses, first_step_grads, stats

    losses_ref, grads_ref, stats_off = _run(enabled=False)
    losses_coat, grads_coat, stats_on = _run(enabled=True)

    assert stats_off.packed_count == 0
    assert stats_on.packed_count > 0
    assert stats_on.compression_ratio < 0.60

    max_loss_rel_delta = max(abs(a - b) / max(abs(b), 1e-9) for a, b in zip(losses_coat, losses_ref, strict=True))
    assert max_loss_rel_delta < 0.002, f"4-step loss delta {max_loss_rel_delta:.5f} >= 0.2%"

    # E4M3 has 3 mantissa bits (theoretical single-tensor rel_l2 floor ~0.022); verify tight gradient cosine
    # similarity (>0.999) and bounded L2 error matching the E4M3 precision floor.
    grad_rel_l2 = float((grads_coat - grads_ref).norm() / grads_ref.norm().clamp(min=1e-12))
    grad_cos_sim = float(F.cosine_similarity(grads_coat.unsqueeze(0), grads_ref.unsqueeze(0)).item())
    assert grad_cos_sim > 0.999, f"LoRA gradient cosine similarity {grad_cos_sim:.6f} <= 0.999"
    assert grad_rel_l2 < 0.03, f"LoRA gradient rel_l2 {grad_rel_l2:.5f} >= 0.03"


def test_env_toggle_and_dynamic_auto_gating():
    with env_pinned("HALO_COAT_ACTCOMP", ""):
        assert coat_actcomp_mode() == "auto"
    with env_pinned("HALO_COAT_ACTCOMP", "on"):
        assert coat_actcomp_mode() == "on"
    with env_pinned("HALO_COAT_ACTCOMP", "off"):
        assert coat_actcomp_mode() == "off"
    with env_pinned("HALO_COAT_ACTCOMP", "bogus_mode"):
        assert coat_actcomp_mode() == "auto"

    # Auto stays off when uncompressed activations fit without checkpointing.
    assert not should_enable_coat_actcomp("auto", need_ckpt=0, predicted_peak_bytes=40_000, budget_bytes=80_000)
    # auto turns ON when need_ckpt > 0 or predicted peak > budget.
    assert should_enable_coat_actcomp("auto", need_ckpt=1, predicted_peak_bytes=70_000, budget_bytes=80_000)
    assert should_enable_coat_actcomp("auto", need_ckpt=0, predicted_peak_bytes=85_000, budget_bytes=80_000)
    # Explicit overrides always win.
    assert should_enable_coat_actcomp("on", need_ckpt=0, predicted_peak_bytes=10_000, budget_bytes=80_000)
    assert not should_enable_coat_actcomp("off", need_ckpt=36, predicted_peak_bytes=99_000, budget_bytes=80_000)


def test_checkpointing_plan_callback_auto_compresses_only_when_needed(tmp_path):
    """Auto leaves fitting activations alone and removes or reduces checkpointing when compression helps."""
    gb = 1_000_000_000
    total_vram = int(102.6 * gb)
    passes = (1,) * 36
    base_ctx = PlanContext(
        num_layers=36,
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
        max_tokens_per_micro_batch=1024,
        attn_implementation="sdpa",
        preserve_rng_state=True,
        world_size=1,
    )

    def _run_profile(
        name: str,
        *,
        tokens: int,
        peak_gb: float,
        recompute_gb: float,
        coat_env: str = "auto",
        allow_coat: bool = True,
        floor_index: int = 0,
    ) -> GradientCheckpointingPlanCallback:
        ctx = dataclasses.replace(base_ctx, max_tokens_per_micro_batch=tokens)
        head_phase_gb = max(peak_gb - recompute_gb, 16.0)
        reading = StepMemory(
            peak=int(peak_gb * gb),
            head_phase_peak=int(head_phase_gb * gb),
            backward_peak=int(peak_gb * gb),
            layer_recompute_bytes=int(recompute_gb * gb),
            layer_input_bytes=tokens * 2560 * 2,
            reserved_peak=int((peak_gb + 1.0) * gb),
            non_torch_bytes=int(1.2 * gb),
        )
        with env_pinned("HALO_COAT_ACTCOMP", coat_env):
            cb = GradientCheckpointingPlanCallback(
                ctx,
                total_device_bytes=total_vram,
                floor_index=floor_index,
                allow_coat_actcomp=allow_coat,
            )
            cb._probe = SimpleNamespace(close=lambda: reading, measured_tokens=tokens, static_bytes=int(16.0 * gb))
            with mock.patch.object(plan_callback, "apply_invocation_plan", return_value=0):
                cb.on_step_end(
                    SimpleNamespace(output_dir=str(tmp_path / name)),
                    SimpleNamespace(global_step=2),
                    None,
                    model=mock.Mock(),
                )
        return cb

    # The uncompressed activations fit, so auto leaves compression off.
    cb_1k = _run_profile("fits_uncompressed", tokens=1024, peak_gb=18.5, recompute_gb=0.18)
    assert cb_1k.plan.checkpointed_invocations == 0
    assert cb_1k.coat_actcomp_active is False

    # Uncompressed activations exceed the budget; compression brings them under it without recompute.
    cb_16k_off = _run_profile("16k_off", tokens=16384, peak_gb=21.0, recompute_gb=2.85, coat_env="off")
    assert cb_16k_off.coat_actcomp_active is False
    assert cb_16k_off.plan.checkpointed_invocations >= 10

    cb_16k_auto = _run_profile("16k_auto", tokens=16384, peak_gb=21.0, recompute_gb=2.85, coat_env="auto")
    assert cb_16k_auto.coat_actcomp_active is True
    assert cb_16k_auto.plan.checkpointed_invocations == 0

    # At higher activation pressure compression reduces the number of checkpointed layers.
    cb_32k_off = _run_profile("32k_off", tokens=32768, peak_gb=24.0, recompute_gb=5.70, coat_env="off")
    cb_32k_auto = _run_profile("32k_auto", tokens=32768, peak_gb=24.0, recompute_gb=5.70, coat_env="auto")
    assert cb_32k_auto.coat_actcomp_active is True
    assert cb_32k_auto.plan.checkpointed_invocations < cb_32k_off.plan.checkpointed_invocations

    # Crash floor is strictly respected even when COAT activates.
    cb_floored = _run_profile("16k_floor", tokens=16384, peak_gb=21.0, recompute_gb=2.85, floor_index=4)
    assert cb_floored.coat_actcomp_active is True
    assert cb_floored.plan.checkpointed_invocations >= 4

    # Planner memory helper ratio sanity.
    assert 0.55 < coat_effective_memory_ratio(32) < 0.70
    comp_b, margin_b = coat_compressed_layer_bytes(10_000_000, 1_000_000, group_size=32)
    assert 1_000_000 <= comp_b < 10_000_000
    assert comp_b + margin_b == 10_000_000


def test_fp32_autocast_weight_copies_are_not_quantized_while_activations_are(monkeypatch):
    """Both trainable and frozen FP32 parameters cast to BF16 under autocast (fresh BF16 storage) must bypass COAT
    compression, while genuine BF16 activations (even with matching 2D shape) remain compressed."""
    torch.manual_seed(11)
    model = nn.Sequential(
        nn.Linear(256, 512, bias=False),  # trainable FP32 weight
        nn.Linear(512, 256, bias=False),  # frozen FP32 weight (e.g. lm_head)
    )
    model[1].weight.requires_grad_(False)

    protected_ptrs = collect_protected_storage_ptrs(model)
    cast_shapes = collect_protected_cast_weight_shapes(model)
    assert (512, 256) in cast_shapes and (256, 512) in cast_shapes

    # Direct checks: trainable FP32 cast+transpose copy and frozen FP32 cast+transpose copy both bypass.
    trainable_copy = model[0].weight.to(torch.bfloat16).t()
    frozen_copy = model[1].weight.to(torch.bfloat16).t()
    assert (
        resolve_pack_group_size(
            trainable_copy,
            protected_storage_ptrs=protected_ptrs,
            protected_cast_weight_shapes=cast_shapes,
            min_numel=1024,
        )
        is None
    )
    assert (
        resolve_pack_group_size(
            frozen_copy,
            protected_storage_ptrs=protected_ptrs,
            protected_cast_weight_shapes=cast_shapes,
            min_numel=1024,
        )
        is None
    )

    # Genuine BF16 activation with identical (512, 256) shape and requires_grad=True is NOT falsely excluded.
    real_act = torch.randn(512, 256, dtype=torch.bfloat16, requires_grad=True)
    assert (
        resolve_pack_group_size(
            real_act,
            protected_storage_ptrs=protected_ptrs,
            protected_cast_weight_shapes=cast_shapes,
            min_numel=1024,
        )
        == COAT_DEFAULT_GROUP_SIZE
    )

    # End-to-end autocast forward+backward: spy on pack_bf16_to_coat_fp8 to verify ONLY activations are packed.
    packed_tensors: list[tuple[tuple[int, ...], bool]] = []
    orig_pack = coat_mod.pack_bf16_to_coat_fp8

    def _spy_pack(t: torch.Tensor, *, group_size: int = COAT_DEFAULT_GROUP_SIZE):
        packed_tensors.append((tuple(t.shape), t.requires_grad))
        return orig_pack(t, group_size=group_size)

    monkeypatch.setattr(coat_mod, "pack_bf16_to_coat_fp8", _spy_pack)

    x = torch.randn(2, 64, 256, dtype=torch.bfloat16, requires_grad=True)  # flat shape (128, 256), hidden (128, 512)
    stats = CoatActCompStats()
    with (
        coat_actcomp_context(model, enabled=True, min_numel=1024, stats=stats),
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
    ):
        y = model(x)
    y.sum().backward()

    # Layer 0 (trainable FP32) saves activation (128, 256) [packed] + w0_bf16.t() (256, 512) [bypassed];
    # Layer 1 (frozen FP32) saves only w1_bf16.t() (512, 256) [bypassed] (no dW1 needed -> h1 not saved).
    assert stats.packed_count == 1
    assert stats.bypassed_count == 2
    assert packed_tensors == [((128, 256), True)]


def test_triton_jit_kernels_avoid_non_constexpr_module_globals():
    """Guard against Triton ``NameError: Cannot access global variable ...`` inside ``@triton.jit`` kernels."""
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    import halo.kernels.sm120_dense_lowp as lowp_mod  # noqa: PLC0415
    import halo.kernels.zero_sync_ce as zce_mod  # noqa: PLC0415

    forbidden_by_mod = [
        (coat_mod, {"COAT_FP8_MAX", "COAT_SCALE_MIN", "COAT_DEFAULT_GROUP_SIZE", "COAT_FALLBACK_GROUP_SIZE"}),
        (
            lowp_mod,
            {
                "_FP8_E4M3_MAX",
                "_NVFP4_FOUR_SIX_E4M3_MAX",
                "_FP4_E2M1_MAX",
                "_FP4_E2M1_ALT_MAX",
                "_NVFP4_MIN_SCALE",
                "_NVFP4_PTS_MIN",
            },
        ),
        (zce_mod, {"_HAS_TRITON", "_scope_state", "_warmed_ce_variants"}),
    ]
    for mod, forbidden in forbidden_by_mod:
        tree = ast.parse(inspect.getsource(mod))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_jit = any(
                (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
                for d in node.decorator_list
            )
            if not is_jit:
                continue
            loaded = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            hits = loaded & forbidden
            assert not hits, f"{mod.__name__}.{node.name} references forbidden module global(s): {sorted(hits)}"


def test_collect_protected_storage_ptrs_skips_zero_byte_offloaded_storages():
    model = nn.Sequential(nn.Linear(128, 128, bias=False).to(torch.bfloat16))
    with torch.no_grad():
        model[0].weight.untyped_storage().resize_(0)
    ptrs = collect_protected_storage_ptrs(model)
    assert 0 not in ptrs


def test_resolve_pack_group_size_and_context_bypass_zero_byte_offloaded_storage(monkeypatch):
    """Non-Parameter views of offloaded BF16 weights (``untyped_storage().resize_(0)``) saved via
    ``ctx.save_for_backward`` must bypass COAT compression rather than dereferencing a 0-byte storage."""
    model = nn.Sequential(nn.Linear(256, 256, bias=False).to(torch.bfloat16))
    offloaded_view = model[0].weight.detach()
    with torch.no_grad():
        model[0].weight.untyped_storage().resize_(0)
    assert type(offloaded_view) is torch.Tensor
    assert offloaded_view.numel() == 256 * 256
    assert offloaded_view.untyped_storage().nbytes() == 0

    protected = collect_protected_storage_ptrs(model)
    assert resolve_pack_group_size(offloaded_view, protected_storage_ptrs=protected, min_numel=1024) is None

    packed_shapes: list[tuple[int, ...]] = []
    orig_pack = coat_mod.pack_bf16_to_coat_fp8

    def _spy_pack(t: torch.Tensor, *, group_size: int = COAT_DEFAULT_GROUP_SIZE):
        assert t.untyped_storage().nbytes() > 0, "COAT attempted to pack a 0-byte offloaded tensor storage"
        packed_shapes.append(tuple(t.shape))
        return orig_pack(t, group_size=group_size)

    monkeypatch.setattr(coat_mod, "pack_bf16_to_coat_fp8", _spy_pack)

    class _SaveOffloadedWeightFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, w_offloaded: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(x, w_offloaded)
            return x * 2.0

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            _x, _w = ctx.saved_tensors
            return grad_out * 2.0, None

    x = torch.randn(64, 256, dtype=torch.bfloat16, requires_grad=True)
    stats = CoatActCompStats()
    with coat_actcomp_context(model, enabled=True, min_numel=1024, stats=stats):
        y = _SaveOffloadedWeightFn.apply(x, offloaded_view)
    y.sum().backward()

    assert stats.packed_count == 1
    assert stats.bypassed_count == 1
    assert packed_shapes == [(64, 256)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
