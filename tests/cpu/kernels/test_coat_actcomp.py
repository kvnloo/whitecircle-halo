"""CPU unit tests for dynamic VRAM-gated per-group FP8 saved-activation compression (COAT)."""

from __future__ import annotations

import ast
import gc
import inspect
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import halo.kernels.coat_actcomp as coat_mod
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
    is_coat_actcomp_context_active,
    pack_active_coat_activation,
    pack_bf16_to_coat_fp8,
    preserve_coat_checkpoint_input,
    register_protected_storage_provider,
    resolve_pack_group_size,
    should_enable_coat_actcomp,
    unpack_coat_fp8_to_bf16,
)


class _MiniLoRABlock(nn.Module):
    """Minimal BF16 decoder block with frozen base weights and trainable rank-16 LoRA adapters."""

    def __init__(self, hidden: int = 256, inter: int = 512, rank: int = 16):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
        self.qkv_a = nn.Linear(hidden, rank, bias=False)
        self.qkv_b = nn.Linear(rank, hidden * 3, bias=False)
        nn.init.normal_(self.qkv_b.weight, std=0.02)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.o_a = nn.Linear(hidden, rank, bias=False)
        self.o_b = nn.Linear(rank, hidden, bias=False)
        nn.init.normal_(self.o_b.weight, std=0.02)
        self.norm2 = nn.RMSNorm(hidden)
        self.gu = nn.Linear(hidden, inter * 2, bias=False)
        self.gu_a = nn.Linear(hidden, rank, bias=False)
        self.gu_b = nn.Linear(rank, inter * 2, bias=False)
        nn.init.normal_(self.gu_b.weight, std=0.02)
        self.down = nn.Linear(inter, hidden, bias=False)
        self.down_a = nn.Linear(inter, rank, bias=False)
        self.down_b = nn.Linear(rank, hidden, bias=False)
        nn.init.normal_(self.down_b.weight, std=0.02)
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


def test_pack_unpack_roundtrip_storage_and_per_token_isolation():
    torch.manual_seed(7)
    x = torch.randn(4, 32, 256, dtype=torch.bfloat16)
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
    assert unpacked.dtype == torch.bfloat16 and unpacked.shape == x.shape
    # Outlier in token 0 must not corrupt token 1 (per-token last-axis grouping).
    packed_clean = pack_bf16_to_coat_fp8(x, group_size=COAT_DEFAULT_GROUP_SIZE)
    unpacked_clean = unpack_coat_fp8_to_bf16(packed_clean)
    assert torch.equal(unpacked[:, 1:], unpacked_clean[:, 1:])

    rel_err = (unpacked_clean.float() - x.float()).norm() / x.float().norm()
    assert rel_err.item() < 0.03


@pytest.mark.parametrize("last_dim", [128, 256, 4096, 6656, 19968])
def test_pack_unpack_supports_all_muse_glimmer_activation_widths(last_dim):
    """Every Muse Glimmer decoder width (head_dim=128, kv=256, attn=4096, hidden=6656, ffn=19968) packs at group 32."""
    torch.manual_seed(last_dim)
    x = torch.randn(2, 16, last_dim, dtype=torch.bfloat16)
    gs = resolve_pack_group_size(x, protected_storage_ptrs=frozenset(), min_numel=1024)
    assert gs == COAT_DEFAULT_GROUP_SIZE
    packed = pack_bf16_to_coat_fp8(x, group_size=gs)
    unpacked = unpack_coat_fp8_to_bf16(packed)
    assert unpacked.shape == x.shape and unpacked.dtype == torch.bfloat16
    cos = F.cosine_similarity(unpacked.float().flatten(), x.float().flatten(), dim=0)
    assert cos.item() > 0.999


def test_pack_unpack_fallback_group16_and_nan_inf_propagation():
    torch.manual_seed(11)
    # 144 is divisible by 16 (COAT_FALLBACK_GROUP_SIZE) but not by 32.
    x = torch.randn(16, 144, dtype=torch.bfloat16)
    gs = resolve_pack_group_size(x, protected_storage_ptrs=frozenset(), min_numel=1024)
    assert gs == COAT_FALLBACK_GROUP_SIZE
    unpacked = unpack_coat_fp8_to_bf16(pack_bf16_to_coat_fp8(x, group_size=gs))
    assert unpacked.shape == x.shape

    x_special = torch.ones(4, 32, dtype=torch.bfloat16)
    x_special[0, 3] = float("nan")
    x_special[1, 5] = float("inf")
    x_special[2, 7] = float("-inf")
    out = unpack_coat_fp8_to_bf16(pack_bf16_to_coat_fp8(x_special, group_size=32))
    assert torch.isnan(out[0, 3])
    assert torch.isnan(out[1, 5])
    assert torch.isnan(out[2, 7])
    assert torch.isfinite(out[3]).all()


def test_coat_mode_parsing_and_planning_helpers():
    with env_pinned("HALO_COAT_ACTCOMP", ""):
        assert coat_actcomp_mode() == "auto"
    for raw, expected in (("auto", "auto"), ("1", "on"), ("on", "on"), ("0", "off"), ("off", "off"), ("none", "off")):
        with env_pinned("HALO_COAT_ACTCOMP", raw):
            assert coat_actcomp_mode() == expected

    assert not should_enable_coat_actcomp("auto", need_ckpt=0, predicted_peak_bytes=50, budget_bytes=100)
    assert should_enable_coat_actcomp("auto", need_ckpt=1, predicted_peak_bytes=50, budget_bytes=100)
    assert should_enable_coat_actcomp("auto", need_ckpt=0, predicted_peak_bytes=101, budget_bytes=100)
    assert should_enable_coat_actcomp("on", need_ckpt=0, predicted_peak_bytes=10, budget_bytes=100)
    assert not should_enable_coat_actcomp("off", need_ckpt=10, predicted_peak_bytes=200, budget_bytes=100)

    ratio = coat_effective_memory_ratio(32)
    assert 0.56 < ratio < 0.65
    comp, margin = coat_compressed_layer_bytes(1_000_000_000, 50_000_000)
    assert 50_000_000 <= comp < 1_000_000_000
    assert comp + margin == 1_000_000_000


def test_autograd_backward_parity_and_protected_weight_bypass():
    torch.manual_seed(23)
    ref = _MiniLoRABlock().to(torch.bfloat16)
    cand = _MiniLoRABlock().to(torch.bfloat16)
    cand.load_state_dict(ref.state_dict())

    x_ref = torch.randn(4, 128, 256, dtype=torch.bfloat16, requires_grad=True)
    x_cand = x_ref.detach().clone().requires_grad_(True)

    loss_ref = ref(x_ref).float().square().mean()
    loss_ref.backward()

    stats = CoatActCompStats()
    with coat_actcomp_context(cand, enabled=True, min_numel=1024, stats=stats):
        assert is_coat_actcomp_context_active()
        loss_cand = cand(x_cand).float().square().mean()
        loss_cand.backward()
    assert not is_coat_actcomp_context_active()

    assert stats.packed_count > 0
    assert stats.compression_ratio == pytest.approx(0.5625, rel=1e-5)
    assert torch.equal(loss_ref.detach(), loss_cand.detach())

    for (name, p_ref), (_, p_cand) in zip(ref.named_parameters(), cand.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_ref.grad is not None and p_cand.grad is not None, name
            assert p_ref.grad.float().norm().item() > 0, name
            cos = F.cosine_similarity(p_ref.grad.float().flatten(), p_cand.grad.float().flatten(), dim=0)
            assert cos.item() > 0.998, (name, cos.item())


def test_autocast_weight_copies_and_zero_byte_offloaded_storages_bypass(monkeypatch):
    model = nn.Sequential(nn.Linear(256, 512, bias=False), nn.Linear(512, 256, bias=False))
    model[1].weight.requires_grad_(False)
    protected_ptrs = collect_protected_storage_ptrs(model)
    cast_shapes = collect_protected_cast_weight_shapes(model)

    # Autocast copy of trainable FP32 weight has ToCopyBackward -> bypassed.
    trainable_copy = model[0].weight.to(torch.bfloat16).t()
    assert resolve_pack_group_size(trainable_copy, protected_storage_ptrs=protected_ptrs, min_numel=1024) is None

    # Autocast copy of frozen FP32 weight has grad_fn=None and matches protected cast shape -> bypassed.
    frozen_copy = model[1].weight.detach().to(torch.bfloat16).t()
    assert (
        resolve_pack_group_size(
            frozen_copy,
            protected_storage_ptrs=protected_ptrs,
            protected_cast_weight_shapes=cast_shapes,
            min_numel=1024,
        )
        is None
    )

    # Zero-byte CPU-offloaded BF16 weight view must bypass without touching freed GPU storage.
    bf16_layer = nn.Linear(256, 256, bias=False).to(torch.bfloat16)
    offloaded_view = bf16_layer.weight.detach()
    with torch.no_grad():
        bf16_layer.weight.untyped_storage().resize_(0)
    assert 0 not in collect_protected_storage_ptrs(bf16_layer)
    assert (
        resolve_pack_group_size(
            offloaded_view, protected_storage_ptrs=collect_protected_storage_ptrs(bf16_layer), min_numel=1024
        )
        is None
    )

    # Registered external storage provider is honored.
    extra_buf = torch.randn(64, 256, dtype=torch.bfloat16)
    extra_ptr = extra_buf.untyped_storage().data_ptr()
    providers_before = list(coat_mod._protected_storage_providers)
    try:
        register_protected_storage_provider(lambda: (extra_ptr,))
        assert extra_ptr in collect_protected_storage_ptrs(None)
    finally:
        coat_mod._protected_storage_providers[:] = providers_before

    # Direct packing and lossless checkpoint input preservation inside COAT context.
    act = torch.randn(32, 256, dtype=torch.bfloat16, requires_grad=True)
    with coat_actcomp_context(None, enabled=True, min_numel=1024):
        direct = pack_active_coat_activation(act, align_dim=256)
        assert direct is not None and direct.orig_shape == (32, 256)
        with preserve_coat_checkpoint_input(act):
            assert not is_coat_actcomp_context_active()


def test_triton_jit_kernels_avoid_non_constexpr_module_globals():
    """Guard against Triton ``NameError: Cannot access global variable ...`` inside ``@triton.jit`` kernels."""
    forbidden = {"COAT_FP8_MAX", "COAT_SCALE_MIN", "COAT_DEFAULT_GROUP_SIZE", "COAT_FALLBACK_GROUP_SIZE"}
    tree = ast.parse(inspect.getsource(coat_mod))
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
        assert not (loaded & forbidden), f"{node.name} references forbidden globals: {sorted(loaded & forbidden)}"


def test_bypass_hook_returns_detached_alias_without_retaining_abandoned_graph():
    """An op saving its own bypassed output must not retain a reference cycle if backward never runs."""

    class _SaveOwnOutput(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            out = x * 2.0
            ctx.save_for_backward(out)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
            (out,) = ctx.saved_tensors
            return grad_out * (out.detach() * 0.0 + 2.0)

    def _run_abandoned() -> weakref.ref:
        x = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)
        with coat_actcomp_context(None, enabled=True, min_numel=10**9):
            out = _SaveOwnOutput.apply(x)
        return weakref.ref(out)

    ref = _run_abandoned()
    gc.collect()
    assert ref() is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
