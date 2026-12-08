#!/usr/bin/env python
"""CPU and CUDA-conditional tests for lazy centered-RMSNorm COAT references, backward COAT unpack deduplication,
sigmoid-gate pack-cache reuse, and direct-unpack multi-branch Philox4x32-7 LoRA dropout."""

from __future__ import annotations

import ast
import contextlib
import copy
import gc
import inspect
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
except ImportError:  # pragma: no cover - CPU-only hosts without real Triton compiler
    triton = None
    GPUTarget = None
    ASTSource = None

import halo.kernels.coat_actcomp as coat_mod
import halo.kernels.lora_dropout as dropout_mod
import halo.kernels.muse_glimmer as muse_mod
from halo.env import coat_lazy_norm_enabled, env_pinned, lora_multibranch_dropout_enabled
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    CoatActCompStats,
    _reset_observed_lazy_centered_norm,
    coat_actcomp_context,
    has_observed_lazy_centered_norm,
    lookup_active_coat_packed,
    lookup_active_lazy_centered_norm,
    unpack_lazy_centered_norm_to_bf16,
)
from halo.kernels.fused_lora import maybe_fused_multibranch_lora
from halo.kernels.lora_dropout import (
    _get_lora_dropout_seed_counter,
    reset_lora_dropout_seed_counter,
)
from halo.kernels.muse_glimmer import centered_rms_norm, sigmoid_gate
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import (
    STEP3_LAZY_NORM_COAT_SCALE_MIN,
    STEP3_SCALE_MIN,
    InvocationCheckpointingPlan,
    StepMemory,
    calibrate_step3_activation_scale,
    resolve_step3_refinement,
)
from halo.models.peft_adapters import patch_peft_lora_linear


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, (
        f"shape/dtype mismatch ({label}): {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
    )
    if actual.dtype == torch.bfloat16:
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)), f"bf16 bit mismatch ({label})"
    elif actual.dtype == torch.float32:
        assert torch.equal(actual.view(torch.uint32), expected.view(torch.uint32)), f"fp32 bit mismatch ({label})"
    else:
        assert torch.equal(actual, expected), f"tensor mismatch ({label})"


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


@contextlib.contextmanager
def _count_coat_ops():
    counts = {"pack": 0, "unpack": 0, "lazy_unpack": 0}
    unpacked_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    orig_pack = coat_mod.pack_bf16_to_coat_fp8
    orig_unpack = coat_mod.unpack_coat_fp8_to_bf16
    orig_lazy_unpack = coat_mod.unpack_lazy_centered_norm_to_bf16

    def _counting_pack(*args, **kwargs):
        counts["pack"] += 1
        return orig_pack(*args, **kwargs)

    def _counting_unpack(*args, **kwargs):
        counts["unpack"] += 1
        out = orig_unpack(*args, **kwargs)
        unpacked_refs.append(weakref.ref(out))
        return out

    def _counting_lazy_unpack(*args, **kwargs):
        counts["lazy_unpack"] += 1
        out = orig_lazy_unpack(*args, **kwargs)
        unpacked_refs.append(weakref.ref(out))
        return out

    coat_mod.pack_bf16_to_coat_fp8 = _counting_pack
    coat_mod.unpack_coat_fp8_to_bf16 = _counting_unpack
    coat_mod.unpack_lazy_centered_norm_to_bf16 = _counting_lazy_unpack
    try:
        yield counts, unpacked_refs
    finally:
        coat_mod.pack_bf16_to_coat_fp8 = orig_pack
        coat_mod.unpack_coat_fp8_to_bf16 = orig_unpack
        coat_mod.unpack_lazy_centered_norm_to_bf16 = orig_lazy_unpack


class _SaveOutputLikeFlashAttention(torch.autograd.Function):
    """Minimal autograd op saving its own 4D output tensor, mirroring FlashAttention saved-output behavior."""

    @staticmethod
    def forward(ctx, x_4d: torch.Tensor) -> torch.Tensor:
        out = (x_4d * 0.9 + 0.05).contiguous()
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (saved_out,) = ctx.saved_tensors
        return grad_out * (saved_out * 0.0 + 0.9)


class _MutatingBackwardConsumer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, corrupt_saved: bool) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.corrupt_saved = corrupt_saved
        return x @ w.t()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (saved_x,) = ctx.saved_tensors
        grad_w = grad_out.t() @ saved_x
        if ctx.corrupt_saved:
            saved_x.mul_(0.0).add_(42.0)
        return None, grad_w, None


def _tiny_muse_lora_layer(*, dropout_p: float = 0.05, width: int = 256) -> nn.Module:
    patch_peft_lora_linear()
    cfg = MuseGlimmerTextConfig(
        vocab_size=256,
        hidden_size=width,
        intermediate_size=width * 2,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=width // 4,
        layer_types=["full_attention"],
        layer_rope_theta=[0.0],
        sliding_window=128,
        max_position_embeddings=256,
    )
    cfg._attn_implementation = "eager"
    layer = MuseGlimmerTextDecoderLayer(cfg, layer_idx=0)
    layer = get_peft_model(
        layer,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=dropout_p,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        ),
    ).to(torch.bfloat16)
    layer.config = cfg
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.02)
    apply_muse_glimmer_pointwise(layer)
    layer.train()
    return layer


def _make_lora_branch_modules(
    n_branches: int,
    *,
    in_dim: int = 256,
    out_dims: tuple[int, ...] = (256, 128, 128),
    rank: int = 16,
    dropout_p: float = 0.05,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.ModuleList:
    patch_peft_lora_linear()
    container = nn.Module()
    names = [f"proj_{i}" for i in range(n_branches)]
    for i, name in enumerate(names):
        setattr(container, name, nn.Linear(in_dim, out_dims[i], bias=False))
    peft_container = get_peft_model(
        container,
        LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=dropout_p, target_modules=names, bias="none"),
    ).to(dtype)
    with torch.no_grad():
        for name, param in peft_container.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.03)
    peft_container.train()
    return nn.ModuleList([getattr(peft_container.base_model.model, name) for name in names])


def test_env_gates_default_on_and_toggle():
    with env_pinned("HALO_COAT_LAZY_NORM", ""):
        assert coat_lazy_norm_enabled() is True
    with env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", ""):
        assert lora_multibranch_dropout_enabled() is False
    for raw, expected in (("0", False), ("false", False), ("off", False), ("1", True), ("true", True), ("on", True)):
        with env_pinned("HALO_COAT_LAZY_NORM", raw):
            assert coat_lazy_norm_enabled() is expected
        with env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", raw):
            assert lora_multibranch_dropout_enabled() is expected


@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
def test_lazy_centered_norm_ref_zero_pack_unpack_dedup_and_memory_accounting(group_size: int):
    """Centered RMSNorm output consumed by 3 sibling linears produces 0 generic COAT packs, deduplicates its lazy
    backward unpack to 1 call, releases all cached unpack tensors immediately after the last sibling, and matches
    baseline gradients with cosine >= 0.999."""
    torch.manual_seed(17)
    width = 256 if group_size == 32 else 144
    x_init = torch.randn(2, 12, width, dtype=torch.bfloat16)
    w_norm_init = torch.randn(width, dtype=torch.bfloat16) * 0.1
    projs_ref = nn.ModuleList([nn.Linear(width, 64, bias=False).to(torch.bfloat16) for _ in range(3)])
    projs_cand = copy.deepcopy(projs_ref)
    g_out = torch.randn(2, 12, 64, dtype=torch.bfloat16)

    def _run(projs: nn.ModuleList, lazy_flag: str):
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        w_norm = w_norm_init.clone().requires_grad_(False)
        with (
            _count_coat_ops() as (counts, unpacked_refs),
            env_pinned("HALO_COAT_LAZY_NORM", lazy_flag),
            coat_actcomp_context(
                projs, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16, stats=stats
            ),
        ):
            h = centered_rms_norm(x, w_norm, 1e-6)
            assert (lookup_active_lazy_centered_norm(h) is not None) == (lazy_flag == "1")
            out = projs[0](h) + projs[1](h) + projs[2](h)
            out.backward(g_out)
        gc.collect()
        assert all(ref() is None for ref in unpacked_refs), "cached unpack tensor leaked past backward"
        return (
            out.detach(),
            x.grad.detach(),
            [p.weight.grad.detach().clone() for p in projs],
            counts,
            stats,
        )

    out_off, dx_off, dw_off, counts_off, stats_off = _run(projs_ref, "0")
    out_on, dx_on, dw_on, counts_on, stats_on = _run(projs_cand, "1")

    _assert_bits_equal(out_on, out_off, "lazy norm forward out")
    assert counts_off["pack"] == 1 and counts_off["unpack"] == 3
    assert counts_on["pack"] == 0, counts_on
    assert counts_on["lazy_unpack"] == 1, counts_on
    assert stats_on.lazy_norm_hit_count == 3
    assert stats_on.lazy_norm_saved_bytes == 3 * (x_init.numel() + (x_init.numel() // group_size) * 4)
    assert stats_on.unpack_dedup_hit_count == 2
    assert stats_on.compressed_bytes < stats_off.compressed_bytes
    assert _cosine(dx_on, dx_off) >= 0.999
    for idx, (ga, gb) in enumerate(zip(dw_on, dw_off, strict=True)):
        assert _cosine(ga, gb) >= 0.999, f"branch {idx} dW cosine too low"


def test_lazy_norm_residual_and_mutation_and_retain_graph_safety():
    """Verify residual-fused norms never register lazy refs, in-place norm-output mutations miss cleanly, in-place
    weight mutations fail loud, abandoned graphs leak nothing, mutating backward consumers do not corrupt siblings,
    and retain_graph=True replays cleanly."""
    torch.manual_seed(23)
    x = torch.randn(2, 8, 256, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn_like(x)
    w = torch.randn(256, dtype=torch.bfloat16) * 0.1

    # 1. Residual-fused centered norm must NOT register a lazy norm ref.
    with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        y_res = centered_rms_norm(x, w, 1e-6, residual=res)
        assert lookup_active_lazy_centered_norm(y_res) is None

    # 2. In-place mutation of norm output invalidates lazy norm lookup via _version.
    with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        y = centered_rms_norm(x, w, 1e-6)
        assert lookup_active_lazy_centered_norm(y) is not None
        with torch.no_grad():
            y.detach().add_(1.0)
        assert lookup_active_lazy_centered_norm(y) is None

    # 3. In-place mutation of weight before lazy unpack fails loud with RuntimeError.
    w_mut = w.clone()
    with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        y_mut = centered_rms_norm(x, w_mut, 1e-6)
        ref = lookup_active_lazy_centered_norm(y_mut)
        assert ref is not None
        with torch.no_grad():
            w_mut.add_(0.5)
        with pytest.raises(RuntimeError, match="in-place mutation"):
            unpack_lazy_centered_norm_to_bf16(ref)

    # 4. Mutating backward consumer invalidates shared unpack slot via _version so sibling stays clean.
    w1 = torch.randn(32, 256, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(32, 256, dtype=torch.bfloat16, requires_grad=True)
    w1_ref = w1.detach().clone().requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)
    g = torch.randn(16, 32, dtype=torch.bfloat16)
    for flag, a, b in (("0", w1_ref, w2_ref), ("1", w1, w2)):
        xi = x.detach().reshape(-1, 256).clone().requires_grad_(True)
        with (
            env_pinned("HALO_COAT_LAZY_NORM", flag),
            coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16),
        ):
            o1 = _MutatingBackwardConsumer.apply(xi, a, False)
            o2 = _MutatingBackwardConsumer.apply(xi, b, True)
            (o1 + o2).backward(g)
    _assert_bits_equal(w1.grad, w1_ref.grad, "mutating sibling w1.grad")
    _assert_bits_equal(w2.grad, w2_ref.grad, "mutating sibling w2.grad")

    # 5. Abandoned graph + retain_graph=True both clean up with zero leaks.
    lin1 = nn.Linear(256, 32, bias=False).to(torch.bfloat16)
    lin2 = nn.Linear(256, 32, bias=False).to(torch.bfloat16)
    with _count_coat_ops() as (counts, refs):
        with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
            h = centered_rms_norm(x.detach().clone().requires_grad_(True), w, 1e-6)
            out = lin1(h) + lin2(h)
            out.sum().backward(retain_graph=True)
            out.sum().backward()
        del out, h
        gc.collect()
    assert counts["lazy_unpack"] == 3  # 1 deduped unpack on pass 1 + 2 clean unpacks on pass 2
    assert all(r() is None for r in refs)


@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
def test_sigmoid_gate_reuses_pack_cache_across_contiguous_reshaped_attention_output(group_size: int):
    """When FlashAttention-style 4D output (B, S, H, D) is COAT-packed and reshaped to 3D (B, S, H*D) for
    sigmoid_gate, _SigmoidGate reuses the exact cached (q_data, scales) storage with 0 duplicate allocation and
    bitwise identical outputs and gradients."""
    torch.manual_seed(37)
    head_dim = 64 if group_size == 32 else 48
    n_heads = 4
    attn_in_init = torch.randn(2, 8, n_heads, head_dim, dtype=torch.bfloat16)
    gate_init = torch.randn(2, 8, n_heads * head_dim, dtype=torch.bfloat16)
    grad_out = torch.randn_like(gate_init)

    def _run(lazy_flag: str):
        stats = CoatActCompStats()
        attn_in = attn_in_init.clone().requires_grad_(True)
        gate = gate_init.clone().requires_grad_(True)
        with (
            env_pinned("HALO_COAT_LAZY_NORM", lazy_flag),
            coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16, stats=stats),
        ):
            fa_out_4d = _SaveOutputLikeFlashAttention.apply(attn_in)
            fa_out_3d = fa_out_4d.reshape(2, 8, n_heads * head_dim).contiguous()
            cached = lookup_active_coat_packed(fa_out_3d, group_size=group_size)
            assert (cached is not None) == (lazy_flag == "1")
            out = sigmoid_gate(fa_out_3d, gate)
            saved_ptrs = [t.data_ptr() for t in out.grad_fn.saved_tensors if t is not None]
            if cached is not None:
                assert cached.q_data.data_ptr() in saved_ptrs
                assert cached.scales.data_ptr() in saved_ptrs
            out.backward(grad_out)
        return out.detach(), attn_in.grad.detach(), gate.grad.detach(), stats

    out_off, dattn_off, dgate_off, stats_off = _run("0")
    out_on, dattn_on, dgate_on, stats_on = _run("1")

    # Baseline packs fa_out twice (once in FA hook, once in _SigmoidGate) + gate = 3 packs; reuse packs only 2.
    assert stats_off.packed_count == 3 and stats_off.dedup_hit_count == 0
    assert stats_on.packed_count == 2 and stats_on.dedup_hit_count == 1
    assert stats_on.compressed_bytes < stats_off.compressed_bytes
    _assert_bits_equal(out_on, out_off, "sigmoid_gate pack-cache out")
    _assert_bits_equal(dattn_on, dattn_off, "sigmoid_gate pack-cache dattn")
    _assert_bits_equal(dgate_on, dgate_off, "sigmoid_gate pack-cache dgate")


@pytest.mark.parametrize("n_branches", [2, 3])
@pytest.mark.parametrize("coat_enabled", [False, True])
def test_multibranch_philox_qkv_and_gu_forward_bitwise_and_bwd_da_parity(n_branches: int, coat_enabled: bool):
    """Multi-branch QKV (3-way) and GU (2-way) Philox4x32-7 match sequential single-branch forward bit-for-bit on
    both COAT=OFF and COAT=ON, preserve exact seed counter increments, skip BF16 x_norm materialization on COAT=ON,
    and keep backward dW_A cosine >= 0.999."""
    torch.manual_seed(53 + n_branches)
    out_dims = (256, 128, 128) if n_branches == 3 else (512, 512)
    ref_mods = _make_lora_branch_modules(n_branches, in_dim=256, out_dims=out_dims, rank=16, dropout_p=0.1)
    cand_mods = copy.deepcopy(ref_mods)

    x_init = torch.randn(2, 12, 256, dtype=torch.bfloat16)
    w_norm_init = torch.randn(256, dtype=torch.bfloat16) * 0.1
    grad_outs = [torch.randn(2, 12, d, dtype=torch.bfloat16) for d in out_dims]

    def _run(mods: nn.ModuleList, *, multibranch_flag: str, lazy_flag: str):
        reset_lora_dropout_seed_counter(torch.device("cpu"), 200)
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        w_norm = w_norm_init.clone().requires_grad_(False)
        scoped = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))

        def _body(inp: torch.Tensor):
            h = centered_rms_norm(inp, w_norm, 1e-6)
            fused = maybe_fused_multibranch_lora(h, tuple(mods))
            if fused is not None:
                return fused
            return tuple(m(h) for m in mods)

        with (
            _count_coat_ops() as (counts, _),
            env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", multibranch_flag),
            env_pinned("HALO_COAT_LAZY_NORM", lazy_flag),
            coat_actcomp_context(
                mods, enabled=coat_enabled, group_size=32, min_numel=1, min_last_dim=128, stats=stats
            ),
        ):
            outs = scoped(_body, x)
            torch.autograd.backward(outs, grad_outs)
        counter_after = int(_get_lora_dropout_seed_counter(torch.device("cpu")).item())
        grads = {name: p.grad.detach().clone() for name, p in mods.named_parameters() if p.requires_grad}
        return [o.detach() for o in outs], x.grad.detach(), grads, counter_after, counts, stats

    outs_ref, dx_ref, grads_ref, cnt_ref, counts_ref, _ = _run(ref_mods, multibranch_flag="0", lazy_flag="0")
    outs_cand, dx_cand, grads_cand, cnt_cand, counts_cand, stats_cand = _run(
        cand_mods, multibranch_flag="1", lazy_flag="1"
    )

    assert cnt_cand == cnt_ref == 200 + n_branches
    for i, (oc, oref) in enumerate(zip(outs_cand, outs_ref, strict=True)):
        _assert_bits_equal(oc, oref, f"branch={n_branches} coat={coat_enabled} fwd out[{i}]")
    assert _cosine(dx_cand, dx_ref) >= 0.9995
    for name in grads_ref:
        cos = _cosine(grads_cand[name], grads_ref[name])
        assert cos >= 0.999, (name, cos)
    if coat_enabled:
        assert counts_ref["pack"] >= 1
        assert counts_cand["pack"] == 0, counts_cand
        assert stats_cand.lazy_norm_hit_count == 1
    else:
        assert counts_cand["pack"] == 0 and counts_cand["unpack"] == 0


def test_multibranch_philox_recompute_scope_and_partial_grad_safety():
    """Checkpointed multi-branch QKV replays bit-exact forward and gradients under RecomputeScope, and partial output
    differentiation (None gradients on unused branches) completes cleanly."""
    torch.manual_seed(71)
    mods_ckpt = _make_lora_branch_modules(3, in_dim=256, out_dims=(256, 128, 128), rank=8, dropout_p=0.15)
    mods_eager = copy.deepcopy(mods_ckpt)
    x_init = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    g_outs = [torch.randn(2, 8, d, dtype=torch.bfloat16) for d in (256, 128, 128)]

    ckpt_fn = scoped_checkpoint_func(
        lambda fn, *a, **kw: checkpoint(fn, *a, use_reentrant=False, preserve_rng_state=False)
    )
    eager_fn = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))

    with env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", "1"):
        reset_lora_dropout_seed_counter(torch.device("cpu"), 300)
        x1 = x_init.clone().requires_grad_(True)
        outs1 = ckpt_fn(lambda inp: maybe_fused_multibranch_lora(inp, tuple(mods_ckpt)), x1)
        torch.autograd.backward(outs1, g_outs)
        assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == 303

        reset_lora_dropout_seed_counter(torch.device("cpu"), 300)
        x2 = x_init.clone().requires_grad_(True)
        outs2 = eager_fn(lambda inp: maybe_fused_multibranch_lora(inp, tuple(mods_eager)), x2)
        torch.autograd.backward(outs2, g_outs)
        assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == 303

        for i in range(3):
            _assert_bits_equal(outs1[i].detach(), outs2[i].detach(), f"recompute out[{i}]")
        _assert_bits_equal(x1.grad.detach(), x2.grad.detach(), "recompute dx")
        for (name, p1), (_, p2) in zip(mods_ckpt.named_parameters(), mods_eager.named_parameters(), strict=True):
            if p1.requires_grad:
                _assert_bits_equal(p1.grad.detach(), p2.grad.detach(), f"recompute grad {name}")

        # Partial backward: only branch 0 receives gradient (branches 1 and 2 get None).
        mods_ckpt.zero_grad(set_to_none=True)
        xp = x_init.clone().requires_grad_(True)
        q, _, _ = maybe_fused_multibranch_lora(xp, tuple(mods_ckpt))
        q.sum().backward()
        assert xp.grad is not None


def test_full_muse_decoder_layer_lazy_norm_coat_and_multibranch_end_to_end():
    """Full Muse Glimmer LoRA decoder layer with dropout=0.05 produces bit-exact forward output, eliminates lazy-norm
    COAT packs, and maintains gradient cosine >= 0.999 across every adapter parameter."""
    torch.manual_seed(83)
    ref_layer = _tiny_muse_lora_layer(dropout_p=0.05, width=256)
    cand_layer = copy.deepcopy(ref_layer)
    apply_muse_glimmer_pointwise(cand_layer)

    x_init = torch.randn(2, 12, 256, dtype=torch.bfloat16)
    cos = torch.ones(2, 12, 64, dtype=torch.bfloat16)
    sin = torch.zeros(2, 12, 64, dtype=torch.bfloat16)
    g_out = torch.randn(2, 12, 256, dtype=torch.bfloat16)

    def _run(layer: nn.Module, *, enable_new: str):
        reset_lora_dropout_seed_counter(torch.device("cpu"), 500)
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        scoped = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))
        with (
            _count_coat_ops() as (counts, _),
            env_pinned("HALO_COAT_LAZY_NORM", enable_new),
            coat_actcomp_context(layer, enabled=True, group_size=32, min_numel=1, min_last_dim=16, stats=stats),
        ):
            out = scoped(lambda inp: layer(inp, position_embeddings=(cos, sin)), x)
            out.backward(g_out)
        grads = {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.requires_grad}
        return out.detach(), x.grad.detach(), grads, counts, stats

    out_ref, dx_ref, grads_ref, counts_ref, stats_ref = _run(ref_layer, enable_new="0")
    out_cand, dx_cand, grads_cand, counts_cand, stats_cand = _run(cand_layer, enable_new="1")

    _assert_bits_equal(out_cand, out_ref, "full muse layer forward")
    assert stats_cand.lazy_norm_hit_count >= 2
    assert counts_cand["pack"] < counts_ref["pack"], (counts_cand, counts_ref)
    assert stats_cand.compressed_bytes < stats_ref.compressed_bytes
    assert _cosine(dx_cand, dx_ref) >= 0.999
    for name in grads_ref:
        cos_val = _cosine(grads_cand[name], grads_ref[name])
        assert cos_val >= 0.999, (name, cos_val)


def test_non_muse_standard_rmsnorm_fallback_safety():
    """Models using standard nn.RMSNorm (not centered RMSNorm) never register LazyCenteredNormCoatRef and still run
    cleanly with backward unpack deduplication and zero gradient regression."""
    torch.manual_seed(91)
    norm = nn.RMSNorm(256).to(torch.bfloat16)
    norm.weight.requires_grad_(False)
    projs_ref = _make_lora_branch_modules(3, in_dim=256, out_dims=(256, 128, 128), rank=8, dropout_p=0.05)
    projs_cand = copy.deepcopy(projs_ref)
    x_init = torch.randn(2, 12, 256, dtype=torch.bfloat16)
    grad_outs = [torch.randn(2, 12, d, dtype=torch.bfloat16) for d in (256, 128, 128)]

    def _run(projs: nn.ModuleList, flag: str):
        reset_lora_dropout_seed_counter(torch.device("cpu"), 600)
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        scoped = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))
        with (
            env_pinned("HALO_COAT_LAZY_NORM", flag),
            env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", flag),
            coat_actcomp_context(projs, enabled=True, group_size=32, min_numel=1, min_last_dim=16, stats=stats),
        ):
            h = norm(x)
            assert lookup_active_lazy_centered_norm(h) is None
            outs = scoped(lambda inp: tuple(m(inp) for m in projs), h)
            torch.autograd.backward(outs, grad_outs)
        grads = {n: p.grad.detach().clone() for n, p in projs.named_parameters() if p.requires_grad}
        return [o.detach() for o in outs], x.grad.detach(), grads, stats

    outs_off, dx_off, grads_off, _ = _run(projs_ref, "0")
    outs_on, dx_on, grads_on, stats_on = _run(projs_cand, "1")

    assert stats_on.lazy_norm_hit_count == 0
    assert stats_on.unpack_dedup_hit_count == 2
    for i in range(3):
        _assert_bits_equal(outs_on[i], outs_off[i], f"non-muse out[{i}]")
    _assert_bits_equal(dx_on, dx_off, "non-muse dx")
    for name in grads_off:
        _assert_bits_equal(grads_on[name], grads_off[name], f"non-muse grad {name}")


def test_step3_calibration_accommodates_lazy_norm_coat_layer_footprint():
    """Default STEP3_SCALE_MIN stays 0.55 for non-Muse / COAT-off / flag-off runs, while lazy centered-norm COAT
    applies STEP3_LAZY_NORM_COAT_SCALE_MIN (0.40) only when active so a 52-layer model relaxes to 0/52 checkpointed."""
    assert STEP3_SCALE_MIN == 0.55
    assert STEP3_LAZY_NORM_COAT_SCALE_MIN == 0.40
    # Default calibrate_step3_activation_scale clamps at 0.55.
    default_scale = calibrate_step3_activation_scale(
        full_ckpt_peak=45_000_000_000,
        step2_predicted_peak=75_000_000_000,
        step3_actual_alloc_peak=57_600_000_000,
        activation_base_peak=45_000_000_000,
        head_phase_peak=45_000_000_000,
        expected_activation_delta=30_000_000_000,
    )
    assert default_scale == pytest.approx(0.55)

    step2_step = StepMemory(
        peak=45_000_000_000,
        head_phase_peak=45_000_000_000,
        backward_peak=45_000_000_000,
        layer_recompute_bytes=1_850_000_000,
        layer_input_bytes=136_000_000,
        reserved_peak=46_000_000_000,
        non_torch_bytes=1_000_000_000,
    )
    step2_plan = InvocationCheckpointingPlan(
        layer_passes=(1,) * 52,
        invocation_checkpoints=(True,) * 20 + (False,) * 32,
        predicted_peak_bytes=99_848_000_000,
        budget_bytes=92_000_000_000,
    )
    step3_kwargs = {
        "step3_allocated_peak": 68_000_000_000,
        "step3_reserved_peak": 69_000_000_000,
        "total_device_bytes": 102_000_000_000,
        "non_torch_bytes": 1_000_000_000,
        "coat_active": True,
    }
    # Without live lazy-norm COAT active (non-Muse) or with COAT off, scale clamps to 0.55.
    _reset_observed_lazy_centered_norm()
    res_non_muse = resolve_step3_refinement(step2_step, step2_plan, **step3_kwargs)
    assert res_non_muse.scale == pytest.approx(0.55)
    res_coat_off = resolve_step3_refinement(
        step2_step, step2_plan, **{**step3_kwargs, "coat_active": False, "lazy_norm_coat_active": True}
    )
    assert res_coat_off.scale == pytest.approx(0.55)

    # Warmup-only centered RMSNorm (no consumer hit) must NOT trip the lazy-norm hit counter or 0.40 floor.
    x_obs = torch.randn(2, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    w_obs = torch.zeros(128, dtype=torch.bfloat16)
    with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        _ = centered_rms_norm(x_obs, w_obs, 1e-6)
    assert not has_observed_lazy_centered_norm()
    res_warmup_only = resolve_step3_refinement(step2_step, step2_plan, **step3_kwargs)
    assert res_warmup_only.scale == pytest.approx(0.55)

    # Live consumer hit under COAT records a hit; passing lazy_norm_coat_active=True enables 0.40 only when flag=1.
    lin_obs = nn.Linear(128, 32, bias=False).to(torch.bfloat16)
    with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        _ = lin_obs(centered_rms_norm(x_obs, w_obs, 1e-6))
    assert has_observed_lazy_centered_norm()
    with env_pinned("HALO_COAT_LAZY_NORM", "0"):
        res_flag_off = resolve_step3_refinement(
            step2_step, step2_plan, **{**step3_kwargs, "lazy_norm_coat_active": True}
        )
        assert res_flag_off.scale == pytest.approx(0.55)
    with env_pinned("HALO_COAT_LAZY_NORM", "1"):
        res_muse = resolve_step3_refinement(step2_step, step2_plan, **{**step3_kwargs, "lazy_norm_coat_active": True})
        assert 0.45 <= res_muse.scale < 0.50, res_muse.scale
        assert res_muse.plan.checkpointed_invocations == 0


def test_lazy_norm_cached_unpack_validates_weight_version_between_siblings():
    """Mutating centered RMSNorm weight after sibling 1 caches an unpack must raise before sibling 2 reuses it."""
    torch.manual_seed(141)
    x = torch.randn(2, 8, 256, dtype=torch.bfloat16, requires_grad=True)
    w_norm = torch.randn(256, dtype=torch.bfloat16) * 0.1
    lin1 = nn.Linear(256, 32, bias=False).to(torch.bfloat16)
    lin2 = nn.Linear(256, 32, bias=False).to(torch.bfloat16)
    mutated = False

    def _mutate_weight_once(_grad):
        nonlocal mutated
        if not mutated:
            mutated = True
            with torch.no_grad():
                w_norm.add_(1.0)

    lin2.weight.register_hook(_mutate_weight_once)
    lin1.weight.register_hook(_mutate_weight_once)
    with _count_coat_ops() as (counts, _):
        with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
            h = centered_rms_norm(x, w_norm, 1e-6)
            y1 = lin1(h)
            y2 = lin2(h)
            with pytest.raises(RuntimeError, match="in-place mutation"):
                (y1 + y2).sum().backward()
    assert mutated and counts["lazy_unpack"] == 1


def test_partial_sibling_backward_releases_cached_unpack_on_task_completion():
    """Backpropagating only one of two sibling consumers releases the cached BF16 unpack at backward end."""
    torch.manual_seed(149)
    x = torch.randn(2, 8, 256, dtype=torch.bfloat16, requires_grad=True)
    w_norm = torch.randn(256, dtype=torch.bfloat16) * 0.1
    lin1 = nn.Linear(256, 32, bias=False).to(torch.bfloat16)
    lin2 = nn.Linear(256, 32, bias=False).to(torch.bfloat16)

    with _count_coat_ops() as (counts, refs):
        with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
            h = centered_rms_norm(x, w_norm, 1e-6)
            y1 = lin1(h)
            y2 = lin2(h)
        # Backpropagate only y1 while y2 (the unused sibling) stays alive; queue_callback must clear unpack_lru.
        y1.sum().backward()
        gc.collect()
        assert counts["lazy_unpack"] == 1
        assert all(ref() is None for ref in refs), "unused sibling left cached BF16 unpack pinned in LRU"
        del y2


def test_multibranch_unused_sibling_keeps_none_adapter_grads():
    """Unused sibling outputs in _FusedMultiBranchLoraLinearFunction must keep .grad as None (never zero tensors)."""
    torch.manual_seed(157)
    mods = _make_lora_branch_modules(3, in_dim=256, out_dims=(256, 128, 128), rank=8, dropout_p=0.1)
    x = torch.randn(2, 8, 256, dtype=torch.bfloat16, requires_grad=True)
    mods.zero_grad(set_to_none=True)

    with env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", "1"):
        q, k, v = maybe_fused_multibranch_lora(x, tuple(mods))
        q.sum().backward()

    assert x.grad is not None
    assert any(p.grad is not None for p in mods[0].parameters() if p.requires_grad)
    for unused_idx in (1, 2):
        for name, param in mods[unused_idx].named_parameters():
            if param.requires_grad:
                assert param.grad is None, f"unused branch {unused_idx} param {name} materialized non-None grad"
    del k, v


def test_new_triton_kernels_static_guardrails():
    """Verify zero forbidden non-constexpr globals and zero capture-unsafe host syncs in new Triton kernels."""
    forbidden_globals = {
        "COAT_FP8_MAX",
        "COAT_SCALE_MIN",
        "COAT_DEFAULT_GROUP_SIZE",
        "COAT_FALLBACK_GROUP_SIZE",
        "COAT_FP8_DTYPE",
        "_PHILOX_ROUNDS",
        "_PHILOX_CHUNK",
        "_PHILOX_GROUP",
    }
    expected = {
        coat_mod: {"_lazy_centered_norm_unpack_kernel"},
        muse_mod: {"_sigmoid_gate_fwd_pack_gate_only_coat_fp8_kernel"},
        dropout_mod: {
            "_philox_dropout_multibranch_fwd_kernel",
            "_lazy_norm_philox_dropout_multibranch_bwd_kernel",
        },
    }
    for mod, names in expected.items():
        tree = ast.parse(inspect.getsource(mod))
        found: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name not in names:
                continue
            found.add(node.name)
            loaded = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            assert not (loaded & forbidden_globals), (node.name, sorted(loaded & forbidden_globals))
            has_dns = any(
                isinstance(d, ast.Call) and any(kw.arg == "do_not_specialize" for kw in d.keywords)
                for d in node.decorator_list
            )
            assert has_dns, f"{node.name} must declare do_not_specialize"
        assert found == names, (mod.__name__, names - found)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_branches", [2, 3])
def test_cuda_multibranch_philox_and_lazy_norm_direct_unpack_parity(n_branches: int):
    """On CUDA, direct-unpack multi-branch Philox4x32-7 matches sequential forward bit-for-bit, emits zero BF16
    x_norm unpacks, and matches backward dW_A with cosine >= 0.999."""
    device = torch.device("cuda")
    torch.manual_seed(113 + n_branches)
    out_dims = (512, 256, 256) if n_branches == 3 else (512, 512)
    ref_mods = _make_lora_branch_modules(n_branches, in_dim=512, out_dims=out_dims, rank=16, dropout_p=0.05).to(device)
    cand_mods = copy.deepcopy(ref_mods)

    x_init = torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16)
    w_norm_init = torch.randn(512, device=device, dtype=torch.bfloat16) * 0.1
    grad_outs = [torch.randn(2, 16, d, device=device, dtype=torch.bfloat16) for d in out_dims]

    def _run(mods: nn.ModuleList, flag: str):
        reset_lora_dropout_seed_counter(device, 700)
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        w_norm = w_norm_init.clone().requires_grad_(False)
        with (
            _count_coat_ops() as (counts, _),
            env_pinned("HALO_COAT_LAZY_NORM", flag),
            env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", flag),
            coat_actcomp_context(mods, enabled=True, group_size=32, min_numel=1, min_last_dim=128, stats=stats),
        ):
            h = centered_rms_norm(x, w_norm, 1e-6)
            fused = maybe_fused_multibranch_lora(h, tuple(mods))
            outs = fused if fused is not None else tuple(m(h) for m in mods)
            torch.autograd.backward(outs, grad_outs)
        torch.cuda.synchronize(device)
        grads = {n: p.grad.detach().clone() for n, p in mods.named_parameters() if p.requires_grad}
        return [o.detach() for o in outs], x.grad.detach(), grads, counts, stats

    outs_ref, dx_ref, grads_ref, counts_ref, _ = _run(ref_mods, "0")
    outs_cand, dx_cand, grads_cand, counts_cand, stats_cand = _run(cand_mods, "1")

    for i in range(n_branches):
        _assert_bits_equal(outs_cand[i], outs_ref[i], f"cuda branch={n_branches} out[{i}]")
    assert counts_ref["pack"] >= 1
    assert counts_cand["pack"] == 0 and counts_cand["lazy_unpack"] == 0, counts_cand
    assert stats_cand.lazy_norm_hit_count == 1
    assert _cosine(dx_cand, dx_ref) >= 0.999
    for name in grads_ref:
        assert _cosine(grads_cand[name], grads_ref[name]) >= 0.999, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_lazy_norm_coat_and_multibranch_cuda_graph_capture_and_replay():
    """Full Muse Glimmer LoRA layer with lazy-norm COAT and multi-branch Philox4x captures cleanly into a CUDA Graph
    and replays identically across multiple steps."""
    device = torch.device("cuda")
    torch.manual_seed(131)
    layer_eager = _tiny_muse_lora_layer(dropout_p=0.05, width=256).to(device)
    layer_graph = copy.deepcopy(layer_eager)
    apply_muse_glimmer_pointwise(layer_graph)

    static_x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    static_g = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    cos = torch.ones(2, 16, 64, device=device, dtype=torch.bfloat16)
    sin = torch.zeros(2, 16, 64, device=device, dtype=torch.bfloat16)

    reset_lora_dropout_seed_counter(device, 900)
    with (
        env_pinned("HALO_COAT_LAZY_NORM", "1"),
        env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", "1"),
        coat_actcomp_context(layer_graph, enabled=True, group_size=32, min_numel=1, min_last_dim=16),
    ):
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                layer_graph.zero_grad(set_to_none=False)
                if static_x.grad is not None:
                    static_x.grad.zero_()
                out_w = layer_graph(static_x, position_embeddings=(cos, sin))
                out_w.backward(static_g)
        torch.cuda.current_stream(device).wait_stream(stream)

        reset_lora_dropout_seed_counter(device, 1000)
        graph = torch.cuda.CUDAGraph()
        layer_graph.zero_grad(set_to_none=False)
        static_x.grad.zero_()
        with torch.cuda.graph(graph):
            static_out = layer_graph(static_x, position_embeddings=(cos, sin))
            static_out.backward(static_g)

    for step in range(2):
        torch.manual_seed(2000 + step)
        fresh_x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
        fresh_g = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
        seed_val = 1100 + step * 10
        reset_lora_dropout_seed_counter(device, seed_val)
        with torch.no_grad():
            static_x.copy_(fresh_x)
            static_g.copy_(fresh_g)
            static_x.grad.zero_()
            layer_graph.zero_grad(set_to_none=False)
        graph.replay()
        torch.cuda.synchronize(device)

        reset_lora_dropout_seed_counter(device, seed_val)
        layer_eager.zero_grad(set_to_none=True)
        eager_x = fresh_x.clone().requires_grad_(True)
        with (
            env_pinned("HALO_COAT_LAZY_NORM", "1"),
            env_pinned("HALO_LORA_MULTIBRANCH_DROPOUT", "1"),
            coat_actcomp_context(layer_eager, enabled=True, group_size=32, min_numel=1, min_last_dim=16),
        ):
            eager_out = layer_eager(eager_x, position_embeddings=(cos, sin))
            eager_out.backward(fresh_g)
        torch.cuda.synchronize(device)

        _assert_bits_equal(static_out.detach(), eager_out.detach(), f"graph replay step={step} out")
        _assert_bits_equal(static_x.grad.detach(), eager_x.grad.detach(), f"graph replay step={step} dx")
        for (name, p_g), (_, p_e) in zip(layer_graph.named_parameters(), layer_eager.named_parameters(), strict=True):
            if p_e.requires_grad:
                _assert_bits_equal(p_g.grad.detach(), p_e.grad.detach(), f"graph replay step={step} grad {name}")


@pytest.mark.skipif(
    triton is None
    or GPUTarget is None
    or ASTSource is None
    or not hasattr(coat_mod._lazy_centered_norm_unpack_kernel, "arg_names"),
    reason="Real Triton compiler required",
)
def test_new_triton_kernels_sm120_no_stack_spills():
    """Compile all new Triton kernels to SM120 PTX and verify zero local stack spills."""

    def _compile_and_check(kernel, constexprs, *, fp32_ptrs=(), fp8_ptrs=(), i32_ptrs=(), fp32_scalars=()):
        signature = {}
        for name in kernel.arg_names:
            if name in constexprs:
                signature[name] = "constexpr"
            elif name in fp8_ptrs:
                signature[name] = "*fp8e4nv"
            elif name in fp32_ptrs:
                signature[name] = "*fp32"
            elif name in i32_ptrs:
                signature[name] = "*i32"
            elif name.endswith("_ptr"):
                signature[name] = "*bf16"
            elif name in fp32_scalars:
                signature[name] = "fp32"
            else:
                signature[name] = "i32"
        compiled = triton.compile(
            ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=GPUTarget("cuda", 120, 32)
        )
        ptx = compiled.asm["ptx"]
        assert "ld.local" not in ptx and "st.local" not in ptx, kernel.__name__
        assert compiled.metadata.global_scratch_size == 0, kernel.__name__

    for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
        _compile_and_check(
            coat_mod._lazy_centered_norm_unpack_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": 1024 // gs},
            fp32_ptrs={"s_ptr", "rstd_ptr"},
            fp8_ptrs={"q_ptr"},
        )
        _compile_and_check(
            muse_mod._sigmoid_gate_fwd_pack_gate_only_coat_fp8_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": muse_mod._POINTWISE_BLOCK // gs},
            fp32_ptrs={"s_gate_ptr"},
            fp8_ptrs={"q_gate_ptr"},
        )
        for n_branches in (2, 3):
            _compile_and_check(
                dropout_mod._lazy_norm_philox_dropout_multibranch_bwd_kernel,
                {"N_BRANCHES": n_branches, "GROUP_SIZE": gs, "BLOCK_M": 4, "CHUNK": 64},
                fp32_ptrs={"s_ptr", "rstd_ptr"},
                fp8_ptrs={"q_ptr"},
                i32_ptrs={"seed0_ptr", "seed1_ptr", "seed2_ptr"},
                fp32_scalars={"p", "ik"},
            )
    for n_branches in (2, 3):
        for from_base, save_snaps in ((True, True), (False, False)):
            _compile_and_check(
                dropout_mod._philox_dropout_multibranch_fwd_kernel,
                {
                    "N_BRANCHES": n_branches,
                    "FROM_BASE_SEED": from_base,
                    "SAVE_SEED_SNAPS": save_snaps,
                    "GROUPS_PER_CTA": 4,
                    "CHUNK": 64,
                    "ALIGNED_N8": True,
                },
                i32_ptrs={"seed0_ptr", "seed1_ptr", "seed2_ptr", "snap0_ptr", "snap1_ptr", "snap2_ptr"},
                fp32_scalars={"p", "ik"},
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
