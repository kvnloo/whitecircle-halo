"""CPU and CUDA-conditional tests for Muse-WS13 forward sibling COAT FP8 memoization."""

from __future__ import annotations

import contextlib
import copy
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

import halo.kernels.coat_actcomp as coat_mod
import halo.trainers.cuda_graph_runner as graph_runner_mod
from halo.env import coat_sibling_dedup_enabled, env_pinned
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    CoatActCompStats,
    PackedCoatActivation,
    coat_actcomp_context,
    preserve_coat_checkpoint_input,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing import RecomputeScope
from halo.trainers.cuda_graph_runner import CudaGraphSftRunner, GraphShapeKey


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


@contextlib.contextmanager
def _count_coat_calls():
    counts: dict[str, int] = {"pack": 0, "unpack": 0}
    packed_items: list[PackedCoatActivation] = []
    unpacked_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    orig_pack = coat_mod.pack_bf16_to_coat_fp8
    orig_unpack = coat_mod.unpack_coat_fp8_to_bf16

    def _counting_pack(*args, **kwargs):
        counts["pack"] += 1
        packed = orig_pack(*args, **kwargs)
        packed_items.append(packed)
        return packed

    def _counting_unpack(*args, **kwargs):
        counts["unpack"] += 1
        out = orig_unpack(*args, **kwargs)
        unpacked_refs.append(weakref.ref(out))
        return out

    coat_mod.pack_bf16_to_coat_fp8 = _counting_pack
    coat_mod.unpack_coat_fp8_to_bf16 = _counting_unpack
    try:
        yield counts, packed_items, unpacked_refs
    finally:
        coat_mod.pack_bf16_to_coat_fp8 = orig_pack
        coat_mod.unpack_coat_fp8_to_bf16 = orig_unpack


class _SiblingAttentionAndMlpBlock(nn.Module):
    """4-sibling attention input (q/k/v/attn_gate, with intermediate ops before attn_gate) + 2-sibling MLP (gate/up),
    plus LoRA-A + trainable base linear sharing the same live input tensor."""

    def __init__(self, hidden: int = 256, inter: int = 512, rank: int = 16, *, with_lora: bool = True):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.attn_gate = nn.Linear(hidden, hidden, bias=False)
        self.with_lora = with_lora
        if with_lora:
            self.q_lora_a = nn.Linear(hidden, rank, bias=False)
            self.q_lora_b = nn.Linear(rank, hidden, bias=False)
            nn.init.normal_(self.q_lora_b.weight, std=0.02)
        self.mlp_gate = nn.Linear(hidden, inter, bias=False)
        self.mlp_up = nn.Linear(hidden, inter, bias=False)
        self.mlp_down = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        if self.with_lora:
            q = q + self.q_lora_b(self.q_lora_a(x))
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Several intermediates between v_proj and attn_gate, mirroring QK-norm/RoPE/SDPA in Muse Glimmer.
        attn = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(
            1
        )
        gated = attn * torch.sigmoid(self.attn_gate(x))
        h2 = x + gated
        g = self.mlp_gate(h2)
        u = self.mlp_up(h2)
        return h2 + self.mlp_down(F.silu(g) * u)


class _PureFourSiblingProj(nn.Module):
    """Four projections consuming the exact same input with no intervening ops (isolates 4x pack/unpack ratio)."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.attn_gate = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_proj(x) + self.k_proj(x) + self.v_proj(x) + self.attn_gate(x)


class _PureTwoSiblingMlp(nn.Module):
    """Two projections (mlp.gate_proj, mlp.up_proj) consuming the exact same input."""

    def __init__(self, hidden: int = 256, inter: int = 512):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate_proj(x) + self.up_proj(x)


def _tiny_muse_lora_layer() -> nn.Module:
    cfg = MuseGlimmerTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["full_attention"],
        layer_rope_theta=[0.0],
        sliding_window=128,
        max_position_embeddings=256,
    )
    layer = MuseGlimmerTextDecoderLayer(cfg, layer_idx=0)
    layer = get_peft_model(
        layer,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0,
        ),
    )
    layer = layer.to(torch.bfloat16)
    apply_muse_glimmer_pointwise(layer)
    return layer


def test_env_flag_default_and_kill_switch():
    with env_pinned("HALO_COAT_SIBLING_DEDUP", ""):
        assert coat_sibling_dedup_enabled() is True
    for raw, expected in (("1", True), ("true", True), ("on", True), ("0", False), ("false", False), ("off", False)):
        with env_pinned("HALO_COAT_SIBLING_DEDUP", raw):
            assert coat_sibling_dedup_enabled() is expected


def test_four_sibling_qkv_gate_and_two_sibling_mlp_pack_unpack_reduction_and_bitwise_parity():
    torch.manual_seed(13)
    x_init = torch.randn(2, 16, 256, dtype=torch.bfloat16)

    # 1. Isolated 4-sibling q/k/v/gate: 4 packs -> 1 pack (4x reduction), 4 unpacks -> 1 unpack (4x reduction).
    ref4 = _PureFourSiblingProj(256).to(torch.bfloat16)
    cand4 = copy.deepcopy(ref4)

    def _run4(mod: nn.Module, flag: str):
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        with (
            _count_coat_calls() as (counts, _, _),
            env_pinned("HALO_COAT_SIBLING_DEDUP", flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
        ):
            with coat_actcomp_context(mod, enabled=True, min_numel=1, min_last_dim=16, stats=stats):
                out = mod(x)
                out.float().square().mean().backward()
        grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
        return out.detach(), x.grad.detach(), grads, counts, stats

    out4_off, gx4_off, g4_off, c4_off, s4_off = _run4(ref4, "0")
    out4_on, gx4_on, g4_on, c4_on, s4_on = _run4(cand4, "1")

    assert c4_off == {"pack": 4, "unpack": 4}
    assert c4_on == {"pack": 1, "unpack": 4}
    assert c4_off["pack"] >= 3 * c4_on["pack"]
    assert s4_on.packed_count == 1 and s4_on.dedup_hit_count == 3
    assert s4_on.dedup_saved_bytes == 3 * s4_on.compressed_bytes
    assert s4_on.compressed_bytes * 4 == s4_off.compressed_bytes
    _assert_bits_equal(out4_on, out4_off, "4-sibling out")
    _assert_bits_equal(gx4_on, gx4_off, "4-sibling dx")
    for name in g4_off:
        _assert_bits_equal(g4_on[name], g4_off[name], f"4-sibling grad {name}")

    # 2. Isolated 2-sibling mlp gate/up: 2 packs -> 1 pack; independent backward unpacks (zero aliasing).
    ref2 = _PureTwoSiblingMlp(256, 512).to(torch.bfloat16)
    cand2 = copy.deepcopy(ref2)
    out2_off, gx2_off, g2_off, c2_off, s2_off = _run4(ref2, "0")
    out2_on, gx2_on, g2_on, c2_on, s2_on = _run4(cand2, "1")

    assert c2_off == {"pack": 2, "unpack": 2}
    assert c2_on == {"pack": 1, "unpack": 2}
    assert s2_on.dedup_hit_count == 1
    assert s2_on.compressed_bytes * 2 == s2_off.compressed_bytes
    _assert_bits_equal(out2_on, out2_off, "2-sibling out")
    _assert_bits_equal(gx2_on, gx2_off, "2-sibling dx")
    for name in g2_off:
        _assert_bits_equal(g2_on[name], g2_off[name], f"2-sibling grad {name}")

    # 3. Full block with SDPA between v_proj and attn_gate + LoRA-A + base sharing x + 2-sibling MLP.
    ref_blk = _SiblingAttentionAndMlpBlock(256, 512, 16, with_lora=True).to(torch.bfloat16)
    cand_blk = copy.deepcopy(ref_blk)
    outb_off, gxb_off, gb_off, cb_off, sb_off = _run4(ref_blk, "0")
    outb_on, gxb_on, gb_on, cb_on, sb_on = _run4(cand_blk, "1")

    # 5 saves of x (q, q_lora_a, k, v, attn_gate) -> 1 pack (4 dedup hits), plus 2 saves of h2 (gate, up) -> 1 pack.
    assert cb_off["pack"] - cb_on["pack"] >= 5, (cb_off, cb_on)
    assert cb_on["unpack"] == cb_off["unpack"], (cb_off, cb_on)
    assert sb_on.dedup_hit_count >= 5
    assert sb_on.compressed_bytes < sb_off.compressed_bytes
    _assert_bits_equal(outb_on, outb_off, "block out")
    _assert_bits_equal(gxb_on, gxb_off, "block dx")
    for name in gb_off:
        _assert_bits_equal(gb_on[name], gb_off[name], f"block grad {name}")


@pytest.mark.parametrize("direct_coat", ["0", "1"])
def test_muse_glimmer_decoder_layer_lora_sibling_dedup_parity_and_direct_coat_coexistence(direct_coat: str):
    torch.manual_seed(29)
    ref_layer = _tiny_muse_lora_layer()
    cand_layer = copy.deepcopy(ref_layer)

    x_init = torch.randn(2, 16, 256, dtype=torch.bfloat16)
    cos = torch.ones(2, 16, 64, dtype=torch.bfloat16)
    sin = torch.zeros(2, 16, 64, dtype=torch.bfloat16)
    g_out = torch.randn(2, 16, 256, dtype=torch.bfloat16)

    def _run(layer: nn.Module, dedup_flag: str):
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        with (
            _count_coat_calls() as (counts, _, _),
            env_pinned("HALO_MUSE_DIRECT_COAT", direct_coat),
            env_pinned("HALO_COAT_SIBLING_DEDUP", dedup_flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
            coat_actcomp_context(layer, enabled=True, group_size=32, min_numel=1, min_last_dim=16, stats=stats),
        ):
            out = layer(x, position_embeddings=(cos, sin))
            out.backward(g_out)
        grads = {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.requires_grad}
        return out.detach(), x.grad.detach(), grads, counts, stats

    out_off, gx_off, grads_off, c_off, s_off = _run(ref_layer, "0")
    out_on, gx_on, grads_on, c_on, s_on = _run(cand_layer, "1")

    # 3 redundant packs on post-attn-norm h (k/v/attn_gate) + 1 redundant pack on post-mlp-norm h2 (up_proj).
    assert c_off["pack"] - c_on["pack"] >= 4, (direct_coat, c_off, c_on)
    assert c_on["unpack"] == c_off["unpack"], (direct_coat, c_off, c_on)
    assert s_on.dedup_hit_count >= 4
    assert s_on.compressed_bytes < s_off.compressed_bytes

    _assert_bits_equal(out_on, out_off, f"muse layer out (direct={direct_coat})")
    _assert_bits_equal(gx_on, gx_off, f"muse layer dx (direct={direct_coat})")
    for name in grads_off:
        _assert_bits_equal(grads_on[name], grads_off[name], f"muse layer grad {name} (direct={direct_coat})")


def test_inplace_mutation_set_alias_safety_and_independent_backward_unpacks():
    torch.manual_seed(41)

    # 1. Forward in-place mutation on a requires_grad activation must invalidate the forward pack cache via _version.
    class _SaveAndScale(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(x)
            return x * scale

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (saved_x,) = ctx.saved_tensors
            return None, (grad_out * saved_x).sum()

    buf_init = torch.randn(16, 256, dtype=torch.bfloat16)

    def _run_fwd_mutation(flag: str):
        stats = CoatActCompStats()
        buf = buf_init.clone().requires_grad_(True)
        s1 = torch.tensor(1.5, dtype=torch.bfloat16, requires_grad=True)
        s2 = torch.tensor(0.75, dtype=torch.bfloat16, requires_grad=True)
        g_out = torch.ones(16, 256, dtype=torch.bfloat16)
        with (
            _count_coat_calls() as (counts, _, _),
            env_pinned("HALO_COAT_SIBLING_DEDUP", flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
        ):
            with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=stats):
                y1 = _SaveAndScale.apply(buf, s1)
                with torch.no_grad():
                    buf.detach().add_(3.5)
                y2 = _SaveAndScale.apply(buf, s2)
                (y1 + y2).backward(g_out)
        return s1.grad.detach(), s2.grad.detach(), counts, stats

    g1_off, g2_off, c_off, _ = _run_fwd_mutation("0")
    g1_on, g2_on, c_on, s_on = _run_fwd_mutation("1")
    assert c_off["pack"] == 2 and c_on["pack"] == 2
    assert s_on.dedup_hit_count == 0
    _assert_bits_equal(g1_on, g1_off, "fwd mutate s1.grad")
    _assert_bits_equal(g2_on, g2_off, "fwd mutate s2.grad")
    assert not torch.equal(g1_on, g2_on)

    # 2. set_-aliased external storage mutations (both non-grad buffer and alias of a grad tensor) never false-hit.
    def _run_set_alias(flag: str):
        stats = CoatActCompStats()
        raw_buf = buf_init.clone()
        raw_alias = torch.empty(0, dtype=torch.bfloat16).set_(
            raw_buf.untyped_storage(), 0, raw_buf.shape, raw_buf.stride()
        )
        grad_buf = buf_init.clone().requires_grad_(True)
        grad_alias = torch.empty(0, dtype=torch.bfloat16).set_(
            grad_buf.untyped_storage(), 0, grad_buf.shape, grad_buf.stride()
        )
        scales = [torch.tensor(1.0 + 0.1 * i, dtype=torch.bfloat16, requires_grad=True) for i in range(4)]
        g_out = torch.ones(16, 256, dtype=torch.bfloat16)
        with (
            _count_coat_calls() as (counts, _, _),
            env_pinned("HALO_COAT_SIBLING_DEDUP", flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
        ):
            with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=stats):
                # Non-grad buffer mutated via set_ alias without bumping raw_buf._version.
                y0 = _SaveAndScale.apply(raw_buf, scales[0])
                raw_alias.add_(4.0)
                y1 = _SaveAndScale.apply(raw_buf, scales[1])
                # Grad tensor vs its external set_ alias must stay distinct owners.
                y2 = _SaveAndScale.apply(grad_buf, scales[2])
                y3 = _SaveAndScale.apply(grad_alias, scales[3])
                (y0 + y1 + y2 + y3).backward(g_out)
        return [s.grad.detach() for s in scales], counts, stats

    sa_off, sac_off, _ = _run_set_alias("0")
    sa_on, sac_on, sas_on = _run_set_alias("1")
    assert sac_off["pack"] == 4 and sac_on["pack"] == 4
    assert sas_on.dedup_hit_count == 0
    for idx, (ga, gb) in enumerate(zip(sa_on, sa_off, strict=True)):
        _assert_bits_equal(ga, gb, f"set_alias grad[{idx}]")
    assert not torch.equal(sa_on[0], sa_on[1])

    # 3. Every backward consumer receives its own independent unpacked BF16 storage (zero aliasing across siblings).
    seen_bwd_tensors: list[torch.Tensor] = []

    class _MutatingBackwardConsumer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, w: torch.Tensor, corrupt_saved: bool) -> torch.Tensor:
            ctx.save_for_backward(x)
            ctx.corrupt_saved = corrupt_saved
            return x @ w.t()

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (saved_x,) = ctx.saved_tensors
            seen_bwd_tensors.append(saved_x)
            grad_w = grad_out.t() @ saved_x
            if ctx.corrupt_saved:
                saved_x.mul_(0.0).add_(99.0)
            return None, grad_w, None

    x_base = torch.randn(16, 256, dtype=torch.bfloat16)
    w1_base = torch.randn(64, 256, dtype=torch.bfloat16)
    w2_base = torch.randn(64, 256, dtype=torch.bfloat16)
    g_out = torch.randn(16, 64, dtype=torch.bfloat16)

    def _run_bwd_isolation(flag: str):
        seen_bwd_tensors.clear()
        stats = CoatActCompStats()
        x = x_base.clone().requires_grad_(True)
        w1 = w1_base.clone().requires_grad_(True)
        w2 = w2_base.clone().requires_grad_(True)
        with (
            _count_coat_calls() as (counts, _, _),
            env_pinned("HALO_COAT_SIBLING_DEDUP", flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
        ):
            with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=stats):
                y1 = _MutatingBackwardConsumer.apply(x, w1, False)
                y2 = _MutatingBackwardConsumer.apply(x, w2, True)
                (y1 + y2).backward(g_out)
        cdatas = [t.untyped_storage()._cdata for t in seen_bwd_tensors]
        seen_bwd_tensors.clear()
        return w1.grad.detach(), w2.grad.detach(), counts, stats, cdatas

    bw1_off, bw2_off, bc_off, _, _ = _run_bwd_isolation("0")
    bw1_on, bw2_on, bc_on, bs_on, cdatas_on = _run_bwd_isolation("1")
    assert bc_off["pack"] == 2 and bc_on["pack"] == 1
    assert bc_on["unpack"] == 2
    assert bs_on.dedup_hit_count == 1
    assert len(cdatas_on) == 2 and cdatas_on[0] != cdatas_on[1]
    _assert_bits_equal(bw1_on, bw1_off, "bwd mutate w1.grad")
    _assert_bits_equal(bw2_on, bw2_off, "bwd mutate w2.grad")


def test_freed_storage_address_reuse_never_produces_false_cache_hit(monkeypatch):
    """Wave 141/143 Probe D regression: a newly allocated tensor reusing the exact same data_ptr after a freed
    temporary tensor must NEVER produce a false forward pack cache hit."""
    torch.manual_seed(53)
    w1 = torch.randn(64, 256, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(64, 256, dtype=torch.bfloat16, requires_grad=True)

    # Synthetic worst-case allocator address reuse: two distinct UntypedStorage objects report the exact same data_ptr
    # (first freed before second is allocated, then also tested while both are live!).
    fake_ptr = 0xDEADBEEF00
    orig_data_ptr = torch.UntypedStorage.data_ptr
    tracked_cdatas: set[int] = set()

    def _colliding_data_ptr(self: torch.UntypedStorage) -> int:
        if self._cdata in tracked_cdatas:
            return fake_ptr
        return orig_data_ptr(self)

    monkeypatch.setattr(torch.UntypedStorage, "data_ptr", _colliding_data_ptr)

    class _LinearInputSaver(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(x)
            return x @ w.t()

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (sx,) = ctx.saved_tensors
            return None, grad_out.t() @ sx

    def _run(flag: str):
        stats = CoatActCompStats()
        w1_c = w1.detach().clone().requires_grad_(True)
        w2_c = w2.detach().clone().requires_grad_(True)
        g_out = torch.ones(16, 64, dtype=torch.bfloat16)
        with (
            _count_coat_calls() as (counts, _, _),
            env_pinned("HALO_COAT_SIBLING_DEDUP", flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
        ):
            with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=stats):
                t1 = torch.full((16, 256), 1.25, dtype=torch.bfloat16, requires_grad=True)
                tracked_cdatas.add(t1.untyped_storage()._cdata)
                y1 = _LinearInputSaver.apply(t1, w1_c)
                del t1
                gc.collect()

                # New storage with totally different values, forced to report the exact same data_ptr as freed t1!
                t2 = torch.full((16, 256), -2.5, dtype=torch.bfloat16, requires_grad=True)
                tracked_cdatas.add(t2.untyped_storage()._cdata)
                y2 = _LinearInputSaver.apply(t2, w2_c)
                (y1 + y2).backward(g_out)
        return w1_c.grad.detach(), w2_c.grad.detach(), counts, stats

    g1_off, g2_off, c_off, _ = _run("0")
    g1_on, g2_on, c_on, s_on = _run("1")
    assert c_off["pack"] == 2 and c_on["pack"] == 2
    assert s_on.dedup_hit_count == 0
    _assert_bits_equal(g1_on, g1_off, "reuse w1.grad")
    _assert_bits_equal(g2_on, g2_off, "reuse w2.grad")
    assert not torch.equal(g1_on, g2_on)


def test_distinct_views_offset_stride_and_shape_never_collide():
    torch.manual_seed(67)
    base = torch.randn(32, 256, dtype=torch.bfloat16, requires_grad=True)
    g_ref = torch.randn(16, 64, dtype=torch.bfloat16)
    w_base = torch.randn(64, 256, dtype=torch.bfloat16)

    def _run(flag: str):
        stats = CoatActCompStats()
        ws = [nn.Parameter(w_base.clone()) for _ in range(4)]
        with (
            _count_coat_calls() as (counts, _, _),
            env_pinned("HALO_COAT_SIBLING_DEDUP", flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
        ):
            with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=stats):
                # 4 distinct views of the SAME live storage: offset 0, offset > 0, 3D reshape, and zero-stride expand.
                v_head = base[:16]
                v_tail = base[16:]
                v_3d = base[:16].view(2, 8, 256)
                v_expand = base[:1].expand(16, 256)
                y0 = F.linear(v_head, ws[0])
                y1 = F.linear(v_tail, ws[1])
                y2 = F.linear(v_3d, ws[2]).view(16, 64)
                y3 = F.linear(v_expand, ws[3])
                (y0 + y1 + y2 + y3).backward(g_ref)
        return [w.grad.detach() for w in ws], counts, stats

    grads_off, c_off, _ = _run("0")
    grads_on, c_on, s_on = _run("1")
    # Note: F.linear flattens v_3d (2, 8, 256) -> (16, 256) which IS identical to v_head (16, 256), while v_tail
    # (different offset) and v_expand (different stride) MUST NOT collide with v_head!
    assert c_off["pack"] == 4 and c_on["pack"] == 3
    assert s_on.dedup_hit_count == 1
    for idx, (g_on, g_off) in enumerate(zip(grads_on, grads_off, strict=True)):
        _assert_bits_equal(g_on, g_off, f"view[{idx}] grad")


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpoint_boundary_bf16_protection_and_recompute_scope_interaction(use_reentrant: bool):
    torch.manual_seed(73)
    ref_ckpt = _PureFourSiblingProj(256).to(torch.bfloat16)
    ref_tail = _PureFourSiblingProj(256).to(torch.bfloat16)
    cand_ckpt = copy.deepcopy(ref_ckpt)
    cand_tail = copy.deepcopy(ref_tail)
    x_init = torch.randn(2, 16, 256, dtype=torch.bfloat16)

    def _run(ckpt_mod: nn.Module, tail_mod: nn.Module, flag: str):
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        recompute_scope = RecomputeScope()

        def _scoped_fn(inp: torch.Tensor) -> torch.Tensor:
            with recompute_scope:
                return ckpt_mod(inp)

        with (
            _count_coat_calls() as (counts, _, _),
            env_pinned("HALO_COAT_SIBLING_DEDUP", flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
        ):
            with coat_actcomp_context(
                nn.ModuleList([ckpt_mod, tail_mod]), enabled=True, min_numel=1, min_last_dim=16, stats=stats
            ):
                with preserve_coat_checkpoint_input(x):
                    mid = checkpoint(_scoped_fn, x, use_reentrant=use_reentrant)
                # Checkpoint boundary input was preserved in BF16 (0 packs during checkpointed forward).
                assert counts["pack"] == 0
                out = tail_mod(mid)
                out.float().square().mean().backward()
        grads = {
            f"ckpt.{n}": p.grad.detach().clone() for n, p in ckpt_mod.named_parameters() if p.grad is not None
        } | {f"tail.{n}": p.grad.detach().clone() for n, p in tail_mod.named_parameters() if p.grad is not None}
        return out.detach(), x.grad.detach(), grads, counts, stats

    out_off, gx_off, g_off, c_off, _ = _run(ref_ckpt, ref_tail, "0")
    out_on, gx_on, g_on, c_on, s_on = _run(cand_ckpt, cand_tail, "1")

    # Non-reentrant checkpoint stores recomputed saves in PyTorch's _CheckpointFrame; reentrant checkpoint also runs
    # outer COAT hooks during recompute. Both deduplicate every COAT-hooked 4-sibling block 4x -> 1x!
    expected_blocks = 2 if use_reentrant else 1
    assert c_off == {"pack": 4 * expected_blocks, "unpack": 4 * expected_blocks}
    assert c_on == {"pack": expected_blocks, "unpack": 4 * expected_blocks}
    assert s_on.dedup_hit_count == 3 * expected_blocks
    _assert_bits_equal(out_on, out_off, f"ckpt(reentrant={use_reentrant}) out")
    _assert_bits_equal(gx_on, gx_off, f"ckpt(reentrant={use_reentrant}) dx")
    for name in g_off:
        _assert_bits_equal(g_on[name], g_off[name], f"ckpt(reentrant={use_reentrant}) grad {name}")


def test_zero_tensor_retention_on_context_exit_and_after_last_sibling_backward():
    torch.manual_seed(89)
    mod = _PureFourSiblingProj(256).to(torch.bfloat16)

    # 1. Abandoned forward inside context: pack_cache holds only weakrefs, so del out frees FP8 tensors immediately.
    x = torch.randn(2, 16, 256, dtype=torch.bfloat16, requires_grad=True)
    with _count_coat_calls() as (_, packed_items, _), env_pinned("HALO_COAT_SIBLING_DEDUP", "1"):
        with coat_actcomp_context(mod, enabled=True, min_numel=1, min_last_dim=16):
            out = mod(x)
            q_ref = weakref.ref(packed_items[0].q_data)
            s_ref = weakref.ref(packed_items[0].scales)
            packed_items.clear()
            del out
            gc.collect()
            assert q_ref() is None and s_ref() is None

    # 2. Every backward unpack returns a fresh uncached BF16 tensor that is freed immediately once consumed.
    x2 = torch.randn(2, 16, 256, dtype=torch.bfloat16, requires_grad=True)
    with (
        _count_coat_calls() as (counts, packed_items, unpacked_refs),
        env_pinned("HALO_COAT_SIBLING_DEDUP", "1"),
        env_pinned("HALO_COAT_LAZY_NORM", "0"),
    ):
        with coat_actcomp_context(mod, enabled=True, min_numel=1, min_last_dim=16):
            out2 = mod(x2)
            packed_items.clear()
            out2.float().square().mean().backward()
            gc.collect()
            assert counts == {"pack": 1, "unpack": 4}
            assert all(r() is None for r in unpacked_refs)

    # 3. Even with retain_graph=True, zero unpacked BF16 tensors are retained after backward.
    x3 = torch.randn(2, 16, 256, dtype=torch.bfloat16, requires_grad=True)
    with _count_coat_calls() as (_, packed_items, unpacked_refs), env_pinned("HALO_COAT_SIBLING_DEDUP", "1"):
        with coat_actcomp_context(mod, enabled=True, min_numel=1, min_last_dim=16):
            out3 = mod(x3)
            packed_items.clear()
            out3.float().square().mean().backward(retain_graph=True)
            gc.collect()
            assert all(r() is None for r in unpacked_refs)
        del out3


def test_inference_tensor_does_not_crash_version_check():
    torch.manual_seed(97)
    with torch.inference_mode():
        x_inf = torch.randn(16, 256, dtype=torch.bfloat16)

    def _run(flag: str):
        w = torch.randn(64, 256, dtype=torch.bfloat16, requires_grad=True)
        torch.manual_seed(97)
        with torch.no_grad():
            w.normal_()
        with env_pinned("HALO_COAT_SIBLING_DEDUP", flag):
            with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16):
                y = F.linear(x_inf.clone(), w)
                y.float().square().mean().backward()
        return w.grad.detach()

    g_off = _run("0")
    g_on = _run("1")
    _assert_bits_equal(g_on, g_off, "inference tensor grad")


def test_cuda_stream_and_capture_epoch_scoping_isolates_forward_pack_cache(monkeypatch):
    """Cross-stream calls, warmup-vs-capture transitions, two separate CUDA graphs on one stream, and untracked
    captures must never reuse a forward COAT payload produced in a different stream or capture epoch."""
    torch.manual_seed(103)
    active_ctx: list[tuple[int, int, int] | None] = [(0, 101, 0)]
    monkeypatch.setattr(coat_mod, "_active_cuda_execution_context", lambda _tensor: active_ctx[0])

    mod = _PureFourSiblingProj(256).to(torch.bfloat16)
    x = torch.randn(2, 16, 256, dtype=torch.bfloat16, requires_grad=True)

    with _count_coat_calls() as (counts, _, _), env_pinned("HALO_COAT_SIBLING_DEDUP", "1"):
        with coat_actcomp_context(mod, enabled=True, min_numel=1, min_last_dim=16):
            # Stream 101 eager: 4 siblings pack once.
            active_ctx[0] = (0, 101, 0)
            out_s1 = mod(x)
            assert counts["pack"] == 1

            # Different stream (202 eager) on the exact same live x: must pack fresh (never reuse stream 101).
            active_ctx[0] = (0, 202, 0)
            out_s2 = mod(x)
            assert counts["pack"] == 2

            # Graph capture epoch 1 on stream 101: must pack fresh vs eager (0).
            active_ctx[0] = (0, 101, 1)
            out_g1 = mod(x)
            assert counts["pack"] == 3

            # Graph capture epoch 2 on the exact same stream 101: must pack fresh vs graph 1.
            active_ctx[0] = (0, 101, 2)
            out_g2 = mod(x)
            assert counts["pack"] == 4

            # Untracked capture (-1): conservatively bypasses memoization (all 4 siblings pack independently).
            active_ctx[0] = (0, 101, -1)
            out_untracked = mod(x)
            assert counts["pack"] == 8

            del out_s1, out_s2, out_g1, out_g2, out_untracked


def test_try_capture_flushes_default_stream_cache_before_allocating_capture_stream(monkeypatch):
    """Wave 163 regression: when WS13 lowers eager peak enough that _check_vram_headroom skips empty_cache(),
    _try_capture must still synchronize the default stream and call empty_cache() BEFORE creating capture_stream so
    default-stream cached blocks never double-reserve alongside side-stream warmup."""
    events: list[str] = []

    class _FakeStream:
        def __init__(self, device=None):
            if device is not None:
                events.append("new_capture_stream")

        def synchronize(self):
            events.append("default_stream_sync")

        def wait_stream(self, _other):
            events.append("wait_stream")

    class _FakeCudaDevice:
        type = "cuda"

    class _FakeParam(nn.Parameter):
        @property
        def device(self):
            return _FakeCudaDevice()

    orig_tensor = torch.tensor

    def _cpu_tensor(data, *args, device=None, **kwargs):
        if isinstance(device, _FakeCudaDevice):
            device = torch.device("cpu")
        return orig_tensor(data, *args, device=device, **kwargs)

    param = _FakeParam(torch.zeros(4, 4, dtype=torch.bfloat16))
    model = nn.Module()
    model.register_parameter("w", param)
    runner = CudaGraphSftRunner(
        SimpleNamespace(
            model=model,
            args=SimpleNamespace(max_grad_norm=0.0, gradient_accumulation_steps=1),
            optimizer=None,
            callback_handler=SimpleNamespace(callbacks=[]),
            current_gradient_accumulation_steps=1,
            loss_is_scaled_for_ga=False,
            _prepare_inputs=lambda d: d,
        )
    )
    monkeypatch.setattr(runner, "_build_static_inputs", lambda *_a, **_kw: ({}, {}))
    monkeypatch.setattr(torch, "tensor", _cpu_tensor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (_ for _ in ()).throw(RuntimeError("stop_probe")))
    monkeypatch.setattr(graph_runner_mod, "warm_coat_actcomp_kernels", lambda *_a, **_kw: None)
    monkeypatch.setattr(graph_runner_mod, "warm_lora_dropout_kernels", lambda *_a, **_kw: None)

    key = GraphShapeKey(1, 16, False, False, False, None, False)
    with pytest.raises(RuntimeError, match="stop_probe"):
        runner._try_capture(
            key, model, {}, trainable=[param], num_items_in_batch=None, drop_mask=False, coat_active=True
        )

    assert events[:3] == ["default_stream_sync", "empty_cache", "new_capture_stream"], events


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_sibling_dedup_cuda_graph_capture_and_multistep_replay():
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(109)

    ref_blk = _SiblingAttentionAndMlpBlock(256, 512, 16, with_lora=True).to(device=device, dtype=torch.bfloat16)
    graph_blk = copy.deepcopy(ref_blk)

    static_x_leaf = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    static_grad_out = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()

    # Warmup + capture inside ONE single coat_actcomp_context on the same static_x_leaf, mirroring cuda_graph_runner.
    stats = CoatActCompStats()
    with env_pinned("HALO_COAT_SIBLING_DEDUP", "1"):
        with coat_actcomp_context(
            graph_blk, enabled=True, group_size=COAT_DEFAULT_GROUP_SIZE, min_numel=1, stats=stats
        ):
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    graph_blk.zero_grad(set_to_none=False)
                    if static_x_leaf.grad is not None:
                        static_x_leaf.grad.zero_()
                    out_w = graph_blk(static_x_leaf)
                    out_w.backward(static_grad_out)
                del out_w
                stream.synchronize()
                torch.cuda.empty_cache()

                dedup_before_cap = stats.dedup_hit_count
                graph = torch.cuda.CUDAGraph()
                with _count_coat_calls() as (cap_counts, _, _):
                    with torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                        graph_blk.zero_grad(set_to_none=False)
                        if static_x_leaf.grad is not None:
                            static_x_leaf.grad.zero_()
                        static_out = graph_blk(static_x_leaf)
                        static_out.backward(static_grad_out)
            torch.cuda.current_stream(device).wait_stream(stream)

    assert stats.dedup_hit_count - dedup_before_cap >= 5
    assert cap_counts["pack"] >= 1

    # Replay 3 distinct random inputs and verify exact bitwise parity vs eager dedup=0 on every step.
    for step in range(3):
        torch.manual_seed(200 + step)
        step_x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
        step_g = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            static_x_leaf.copy_(step_x)
            static_grad_out.copy_(step_g)
        graph.replay()
        torch.cuda.synchronize(device)

        ref_blk.zero_grad(set_to_none=True)
        x_ref = step_x.clone().requires_grad_(True)
        with env_pinned("HALO_COAT_SIBLING_DEDUP", "0"):
            with coat_actcomp_context(ref_blk, enabled=True, group_size=COAT_DEFAULT_GROUP_SIZE, min_numel=1):
                out_ref = ref_blk(x_ref)
                out_ref.backward(step_g)
        torch.cuda.synchronize(device)

        _assert_bits_equal(static_out.detach(), out_ref.detach(), f"cuda graph step={step} out")
        _assert_bits_equal(static_x_leaf.grad.detach(), x_ref.grad.detach(), f"cuda graph step={step} dx")
        for (name, p_ref), (_, p_g) in zip(ref_blk.named_parameters(), graph_blk.named_parameters(), strict=True):
            _assert_bits_equal(p_g.grad.detach(), p_ref.grad.detach(), f"cuda graph step={step} grad {name}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
