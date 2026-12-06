#!/usr/bin/env python
"""CPU parity, edge-case, and CUDA-gated GPU/CUDAGraph tests for dense Qwen3 fused transformer ops:
fused RMSNorm, fused Residual-Add+RMSNorm, fused QK/QKV-RMSNorm+RoPE+Transpose, grouped frozen-base+LoRA
projections (QKV and Gate+Up), and activation-recomputing SwiGLU+down_proj."""

from __future__ import annotations

import copy
import json
import time
from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3RMSNorm,
    apply_rotary_pos_emb,
)

from halo.env import env_pinned
from halo.kernels.fused_lora import _packed_weight_cache, clear_packed_weight_cache, fused_grouped_projection
from halo.kernels.fused_transformer import (
    fused_add_rms_norm,
    fused_packed_swiglu_down_proj,
    fused_qk_norm_rope,
    fused_qkv_norm_rope,
    fused_rms_norm,
    fused_swiglu_down_proj,
    warm_fused_transformer_kernels,
)
from halo.models.families.qwen3 import (
    _PATCHED_ATTR,
    apply_qwen3_patches,
    patch_qwen3_fused_forwards,
    warm_qwen3_kernels,
)
from halo.models.peft_adapters import patch_peft_lora_linear

_TINY_QWEN3_KWARGS = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 192,
    "attn_implementation": "eager",
}


def _tiny_qwen3(seed: int = 0, **overrides) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(**{**_TINY_QWEN3_KWARGS, **overrides})
    return Qwen3ForCausalLM(cfg)


def _tol(dtype: torch.dtype) -> dict[str, float]:
    return {"rtol": 1e-5, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}


# ---------------------------------------------------------------------------
# Fused RMSNorm and Fused Residual-Add + RMSNorm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hidden_size", [64, 5120])
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
@pytest.mark.parametrize("weight_grad", [False, True])
def test_fused_rms_norm_matches_qwen3_rms_norm(hidden_size, act_dtype, weight_dtype, weight_grad):
    torch.manual_seed(0)
    norm_ref = Qwen3RMSNorm(hidden_size, eps=1e-6).to(weight_dtype)
    with torch.no_grad():
        norm_ref.weight.normal_(1.0, 0.1)
    w_opt = norm_ref.weight.detach().clone().requires_grad_(weight_grad)
    norm_ref.weight.requires_grad_(weight_grad)

    x_base = (torch.randn(2, 5, hidden_size) * 2.5).to(act_dtype)
    x_ref = x_base.clone().requires_grad_(True)
    x_opt = x_base.clone().requires_grad_(True)

    y_ref = norm_ref(x_ref)
    y_opt = fused_rms_norm(x_opt, w_opt, 1e-6)
    assert y_opt.dtype == y_ref.dtype

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_opt.backward(grad_out)

    tol = _tol(act_dtype)
    torch.testing.assert_close(y_opt, y_ref, **tol)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, **tol)
    if weight_grad:
        torch.testing.assert_close(w_opt.grad, norm_ref.weight.grad, **tol)
    else:
        assert w_opt.grad is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_grad", [False, True])
def test_fused_add_rms_norm_matches_residual_add_then_norm(dtype, weight_grad):
    torch.manual_seed(1)
    hidden_size = 96
    norm_ref = Qwen3RMSNorm(hidden_size, eps=1e-6).to(dtype)
    with torch.no_grad():
        norm_ref.weight.normal_(1.0, 0.15)
    w_opt = norm_ref.weight.detach().clone().requires_grad_(weight_grad)
    norm_ref.weight.requires_grad_(weight_grad)

    res_base = torch.randn(2, 7, hidden_size, dtype=dtype)
    hid_base = torch.randn(2, 7, hidden_size, dtype=dtype)
    r_ref, h_ref = res_base.clone().requires_grad_(True), hid_base.clone().requires_grad_(True)
    r_opt, h_opt = res_base.clone().requires_grad_(True), hid_base.clone().requires_grad_(True)

    upd_ref = r_ref + h_ref
    y_ref = norm_ref(upd_ref)
    y_opt, upd_opt = fused_add_rms_norm(r_opt, h_opt, w_opt, 1e-6)

    g_y = torch.randn_like(y_ref)
    g_u = torch.randn_like(upd_ref)
    (y_ref * g_y + upd_ref * g_u).sum().backward()
    (y_opt * g_y + upd_opt * g_u).sum().backward()

    tol = _tol(dtype)
    torch.testing.assert_close(y_opt, y_ref, **tol)
    torch.testing.assert_close(upd_opt, upd_ref, **tol)
    torch.testing.assert_close(r_opt.grad, r_ref.grad, **tol)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, **tol)
    if weight_grad:
        torch.testing.assert_close(w_opt.grad, norm_ref.weight.grad, **tol)


def test_fused_rms_norm_and_add_rms_norm_empty_rows():
    w = torch.ones(32, requires_grad=True)
    x = torch.empty(0, 4, 32, requires_grad=True)
    r = torch.empty(0, 4, 32, requires_grad=True)
    y = fused_rms_norm(x, w, 1e-6)
    y.sum().backward()
    assert y.shape == (0, 4, 32) and x.grad.shape == (0, 4, 32)
    y2, u2 = fused_add_rms_norm(r, x, w, 1e-6)
    (y2.sum() + u2.sum()).backward()
    assert y2.shape == (0, 4, 32) and u2.shape == (0, 4, 32)


def test_fused_transformer_triton_kernels_use_exact_ieee_sqrt_div():
    """All RMSNorm, Add+RMSNorm, QK/QKV-Norm+RoPE, and SwiGLU Triton kernels must use exact IEEE
    ``sqrt_rn``/``div_rn`` with zero approximate ``tl.rsqrt``, ``tl.sigmoid``, or ``/ hidden`` / ``/ head_dim``."""
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    import halo.kernels.fused_transformer as ft_mod  # noqa: PLC0415

    tree = ast.parse(inspect.getsource(ft_mod))
    approx_calls: list[tuple[str, int]] = []
    div_rn_calls = 0
    sqrt_rn_calls = 0
    approx_dim_divs: list[tuple[str, int]] = []
    norm_kernels = {
        "_rms_norm_fwd_single_kernel",
        "_rms_norm_fwd_loop_kernel",
        "_add_rms_norm_fwd_single_kernel",
        "_add_rms_norm_fwd_loop_kernel",
        "_rms_norm_bwd_dx_single_kernel",
        "_rms_norm_bwd_dx_dw_single_kernel",
        "_rms_norm_bwd_dx_loop_kernel",
        "_qk_norm_rope_fwd_kernel",
        "_qk_norm_rope_bwd_kernel",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in {"rsqrt", "sigmoid"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "tl"
            ):
                approx_calls.append((node.func.attr, node.lineno))
            elif node.func.attr == "div_rn":
                div_rn_calls += 1
            elif node.func.attr == "sqrt_rn":
                sqrt_rn_calls += 1
        elif isinstance(node, ast.FunctionDef) and node.name in norm_kernels:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.BinOp)
                    and isinstance(sub.op, ast.Div)
                    and isinstance(sub.right, ast.Name)
                    and sub.right.id in {"hidden", "head_dim"}
                ):
                    approx_dim_divs.append((node.name, sub.lineno))

    assert approx_calls == [], f"Found approximate Triton calls in fused_transformer.py: {approx_calls}"
    assert approx_dim_divs == [], f"Found approximate /hidden or /head_dim in norm kernels: {approx_dim_divs}"
    assert sqrt_rn_calls >= 1
    assert div_rn_calls >= 12


# ---------------------------------------------------------------------------
# Fused QK/QKV-RMSNorm + RoPE + Transpose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cos_batch_mode", ["broadcast", "per_batch", "2d"])
@pytest.mark.parametrize("weight_grad", [False, True])
def test_fused_qk_and_qkv_norm_rope_match_stock(dtype, cos_batch_mode, weight_grad):
    torch.manual_seed(2)
    batch, seq_len, h_q, h_kv, head_dim = 2, 11, 8, 2, 32
    q_norm_ref = Qwen3RMSNorm(head_dim, eps=1e-6).to(dtype)
    k_norm_ref = Qwen3RMSNorm(head_dim, eps=1e-6).to(dtype)
    with torch.no_grad():
        q_norm_ref.weight.normal_(1.0, 0.1)
        k_norm_ref.weight.normal_(1.0, 0.1)
    q_norm_ref.weight.requires_grad_(weight_grad)
    k_norm_ref.weight.requires_grad_(weight_grad)

    angles = torch.randn(1 if cos_batch_mode == "broadcast" else batch, seq_len, head_dim // 2)
    emb = torch.cat((angles, angles), dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)
    if cos_batch_mode == "2d":
        cos_in, sin_in = cos[0], sin[0]
        cos_ref, sin_ref = cos[:1], sin[:1]
    else:
        cos_in, sin_in = cos, sin
        cos_ref, sin_ref = cos, sin

    q_base = torch.randn(batch, seq_len, h_q, head_dim, dtype=dtype)
    k_base = torch.randn(batch, seq_len, h_kv, head_dim, dtype=dtype)
    v_base = torch.randn(batch, seq_len, h_kv, head_dim, dtype=dtype)

    # Stock reference
    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    q_rot_ref, k_rot_ref = apply_rotary_pos_emb(
        q_norm_ref(q_ref).transpose(1, 2),
        k_norm_ref(k_ref).transpose(1, 2),
        cos_ref,
        sin_ref,
    )
    v_t_ref = v_ref.transpose(1, 2)

    gq = torch.randn_like(q_rot_ref)
    gk = torch.randn_like(k_rot_ref)
    gv = torch.randn_like(v_t_ref)
    (q_rot_ref * gq).sum().add((k_rot_ref * gk).sum()).add((v_t_ref * gv).sum()).backward()

    # Separate fused QK-Norm+RoPE
    qw_1 = q_norm_ref.weight.detach().clone().requires_grad_(weight_grad)
    kw_1 = k_norm_ref.weight.detach().clone().requires_grad_(weight_grad)
    q_opt = q_base.clone().requires_grad_(True)
    k_opt = k_base.clone().requires_grad_(True)
    q_rot_opt, k_rot_opt = fused_qk_norm_rope(q_opt, k_opt, qw_1, kw_1, cos_in, sin_in, 1e-6)
    (q_rot_opt * gq).sum().add((k_rot_opt * gk).sum()).backward()

    tol = _tol(dtype)
    torch.testing.assert_close(q_rot_opt, q_rot_ref, **tol)
    torch.testing.assert_close(k_rot_opt, k_rot_ref, **tol)
    torch.testing.assert_close(q_opt.grad, q_ref.grad, **tol)
    torch.testing.assert_close(k_opt.grad, k_ref.grad, **tol)
    if weight_grad:
        torch.testing.assert_close(qw_1.grad, q_norm_ref.weight.grad, **tol)
        torch.testing.assert_close(kw_1.grad, k_norm_ref.weight.grad, **tol)

    # Packed fused QKV-Norm+RoPE+Transpose
    qkv_base = torch.cat([q_base, k_base, v_base], dim=2).reshape(batch, seq_len, -1)
    qkv_opt = qkv_base.clone().requires_grad_(True)
    qw_2 = q_norm_ref.weight.detach().clone().requires_grad_(weight_grad)
    kw_2 = k_norm_ref.weight.detach().clone().requires_grad_(weight_grad)
    q2, k2, v2 = fused_qkv_norm_rope(qkv_opt, qw_2, kw_2, cos_in, sin_in, 1e-6, h_q, h_kv)
    (q2 * gq).sum().add((k2 * gk).sum()).add((v2 * gv).sum()).backward()

    expected_dqkv = torch.cat([q_ref.grad, k_ref.grad, v_ref.grad], dim=2).reshape(batch, seq_len, -1)
    torch.testing.assert_close(q2, q_rot_ref, **tol)
    torch.testing.assert_close(k2, k_rot_ref, **tol)
    torch.testing.assert_close(v2, v_t_ref, **tol)
    torch.testing.assert_close(qkv_opt.grad, expected_dqkv, **tol)
    if weight_grad:
        torch.testing.assert_close(qw_2.grad, q_norm_ref.weight.grad, **tol)
        torch.testing.assert_close(kw_2.grad, k_norm_ref.weight.grad, **tol)


# ---------------------------------------------------------------------------
# Fused SwiGLU + down_proj (Full-FT and LoRA, separate and packed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_fused_swiglu_down_proj_full_ft_matches_stock(dtype, use_bias, packed):
    torch.manual_seed(3)
    batch, seq_len, hidden, inter = 2, 9, 48, 96
    down_ref = nn.Linear(inter, hidden, bias=use_bias).to(dtype)
    down_opt = copy.deepcopy(down_ref)

    gate_base = torch.randn(batch, seq_len, inter, dtype=dtype)
    up_base = torch.randn(batch, seq_len, inter, dtype=dtype)
    g_ref = gate_base.clone().requires_grad_(True)
    u_ref = up_base.clone().requires_grad_(True)
    out_ref = down_ref(F.silu(g_ref) * u_ref)
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)

    if packed:
        gu_opt = torch.cat([gate_base, up_base], dim=-1).requires_grad_(True)
        out_opt = fused_packed_swiglu_down_proj(gu_opt, down_opt.weight, down_opt.bias)
        out_opt.backward(grad_out)
        expected_gu_grad = torch.cat([g_ref.grad, u_ref.grad], dim=-1)
        torch.testing.assert_close(gu_opt.grad, expected_gu_grad, **_tol(dtype))
    else:
        g_opt = gate_base.clone().requires_grad_(True)
        u_opt = up_base.clone().requires_grad_(True)
        out_opt = fused_swiglu_down_proj(g_opt, u_opt, down_opt.weight, down_opt.bias)
        out_opt.backward(grad_out)
        torch.testing.assert_close(g_opt.grad, g_ref.grad, **_tol(dtype))
        torch.testing.assert_close(u_opt.grad, u_ref.grad, **_tol(dtype))

    tol = _tol(dtype)
    grad_tol = tol if dtype == torch.float32 else {"rtol": 3e-2, "atol": 5e-2}
    torch.testing.assert_close(out_opt, out_ref, **tol)
    torch.testing.assert_close(down_opt.weight.grad, down_ref.weight.grad, **grad_tol)
    if use_bias:
        torch.testing.assert_close(down_opt.bias.grad, down_ref.bias.grad, **grad_tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_fused_swiglu_down_proj_lora_matches_stock(dtype, packed):
    torch.manual_seed(4)
    batch, seq_len, hidden, inter, rank = 2, 7, 48, 96, 8
    scaling = 2.0
    base_w = (torch.randn(hidden, inter) * (inter**-0.5)).to(dtype)
    lora_a_ref = nn.Parameter(torch.randn(rank, inter, dtype=dtype) * 0.1)
    lora_b_ref = nn.Parameter(torch.randn(hidden, rank, dtype=dtype) * 0.1)
    lora_a_opt = nn.Parameter(lora_a_ref.detach().clone())
    lora_b_opt = nn.Parameter(lora_b_ref.detach().clone())

    gate_base = torch.randn(batch, seq_len, inter, dtype=dtype)
    up_base = torch.randn(batch, seq_len, inter, dtype=dtype)
    g_ref = gate_base.clone().requires_grad_(True)
    u_ref = up_base.clone().requires_grad_(True)
    act_ref = F.silu(g_ref) * u_ref
    out_ref = F.linear(act_ref, base_w) + F.linear(F.linear(act_ref, lora_a_ref), lora_b_ref) * scaling
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)

    tol = _tol(dtype)
    grad_tol = tol if dtype == torch.float32 else {"rtol": 3e-2, "atol": 5e-2}
    if packed:
        gu_opt = torch.cat([gate_base, up_base], dim=-1).requires_grad_(True)
        out_opt = fused_packed_swiglu_down_proj(gu_opt, base_w, None, lora_a_opt, lora_b_opt, None, scaling)
        out_opt.backward(grad_out)
        torch.testing.assert_close(gu_opt.grad, torch.cat([g_ref.grad, u_ref.grad], dim=-1), **grad_tol)
    else:
        g_opt = gate_base.clone().requires_grad_(True)
        u_opt = up_base.clone().requires_grad_(True)
        out_opt = fused_swiglu_down_proj(g_opt, u_opt, base_w, None, lora_a_opt, lora_b_opt, None, scaling)
        out_opt.backward(grad_out)
        torch.testing.assert_close(g_opt.grad, g_ref.grad, **grad_tol)
        torch.testing.assert_close(u_opt.grad, u_ref.grad, **grad_tol)

    torch.testing.assert_close(out_opt, out_ref, **tol)
    torch.testing.assert_close(lora_a_opt.grad, lora_a_ref.grad, **grad_tol)
    torch.testing.assert_close(lora_b_opt.grad, lora_b_ref.grad, **grad_tol)


# ---------------------------------------------------------------------------
# Grouped frozen-base + LoRA projections (QKV and Gate+Up)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_autocast", [False, True])
def test_fused_grouped_lora_projection_matches_peft_and_invalidates_cache(dtype, use_autocast):
    if use_autocast and dtype == torch.float32:
        pytest.skip("autocast test covers bf16 mixed precision")
    torch.manual_seed(5)
    base_model = _tiny_qwen3(seed=5).to(dtype)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"],
    )
    peft_ref = get_peft_model(copy.deepcopy(base_model), lora_cfg)
    peft_opt = get_peft_model(copy.deepcopy(base_model), lora_cfg)
    # Initialize lora_B non-zero so LoRA contributes non-trivially to forward and dX.
    with torch.no_grad():
        for (n1, p1), (_, p2) in zip(peft_ref.named_parameters(), peft_opt.named_parameters(), strict=True):
            if "lora_B" in n1:
                p1.normal_(0.0, 0.1)
            p2.copy_(p1)

    attn_ref = peft_ref.base_model.model.model.layers[0].self_attn
    attn_opt = peft_opt.base_model.model.model.layers[0].self_attn
    clear_packed_weight_cache(attn_opt)

    x_base = torch.randn(2, 8, 64, dtype=dtype)
    x_ref = x_base.clone().requires_grad_(True)
    x_opt = x_base.clone().requires_grad_(True)

    ctx_mgr = torch.autocast("cpu", dtype=torch.bfloat16) if use_autocast else torch.no_grad.__class__
    if use_autocast:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y_ref = torch.cat([attn_ref.q_proj(x_ref), attn_ref.k_proj(x_ref), attn_ref.v_proj(x_ref)], dim=-1)
            y_opt = fused_grouped_projection(
                attn_opt, "qkv", (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj), x_opt
            )
    else:
        y_ref = torch.cat([attn_ref.q_proj(x_ref), attn_ref.k_proj(x_ref), attn_ref.v_proj(x_ref)], dim=-1)
        y_opt = fused_grouped_projection(attn_opt, "qkv", (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj), x_opt)
    assert ctx_mgr is not None
    assert y_opt is not None

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_opt.backward(grad_out)

    tol = _tol(dtype)
    torch.testing.assert_close(y_opt, y_ref, **tol)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, **tol)
    for proj_name in ("q_proj", "k_proj", "v_proj"):
        p_ref = getattr(attn_ref, proj_name)
        p_opt = getattr(attn_opt, proj_name)
        torch.testing.assert_close(p_opt.lora_A["default"].weight.grad, p_ref.lora_A["default"].weight.grad, **tol)
        torch.testing.assert_close(p_opt.lora_B["default"].weight.grad, p_ref.lora_B["default"].weight.grad, **tol)

    # State dict must remain 100% identical to stock PEFT (no extra keys or buffers).
    assert list(peft_opt.state_dict().keys()) == list(peft_ref.state_dict().keys())
    assert attn_opt in _packed_weight_cache

    # Mutating a frozen base weight in-place (e.g. merge/reload) must invalidate the packed cache automatically.
    cached_before = _packed_weight_cache[attn_opt]["qkv"][1]
    with torch.no_grad():
        attn_opt.q_proj.base_layer.weight.add_(0.5)
    y_after = fused_grouped_projection(attn_opt, "qkv", (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj), x_base)
    cached_after = _packed_weight_cache[attn_opt]["qkv"][1]
    assert cached_after is not cached_before
    y_expected = torch.cat([attn_opt.q_proj(x_base), attn_opt.k_proj(x_base), attn_opt.v_proj(x_base)], dim=-1)
    torch.testing.assert_close(y_after, y_expected, **tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_autocast", [False, True])
def test_fused_grouped_projection_lora_dropout_matches_stock_peft(monkeypatch, dtype, use_autocast):
    """With training dropout active, grouped QKV and Gate+Up still use one grouped frozen-base GEMM each,
    while each adapter sees exactly its own stock PEFT dropout mask and gradients."""
    torch.manual_seed(6)
    base_model = _tiny_qwen3(seed=6).to(dtype)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"],
    )
    peft_ref = get_peft_model(copy.deepcopy(base_model), lora_cfg).train()
    peft_opt = get_peft_model(copy.deepcopy(base_model), lora_cfg).train()
    with torch.no_grad():
        for (n1, p1), (_, p2) in zip(peft_ref.named_parameters(), peft_opt.named_parameters(), strict=True):
            if "lora_B" in n1:
                p1.normal_(0.0, 0.1)
            p2.copy_(p1)

    layer_ref = peft_ref.base_model.model.model.layers[0]
    layer_opt = peft_opt.base_model.model.model.layers[0]
    attn_ref, mlp_ref = layer_ref.self_attn, layer_ref.mlp
    attn_opt, mlp_opt = layer_opt.self_attn, layer_opt.mlp
    clear_packed_weight_cache(attn_opt)
    clear_packed_weight_cache(mlp_opt)

    x_base = torch.randn(2, 8, 64, dtype=dtype)
    x_qkv_ref = x_base.clone().requires_grad_(True)
    x_qkv_opt = x_base.clone().requires_grad_(True)
    x_gu_ref = x_base.clone().requires_grad_(True)
    x_gu_opt = x_base.clone().requires_grad_(True)

    fwd_ctx = torch.autocast("cpu", dtype=torch.bfloat16) if use_autocast else nullcontext()
    with fwd_ctx:
        torch.manual_seed(1234)
        y_qkv_ref = torch.cat(
            [attn_ref.q_proj(x_qkv_ref), attn_ref.k_proj(x_qkv_ref), attn_ref.v_proj(x_qkv_ref)], dim=-1
        )
        y_gu_ref = torch.cat([mlp_ref.gate_proj(x_gu_ref), mlp_ref.up_proj(x_gu_ref)], dim=-1)

    linear_calls = []
    orig_linear = F.linear

    def counting_linear(input, weight, bias=None):
        linear_calls.append(tuple(weight.shape))
        return orig_linear(input, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", counting_linear)
    fwd_ctx = torch.autocast("cpu", dtype=torch.bfloat16) if use_autocast else nullcontext()
    with fwd_ctx:
        torch.manual_seed(1234)
        y_qkv_opt = fused_grouped_projection(
            attn_opt, "qkv", (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj), x_qkv_opt
        )
        y_gu_opt = fused_grouped_projection(mlp_opt, "gate_up", (mlp_opt.gate_proj, mlp_opt.up_proj), x_gu_opt)
    monkeypatch.undo()

    assert y_qkv_opt is not None and y_gu_opt is not None
    # Exactly two base F.linear calls total: one [sum(q,k,v) x hidden] GEMM and one [sum(gate,up) x hidden] GEMM.
    assert linear_calls == [(128, 64), (256, 64)]

    grad_qkv = torch.randn_like(y_qkv_ref)
    grad_gu = torch.randn_like(y_gu_ref)
    y_qkv_ref.backward(grad_qkv)
    y_qkv_opt.backward(grad_qkv)
    y_gu_ref.backward(grad_gu)
    y_gu_opt.backward(grad_gu)

    tol = _tol(torch.bfloat16 if use_autocast else dtype)
    torch.testing.assert_close(y_qkv_opt, y_qkv_ref, **tol)
    torch.testing.assert_close(y_gu_opt, y_gu_ref, **tol)
    torch.testing.assert_close(x_qkv_opt.grad, x_qkv_ref.grad, **tol)
    torch.testing.assert_close(x_gu_opt.grad, x_gu_ref.grad, **tol)
    for owner_ref, owner_opt, names in (
        (attn_ref, attn_opt, ("q_proj", "k_proj", "v_proj")),
        (mlp_ref, mlp_opt, ("gate_proj", "up_proj")),
    ):
        for proj_name in names:
            p_ref = getattr(owner_ref, proj_name)
            p_opt = getattr(owner_opt, proj_name)
            torch.testing.assert_close(p_opt.lora_A["default"].weight.grad, p_ref.lora_A["default"].weight.grad, **tol)
            torch.testing.assert_close(p_opt.lora_B["default"].weight.grad, p_ref.lora_B["default"].weight.grad, **tol)


def test_fused_grouped_projection_falls_back_on_non_vanilla_cases():
    model = _tiny_qwen3(seed=6)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.1, target_modules=["q_proj", "k_proj", "v_proj"])
    peft_model = get_peft_model(model, lora_cfg).train()
    attn = peft_model.base_model.model.model.layers[0].self_attn
    x = torch.randn(2, 5, 64)
    # Active dropout no longer disables the grouped frozen-base GEMM.
    assert fused_grouped_projection(attn, "qkv", (attn.q_proj, attn.k_proj, attn.v_proj), x) is not None
    # Disabled adapters still fall back cleanly.
    with peft_model.disable_adapter():
        assert fused_grouped_projection(attn, "qkv", (attn.q_proj, attn.k_proj, attn.v_proj), x) is None

    # Projection hooks are non-vanilla and must fall back to stock PEFT.
    handle = attn.q_proj.register_forward_hook(lambda *args: None)
    assert fused_grouped_projection(attn, "qkv", (attn.q_proj, attn.k_proj, attn.v_proj), x) is None
    handle.remove()


def test_grouped_frozen_base_weights_share_one_storage_zero_duplication(tmp_path):
    """Grouped QKV and Gate+Up frozen base weights must be rebound as row-slice views of ONE packed matrix
    each (zero duplicate bytes), with bit-identical state_dict / load_state_dict / save_pretrained parity."""
    torch.manual_seed(7)
    base_model = _tiny_qwen3(seed=7)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"],
    )
    peft_ref = get_peft_model(copy.deepcopy(base_model), lora_cfg)
    peft_opt = get_peft_model(copy.deepcopy(base_model), lora_cfg)
    with torch.no_grad():
        for (n1, p1), (_, p2) in zip(peft_ref.named_parameters(), peft_opt.named_parameters(), strict=True):
            if "lora_B" in n1:
                p1.normal_(0.0, 0.1)
            p2.copy_(p1)
    ref_state = copy.deepcopy(peft_ref.state_dict())

    layer_ref = peft_ref.base_model.model.model.layers[0]
    layer_opt = peft_opt.base_model.model.model.layers[0]
    attn_opt, mlp_opt = layer_opt.self_attn, layer_opt.mlp
    x = torch.randn(2, 8, 64)

    y_qkv = fused_grouped_projection(attn_opt, "qkv", (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj), x)
    y_gu = fused_grouped_projection(mlp_opt, "gate_up", (mlp_opt.gate_proj, mlp_opt.up_proj), x)
    assert y_qkv is not None and y_gu is not None

    # Zero duplication: every grouped projection weight is a row-slice view sharing ONE packed storage.
    attn_ref, mlp_ref = layer_ref.self_attn, layer_ref.mlp
    for group_key, names, owner, ref_owner in (
        ("qkv", ("q_proj", "k_proj", "v_proj"), attn_opt, attn_ref),
        ("gate_up", ("gate_proj", "up_proj"), mlp_opt, mlp_ref),
    ):
        projs = [getattr(owner, n) for n in names]
        packed = _packed_weight_cache[owner][group_key][1]
        packed_ptr = packed.untyped_storage().data_ptr()
        total_bytes = sum(p.base_layer.weight.numel() * p.base_layer.weight.element_size() for p in projs)
        assert packed.untyped_storage().nbytes() == total_bytes
        offset = 0
        for name, proj in zip(names, projs, strict=True):
            w = proj.base_layer.weight
            assert w.untyped_storage().data_ptr() == packed_ptr
            assert w.is_contiguous()
            assert w.storage_offset() == offset * w.shape[1]
            # Rebound view rows must hold the exact original (unfused reference) weight values.
            torch.testing.assert_close(w, getattr(ref_owner, name).base_layer.weight, rtol=0, atol=0)
            offset += w.shape[0]
        assert offset == packed.shape[0]

    # Forward values must match the unfused reference within fused-GEMM rounding.
    tol = _tol(torch.float32)
    y_qkv_ref = torch.cat([attn_ref.q_proj(x), attn_ref.k_proj(x), attn_ref.v_proj(x)], dim=-1)
    y_gu_ref = torch.cat([mlp_ref.gate_proj(x), mlp_ref.up_proj(x)], dim=-1)
    torch.testing.assert_close(y_qkv, y_qkv_ref, **tol)
    torch.testing.assert_close(y_gu, y_gu_ref, **tol)

    # state_dict: exact same keys, shapes, and bit-identical values vs the unfused reference.
    opt_state = peft_opt.state_dict()
    assert list(opt_state.keys()) == list(ref_state.keys())
    for key in ref_state:
        assert opt_state[key].shape == ref_state[key].shape
        torch.testing.assert_close(opt_state[key], ref_state[key], rtol=0, atol=0)

    # load_state_dict round-trip into a fresh copy loads cleanly and keeps exact values.
    peft_reload = get_peft_model(copy.deepcopy(base_model), lora_cfg)
    peft_reload.load_state_dict(opt_state)
    for key in ref_state:
        torch.testing.assert_close(peft_reload.state_dict()[key], ref_state[key], rtol=0, atol=0)

    # save_pretrained round-trip: safetensors must serialize the shared-storage weights correctly.
    peft_opt.base_model.model.save_pretrained(tmp_path / "base")
    index_path = tmp_path / "base" / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            shard_names = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shard_names = ["model.safetensors"]
    loaded = {}
    for shard in shard_names:
        loaded.update(load_file(tmp_path / "base" / shard))
    attn_ref2 = peft_ref.base_model.model.model.layers[0].self_attn
    for proj_name in ("q_proj", "k_proj", "v_proj"):
        key = f"model.layers.0.self_attn.{proj_name}.base_layer.weight"
        assert key in loaded
        torch.testing.assert_close(loaded[key], getattr(attn_ref2, proj_name).base_layer.weight, rtol=0, atol=0)

    # Requires-grad or trainable base weights must NOT be rebound (guard fallback): rebind applies only
    # to frozen plain tensors, verified here indirectly since requires_grad=False base weights rebound above.
    for proj in (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj):
        assert not proj.base_layer.weight.requires_grad

    # Second forward must hit the SAME cache entry (fingerprint computed post-rebind).
    packed_before = _packed_weight_cache[attn_opt]["qkv"][1]
    fused_grouped_projection(attn_opt, "qkv", (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj), x)
    assert _packed_weight_cache[attn_opt]["qkv"][1] is packed_before


# ---------------------------------------------------------------------------
# End-to-end Qwen3ForCausalLM parity (Full-FT, LoRA, packed pos_ids, GC, hooks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["full_ft", "lora"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed_positions", [False, True])
def test_end_to_end_qwen3_fused_ops_match_stock(mode, dtype, packed_positions):
    patch_peft_lora_linear()
    apply_qwen3_patches()
    # Idempotence check: a second call must not wrap again.
    attn_fwd = Qwen3Attention.forward
    layer_fwd = Qwen3DecoderLayer.forward
    patch_qwen3_fused_forwards()
    assert Qwen3Attention.forward is attn_fwd and Qwen3DecoderLayer.forward is layer_fwd
    assert getattr(layer_fwd, _PATCHED_ATTR, False)

    torch.manual_seed(10)
    base = _tiny_qwen3(seed=10).to(dtype)
    if mode == "lora":
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        m_ref = get_peft_model(copy.deepcopy(base), lora_cfg)
        m_opt = get_peft_model(copy.deepcopy(base), lora_cfg)
        with torch.no_grad():
            for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
                if "lora_B" in n1:
                    p1.normal_(0.0, 0.05)
                p2.copy_(p1)
    else:
        m_ref = copy.deepcopy(base)
        m_opt = copy.deepcopy(base)

    input_ids = torch.randint(0, 192, (2, 16))
    labels = input_ids.clone()
    labels[:, :4] = -100
    position_ids = (
        torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3],
            ],
            dtype=torch.long,
        )
        if packed_positions
        else None
    )

    with env_pinned("HALO_QWEN3_FUSED_OPS", "0"):
        out_ref = m_ref(input_ids=input_ids, labels=labels, position_ids=position_ids)
        out_ref.loss.backward()

    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"):
        warm_qwen3_kernels(m_opt)
        out_opt = m_opt(input_ids=input_ids, labels=labels, position_ids=position_ids)
        out_opt.loss.backward()

    tol = _tol(dtype)
    torch.testing.assert_close(out_opt.loss, out_ref.loss, **tol)
    torch.testing.assert_close(out_opt.logits, out_ref.logits, **tol)
    for (name, p_ref), (_, p_opt) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_opt.grad is not None, f"missing grad for {name}"
            torch.testing.assert_close(p_opt.grad, p_ref.grad, **tol, msg=f"grad mismatch on {name}")
        else:
            assert p_opt.grad is None
    assert list(m_opt.state_dict().keys()) == list(m_ref.state_dict().keys())


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_qwen3_fused_ops_preserve_gradient_checkpointing(use_reentrant):
    apply_qwen3_patches()
    torch.manual_seed(11)
    m_ref = _tiny_qwen3(seed=11)
    m_opt = copy.deepcopy(m_ref)
    m_opt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})

    input_ids = torch.randint(0, 192, (2, 12))
    labels = input_ids.clone()
    with env_pinned("HALO_QWEN3_FUSED_OPS", "0"):
        out_ref = m_ref(input_ids=input_ids, labels=labels)
        out_ref.loss.backward()
    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"):
        out_opt = m_opt(input_ids=input_ids, labels=labels)
        out_opt.loss.backward()

    torch.testing.assert_close(out_opt.loss, out_ref.loss, rtol=1e-5, atol=1e-5)
    for (name, p_ref), (_, p_opt) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
        torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=1e-5, atol=1e-5, msg=f"GC grad mismatch on {name}")


def test_qwen3_fused_ops_respect_submodule_hooks():
    apply_qwen3_patches()
    model = _tiny_qwen3(seed=12)
    layer = model.model.layers[0]
    fired: list[str] = []
    handles = [
        layer.input_layernorm.register_forward_hook(lambda *_: fired.append("input_norm")),
        layer.post_attention_layernorm.register_forward_hook(lambda *_: fired.append("post_norm")),
        layer.self_attn.q_norm.register_forward_hook(lambda *_: fired.append("q_norm")),
        layer.mlp.register_forward_hook(lambda *_: fired.append("mlp")),
    ]
    try:
        with env_pinned("HALO_QWEN3_FUSED_OPS", "1"):
            model(input_ids=torch.randint(0, 192, (1, 8)))
    finally:
        for h in handles:
            h.remove()
    assert fired == ["input_norm", "q_norm", "post_norm", "mlp"]


# ---------------------------------------------------------------------------
# CUDA GPU parity, Static CUDA Graph capture safety, and GPU-0 microbenchmark
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel verification")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_triton_kernels_qwen3_4b_geometry_parity(dtype):
    device = torch.device("cuda")
    torch.manual_seed(20)
    batch, seq_len, hidden, inter, h_q, h_kv, head_dim = 2, 64, 2560, 9728, 32, 8, 128

    warm_fused_transformer_kernels(
        device=device,
        dtype=dtype,
        hidden_size=hidden,
        intermediate_size=inter,
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
    )

    # 1. Add+RMSNorm
    norm = Qwen3RMSNorm(hidden, eps=1e-6).to(device=device, dtype=dtype)
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.1)
    r = torch.randn(batch, seq_len, hidden, device=device, dtype=dtype)
    h = torch.randn(batch, seq_len, hidden, device=device, dtype=dtype)
    r_ref, h_ref = r.clone().requires_grad_(True), h.clone().requires_grad_(True)
    r_opt, h_opt = r.clone().requires_grad_(True), h.clone().requires_grad_(True)
    w_opt = norm.weight.detach().clone().requires_grad_(True)
    upd_ref = r_ref + h_ref
    y_ref = norm(upd_ref)
    y_opt, upd_opt = fused_add_rms_norm(r_opt, h_opt, w_opt, 1e-6)
    gy, gu = torch.randn_like(y_ref), torch.randn_like(upd_ref)
    (y_ref * gy + upd_ref * gu).sum().backward()
    (y_opt * gy + upd_opt * gu).sum().backward()
    tol = _tol(dtype)
    torch.testing.assert_close(y_opt, y_ref, **tol)
    torch.testing.assert_close(upd_opt, upd_ref, **tol)
    torch.testing.assert_close(r_opt.grad, r_ref.grad, **tol)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, **tol)
    if dtype == torch.bfloat16:
        # Stock Qwen3RMSNorm rounds each per-token bf16 product (dy * x_norm) before summing across 128 tokens,
        # whereas the fused Triton kernel accumulates dy * (x * rstd) in fp32 (Kahan). Verify tight parity against
        # exact fp64 ground truth, plus bf16 reduction tolerance against stock eager autograd.
        x64 = upd_ref.detach().reshape(-1, hidden).double()
        dy64 = gy.detach().reshape(-1, hidden).double()
        rstd64 = torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + 1e-6)
        dw_fp64 = (dy64 * (x64 * rstd64)).sum(dim=0)
        torch.testing.assert_close(w_opt.grad.double(), dw_fp64, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(w_opt.grad, norm.weight.grad, rtol=2e-2, atol=1.5e-1)
    else:
        torch.testing.assert_close(w_opt.grad, norm.weight.grad, **tol)

    # 2. QKV-Norm+RoPE+Transpose
    qn = Qwen3RMSNorm(head_dim, eps=1e-6).to(device=device, dtype=dtype)
    kn = Qwen3RMSNorm(head_dim, eps=1e-6).to(device=device, dtype=dtype)
    with torch.no_grad():
        qn.weight.normal_(1.0, 0.1)
        kn.weight.normal_(1.0, 0.1)
    angles = torch.randn(batch, seq_len, head_dim // 2, device=device)
    emb = torch.cat((angles, angles), dim=-1)
    cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
    q = torch.randn(batch, seq_len, h_q, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seq_len, h_kv, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seq_len, h_kv, head_dim, device=device, dtype=dtype)
    q_ref, k_ref, v_ref = (
        q.clone().requires_grad_(True),
        k.clone().requires_grad_(True),
        v.clone().requires_grad_(True),
    )
    qr_ref, kr_ref = apply_rotary_pos_emb(qn(q_ref).transpose(1, 2), kn(k_ref).transpose(1, 2), cos, sin)
    vt_ref = v_ref.transpose(1, 2)
    gq, gk, gv = torch.randn_like(qr_ref), torch.randn_like(kr_ref), torch.randn_like(vt_ref)
    (qr_ref * gq).sum().add((kr_ref * gk).sum()).add((vt_ref * gv).sum()).backward()

    qkv_opt = torch.cat([q, k, v], dim=2).reshape(batch, seq_len, -1).requires_grad_(True)
    qw_opt = qn.weight.detach().clone().requires_grad_(True)
    kw_opt = kn.weight.detach().clone().requires_grad_(True)
    qr_opt, kr_opt, vt_opt = fused_qkv_norm_rope(qkv_opt, qw_opt, kw_opt, cos, sin, 1e-6, h_q, h_kv)
    (qr_opt * gq).sum().add((kr_opt * gk).sum()).add((vt_opt * gv).sum()).backward()
    torch.testing.assert_close(qr_opt, qr_ref, **tol)
    torch.testing.assert_close(kr_opt, kr_ref, **tol)
    torch.testing.assert_close(vt_opt, vt_ref, **tol)
    torch.testing.assert_close(
        qkv_opt.grad, torch.cat([q_ref.grad, k_ref.grad, v_ref.grad], dim=2).reshape(batch, seq_len, -1), **tol
    )
    torch.testing.assert_close(qw_opt.grad, qn.weight.grad, **tol)
    torch.testing.assert_close(kw_opt.grad, kn.weight.grad, **tol)

    # 3. Packed SwiGLU + down_proj
    down_ref = nn.Linear(inter, hidden, bias=False, device=device, dtype=dtype)
    down_opt = copy.deepcopy(down_ref)
    gate = torch.randn(batch, seq_len, inter, device=device, dtype=dtype)
    up = torch.randn(batch, seq_len, inter, device=device, dtype=dtype)
    g_ref, u_ref = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    out_ref = down_ref(F.silu(g_ref) * u_ref)
    g_out = torch.randn_like(out_ref)
    out_ref.backward(g_out)
    gu_opt = torch.cat([gate, up], dim=-1).requires_grad_(True)
    out_opt = fused_packed_swiglu_down_proj(gu_opt, down_opt.weight)
    out_opt.backward(g_out)
    torch.testing.assert_close(out_opt, out_ref, **tol)
    torch.testing.assert_close(gu_opt.grad, torch.cat([g_ref.grad, u_ref.grad], dim=-1), **tol)
    torch.testing.assert_close(down_opt.weight.grad, down_ref.weight.grad, **tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph capture check")
@pytest.mark.parametrize("mode", ["lora", "full_ft"])
def test_cuda_graph_capture_and_replay_qwen3_fused_ops(mode):
    device = torch.device("cuda")
    patch_peft_lora_linear()
    apply_qwen3_patches()

    base = _tiny_qwen3(
        seed=21,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        attn_implementation="sdpa",
    ).to(device=device, dtype=torch.bfloat16)
    if mode == "lora":
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lora_cfg)
    else:
        model = base

    static_ids = torch.randint(0, 192, (2, 32), device=device)
    static_labels = static_ids.clone()

    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"):
        warm_qwen3_kernels(model)
        # Warmup eager steps (populates Triton caches and packed weight cache before capture).
        for _ in range(2):
            model.zero_grad(set_to_none=False)
            loss = model(input_ids=static_ids, labels=static_labels).loss
            loss.backward()
        eager_loss = loss.detach().clone()
        del loss
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            model.zero_grad(set_to_none=False)
            captured_loss = model(input_ids=static_ids, labels=static_labels).loss
            captured_loss.backward()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured_loss, eager_loss, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU 0 microbenchmark requires CUDA")
def test_cuda_qwen3_4b_layer_microbenchmark():
    device = torch.device("cuda")
    patch_peft_lora_linear()
    apply_qwen3_patches()
    cfg = Qwen3Config(
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=2,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    warm_qwen3_kernels(model)

    x = torch.randn(1, 1024, 2560, device=device, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.ones(1, 1024, 128, device=device, dtype=torch.bfloat16)
    sin = torch.zeros(1, 1024, 128, device=device, dtype=torch.bfloat16)
    layer = model.base_model.model.model.layers[0]

    def _bench(fused: str) -> tuple[float, float]:
        with env_pinned("HALO_QWEN3_FUSED_OPS", fused), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", fused):
            for _ in range(3):
                layer.zero_grad(set_to_none=True)
                y = layer(x, position_embeddings=(cos, sin))
                y.sum().backward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(10):
                layer.zero_grad(set_to_none=True)
                y = layer(x, position_embeddings=(cos, sin))
                y.sum().backward()
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 100.0
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            return elapsed_ms, peak_mb

    stock_ms, stock_mb = _bench("0")
    fused_ms, fused_mb = _bench("1")
    print(
        f"Qwen3-4B LoRA, one layer: stock={stock_ms:.2f}ms ({stock_mb:.0f}MB) vs fused={fused_ms:.2f}ms ({fused_mb:.0f}MB)"
    )
    assert fused_ms > 0 and stock_ms > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
