"""CPU parity, gradient, checkpoint-RNG, and CUDA-gated tests for fused Philox-dropout LoRA kernels,
fused NVFP4 per-tensor amax scaling, and Qwen3 default FA2 SDPA priority preservation."""

from __future__ import annotations

import ast
import inspect
import math
import pathlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import (
    env_pinned,
    lora_retain_dropped_operands_enabled,
    qwen3_fused_lora_dropout_enabled,
    sm120_fused_nvfp4_amax_enabled,
)
from halo.kernels import fused_lora, fused_transformer, lora_triton, sm120_dense_lowp
from halo.kernels.coat_actcomp import coat_actcomp_context
from halo.kernels.fused_lora import (
    _FusedGroupedLoraLinearFunction,
    extract_vanilla_lora_parts_with_dropout,
    fused_lora_linear,
)
from halo.kernels.fused_transformer import fused_packed_swiglu_down_proj, fused_swiglu_down_proj
from halo.kernels.lora_triton import (
    _cpu_philox_mask,
    _cpu_philox_u01,
    lora_dropout_checkpoint_rng_context,
    resolve_lora_dropout_seed,
)
from halo.kernels.sm120_dense_lowp import compute_nvfp4_per_tensor_scale
from halo.models.families import qwen3 as qwen3_mod
from halo.models.families.qwen3 import apply_qwen3_patches

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None


def _tiny_qwen3(*, seed: int = 7, num_hidden_layers: int = 1) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=192,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg)


# ---------------------------------------------------------------------------
# Env toggles
# ---------------------------------------------------------------------------


def test_env_toggles_default_on_and_disable():
    with (
        env_pinned("HALO_QWEN3_FUSED_LORA_DROPOUT", ""),
        env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", ""),
        env_pinned("HALO_SM120_FUSED_NVFP4_AMAX", ""),
    ):
        assert qwen3_fused_lora_dropout_enabled() is True
        assert lora_retain_dropped_operands_enabled() is True
        assert sm120_fused_nvfp4_amax_enabled() is True

    with (
        env_pinned("HALO_QWEN3_FUSED_LORA_DROPOUT", "0"),
        env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", "0"),
        env_pinned("HALO_SM120_FUSED_NVFP4_AMAX", "0"),
    ):
        assert qwen3_fused_lora_dropout_enabled() is False
        assert lora_retain_dropped_operands_enabled() is False
        assert sm120_fused_nvfp4_amax_enabled() is False


# ---------------------------------------------------------------------------
# Fused Philox-dropout single & grouped LoRA exact forward/backward parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dropout_p", [0.0, 0.05, 0.25, 1.0])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_lora_linear_dropout_exact_mask_and_grad_parity(monkeypatch, dropout_p, use_bias, dtype):
    torch.manual_seed(101)
    m_rows, k_dim, n_out, rank = 12, 32, 48, 8
    scaling = 2.0
    fixed_seed = torch.tensor([1337], dtype=torch.int32)
    monkeypatch.setattr(
        fused_lora,
        "resolve_lora_dropout_seed",
        lambda device, *, use_dropout: (fixed_seed.to(device), False) if use_dropout else (None, False),
    )

    x_init = torch.randn((2, m_rows // 2, k_dim), dtype=dtype)
    w_base = torch.randn((n_out, k_dim), dtype=dtype)
    b_base = torch.randn((n_out,), dtype=dtype) if use_bias else None
    w_a_init = torch.randn((rank, k_dim), dtype=torch.float32) * 0.1
    w_b_init = torch.randn((n_out, rank), dtype=torch.float32) * 0.1
    b_b_init = (torch.randn((n_out,), dtype=torch.float32) * 0.1) if use_bias else None

    x_opt = x_init.clone().requires_grad_(True)
    w_a_opt = w_a_init.clone().requires_grad_(True)
    w_b_opt = w_b_init.clone().requires_grad_(True)
    b_b_opt = b_b_init.clone().requires_grad_(True) if use_bias else None

    y_opt = fused_lora_linear(x_opt, w_base, b_base, w_a_opt, w_b_opt, b_b_opt, scaling, dropout_p)

    # Independent exact-mask reference.
    x_ref = x_init.clone().requires_grad_(True)
    w_a_ref = w_a_init.clone().requires_grad_(True)
    w_b_ref = w_b_init.clone().requires_grad_(True)
    b_b_ref = b_b_init.clone().requires_grad_(True) if use_bias else None

    mask = _cpu_philox_mask(1337 * 3, m_rows, k_dim, dropout_p, x_ref.device).view_as(x_ref)
    x_drop = x_ref.float() * mask
    y_lora = F.linear(F.linear(x_drop, w_a_ref), w_b_ref, b_b_ref) * scaling
    y_ref = F.linear(x_ref, w_base, b_base) + y_lora.to(dtype)

    grad_y = torch.randn_like(y_opt)
    y_opt.backward(grad_y)
    y_ref.backward(grad_y)

    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {"rtol": 3e-2, "atol": 3e-2}
    torch.testing.assert_close(y_opt, y_ref, **tol)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, **tol)
    torch.testing.assert_close(w_a_opt.grad, w_a_ref.grad, **tol)
    torch.testing.assert_close(w_b_opt.grad, w_b_ref.grad, **tol)
    if use_bias:
        torch.testing.assert_close(b_b_opt.grad, b_b_ref.grad, **tol)
    if dropout_p == 1.0:
        torch.testing.assert_close(w_a_opt.grad, torch.zeros_like(w_a_opt.grad), rtol=0, atol=0)
        torch.testing.assert_close(w_b_opt.grad, torch.zeros_like(w_b_opt.grad), rtol=0, atol=0)


@pytest.mark.parametrize("out_splits", [(32, 16, 16), (48, 48)])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05, 0.2])
def test_fused_grouped_lora_dropout_exact_parity_and_finite_diff(monkeypatch, out_splits, dropout_p):
    torch.manual_seed(202)
    m_rows, k_dim, rank = 8, 24, 6
    count = len(out_splits)
    total_out = sum(out_splits)
    scalings = tuple(1.5 + 0.5 * i for i in range(count))
    dropout_ps = tuple(dropout_p for _ in range(count))
    fixed_seed = torch.tensor([4242], dtype=torch.int32)
    monkeypatch.setattr(
        fused_lora,
        "resolve_lora_dropout_seed",
        lambda device, *, use_dropout: (fixed_seed.to(device), False) if use_dropout else (None, False),
    )

    x_init = torch.randn((2, m_rows // 2, k_dim), dtype=torch.float32)
    packed_w = torch.randn((total_out, k_dim), dtype=torch.float32)
    packed_b = torch.randn((total_out,), dtype=torch.float32)
    wa_inits = [torch.randn((rank, k_dim), dtype=torch.float32) * 0.1 for _ in range(count)]
    wb_inits = [torch.randn((w, rank), dtype=torch.float32) * 0.1 for w in out_splits]
    bb_inits = [torch.randn((w,), dtype=torch.float32) * 0.1 for w in out_splits]

    x_opt = x_init.clone().requires_grad_(True)
    wa_opt = [t.clone().requires_grad_(True) for t in wa_inits]
    wb_opt = [t.clone().requires_grad_(True) for t in wb_inits]
    bb_opt = [t.clone().requires_grad_(True) for t in bb_inits]

    y_opt = _FusedGroupedLoraLinearFunction.apply(
        x_opt,
        packed_w,
        packed_b,
        out_splits,
        tuple(rank for _ in range(count)),
        scalings,
        tuple(True for _ in range(count)),
        dropout_ps,
        *wa_opt,
        *wb_opt,
        *bb_opt,
    )

    x_ref = x_init.clone().requires_grad_(True)
    wa_ref = [t.clone().requires_grad_(True) for t in wa_inits]
    wb_ref = [t.clone().requires_grad_(True) for t in wb_inits]
    bb_ref = [t.clone().requires_grad_(True) for t in bb_inits]

    base_out = F.linear(x_ref, packed_w, packed_b)
    lora_slices = []
    for idx in range(count):
        mask = _cpu_philox_mask(4242 * 3 + idx, m_rows, k_dim, dropout_p, x_ref.device).view_as(x_ref)
        x_drop = x_ref * mask
        lora_slices.append(F.linear(F.linear(x_drop, wa_ref[idx]), wb_ref[idx], bb_ref[idx]) * scalings[idx])
    y_ref = base_out + torch.cat(lora_slices, dim=-1)

    grad_y = torch.randn_like(y_opt)
    y_opt.backward(grad_y)
    y_ref.backward(grad_y)

    torch.testing.assert_close(y_opt, y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
    for idx in range(count):
        torch.testing.assert_close(wa_opt[idx].grad, wa_ref[idx].grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(wb_opt[idx].grad, wb_ref[idx].grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(bb_opt[idx].grad, bb_ref[idx].grad, rtol=1e-4, atol=1e-4)

    # Finite-difference check on x proves backward regenerates the exact forward Philox mask.
    if dropout_p > 0.0:
        eps = 1e-3
        probe_indices = [(0, 0, 0), (0, 2, 7), (1, 1, 15)]
        for bi, si, ki in probe_indices:
            x_plus = x_init.clone()
            x_minus = x_init.clone()
            x_plus[bi, si, ki] += eps
            x_minus[bi, si, ki] -= eps
            with torch.no_grad():
                y_p = _FusedGroupedLoraLinearFunction.apply(
                    x_plus,
                    packed_w,
                    packed_b,
                    out_splits,
                    tuple(rank for _ in range(count)),
                    scalings,
                    tuple(True for _ in range(count)),
                    dropout_ps,
                    *wa_inits,
                    *wb_inits,
                    *bb_inits,
                )
                y_m = _FusedGroupedLoraLinearFunction.apply(
                    x_minus,
                    packed_w,
                    packed_b,
                    out_splits,
                    tuple(rank for _ in range(count)),
                    scalings,
                    tuple(True for _ in range(count)),
                    dropout_ps,
                    *wa_inits,
                    *wb_inits,
                    *bb_inits,
                )
                fd = ((y_p - y_m) * grad_y).sum() / (2.0 * eps)
            torch.testing.assert_close(x_opt.grad[bi, si, ki], fd, rtol=2e-2, atol=2e-2)


def test_philox_dropout_mask_unbiased_and_branch_independent():
    rows, cols = 256, 256
    for p in (0.05, 0.2):
        m0 = _cpu_philox_mask(999 * 3 + 0, rows, cols, p, torch.device("cpu"))
        m1 = _cpu_philox_mask(999 * 3 + 1, rows, cols, p, torch.device("cpu"))
        m2 = _cpu_philox_mask(999 * 3 + 2, rows, cols, p, torch.device("cpu"))
        keep_frac = (m0 > 0).float().mean().item()
        assert abs(keep_frac - (1.0 - p)) < 0.01
        assert abs(m0.mean().item() - 1.0) < 0.015
        # Branch masks must be statistically uncorrelated.
        for a, b in ((m0, m1), (m0, m2), (m1, m2)):
            ac = a - a.mean()
            bc = b - b.mean()
            corr = (ac * bc).sum().item() / (ac.norm().item() * bc.norm().item())
            assert abs(corr) < 0.03


# ---------------------------------------------------------------------------
# Dropout-capable activation-recomputing SwiGLU + down_proj
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05, 0.25])
def test_fused_swiglu_down_proj_lora_dropout_parity(monkeypatch, packed, dropout_p):
    torch.manual_seed(303)
    b_sz, seq_len, inter, hidden, rank = 2, 6, 32, 24, 6
    scaling = 2.0
    fixed_seed = torch.tensor([777], dtype=torch.int32)
    monkeypatch.setattr(
        "halo.kernels.fused_transformer.resolve_lora_dropout_seed",
        lambda device, *, use_dropout: (fixed_seed.to(device), False) if use_dropout else (None, False),
    )

    gate_init = torch.randn((b_sz, seq_len, inter), dtype=torch.float32)
    up_init = torch.randn((b_sz, seq_len, inter), dtype=torch.float32)
    w_down = torch.randn((hidden, inter), dtype=torch.float32)
    w_a_init = torch.randn((rank, inter), dtype=torch.float32) * 0.1
    w_b_init = torch.randn((hidden, rank), dtype=torch.float32) * 0.1

    w_a_opt = w_a_init.clone().requires_grad_(True)
    w_b_opt = w_b_init.clone().requires_grad_(True)
    if packed:
        gu_opt = torch.cat([gate_init, up_init], dim=-1).requires_grad_(True)
        y_opt = fused_packed_swiglu_down_proj(gu_opt, w_down, None, w_a_opt, w_b_opt, None, scaling, dropout_p)
    else:
        g_opt = gate_init.clone().requires_grad_(True)
        u_opt = up_init.clone().requires_grad_(True)
        y_opt = fused_swiglu_down_proj(g_opt, u_opt, w_down, None, w_a_opt, w_b_opt, None, scaling, dropout_p)

    g_ref = gate_init.clone().requires_grad_(True)
    u_ref = up_init.clone().requires_grad_(True)
    w_a_ref = w_a_init.clone().requires_grad_(True)
    w_b_ref = w_b_init.clone().requires_grad_(True)
    act_ref = F.silu(g_ref) * u_ref
    mask = _cpu_philox_mask(777 * 3, b_sz * seq_len, inter, dropout_p, act_ref.device).view_as(act_ref)
    y_ref = F.linear(act_ref, w_down) + F.linear(F.linear(act_ref * mask, w_a_ref), w_b_ref) * scaling

    grad_y = torch.randn_like(y_opt)
    y_opt.backward(grad_y)
    y_ref.backward(grad_y)

    torch.testing.assert_close(y_opt, y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w_a_opt.grad, w_a_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w_b_opt.grad, w_b_ref.grad, rtol=1e-4, atol=1e-4)
    if packed:
        torch.testing.assert_close(gu_opt.grad, torch.cat([g_ref.grad, u_ref.grad], dim=-1), rtol=1e-4, atol=1e-4)
    else:
        torch.testing.assert_close(g_opt.grad, g_ref.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(u_opt.grad, u_ref.grad, rtol=1e-4, atol=1e-4)


def test_extract_down_proj_parts_with_dropout_guards(monkeypatch):
    base = _tiny_qwen3(seed=15).to(torch.bfloat16)
    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["down_proj"])
    peft_model = get_peft_model(base, lora_cfg).train()
    down_proj = peft_model.base_model.model.model.layers[0].mlp.down_proj
    probe_x = torch.randn((2, 8, 128), dtype=torch.bfloat16)

    # On CPU (supports_fused_lora_triton=False), active dropout stays None so CPU stock-RNG paths remain intact.
    assert extract_vanilla_lora_parts_with_dropout(down_proj, probe_x) is None

    # When Triton support is active (CUDA), active nn.Dropout unlocks fused SwiGLU+down_proj with dropout_p=0.05.
    monkeypatch.setattr(fused_lora, "supports_fused_lora_triton", lambda *a, **kw: True)
    parts = extract_vanilla_lora_parts_with_dropout(down_proj, probe_x)
    assert parts is not None
    assert parts[-1] == pytest.approx(0.05)

    # Toggle off disables dropout fusion cleanly.
    with env_pinned("HALO_QWEN3_FUSED_LORA_DROPOUT", "0"):
        assert extract_vanilla_lora_parts_with_dropout(down_proj, probe_x) is None

    # Hooks or custom Dropout subclasses refuse cleanly.
    hook = down_proj.lora_dropout["default"].register_forward_hook(lambda *a: None)
    assert extract_vanilla_lora_parts_with_dropout(down_proj, probe_x) is None
    hook.remove()
    assert extract_vanilla_lora_parts_with_dropout(down_proj, probe_x) is not None


def test_resolve_lora_dropout_seed_checkpoint_vs_graph_mode():
    # Inside checkpoint RNG context, draws deterministically from PyTorch RNG and never advances static counter.
    with lora_dropout_checkpoint_rng_context():
        torch.manual_seed(555)
        s1, adv1 = resolve_lora_dropout_seed(torch.device("cpu"), use_dropout=True)
        torch.manual_seed(555)
        s2, adv2 = resolve_lora_dropout_seed(torch.device("cpu"), use_dropout=True)
    assert adv1 is False and adv2 is False
    assert torch.equal(s1, s2)
    s_off, adv_off = resolve_lora_dropout_seed(torch.device("cpu"), use_dropout=False)
    assert s_off is None and adv_off is False


# ---------------------------------------------------------------------------
# Fused NVFP4 per-tensor amax scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("e4m3_cap", [256.0, 448.0])
def test_compute_nvfp4_per_tensor_scale_exact_and_edge_cases(e4m3_cap):
    torch.manual_seed(404)
    x = torch.randn((32, 128), dtype=torch.bfloat16) * 3.5
    counter = torch.tensor([10], dtype=torch.int32)
    pts = compute_nvfp4_per_tensor_scale(x, e4m3_cap=e4m3_cap, use_sr=True, seed_counter=counter)
    expected = (x.abs().amax().float() / (e4m3_cap * 6.0)).clamp(min=1e-12).reshape(1)
    torch.testing.assert_close(pts, expected, rtol=1e-6, atol=1e-7)
    assert int(counter.item()) == 11

    # Zero tensor clamps to 1e-12 floor without touching counter when use_sr=False.
    zeros = torch.zeros((16, 64), dtype=torch.bfloat16)
    pts_zero = compute_nvfp4_per_tensor_scale(zeros, e4m3_cap=e4m3_cap, use_sr=False, seed_counter=counter)
    torch.testing.assert_close(pts_zero, torch.tensor([1e-12], dtype=torch.float32), rtol=0, atol=0)
    assert int(counter.item()) == 11

    # NaN propagates cleanly so step_guard never misses non-finite gradients.
    x_nan = x.clone()
    x_nan[5, 7] = float("nan")
    pts_nan = compute_nvfp4_per_tensor_scale(x_nan, e4m3_cap=e4m3_cap, use_sr=False)
    assert torch.isnan(pts_nan).all()


def test_philox_triton_kernel_uses_signed_int32_mix_literal():
    """Triton 3.6 rejects unsigned literals > 2^31-1 in int32 expressions (e.g. ``hi32 * 0x9E3779B9``).
    Ensure every Triton JIT function in ``lora_triton`` uses signed int32 constants (except 0xFFFFFFFF masks)."""
    assert (-1640531527 & 0xFFFFFFFF) == 0x9E3779B9
    src = inspect.getsource(lora_triton)
    tree = ast.parse(src)
    jit_fns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(
            (isinstance(d, ast.Attribute) and d.attr == "jit")
            or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
            for d in node.decorator_list
        )
    ]
    names = {fn.name for fn in jit_fns}
    assert "_philox_dropout_keep4x" in names
    assert "_philox_dropout_bwd_dx_fused_gemm_kernel" in names
    assert "_pack_cast_2d_kernel" in names
    for fn in jit_fns:
        for node in ast.walk(fn):
            if isinstance(node, ast.Constant) and isinstance(node.value, int):
                # 0xFFFFFFFF is used only for int64 bit-masking before `.to(tl.int32)`.
                assert node.value == 0xFFFFFFFF or (-(2**31) <= node.value <= 2**31 - 1), (
                    f"Out-of-range int32 literal {hex(node.value)} in {fn.name}"
                )


def test_cpu_philox_u01_matches_triton_rand_spec():
    """``_cpu_philox_u01`` must match the 4-chunk ``tl.rand4x(seed_i32, q_id)`` layout and
    ``uint_to_uniform_float`` conversion bit-for-bit across aligned and unaligned lengths."""

    def _scalar_triton_rand4x(seed: int, q_id: int) -> tuple[float, float, float, float]:
        mask32 = 0xFFFFFFFF
        seed_i32 = ((seed + 0x80000000) & mask32) - 0x80000000
        seed_u64 = seed_i32 & 0xFFFFFFFFFFFFFFFF
        k0, k1 = seed_u64 & mask32, (seed_u64 >> 32) & mask32
        c0, c1, c2, c3 = q_id & mask32, 0, 0, 0
        for _ in range(lora_triton._PHILOX_ROUNDS):
            p0 = c0 * 0xD2511F53
            p1 = c2 * 0xCD9E8D57
            c0 = (((p1 >> 32) & mask32) ^ c1 ^ k0) & mask32
            c1 = p1 & mask32
            c2 = (((p0 >> 32) & mask32) ^ c3 ^ k1) & mask32
            c3 = p0 & mask32
            k0 = (k0 + 0x9E3779B9) & mask32
            k1 = (k1 + 0xBB67AE85) & mask32
        out = []
        for c in (c0, c1, c2, c3):
            signed = c - 0x100000000 if c >= 0x80000000 else c
            nonneg = ~signed if signed < 0 else signed
            out.append(float(torch.tensor(nonneg, dtype=torch.float32) * 4.6566127342e-10))
        return (out[0], out[1], out[2], out[3])

    chunk = lora_triton._PHILOX_CHUNK
    group = lora_triton._PHILOX_GROUP
    assert _cpu_philox_u01(1, 0, torch.device("cpu")).numel() == 0
    for n_elems in (19, 275, 512):
        for seed in (0, 1337, -42, 0x7FFFFFFF):
            u = _cpu_philox_u01(seed, n_elems, torch.device("cpu"))
            assert u.dtype == torch.float32
            assert bool(((u >= 0.0) & (u < 1.0)).all())
            expected_vals = []
            for elem_id in range(n_elems):
                g_id = elem_id // group
                in_group = elem_id % group
                lane = in_group // chunk
                in_chunk = in_group % chunk
                expected_vals.append(_scalar_triton_rand4x(seed, g_id * chunk + in_chunk)[lane])
            expected = torch.tensor(expected_vals, dtype=torch.float32)
            assert torch.equal(u, expected), f"Mismatch for seed={seed}, n_elems={n_elems}"

    if torch.cuda.is_available() and triton is not None and tl is not None:

        @triton.jit
        def _ref_rand4x_kernel(out_ptr, seed_i32, n_elems, CHUNK: tl.constexpr, ROUNDS: tl.constexpr):
            g_id = tl.program_id(0).to(tl.int64)
            c_offs = tl.arange(0, CHUNK).to(tl.int64)
            q_id = g_id * CHUNK + c_offs
            u0, u1, u2, u3 = tl.rand4x(seed_i32, (q_id & 0xFFFFFFFF).to(tl.int32), n_rounds=ROUNDS)
            base = g_id * (4 * CHUNK) + c_offs
            tl.store(out_ptr + base, u0, mask=base < n_elems)
            tl.store(out_ptr + base + CHUNK, u1, mask=(base + CHUNK) < n_elems)
            tl.store(out_ptr + base + 2 * CHUNK, u2, mask=(base + 2 * CHUNK) < n_elems)
            tl.store(out_ptr + base + 3 * CHUNK, u3, mask=(base + 3 * CHUNK) < n_elems)

        for n_elems in (19, 275, 512):
            for seed in (0, 1337, -42):
                gpu_out = torch.empty((n_elems,), dtype=torch.float32, device="cuda")
                grid = ((n_elems + group - 1) // group,)
                _ref_rand4x_kernel[grid](gpu_out, seed, n_elems, CHUNK=chunk, ROUNDS=lora_triton._PHILOX_ROUNDS)
                cpu_out = _cpu_philox_u01(seed, n_elems, torch.device("cpu"))
                assert torch.equal(cpu_out, gpu_out.cpu()), f"CPU vs Triton tl.rand4x mismatch for seed={seed}"


def test_saved_x_drops_skips_backward_recompute_and_respects_row_budget(monkeypatch):
    """Unpatched end-to-end autograd verification: ``x_drops`` caches inside ``Function.forward`` during
    uncompressed non-checkpointed training up to ``M <= 8192``, strictly opts out under ``torch.no_grad()``,
    ``HALO_LORA_RETAIN_DROPPED_OPERANDS=0``, activation compression, checkpointing, VRAM pressure, or
    ``M > 8192``, and produces bit-exact gradients."""
    assert lora_triton.should_save_lora_x_drops(0) is False
    assert lora_triton.should_save_lora_x_drops(1024) is True
    assert lora_triton.should_save_lora_x_drops(2048) is True
    assert lora_triton.should_save_lora_x_drops(4096) is True
    assert lora_triton.should_save_lora_x_drops(8192) is True
    assert lora_triton.should_save_lora_x_drops(8193) is False
    assert lora_triton.should_save_lora_x_drops(16384) is False
    assert lora_triton.should_save_lora_x_drops(32768) is False

    with env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", "0"):
        assert lora_triton.should_save_lora_x_drops(1024) is False
        assert lora_triton.should_save_lora_x_drops(8192) is False
    with lora_dropout_checkpoint_rng_context():
        assert lora_triton.should_save_lora_x_drops(1024) is False
        assert lora_triton.should_save_lora_x_drops(4096) is False
        assert lora_triton.should_save_lora_x_drops(8192) is False
        assert lora_triton.should_save_lora_x_drops(16384) is False
    with coat_actcomp_context(enabled=True):
        assert lora_triton.should_save_lora_x_drops(1024) is False
        assert lora_triton.should_save_lora_x_drops(8192) is False
    with coat_actcomp_context(enabled=False):
        assert lora_triton.should_save_lora_x_drops(8192) is True
    with torch.autograd.graph.save_on_cpu():
        assert lora_triton.should_save_lora_x_drops(1024) is False
    with torch.no_grad():
        assert lora_triton.should_save_lora_x_drops(1024) is False

    # CUDA VRAM headroom gate: uses real available VRAM (mem_get_info free + PyTorch free cache) against
    # safety margin + estimated step retention footprint.
    with monkeypatch.context() as mp:
        fake_dev_96 = SimpleNamespace(type="cuda", index=0)
        fake_dev_24 = SimpleNamespace(type="cuda", index=1)
        totals = {0: 96 * 10**9, 1: 24 * 10**9}
        driver_free = {0: 46 * 10**9, 1: 11 * 10**9}
        reserved = {0: 48 * 10**9, 1: 12 * 10**9}
        allocated = {0: 46 * 10**9, 1: 11 * 10**9}
        mp.setattr(lora_triton, "_pre_capture_vram_snapshot", {})
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(torch.cuda, "mem_get_info", lambda dev: (driver_free[dev.index], totals[dev.index]))
        mp.setattr(torch.cuda, "memory_reserved", lambda dev: reserved[dev.index])
        mp.setattr(torch.cuda, "memory_allocated", lambda dev: allocated[dev.index])
        # 46 GB driver_free + 2 GB allocator_free = 48 GB >= 16 GB margin + 128*160 MB (20.48 GB) = 36.48 GB.
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev_96, extra_bytes=160 * 10**6) is True
        driver_free[0] = 15 * 10**9
        reserved[0] = 80 * 10**9
        allocated[0] = 79 * 10**9
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev_96, extra_bytes=160 * 10**6) is False
        # 24 GB GPU: 11 GB driver_free + 1 GB allocator_free = 12 GB >= 4.8 GB margin + 128*40 MB (5.12 GB) = 9.92 GB.
        assert lora_triton.should_save_lora_x_drops(2048, device=fake_dev_24, extra_bytes=40 * 10**6) is True
        driver_free[1] = 4 * 10**9
        reserved[1] = 19 * 10**9
        allocated[1] = 19 * 10**9
        assert lora_triton.should_save_lora_x_drops(2048, device=fake_dev_24, extra_bytes=40 * 10**6) is False

    torch.manual_seed(91)
    k_dim, rank = 64, 8
    out_splits = (32, 16, 16)
    packed_w = torch.randn((sum(out_splits), k_dim), dtype=torch.float32)
    wa_base = [torch.randn((rank, k_dim), dtype=torch.float32) for _ in out_splits]
    wb_base = [torch.randn((w, rank), dtype=torch.float32) for w in out_splits]

    orig_multi = lora_triton._philox_dropout_multi
    orig_fwd_a = fused_lora.fused_dropout_lora_a_fwd
    multi_calls = 0
    saved_flags: list[bool] = []

    def _counting_multi(*args, **kwargs):
        nonlocal multi_calls
        multi_calls += 1
        return orig_multi(*args, **kwargs)

    def _spying_fwd_a(*args, **kwargs):
        saved_flags.append(kwargs.get("saved_x_drops_out") is not None)
        return orig_fwd_a(*args, **kwargs)

    monkeypatch.setattr(lora_triton, "_philox_dropout_multi", _counting_multi)
    monkeypatch.setattr(fused_lora, "fused_dropout_lora_a_fwd", _spying_fwd_a)
    monkeypatch.setattr(
        fused_lora,
        "resolve_lora_dropout_seed",
        lambda dev, *, use_dropout: (torch.tensor([1234], dtype=torch.int32, device=dev), False),
    )

    # 1. Unpatched real autograd at M=16 (<= 8192): MUST cache x_drops and skip backward recompute (1 call total).
    m_small = 16
    x_small = torch.randn((1, m_small, k_dim), dtype=torch.float32)
    g_small = torch.randn((1, m_small, sum(out_splits)), dtype=torch.float32)
    x = x_small.clone().requires_grad_(True)
    wa = [w.clone().requires_grad_(True) for w in wa_base]
    wb = [w.clone().requires_grad_(True) for w in wb_base]
    y_cached = _FusedGroupedLoraLinearFunction.apply(
        x,
        packed_w,
        None,
        out_splits,
        (rank, rank, rank),
        (2.0, 2.0, 2.0),
        (False, False, False),
        (0.05, 0.05, 0.05),
        *wa,
        *wb,
        None,
        None,
        None,
    )
    y_cached.backward(g_small)
    assert saved_flags == [True], "Unpatched Function.forward must cache x_drops when requires_grad and M <= 8192"
    assert multi_calls == 1, "Cached x_drops must eliminate backward _philox_dropout_multi recomputation"
    gx_cached = x.grad.detach().clone()
    gwa_cached = [w.grad.detach().clone() for w in wa]
    gwb_cached = [w.grad.detach().clone() for w in wb]

    # Single-branch fused_lora_linear must also cache unpatched during real training.
    multi_calls = 0
    saved_flags.clear()
    x_s = x_small.clone().requires_grad_(True)
    wa_s = wa_base[0].clone().requires_grad_(True)
    wb_s = wb_base[0].clone().requires_grad_(True)
    y_s = fused_lora_linear(x_s, packed_w[:32], None, wa_s, wb_s, None, 2.0, 0.05)
    y_s.backward(g_small[..., :32])
    assert saved_flags == [True]
    assert multi_calls == 1

    # 2. Under torch.no_grad(): MUST NOT cache x_drops even though tensors have requires_grad=True.
    multi_calls = 0
    saved_flags.clear()
    with torch.no_grad():
        _ = _FusedGroupedLoraLinearFunction.apply(
            x_small.clone().requires_grad_(True),
            packed_w,
            None,
            out_splits,
            (rank, rank, rank),
            (2.0, 2.0, 2.0),
            (False, False, False),
            (0.05, 0.05, 0.05),
            *[w.clone().requires_grad_(True) for w in wa_base],
            *[w.clone().requires_grad_(True) for w in wb_base],
            None,
            None,
            None,
        )
    assert saved_flags == [False], "torch.no_grad() must disable x_drops caching"
    assert multi_calls == 1

    # 3. Non-checkpoint 8k (M=8192) caches; 8k+1 (M=8193) opts out and recomputes in backward (2 calls).
    multi_calls = 0
    saved_flags.clear()
    x_8k = torch.randn((1, 8192, k_dim), dtype=torch.float32, requires_grad=True)
    wa_8k = [w.clone().requires_grad_(True) for w in wa_base]
    wb_8k = [w.clone().requires_grad_(True) for w in wb_base]
    y_8k = _FusedGroupedLoraLinearFunction.apply(
        x_8k,
        packed_w,
        None,
        out_splits,
        (rank, rank, rank),
        (2.0, 2.0, 2.0),
        (False, False, False),
        (0.05, 0.05, 0.05),
        *wa_8k,
        *wb_8k,
        None,
        None,
        None,
    )
    y_8k.sum().backward()
    assert saved_flags == [True], "Uncompressed non-ckpt M=8192 must retain x_drops"
    assert multi_calls == 1, "Retained x_drops at M=8192 must eliminate backward recomputation"

    multi_calls = 0
    saved_flags.clear()
    m_over = 8193
    x_over = torch.randn((1, m_over, k_dim), dtype=torch.float32, requires_grad=True)
    wa_over = [w.clone().requires_grad_(True) for w in wa_base]
    wb_over = [w.clone().requires_grad_(True) for w in wb_base]
    y_over = _FusedGroupedLoraLinearFunction.apply(
        x_over,
        packed_w,
        None,
        out_splits,
        (rank, rank, rank),
        (2.0, 2.0, 2.0),
        (False, False, False),
        (0.05, 0.05, 0.05),
        *wa_over,
        *wb_over,
        None,
        None,
        None,
    )
    y_over.sum().backward()
    assert saved_flags == [False], "M > 8192 must not retain x_drops"
    assert multi_calls == 2, "Uncached M > 8192 must recompute x_drops in backward"

    # 4. Inside use_reentrant=False checkpoint (with and without lora_dropout_checkpoint_rng_context) at M=16:
    # Pass 1 & Pass 2 both opt out consistently (zero saved-tensor slot mismatch) and gradients remain exact.
    for use_rng_ctx in (True, False):
        multi_calls = 0
        saved_flags.clear()
        x_ckpt = x_small.clone().requires_grad_(True)
        wa_ckpt = [w.clone().requires_grad_(True) for w in wa_base]
        wb_ckpt = [w.clone().requires_grad_(True) for w in wb_base]

        def _ckpt_block(inp, *weights, _use_rng=use_rng_ctx):
            ctx_mgr = lora_dropout_checkpoint_rng_context() if _use_rng else torch.enable_grad()
            with ctx_mgr:
                return _FusedGroupedLoraLinearFunction.apply(
                    inp,
                    packed_w,
                    None,
                    out_splits,
                    (rank, rank, rank),
                    (2.0, 2.0, 2.0),
                    (False, False, False),
                    (0.05, 0.05, 0.05),
                    *weights[:3],
                    *weights[3:],
                    None,
                    None,
                    None,
                )

        y_ckpt = torch_checkpoint(_ckpt_block, x_ckpt, *wa_ckpt, *wb_ckpt, use_reentrant=False)
        y_ckpt.backward(g_small)
        assert saved_flags == [False, False], "Checkpoint Pass 1 and Pass 2 must both opt out of x_drops retention"
        assert multi_calls == 3, "Checkpointed opt-out runs Pass 1, Pass 2, and backward recompute cleanly"
        assert torch.equal(y_ckpt.detach(), y_cached.detach())
        assert torch.equal(x_ckpt.grad.detach(), gx_cached)
        for a_c, a_k in zip(gwa_cached, [w.grad.detach() for w in wa_ckpt], strict=True):
            assert torch.equal(a_c, a_k)

    # 5. Bit-exact gradient parity vs uncached recomputation (via HALO_LORA_RETAIN_DROPPED_OPERANDS=0) at M=16.
    with env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", "0"):
        multi_calls = 0
        x_r = x_small.clone().requires_grad_(True)
        wa_r = [w.clone().requires_grad_(True) for w in wa_base]
        wb_r = [w.clone().requires_grad_(True) for w in wb_base]
        y_recomp = _FusedGroupedLoraLinearFunction.apply(
            x_r,
            packed_w,
            None,
            out_splits,
            (rank, rank, rank),
            (2.0, 2.0, 2.0),
            (False, False, False),
            (0.05, 0.05, 0.05),
            *wa_r,
            *wb_r,
            None,
            None,
            None,
        )
        y_recomp.backward(g_small)
        assert multi_calls == 2
        assert torch.equal(y_cached.detach(), y_recomp.detach())
        assert torch.equal(gx_cached, x_r.grad.detach())
        for a_c, a_r in zip(gwa_cached, [w.grad.detach() for w in wa_r], strict=True):
            assert torch.equal(a_c, a_r)
        for b_c, b_r in zip(gwb_cached, [w.grad.detach() for w in wb_r], strict=True):
            assert torch.equal(b_c, b_r)

    # 6. 2D packed-sequence [T, H] inputs (no batch dim) work cleanly for both p=0.0 and p=0.05.
    for p_2d in (0.0, 0.05):
        x2d = x_small.reshape(m_small, k_dim).clone().requires_grad_(True)
        wa2d = [w.clone().requires_grad_(True) for w in wa_base]
        wb2d = [w.clone().requires_grad_(True) for w in wb_base]
        y2d = _FusedGroupedLoraLinearFunction.apply(
            x2d,
            packed_w,
            None,
            out_splits,
            (rank, rank, rank),
            (2.0, 2.0, 2.0),
            (False, False, False),
            (p_2d, p_2d, p_2d),
            *wa2d,
            *wb2d,
            None,
            None,
            None,
        )
        assert y2d.shape == (m_small, sum(out_splits))
        y2d.backward(g_small.reshape(m_small, sum(out_splits)))
        assert x2d.grad is not None and x2d.grad.shape == (m_small, k_dim)
        if p_2d == 0.05:
            assert torch.equal(y2d.detach(), y_cached.detach().reshape(m_small, sum(out_splits)))
            assert torch.equal(x2d.grad.detach(), gx_cached.reshape(m_small, k_dim))


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05, 1.0])
def test_down_proj_retained_vs_regenerated_bf16_bitwise_parity_and_act_skip(monkeypatch, packed, dropout_p):
    """Packed and unpacked ``SwiGLU + down_proj`` must retain the exact BF16 dropped operand for ``dW_A``,
    omit the unneeded backward ``act`` store when frozen, preserve gate/up derivatives, Philox seed snapshots,
    and ``dX`` masks bit-for-bit across partial tiles, signed zero, and consecutive steps."""
    torch.manual_seed(613)
    # Non-multiple-of-256 partial-tile width and odd row count to exercise tail masking.
    b_sz, seq_len, inter, hidden, rank = 1, 19, 275, 48, 8
    scaling = 2.0

    gate_init = torch.randn((b_sz, seq_len, inter), dtype=torch.bfloat16)
    up_init = torch.randn((b_sz, seq_len, inter), dtype=torch.bfloat16)
    # Inject +0.0 and -0.0 elements to verify signed-zero bit preservation.
    gate_init[0, 0, :8] = torch.tensor([-0.0, 0.0, -0.0, 0.0, 1.0, -1.0, -0.0, 0.0], dtype=torch.bfloat16)
    up_init[0, 0, :8] = torch.tensor([1.0, 1.0, -1.0, -1.0, -0.0, -0.0, 0.0, 0.0], dtype=torch.bfloat16)
    w_down = torch.randn((hidden, inter), dtype=torch.bfloat16)
    w_a_init = (torch.randn((rank, inter), dtype=torch.bfloat16) * 0.1).contiguous()
    w_b_init = (torch.randn((hidden, rank), dtype=torch.bfloat16) * 0.1).contiguous()
    grad_ys = [torch.randn((b_sz, seq_len, hidden), dtype=torch.bfloat16) for _ in range(3)]

    def _run_three_steps(retain_flag: str):
        counter = torch.tensor([1], dtype=torch.int32)
        orig_multi = lora_triton._philox_dropout_multi
        orig_recomp = fused_transformer._swiglu_backward_recompute_2d
        multi_calls = 0
        need_act_flags: list[bool] = []
        seed_snaps: list[int] = []
        captured_operands: list[torch.Tensor] = []

        def _spy_multi(*args, **kwargs):
            nonlocal multi_calls
            multi_calls += 1
            out_buf, snap = orig_multi(*args, **kwargs)
            if kwargs.get("save_seed_snap", False):
                seed_snaps.append(int(snap.item()))
            captured_operands.append(out_buf.detach().clone())
            return out_buf, snap

        def _spy_recomp(*args, **kwargs):
            need_act_flags.append(bool(kwargs["need_act"]))
            return orig_recomp(*args, **kwargs)

        step_records = []
        with monkeypatch.context() as mp, env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", retain_flag):
            mp.setattr(lora_triton, "_philox_dropout_multi", _spy_multi)
            mp.setattr(fused_transformer, "_swiglu_backward_recompute_2d", _spy_recomp)
            mp.setattr(
                fused_transformer,
                "resolve_lora_dropout_seed",
                lambda dev, *, use_dropout: (counter, True) if use_dropout else (None, False),
            )
            for grad_y in grad_ys:
                wa = w_a_init.clone().requires_grad_(True)
                wb = w_b_init.clone().requires_grad_(True)
                if packed:
                    gu = torch.cat([gate_init, up_init], dim=-1).requires_grad_(True)
                    y = fused_packed_swiglu_down_proj(gu, w_down, None, wa, wb, None, scaling, dropout_p)
                    y.backward(grad_y)
                    dx = gu.grad.detach().clone()
                else:
                    g = gate_init.clone().requires_grad_(True)
                    u = up_init.clone().requires_grad_(True)
                    y = fused_swiglu_down_proj(g, u, w_down, None, wa, wb, None, scaling, dropout_p)
                    y.backward(grad_y)
                    dx = torch.cat([g.grad.detach().clone(), u.grad.detach().clone()], dim=-1)
                step_records.append((y.detach().clone(), dx, wa.grad.detach().clone(), wb.grad.detach().clone()))
        return step_records, int(counter.item()), seed_snaps, multi_calls, need_act_flags, captured_operands

    ret_steps, ret_ctr, ret_snaps, ret_calls, ret_need_act, ret_ops = _run_three_steps("1")
    reg_steps, reg_ctr, reg_snaps, reg_calls, reg_need_act, reg_ops = _run_three_steps("0")

    if dropout_p > 0.0:
        assert ret_ctr == 4 and reg_ctr == 4, "Philox seed counter must advance identically across consecutive steps"
        assert ret_snaps == [1, 2, 3] and reg_snaps == [1, 2, 3]
        assert ret_calls == 3, "Retained down_proj must run dropout once per step (forward only)"
        assert reg_calls == 6, "Regenerated down_proj must run dropout twice per step (forward + backward)"
        assert ret_need_act == [False, False, False], "Frozen retained down_proj must skip unneeded backward act store"
        assert reg_need_act == [True, True, True], "Uncached down_proj must recompute backward act"
        # Compare raw BF16 bit patterns of forward-retained vs backward-regenerated dropped operands.
        for step_idx in range(3):
            retained_bf16 = ret_ops[step_idx]
            regen_fwd_bf16 = reg_ops[2 * step_idx]
            regen_bwd_bf16 = reg_ops[2 * step_idx + 1]
            assert retained_bf16.dtype == torch.bfloat16
            assert torch.equal(retained_bf16.view(torch.uint16), regen_fwd_bf16.view(torch.uint16))
            assert torch.equal(retained_bf16.view(torch.uint16), regen_bwd_bf16.view(torch.uint16))
        if dropout_p == 0.05:
            assert not torch.equal(ret_steps[0][0], ret_steps[1][0]), "Consecutive steps must draw fresh masks"
    else:
        assert ret_ctr == 1 and reg_ctr == 1
        assert ret_calls == 0 and reg_calls == 0
        assert ret_need_act == [True, True, True] and reg_need_act == [True, True, True]

    for (y_ret, dx_ret, da_ret, db_ret), (y_reg, dx_reg, da_reg, db_reg) in zip(ret_steps, reg_steps, strict=True):
        assert torch.equal(y_ret.view(torch.uint16), y_reg.view(torch.uint16))
        assert torch.equal(dx_ret.view(torch.uint16), dx_reg.view(torch.uint16))
        assert torch.equal(da_ret.view(torch.uint16), da_reg.view(torch.uint16))
        assert torch.equal(db_ret.view(torch.uint16), db_reg.view(torch.uint16))
        if dropout_p == 1.0:
            assert torch.equal(da_ret, torch.zeros_like(da_ret))
            assert torch.equal(db_ret, torch.zeros_like(db_ret))


def test_retained_vs_regenerated_preserves_pre_scaling_dtype_and_coat_or_trainable_opt_out(monkeypatch):
    """Input dtype before dropout scaling must stay identical between forward retention and backward regeneration
    (preventing BF16 rounding drift such as 1.003906369 * (1/0.95) -> 1.0546875 vs 1.0625), and COAT compression
    or trainable base weights must cleanly opt out of retention."""
    # Exact boundary value where pre-scaling FP32 vs BF16 rounding diverges at p=0.05.
    val_f32 = torch.tensor([[1.003906369]], dtype=torch.float32)
    inv_keep = 1.0 / 0.95
    assert (val_f32 * inv_keep).to(torch.bfloat16).item() == 1.0546875
    assert (val_f32.to(torch.bfloat16).float() * inv_keep).to(torch.bfloat16).item() == 1.0625

    torch.manual_seed(719)
    m_rows, k_dim, n_out, rank = 13, 275, 32, 8
    x_init = torch.full((1, m_rows, k_dim), 1.003906369, dtype=torch.float32)
    x_init[0, 0, :4] = torch.tensor([-0.0, 0.0, 1.003906369, -1.003906369], dtype=torch.float32)
    w_base = torch.randn((n_out, k_dim), dtype=torch.bfloat16)
    wa_init = (torch.randn((rank, k_dim), dtype=torch.bfloat16) * 0.1).contiguous()
    wb_init = (torch.randn((n_out, rank), dtype=torch.bfloat16) * 0.1).contiguous()
    grad_y = torch.randn((1, m_rows, n_out), dtype=torch.bfloat16)

    def _run_single(retain_flag: str):
        captured: list[torch.Tensor] = []
        orig_multi = lora_triton._philox_dropout_multi

        def _spy_multi(*args, **kwargs):
            out_buf, snap = orig_multi(*args, **kwargs)
            captured.append(out_buf.detach().clone())
            return out_buf, snap

        with monkeypatch.context() as mp, env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", retain_flag):
            mp.setattr(lora_triton, "_philox_dropout_multi", _spy_multi)
            mp.setattr(
                fused_lora,
                "resolve_lora_dropout_seed",
                lambda dev, *, use_dropout: (torch.tensor([99], dtype=torch.int32, device=dev), False),
            )
            x = x_init.clone().requires_grad_(True)
            wa = wa_init.clone().requires_grad_(True)
            wb = wb_init.clone().requires_grad_(True)
            y = fused_lora_linear(x, w_base, None, wa, wb, None, 2.0, 0.05)
            y.backward(grad_y)
            return y.detach(), x.grad.detach(), wa.grad.detach(), wb.grad.detach(), captured

    y_ret, dx_ret, da_ret, db_ret, ops_ret = _run_single("1")
    y_reg, dx_reg, da_reg, db_reg, ops_reg = _run_single("0")
    assert len(ops_ret) == 1 and len(ops_reg) == 2
    assert torch.equal(ops_ret[0].view(torch.uint16), ops_reg[0].view(torch.uint16))
    assert torch.equal(ops_ret[0].view(torch.uint16), ops_reg[1].view(torch.uint16))
    # Kept elements of 1.003906369 must all carry the pre-cast BF16 scaled value 1.0625, never 1.0546875.
    kept_vals = ops_ret[0][1:, :][ops_ret[0][1:, :] != 0]
    assert kept_vals.numel() > 0
    assert torch.equal(kept_vals, torch.full_like(kept_vals, 1.0625))
    assert torch.equal(y_ret.view(torch.uint16), y_reg.view(torch.uint16))
    assert torch.equal(dx_ret, dx_reg)
    assert torch.equal(da_ret.view(torch.uint16), da_reg.view(torch.uint16))
    assert torch.equal(db_ret.view(torch.uint16), db_reg.view(torch.uint16))

    # COAT activation compression and trainable down_weight must both opt out of saved_x_drops in down_proj.
    gu_init = torch.randn((1, 16, 128), dtype=torch.bfloat16)
    w_down_bf16 = torch.randn((32, 64), dtype=torch.bfloat16)
    wa_down = (torch.randn((8, 64), dtype=torch.bfloat16) * 0.1).contiguous()
    wb_down = (torch.randn((32, 8), dtype=torch.bfloat16) * 0.1).contiguous()
    grad_down = torch.randn((1, 16, 32), dtype=torch.bfloat16)

    for case in ("coat_active", "trainable_base"):
        multi_calls = 0
        need_act_seen: list[bool] = []
        orig_multi = lora_triton._philox_dropout_multi
        orig_recomp = fused_transformer._swiglu_backward_recompute_2d

        def _count_multi(*args, **kwargs):
            nonlocal multi_calls
            multi_calls += 1
            return orig_multi(*args, **kwargs)

        def _spy_recomp(*args, **kwargs):
            need_act_seen.append(bool(kwargs["need_act"]))
            return orig_recomp(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(lora_triton, "_philox_dropout_multi", _count_multi)
            mp.setattr(fused_transformer, "_swiglu_backward_recompute_2d", _spy_recomp)
            mp.setattr(
                fused_transformer,
                "resolve_lora_dropout_seed",
                lambda dev, *, use_dropout: (torch.tensor([313], dtype=torch.int32, device=dev), False),
            )
            gu = gu_init.clone().requires_grad_(True)
            wd = w_down_bf16.clone().requires_grad_(case == "trainable_base")
            wa = wa_down.clone().requires_grad_(True)
            wb = wb_down.clone().requires_grad_(True)
            with coat_actcomp_context(enabled=(case == "coat_active")):
                y = fused_packed_swiglu_down_proj(gu, wd, None, wa, wb, None, 2.0, 0.05)
                y.backward(grad_down)
        assert multi_calls == 2, f"{case} must opt out of retained x_drops and recompute in backward"
        assert need_act_seen == [True], f"{case} must keep need_act=True in backward"
        assert wa.grad is not None and wb.grad is not None and gu.grad is not None
        if case == "trainable_base":
            assert wd.grad is not None


@pytest.mark.parametrize("out_splits", [(64, 32, 32), (64, 64)])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05, 1.0])
def test_grouped_lora_retained_vs_regenerated_bf16_bitwise_parity_consecutive_steps(monkeypatch, out_splits, dropout_p):
    """Grouped QKV/Gate+Up projections must produce bit-identical BF16 dropped operands, outputs, ``dX``, ``dA``,
    ``dB``, and Philox seed snapshots across consecutive steps with partial tiles and signed zero."""
    torch.manual_seed(823 + len(out_splits))
    n_b = len(out_splits)
    m_rows, k_dim, rank = 19, 275, 8
    scalings = tuple(2.0 for _ in range(n_b))
    dropout_ps = tuple(dropout_p for _ in range(n_b))

    x_init = torch.randn((1, m_rows, k_dim), dtype=torch.bfloat16)
    x_init[0, 0, :6] = torch.tensor([-0.0, 0.0, 1.0078125, -1.0078125, -0.0, 0.0], dtype=torch.bfloat16)
    packed_w = torch.randn((sum(out_splits), k_dim), dtype=torch.bfloat16)
    wa_base = [(torch.randn((rank, k_dim), dtype=torch.bfloat16) * 0.1).contiguous() for _ in range(n_b)]
    wb_base = [(torch.randn((w, rank), dtype=torch.bfloat16) * 0.1).contiguous() for w in out_splits]
    grad_ys = [torch.randn((1, m_rows, sum(out_splits)), dtype=torch.bfloat16) for _ in range(3)]

    def _run_grouped(retain_flag: str):
        counter = torch.tensor([1], dtype=torch.int32)
        orig_multi = lora_triton._philox_dropout_multi
        captured_ops: list[torch.Tensor] = []
        seed_snaps: list[int] = []

        def _spy_multi(*args, **kwargs):
            out_buf, snap = orig_multi(*args, **kwargs)
            if kwargs.get("save_seed_snap", False):
                seed_snaps.append(int(snap.item()))
            captured_ops.append(out_buf.detach().clone())
            return out_buf, snap

        records = []
        with monkeypatch.context() as mp, env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", retain_flag):
            mp.setattr(lora_triton, "_philox_dropout_multi", _spy_multi)
            mp.setattr(
                fused_lora,
                "resolve_lora_dropout_seed",
                lambda dev, *, use_dropout: (counter, True) if use_dropout else (None, False),
            )
            for grad_y in grad_ys:
                x = x_init.clone().requires_grad_(True)
                wa = [w.clone().requires_grad_(True) for w in wa_base]
                wb = [w.clone().requires_grad_(True) for w in wb_base]
                y = _FusedGroupedLoraLinearFunction.apply(
                    x,
                    packed_w,
                    None,
                    out_splits,
                    tuple(rank for _ in range(n_b)),
                    scalings,
                    tuple(False for _ in range(n_b)),
                    dropout_ps,
                    *wa,
                    *wb,
                    *(None for _ in range(n_b)),
                )
                y.backward(grad_y)
                records.append(
                    (
                        y.detach().clone(),
                        x.grad.detach().clone(),
                        [w.grad.detach().clone() for w in wa],
                        [w.grad.detach().clone() for w in wb],
                    )
                )
        return records, int(counter.item()), seed_snaps, captured_ops

    ret_rec, ret_ctr, ret_snaps, ret_ops = _run_grouped("1")
    reg_rec, reg_ctr, reg_snaps, reg_ops = _run_grouped("0")

    if dropout_p > 0.0:
        assert ret_ctr == 4 and reg_ctr == 4
        assert ret_snaps == [1, 2, 3] and reg_snaps == [1, 2, 3]
        assert len(ret_ops) == 3 and len(reg_ops) == 6
        for step_idx in range(3):
            assert torch.equal(ret_ops[step_idx].view(torch.uint16), reg_ops[2 * step_idx].view(torch.uint16))
            assert torch.equal(ret_ops[step_idx].view(torch.uint16), reg_ops[2 * step_idx + 1].view(torch.uint16))
    else:
        assert ret_ctr == 1 and reg_ctr == 1
        assert len(ret_ops) == 0 and len(reg_ops) == 0

    for (y_r, dx_r, da_r, db_r), (y_g, dx_g, da_g, db_g) in zip(ret_rec, reg_rec, strict=True):
        assert torch.equal(y_r.view(torch.uint16), y_g.view(torch.uint16))
        assert torch.equal(dx_r.view(torch.uint16), dx_g.view(torch.uint16))
        for a1, a2 in zip(da_r, da_g, strict=True):
            assert torch.equal(a1.view(torch.uint16), a2.view(torch.uint16))
        for b1, b2 in zip(db_r, db_g, strict=True):
            assert torch.equal(b1.view(torch.uint16), b2.view(torch.uint16))


def test_saved_x_drops_vram_headroom_external_memory_capture_safety_and_step_margin(monkeypatch):
    """VRAM headroom gating must account for external/non-PyTorch allocations via ``mem_get_info`` + PyTorch free
    cache, price a conservative full-step retention margin (not one call), and never invoke ``mem_get_info`` inside
    CUDA Graph capture (reusing a pre-capture budget or falling back to ``<= 2048`` rows when unverified)."""
    fake_dev = SimpleNamespace(type="cuda", index=0)
    total_96 = 96 * 10**9
    state = {
        "capturing": False,
        "driver_free": 23 * 10**9,
        "reserved": 8 * 10**9,
        "allocated": 8 * 10**9,
        "mem_info_calls": 0,
    }

    def _mock_mem_get_info(_dev):
        if state["capturing"]:
            raise AssertionError("torch.cuda.mem_get_info must never be called during CUDA Graph capture")
        state["mem_info_calls"] += 1
        return (state["driver_free"], total_96)

    with monkeypatch.context() as mp:
        mp.setattr(lora_triton, "_pre_capture_vram_snapshot", {})
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: state["capturing"])
        mp.setattr(torch.cuda, "mem_get_info", _mock_mem_get_info)
        mp.setattr(torch.cuda, "memory_reserved", lambda _dev: state["reserved"])
        mp.setattr(torch.cuda, "memory_allocated", lambda _dev: state["allocated"])

        # (a) High external/non-PyTorch usage (65 GB held externally; this process only allocates 8 GB):
        # available = 23 GB < 16 GB margin + 10.24/20.48 GB step bytes -> rejects 4096 and 8192 while allowing 2048.
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is False
        assert lora_triton.should_save_lora_x_drops(4096, device=fake_dev, extra_bytes=80 * 10**6) is False
        assert lora_triton.should_save_lora_x_drops(2048, device=fake_dev, extra_bytes=40 * 10**6) is True
        # PyTorch free cached bytes (reserved - allocated = 20 GB) count toward real available VRAM (23 + 20 = 43 GB).
        state["reserved"] = 28 * 10**9
        state["allocated"] = 8 * 10**9
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is True

        # (b) Conservative step-level retention margin (not single-call extra_bytes):
        # 24 GB real available exceeds 16 GB margin + 160 MB single call, yet MUST reject 8192 because
        # full-step retention (128 * 160 MB = 20.48 GB) + 16 GB margin = 36.48 GB > 24 GB.
        state["driver_free"] = 24 * 10**9
        state["reserved"] = 72 * 10**9
        state["allocated"] = 72 * 10**9
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is False
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=0) is False
        assert lora_triton.should_save_lora_x_drops(2048, device=fake_dev, extra_bytes=40 * 10**6) is True

        # (c) CUDA Graph capture with NO pre-capture snapshot: never calls mem_get_info, falls back to <= 2048 rows.
        lora_triton._pre_capture_vram_snapshot.clear()
        calls_before = state["mem_info_calls"]
        state["capturing"] = True
        assert lora_triton.should_save_lora_x_drops(1024, device=fake_dev, extra_bytes=20 * 10**6) is True
        assert lora_triton.should_save_lora_x_drops(2048, device=fake_dev, extra_bytes=40 * 10**6) is True
        assert lora_triton.should_save_lora_x_drops(4096, device=fake_dev, extra_bytes=80 * 10**6) is False
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is False
        assert state["mem_info_calls"] == calls_before

        # (d) CUDA Graph capture WITH pre-capture snapshot: never calls mem_get_info and reuses cached external_bytes.
        # First probe eagerly on a clean 96 GB GPU (external = 2 GB, allocated = 40 GB -> available = 54 GB).
        state["capturing"] = False
        state["driver_free"] = 50 * 10**9
        state["reserved"] = 44 * 10**9
        state["allocated"] = 40 * 10**9
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is True
        calls_before = state["mem_info_calls"]
        state["capturing"] = True
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is True
        # Live allocated growth during capture past budget (96 - 2 - 60 = 34 GB < 36.48 GB) opts out safely.
        state["allocated"] = 60 * 10**9
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is False
        assert state["mem_info_calls"] == calls_before

        # And if pre-capture eager probe saw high external usage (65 GB), capture also rejects 8192 without mem_get_info.
        state["capturing"] = False
        state["driver_free"] = 23 * 10**9
        state["reserved"] = 8 * 10**9
        state["allocated"] = 8 * 10**9
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is False
        calls_before = state["mem_info_calls"]
        state["capturing"] = True
        assert lora_triton.should_save_lora_x_drops(8192, device=fake_dev, extra_bytes=160 * 10**6) is False
        assert state["mem_info_calls"] == calls_before


def test_packed_lora_b_equal_width_runs_parity_state_dict_and_cached_weights(monkeypatch):
    """Equal-width packed LoRA-B / dH / dW_B / dW_A (``qkv`` ``(64, 32, 32)`` and ``gate_up`` ``(64, 64)``)
    must match unfused per-branch math, preserve PEFT ``state_dict`` keys/tensors untouched, and reuse cached
    forward ``W_A``/``W_B`` tensors in backward without redundant casts."""
    assert lora_triton._equal_width_runs((4096, 1024, 1024), (2.0, 2.0, 2.0)) == [
        (0, 1, 4096, 0, 2.0),
        (1, 2, 1024, 4096, 2.0),
    ]
    assert lora_triton._equal_width_runs((9728, 9728), (2.0, 2.0)) == [(0, 2, 9728, 0, 2.0)]
    assert lora_triton._equal_width_runs((4096, 4096, 4096), (2.0, 2.0, 2.0)) == [(0, 3, 4096, 0, 2.0)]
    assert lora_triton._equal_width_runs((128, 128), (1.0, 2.0)) == [(0, 1, 128, 0, 1.0), (1, 1, 128, 128, 2.0)]

    # End-to-end exact parity for both QKV-like (64, 32, 32) and Gate+Up-like (64, 64) groups, including bias
    # and mixed fp32 weights under bf16 autocast-like lora_dtype.
    for out_splits in ((64, 32, 32), (64, 64)):
        torch.manual_seed(141 + len(out_splits))
        n_b = len(out_splits)
        m_rows, k_dim, rank = 12, 48, 8
        scalings = tuple(2.0 for _ in range(n_b))
        dropout_ps = tuple(0.05 for _ in range(n_b))

        x = torch.randn((1, m_rows, k_dim), dtype=torch.float32)
        packed_w = torch.randn((sum(out_splits), k_dim), dtype=torch.float32)
        wa = [torch.randn((rank, k_dim), dtype=torch.float32) * 0.2 for _ in range(n_b)]
        wb = [torch.randn((w, rank), dtype=torch.float32) * 0.2 for w in out_splits]
        bb = [torch.randn((w,), dtype=torch.float32) * 0.1 for w in out_splits]
        g_out = torch.randn((1, m_rows, sum(out_splits)), dtype=torch.float32)

        # Reference unfused per-branch computation with identical Philox masks.
        x_ref = x.clone().requires_grad_(True)
        wa_ref = [w.clone().requires_grad_(True) for w in wa]
        wb_ref = [w.clone().requires_grad_(True) for w in wb]
        bb_ref = [b.clone().requires_grad_(True) for b in bb]
        y_base = F.linear(x_ref, packed_w)
        lora_parts = []
        for idx in range(n_b):
            mask = _cpu_philox_mask(2026 * 3 + idx, m_rows, k_dim, dropout_ps[idx], x_ref.device).view_as(x_ref)
            h_i = F.linear(x_ref * mask, wa_ref[idx])
            lora_parts.append((F.linear(h_i, wb_ref[idx], bb_ref[idx])) * scalings[idx])
        y_ref = y_base + torch.cat(lora_parts, dim=-1)
        y_ref.backward(g_out)

        # Fused packed path with fixed seed 2026, verifying cached packed_wa & packed_wb_runs reach backward.
        seen_dh_cached: list[bool] = []
        seen_dx_cached: list[bool] = []
        orig_dh = fused_lora.fused_grouped_lora_bwd_dh
        orig_dx = fused_lora.fused_grouped_lora_bwd_dx_add

        def _spy_dh(*args, **kwargs):
            seen_dh_cached.append(kwargs.get("packed_wb_runs") is not None)
            return orig_dh(*args, **kwargs)

        def _spy_dx(*args, **kwargs):
            seen_dx_cached.append(kwargs.get("packed_wa") is not None)
            return orig_dx(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(fused_lora, "fused_grouped_lora_bwd_dh", _spy_dh)
            mp.setattr(fused_lora, "fused_grouped_lora_bwd_dx_add", _spy_dx)
            mp.setattr(
                fused_lora,
                "resolve_lora_dropout_seed",
                lambda dev, *, use_dropout: (torch.tensor([2026], dtype=torch.int32, device=dev), False),
            )
            x_f = x.clone().requires_grad_(True)
            wa_f = [w.clone().requires_grad_(True) for w in wa]
            wb_f = [w.clone().requires_grad_(True) for w in wb]
            bb_f = [b.clone().requires_grad_(True) for b in bb]
            y_f = _FusedGroupedLoraLinearFunction.apply(
                x_f,
                packed_w,
                None,
                out_splits,
                tuple(rank for _ in range(n_b)),
                scalings,
                tuple(True for _ in range(n_b)),
                dropout_ps,
                *wa_f,
                *wb_f,
                *bb_f,
            )
            y_f.backward(g_out)

        assert seen_dh_cached == [True], "Backward dH must reuse cached packed_wb_runs"
        assert seen_dx_cached == [True], "Backward dX must reuse cached packed_wa"
        torch.testing.assert_close(y_f.detach(), y_ref.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x_f.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
        for a_f, a_r in zip(wa_f, wa_ref, strict=True):
            torch.testing.assert_close(a_f.grad, a_r.grad, rtol=1e-5, atol=1e-5)
        for b_f, b_r in zip(wb_f, wb_ref, strict=True):
            torch.testing.assert_close(b_f.grad, b_r.grad, rtol=1e-5, atol=1e-5)
        for bb_fi, bb_ri in zip(bb_f, bb_ref, strict=True):
            torch.testing.assert_close(bb_fi.grad, bb_ri.grad, rtol=1e-5, atol=1e-5)

    # Verify PEFT Qwen3 state_dict keys, shapes, and parameter identities stay 100% untouched.
    base = _tiny_qwen3(seed=53, num_hidden_layers=1)
    model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    keys_before = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
    lora_ptrs_before = {
        n: p.data_ptr() for n, p in model.named_parameters() if "lora_A" in n or "lora_B" in n
    }
    apply_qwen3_patches()
    inp = torch.randint(0, 192, (1, 16))
    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"):
        loss = model(input_ids=inp).logits.sum()
        loss.backward()
    keys_after = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
    lora_ptrs_after = {
        n: p.data_ptr() for n, p in model.named_parameters() if "lora_A" in n or "lora_B" in n
    }
    assert keys_after == keys_before
    assert lora_ptrs_after == lora_ptrs_before


def test_noncontiguous_single_branch_wa_packed_and_dx_parity(monkeypatch):
    """Non-contiguous/transposed-stride single-branch ``W_A`` must be materialized contiguous before
    caching and before entering fused 2D ``dX`` on CUDA, matching exact unfused reference on CPU and GPU."""
    torch.manual_seed(2027)
    m_rows, k_dim, rank = 19, 256, 16
    wa_base = torch.randn((k_dim, rank), dtype=torch.bfloat16)
    wa_nc_bf16 = wa_base.t()  # shape [rank, k_dim], strides (1, rank) — non-contiguous!
    assert not wa_nc_bf16.is_contiguous()
    wa_nc_fp32 = wa_base.float().t()
    assert not wa_nc_fp32.is_contiguous()

    for w_nc in (wa_nc_bf16, wa_nc_fp32):
        packed = lora_triton._pack_and_cast_weights((w_nc,), torch.bfloat16)
        assert packed.is_contiguous()
        assert packed.dtype == torch.bfloat16
        assert torch.equal(packed, w_nc.to(torch.bfloat16))

    # CPU end-to-end fused_lora_linear parity with transposed-stride single-branch W_A.
    x = torch.randn((1, m_rows, k_dim), dtype=torch.float32)
    w_frozen = torch.randn((64, k_dim), dtype=torch.float32)
    wb = torch.randn((64, rank), dtype=torch.float32) * 0.2
    g_out = torch.randn((1, m_rows, 64), dtype=torch.float32)
    wa_nc_f32 = (torch.randn((k_dim, rank), dtype=torch.float32) * 0.2).t()
    assert not wa_nc_f32.is_contiguous()

    with monkeypatch.context() as mp:
        mp.setattr(
            fused_lora,
            "resolve_lora_dropout_seed",
            lambda dev, *, use_dropout: (torch.tensor([404], dtype=torch.int32, device=dev), False),
        )
        x_f = x.clone().requires_grad_(True)
        wa_f = wa_nc_f32.clone().detach().t().contiguous().t().requires_grad_(True)
        assert not wa_f.is_contiguous()
        wb_f = wb.clone().requires_grad_(True)
        y_f = fused_lora_linear(x_f, w_frozen, None, wa_f, wb_f, None, 2.0, 0.05)
        y_f.backward(g_out)

    x_r = x.clone().requires_grad_(True)
    wa_r = wa_nc_f32.contiguous().clone().requires_grad_(True)
    wb_r = wb.clone().requires_grad_(True)
    mask = _cpu_philox_mask(404 * 3, m_rows, k_dim, 0.05, x_r.device).view_as(x_r)
    y_r = F.linear(x_r, w_frozen) + F.linear(F.linear(x_r * mask, wa_r), wb_r) * 2.0
    y_r.backward(g_out)
    torch.testing.assert_close(y_f.detach(), y_r.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_f.grad, x_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wa_f.grad, wa_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wb_f.grad, wb_r.grad, rtol=1e-5, atol=1e-5)

    # CUDA-gated fused 2D dX parity on transposed-stride single-branch W_A (both cached and direct).
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dx_init = torch.randn((m_rows, k_dim), dtype=torch.bfloat16)
        dh = torch.randn((m_rows, rank), dtype=torch.bfloat16)
        seed_gpu = torch.tensor([404], dtype=torch.int32, device=device)
        wa_gpu_nc = wa_base.to(device=device).t()
        assert not wa_gpu_nc.is_contiguous()
        dx_ref = dx_init.float() + torch.mm(dh.float(), wa_nc_bf16.float()) * _cpu_philox_mask(
            404 * 3, m_rows, k_dim, 0.05, torch.device("cpu")
        )
        packed_gpu = lora_triton._pack_and_cast_weights((wa_gpu_nc,), torch.bfloat16)
        assert packed_gpu.is_contiguous()
        for pass_packed in (None, packed_gpu, wa_gpu_nc):
            dx_gpu = dx_init.to(device=device)
            lora_triton.fused_grouped_lora_bwd_dx_add(
                dx_gpu, dh.to(device=device), (wa_gpu_nc,), (0.05,), seed_snap=seed_gpu, packed_wa=pass_packed
            )
            dx_gpu_f32 = dx_gpu.cpu().float()
            torch.testing.assert_close(dx_gpu_f32, dx_ref, rtol=2e-2, atol=2e-2)
            rel_l2 = (dx_gpu_f32 - dx_ref).norm() / dx_ref.norm().clamp(min=1e-8)
            assert float(rel_l2) < 5e-3


def test_warm_sm120_dense_lora_model_warms_bf16_triton_for_fp32_stored_weights(monkeypatch):
    """When both stored base and LoRA weights are fp32, ``warm_sm120_dense_lora_model`` must
    precompile both native ``(fp32, fp32)`` and bf16-autocast ``(bf16, bf16)`` Triton LoRA kernels."""

    class _FakeCudaParam(nn.Parameter):
        @property
        def device(self):
            return torch.device("cuda", 0)

    base = _tiny_qwen3(seed=31, num_hidden_layers=1)  # stored in torch.float32
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    for mod in model.modules():
        if type(mod) is nn.Linear and mod.weight is not None:
            assert mod.weight.dtype == torch.float32
            mod._parameters["weight"] = _FakeCudaParam(mod.weight.data, requires_grad=mod.weight.requires_grad)

    warmed_calls: list[dict] = []
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(fused_lora, "warm_fused_lora_triton_kernels", lambda **kw: warmed_calls.append(kw))
    monkeypatch.setattr(fused_lora, "warm_sm120_dense_lowp_weights", lambda *_a, **_k: (0, 0))
    monkeypatch.setattr(fused_lora, "_cached_packed_weights", lambda _o, _k, ws, _bs: (ws[0], None))

    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"):
        fused_lora.warm_sm120_dense_lora_model(model)

    assert len(warmed_calls) > 0
    assert {(c["base_dtype"], c["lora_dtype"]) for c in warmed_calls} == {
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    }
    assert all(c["weight_dtype"] == torch.float32 for c in warmed_calls)
    assert {c["n_branches"] for c in warmed_calls} == {1, 2, 3}
    assert {c["use_dropout"] for c in warmed_calls} == {False, True}


@pytest.mark.parametrize(
    ("base_dtype", "lora_weight_dtype", "expected_pairs"),
    [
        (
            torch.bfloat16,
            torch.float32,
            {(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)},
        ),
        (
            torch.bfloat16,
            torch.bfloat16,
            {(torch.bfloat16, torch.bfloat16)},
        ),
    ],
)
def test_warm_sm120_dense_lora_model_fp32_warmup_follows_weight_dtypes(
    monkeypatch, base_dtype, lora_weight_dtype, expected_pairs
):
    """Load-time warmup includes ``torch.float32`` whenever fp32 LoRA/base weights exist,
    and skips unnecessary ``fp32`` compilation when all base and adapter weights are ``bf16``."""

    class _FakeCudaParam(nn.Parameter):
        @property
        def device(self):
            return torch.device("cuda", 0)

    base = _tiny_qwen3(seed=37, num_hidden_layers=1).to(dtype=base_dtype)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    for name, mod in model.named_modules():
        if type(mod) is nn.Linear and mod.weight is not None:
            target_dtype = lora_weight_dtype if ("lora_A" in name or "lora_B" in name) else base_dtype
            mod._parameters["weight"] = _FakeCudaParam(
                mod.weight.data.to(dtype=target_dtype), requires_grad=mod.weight.requires_grad
            )

    warmed_calls: list[dict] = []
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(fused_lora, "warm_fused_lora_triton_kernels", lambda **kw: warmed_calls.append(kw))
    monkeypatch.setattr(fused_lora, "warm_sm120_dense_lowp_weights", lambda *_a, **_k: (0, 0))
    monkeypatch.setattr(fused_lora, "_cached_packed_weights", lambda _o, _k, ws, _bs: (ws[0], None))

    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"):
        fused_lora.warm_sm120_dense_lora_model(model)

    assert len(warmed_calls) > 0
    assert {(c["base_dtype"], c["lora_dtype"]) for c in warmed_calls} == expected_pairs


def test_nvfp4_amax_scratch_is_stream_keyed_and_skips_caching_during_capture(monkeypatch):
    """Concurrent streams on the same device must receive independent amax scratch/counter tensors,
    and unwarmed streams inside CUDA Graph capture must not leak graph-pool buffers into the global cache."""
    scratch_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    stream_state = {"id": 101, "capturing": False}
    orig_empty = torch.empty
    orig_zeros = torch.zeros

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    def _cpu_alloc(fn):
        def _wrapped(*args, **kwargs):
            if isinstance(kwargs.get("device"), _FakeCudaDevice):
                kwargs = {**kwargs, "device": torch.device("cpu")}
            return fn(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(sm120_dense_lowp, "_nvfp4_amax_scratch", scratch_cache)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _dev=None: SimpleNamespace(cuda_stream=stream_state["id"])
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: stream_state["capturing"])
    monkeypatch.setattr(torch, "empty", _cpu_alloc(orig_empty))
    monkeypatch.setattr(torch, "zeros", _cpu_alloc(orig_zeros))

    dev = _FakeCudaDevice()
    p1, c1 = sm120_dense_lowp._get_nvfp4_amax_scratch(dev)
    p1_again, c1_again = sm120_dense_lowp._get_nvfp4_amax_scratch(dev)
    assert p1_again is p1 and c1_again is c1
    assert int(c1.item()) == 0

    stream_state["id"] = 202
    p2, c2 = sm120_dense_lowp._get_nvfp4_amax_scratch(dev)
    assert p2 is not p1 and c2 is not c1
    assert set(scratch_cache.keys()) == {(0, 101), (0, 202)}

    stream_state["id"] = 303
    stream_state["capturing"] = True
    p3, c3 = sm120_dense_lowp._get_nvfp4_amax_scratch(dev)
    assert p3 is not p1 and p3 is not p2 and int(c3.item()) == 0
    assert (0, 303) not in scratch_cache


def test_supports_fused_lora_triton_accepts_fp32_and_zero_dropout_stays_on_cublas(monkeypatch):
    """Philox elementwise + cuBLAS LoRA supports fp32/fp16/bf16 on CUDA (eliminating fp32 fallback syncs),
    while zero-dropout calls bypass Philox kernels and run pure stacked cuBLAS directly."""

    class _FakeCudaTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = True

    monkeypatch.setattr(lora_triton, "_HAS_TRITON", True)
    x = _FakeCudaTensor((1024, 2560), torch.bfloat16)
    wa = (_FakeCudaTensor((64, 2560), torch.float32),)
    wb = (_FakeCudaTensor((2560, 64), torch.float32),)

    for lora_dt in (torch.bfloat16, torch.float16, torch.float32):
        assert lora_triton.supports_fused_lora_triton(x, wa, wb, lora_dtype=lora_dt, base_dtype=torch.bfloat16) is True

    # Zero-dropout forward/backward must NOT enter fused_dropout_lora_a_fwd.
    def _forbid_philox(*_a, **_kw):
        raise AssertionError("dropout_p=0.0 must stay on direct stacked cuBLAS without Philox dropout kernels")

    monkeypatch.setattr(fused_lora, "fused_dropout_lora_a_fwd", _forbid_philox)
    x_cpu = torch.randn((8, 16), requires_grad=True)
    w_base = torch.randn((24, 16))
    wa_cpu = torch.randn((4, 16), requires_grad=True)
    wb_cpu = torch.randn((24, 4), requires_grad=True)
    y = fused_lora_linear(x_cpu, w_base, None, wa_cpu, wb_cpu, None, 2.0, dropout_p=0.0)
    y.sum().backward()
    assert x_cpu.grad is not None and wa_cpu.grad is not None and wb_cpu.grad is not None


# ---------------------------------------------------------------------------
# Qwen3 SDPA preserves PyTorch default FA2-first backend priority
# ---------------------------------------------------------------------------


def test_qwen3_attention_preserves_default_sdpa_priority_order(monkeypatch):
    apply_qwen3_patches()
    model = _tiny_qwen3(seed=19)
    attn = model.model.layers[0].self_attn
    seen_orders: list[list[int]] = []

    orig_iface = qwen3_mod.ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)

    def spy_sdpa(module, q, k, v, attention_mask, **kwargs):
        seen_orders.append(list(torch._C._get_sdp_priority_order()))
        return orig_iface(module, q, k, v, attention_mask, **kwargs)

    monkeypatch.setattr(qwen3_mod.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda *a, **kw: spy_sdpa)

    order_before = list(torch._C._get_sdp_priority_order())
    x = torch.randn((1, 8, 64))
    cos = torch.ones((1, 8, 16))
    sin = torch.zeros((1, 8, 16))
    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"):
        out, _ = attn(x, position_embeddings=(cos, sin), attention_mask=None)
    order_after = list(torch._C._get_sdp_priority_order())

    assert out.shape == (1, 8, 64)
    assert len(seen_orders) == 1
    assert seen_orders[0] == order_before
    assert order_after == order_before


# ---------------------------------------------------------------------------
# Live CUDA Triton & Static CUDA Graph verification (skipped on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Triton kernel verification")
@pytest.mark.parametrize("out_splits", [(256,), (256, 256), (256, 128, 128)])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
def test_cuda_triton_fused_lora_and_graph_replay(out_splits, dropout_p):
    device = torch.device("cuda")
    n_branches = len(out_splits)
    m_rows, k_dim, rank = 128, 256, 64
    total_out = sum(out_splits)
    scalings = tuple(2.0 for _ in range(n_branches))
    dropout_ps = tuple(dropout_p for _ in range(n_branches))

    x = torch.randn((m_rows, k_dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    packed_w = torch.randn((total_out, k_dim), dtype=torch.bfloat16, device=device)
    wa = [torch.randn((rank, k_dim), dtype=torch.float32, device=device, requires_grad=True) for _ in range(n_branches)]
    wb = [
        torch.randn((w, rank), dtype=torch.float32, device=device, requires_grad=True) for w in out_splits
    ]

    lora_triton.warm_fused_lora_triton_kernels(
        device=device,
        base_dtype=torch.bfloat16,
        lora_dtype=torch.bfloat16,
        weight_dtype=torch.float32,
        rank=rank,
        n_branches=n_branches,
        in_features=k_dim,
        out_splits=out_splits,
        has_b_biases=tuple(False for _ in range(n_branches)),
        use_dropout=dropout_p > 0.0,
    )

    def _step():
        y = _FusedGroupedLoraLinearFunction.apply(
            x,
            packed_w,
            None,
            out_splits,
            tuple(rank for _ in range(n_branches)),
            scalings,
            tuple(False for _ in range(n_branches)),
            dropout_ps,
            *wa,
            *wb,
            *(None for _ in range(n_branches)),
        )
        y.sum().backward()
        return y

    # Warmup before static CUDA Graph capture.
    for _ in range(2):
        _step()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_buf = _step()
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    y1 = y_buf.detach().clone()
    g.replay()
    torch.cuda.synchronize()
    y2 = y_buf.detach().clone()

    assert torch.isfinite(y1).all() and torch.isfinite(y2).all()
    if dropout_p > 0.0:
        assert not torch.equal(y1, y2), "Static CUDA Graph replay must draw fresh Philox dropout masks"
    else:
        torch.testing.assert_close(y1, y2, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for fused 2D LoRA dX verification")
@pytest.mark.parametrize("n_branches", [1, 2, 3])
@pytest.mark.parametrize("rank", [8, 64])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_cuda_fused_2d_dx_gemm_matches_cpu_philox_reference(n_branches, rank, weight_dtype):
    """Fused 2D Tensor Core ``_philox_dropout_bwd_dx_fused_gemm_kernel`` (K % 256 == 0, including
    non-multiple-of-32 M, cached bf16 packed_wa, and raw fp32 W_A) must match the CPU Philox reference."""
    torch.manual_seed(707 + n_branches * 13 + rank)
    device = torch.device("cuda")
    m_rows, k_dim = 45, 512
    dropout_ps = tuple(0.05 for _ in range(n_branches))
    dx_init = torch.randn((m_rows, k_dim), dtype=torch.bfloat16)
    dh_all = torch.randn((m_rows, n_branches * rank), dtype=torch.bfloat16)
    wa_list = [torch.randn((rank, k_dim), dtype=weight_dtype) * 0.1 for _ in range(n_branches)]
    seed_cpu = torch.tensor([2025], dtype=torch.int32)

    wa_gpu = [w.to(device=device) for w in wa_list]
    packed_wa = lora_triton._pack_and_cast_weights(wa_gpu, torch.bfloat16)
    expected_packed = (
        wa_gpu[0].to(torch.bfloat16)
        if n_branches == 1
        else torch.stack([w.to(torch.bfloat16) for w in wa_gpu], dim=0)
    )
    assert torch.equal(packed_wa, expected_packed)

    dx_ref = dx_init.float()
    for idx in range(n_branches):
        dh_b = dh_all[:, idx * rank : (idx + 1) * rank].float()
        part = torch.mm(dh_b, wa_list[idx].to(torch.bfloat16).float())
        mask = _cpu_philox_mask(2025 * 3 + idx, m_rows, k_dim, dropout_ps[idx], torch.device("cpu"))
        dx_ref = dx_ref + part * mask

    for pass_packed in (None, packed_wa):
        dx_gpu = dx_init.to(device=device)
        lora_triton.fused_grouped_lora_bwd_dx_add(
            dx_gpu,
            dh_all.to(device=device),
            wa_gpu,
            dropout_ps,
            seed_snap=seed_cpu.to(device=device),
            packed_wa=pass_packed,
        )
        dx_gpu_f32 = dx_gpu.cpu().float()
        torch.testing.assert_close(dx_gpu_f32, dx_ref, rtol=2e-2, atol=2e-2)
        rel_l2 = (dx_gpu_f32 - dx_ref).norm() / dx_ref.norm().clamp(min=1e-8)
        assert float(rel_l2) < 5e-3, f"Fused 2D dX rel_l2 too high: {float(rel_l2):.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for fused NVFP4 amax kernel")
def test_cuda_fused_nvfp4_amax_pts_parity_and_graph_replay():
    device = torch.device("cuda")
    x = torch.randn((512, 2560), dtype=torch.bfloat16, device=device) * 4.25
    counter = torch.tensor([5], dtype=torch.int32, device=device)
    pts = compute_nvfp4_per_tensor_scale(x, e4m3_cap=256.0, use_sr=True, seed_counter=counter)
    expected = (x.abs().amax().float() / (256.0 * 6.0)).clamp(min=1e-12).reshape(1)
    torch.testing.assert_close(pts, expected, rtol=1e-6, atol=1e-7)
    assert int(counter.item()) == 6
    _, done_counter = sm120_dense_lowp._get_nvfp4_amax_scratch(device)
    assert int(done_counter.item()) == 0

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pts_buf = compute_nvfp4_per_tensor_scale(x, e4m3_cap=448.0, use_sr=True, seed_counter=counter)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    expected_448 = (x.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-12).reshape(1)
    torch.testing.assert_close(pts_buf, expected_448, rtol=1e-6, atol=1e-7)
    assert int(done_counter.item()) == 0


# ---------------------------------------------------------------------------
# 128-bit Vectorized LoRAFusion Backward (single-read dY->dH/dB + aligned dA/dX + BLOCK_C=32 + LDG16=0 Philox)
# ---------------------------------------------------------------------------


def test_qwen3_lorafusion_bwd_env_toggle():
    """Verify ``HALO_QWEN3_LORAFUSION_BWD`` defaults to True and supports 1-flag A/B disable."""
    from halo.env import qwen3_lorafusion_bwd_enabled  # noqa: PLC0415

    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", ""):
        assert qwen3_lorafusion_bwd_enabled() is True
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "0"):
        assert qwen3_lorafusion_bwd_enabled() is False
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        assert qwen3_lorafusion_bwd_enabled() is True
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "invalid"):
        assert qwen3_lorafusion_bwd_enabled() is True


@pytest.mark.parametrize(
    "out_splits,h_batched,return_batched_dh",
    [
        ((64,), False, False),
        ((64, 64), True, True),
        ((64, 64), False, False),
        ((96, 32, 32), True, True),
        ((96, 32, 32), False, False),
    ],
)
@pytest.mark.parametrize("act_dtype,weight_dtype", [(torch.float32, torch.float32), (torch.bfloat16, torch.float32)])
def test_lorafusion_bwd_dy_dh_db_cpu_exact_parity(out_splits, h_batched, return_batched_dh, act_dtype, weight_dtype):
    """CPU fallback of ``fused_grouped_lora_bwd_dy_dh_db`` matches fp64 ground truth across single/grouped geometries,
    2D/3D ``h_all``, mixed ``bf16``/``fp32`` weights, cached ``packed_wb_runs``, and partial ``need_w_b``."""
    torch.manual_seed(4410 + len(out_splits) * 17)
    m_rows, rank = 24, 16
    n_branches = len(out_splits)
    total_out = sum(out_splits)
    scalings = tuple(2.0 for _ in range(n_branches))

    dy = torch.randn((m_rows, total_out), dtype=act_dtype)
    if n_branches == 1:
        h_all = torch.randn((m_rows, rank), dtype=act_dtype)
    elif h_batched:
        h_all = torch.randn((n_branches, m_rows, rank), dtype=act_dtype)
    else:
        h_all = torch.randn((m_rows, n_branches * rank), dtype=act_dtype)
    wb_list = [torch.randn((w, rank), dtype=weight_dtype) * 0.1 for w in out_splits]
    wb_dtypes = tuple(weight_dtype for _ in range(n_branches))
    all_true = tuple(True for _ in range(n_branches))

    dh_out, db_list = lora_triton.fused_grouped_lora_bwd_dy_dh_db(
        dy,
        h_all,
        wb_list,
        out_splits,
        scalings,
        wb_dtypes,
        all_true,
        lora_dtype=act_dtype,
        compute_dh=True,
        return_batched_dh=return_batched_dh,
    )
    assert dh_out is not None
    expected_dh_shape = (
        (m_rows, rank)
        if n_branches == 1
        else ((n_branches, m_rows, rank) if return_batched_dh else (m_rows, n_branches * rank))
    )
    assert dh_out.shape == expected_dh_shape and dh_out.dtype == act_dtype

    tol = {"rtol": 1e-4, "atol": 1e-4} if act_dtype == torch.float32 else {"rtol": 3e-2, "atol": 3e-2}
    col = 0
    for idx, width in enumerate(out_splits):
        dy_i = dy[:, col : col + width].double()
        col += width
        if n_branches == 1:
            h_i = h_all.double()
            dh_i = dh_out
        elif h_batched:
            h_i = h_all[idx].double()
            dh_i = dh_out[idx] if return_batched_dh else dh_out[:, idx * rank : (idx + 1) * rank]
        else:
            h_i = h_all[:, idx * rank : (idx + 1) * rank].double()
            dh_i = dh_out[idx] if return_batched_dh else dh_out[:, idx * rank : (idx + 1) * rank]
        dh_ref = (dy_i @ wb_list[idx].double()) * scalings[idx]
        db_ref = (dy_i.t() @ h_i) * scalings[idx]
        torch.testing.assert_close(dh_i.double(), dh_ref, **tol)
        assert db_list[idx] is not None and db_list[idx].dtype == weight_dtype
        torch.testing.assert_close(db_list[idx].double(), db_ref, **tol)


@pytest.mark.parametrize("r_tot", [16, 64, 96])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lorafusion_bwd_da_dx_cpu_exact_parity(r_tot, inplace, dtype):
    """Verify ``fused_lora_bwd_da_dx`` matches fp64 ground truth across ``R <= 64`` and ``R > 64``, in-place vs
    out-of-place, mixed ``da_dtype``, partial flags, and empty ``M=0``."""
    torch.manual_seed(4420 + r_tot)
    m_rows, k_dim = 20, 64
    scaling = 1.5
    x = torch.randn((m_rows, k_dim), dtype=dtype)
    dx_base = torch.randn((m_rows, k_dim), dtype=dtype)
    dx_orig = dx_base.clone()
    dh = torch.randn((m_rows, r_tot), dtype=dtype)
    w_a = torch.randn((r_tot, k_dim), dtype=torch.float32) * 0.1

    da, dx = lora_triton.fused_lora_bwd_da_dx(
        x, dx_base, dh, w_a, scaling, inplace=inplace, compute_da=True, compute_dx=True, da_dtype=torch.float32
    )
    assert da is not None and dx is not None
    assert da.dtype == torch.float32 and dx.dtype == dtype
    if inplace:
        assert dx.data_ptr() == dx_base.data_ptr()
    else:
        assert dx.data_ptr() != dx_base.data_ptr()

    da_ref = (dh.double().t() @ x.double()) * scaling
    dx_ref = dx_orig.double() + scaling * (dh.double() @ w_a.double())
    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {"rtol": 3e-2, "atol": 3e-2}
    torch.testing.assert_close(da.double(), da_ref, **tol)
    torch.testing.assert_close(dx.double(), dx_ref, **tol)

    # Partial compute flags + empty M=0 guard.
    da_only, dx_none = lora_triton.fused_lora_bwd_da_dx(x, None, dh, None, scaling, compute_da=True, compute_dx=False)
    assert da_only is not None and dx_none is None
    da_none, dx_only = lora_triton.fused_lora_bwd_da_dx(
        x, dx_orig.clone(), dh, w_a, scaling, compute_da=False, compute_dx=True
    )
    assert da_none is None and dx_only is not None

    da_empty, dx_empty = lora_triton.fused_lora_bwd_da_dx(
        torch.empty((0, k_dim), dtype=dtype),
        torch.empty((0, k_dim), dtype=dtype),
        torch.empty((0, r_tot), dtype=dtype),
        w_a,
        scaling,
    )
    assert da_empty is not None and da_empty.shape == (r_tot, k_dim) and da_empty.abs().max().item() == 0.0
    assert dx_empty is not None and dx_empty.shape == (0, k_dim)


def test_lorafusion_bwd_mock_cuda_dispatch_ldg128_block_c32_and_capture_safety(monkeypatch):
    """Mock-CUDA dispatch verification of vectorized LoRA backward kernels:
    - Single & packed wide-dY ``dY -> (dH, dW_B)`` with ``ALIGNED_DYM/BN/COLS/N8/R8``, zero ``W_B`` concat, capture
      safety, and 512 MB ``dh_part`` VRAM cap at 32k;
    - Aligned ``dA/dX`` with ``BLOCK_K=64/128``, ``max_splits``, ``BLOCK_C=32`` split reduction, and ``R>64`` chunking;
    - 128-bit ``ALIGNED_N8/K8/R8`` Philox-dropout fwd/bwd kernels and 1-flag ``HALO_QWEN3_LORAFUSION_BWD=0`` A/B."""
    single_b2_calls: list[dict] = []
    packed_b2_calls: list[dict] = []
    reduce_b2_calls: list[dict] = []
    b3_calls: list[dict] = []
    reduce_2d_calls: list[dict] = []
    philox_fwd_calls: list[dict] = []
    philox_dx_gemm_calls: list[dict] = []
    philox_dx_add_calls: list[dict] = []

    class _FakeKernel:
        def __init__(self, sink: list[dict]):
            self._sink = sink

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self._sink.append({"grid": grid, "args": args, "kwargs": kwargs})

            return _launch

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor, *, ptr: int = 4096):
            self._t = t
            self._ptr = ptr
            self.shape = t.shape
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.device = torch.device("cpu")
            self.is_cuda = True

        def contiguous(self):
            return self

        def is_contiguous(self) -> bool:
            return self._t.is_contiguous()

        def numel(self) -> int:
            return self._t.numel()

        def element_size(self) -> int:
            return self._t.element_size()

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self, dim: int | None = None):
            return self._t.stride() if dim is None else self._t.stride(dim)

        def to(self, dtype):
            if dtype == self.dtype:
                return self
            return _FakeCudaTensor(self._t.to(dtype), ptr=self._ptr)

        def __getitem__(self, idx):
            sub = self._t[idx]
            return _FakeCudaTensor(sub, ptr=self._ptr + sub.storage_offset() * sub.element_size())

    capturing = {"active": False}
    monkeypatch.setattr(lora_triton, "_HAS_TRITON", True)
    monkeypatch.setattr(lora_triton, "_lora_bwd_dy_dh_db_single_kernel", _FakeKernel(single_b2_calls), raising=False)
    monkeypatch.setattr(lora_triton, "_lora_bwd_dy_dh_db_packed_kernel", _FakeKernel(packed_b2_calls), raising=False)
    monkeypatch.setattr(lora_triton, "_reduce_dh_db_fused_kernel", _FakeKernel(reduce_b2_calls), raising=False)
    monkeypatch.setattr(lora_triton, "_lora_bwd_da_dx_kernel", _FakeKernel(b3_calls), raising=False)
    monkeypatch.setattr(lora_triton, "_reduce_splits_2d_kernel", _FakeKernel(reduce_2d_calls), raising=False)
    monkeypatch.setattr(lora_triton, "_philox_dropout_multi_fwd_kernel", _FakeKernel(philox_fwd_calls), raising=False)
    monkeypatch.setattr(
        lora_triton, "_philox_dropout_bwd_dx_fused_gemm_kernel", _FakeKernel(philox_dx_gemm_calls), raising=False
    )
    monkeypatch.setattr(lora_triton, "_philox_dropout_bwd_dx_add_kernel", _FakeKernel(philox_dx_add_calls), raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["active"])
    lora_triton._packed_bwd_tile_meta_cache.clear()

    # 1. Single-branch wide-dY fusion (o_proj / down_proj: M=1024, N_out=2560, R=64).
    dy_s = _FakeCudaTensor(torch.zeros((1024, 2560), dtype=torch.bfloat16), ptr=4096)
    h_s = _FakeCudaTensor(torch.zeros((1024, 64), dtype=torch.bfloat16), ptr=8192)
    wb_s = _FakeCudaTensor(torch.zeros((2560, 64), dtype=torch.bfloat16), ptr=16384)
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        dh_s, db_s = lora_triton.fused_grouped_lora_bwd_dy_dh_db(
            dy_s,
            h_s,
            (wb_s,),
            (2560,),
            (2.0,),
            (torch.float32,),
            (True,),
            lora_dtype=torch.bfloat16,
            compute_dh=True,
            packed_wb_runs=(wb_s,),
            return_batched_dh=False,
        )
    assert len(single_b2_calls) == 1 and len(reduce_b2_calls) == 1
    skw = single_b2_calls[-1]["kwargs"]
    assert skw["ALIGNED_DYM"] is True and skw["ALIGNED_BN"] is True
    assert skw["ALIGNED_N8"] is True and skw["ALIGNED_R8"] is True
    assert skw["G_N"] == 2 and skw["R_PAD"] == 64 and skw["BLOCK_M"] == 32
    assert skw["DIRECT_DH"] is False and skw["num_stages"] == 2
    assert dh_s is not None and dh_s.shape == (1024, 64)
    assert db_s[0] is not None and db_s[0].shape == (2560, 64) and db_s[0].dtype == torch.float32

    # 1b. Synthetic tiny-width DIRECT_DH=True with G_N=2, R_PAD=64 uses num_stages=1 (fits SM120 99 KB SMEM);
    # fp32 wide-rank B2 uses G_N=1, BLOCK_M=32, num_stages=1 on both single and packed paths.
    dy_256 = _FakeCudaTensor(torch.zeros((128, 256), dtype=torch.bfloat16), ptr=4096)
    h_128 = _FakeCudaTensor(torch.zeros((128, 64), dtype=torch.bfloat16), ptr=8192)
    wb_256 = _FakeCudaTensor(torch.zeros((256, 64), dtype=torch.bfloat16), ptr=16384)
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        lora_triton.fused_grouped_lora_bwd_dy_dh_db(
            dy_256,
            h_128,
            (wb_256,),
            (256,),
            (2.0,),
            (torch.float32,),
            (True,),
            lora_dtype=torch.bfloat16,
            compute_dh=True,
            packed_wb_runs=(wb_256,),
            return_batched_dh=False,
        )
    skw_direct = single_b2_calls[-1]["kwargs"]
    assert skw_direct["DIRECT_DH"] is True and skw_direct["G_N"] == 2 and skw_direct["R_PAD"] == 64
    assert skw_direct["BLOCK_M"] == 32 and skw_direct["num_stages"] == 1

    dy_fp32_2 = _FakeCudaTensor(torch.zeros((128, 512), dtype=torch.float32), ptr=4096)
    h_fp32_2 = _FakeCudaTensor(torch.zeros((2, 128, 64), dtype=torch.float32), ptr=8192)
    wb_fp32_2 = _FakeCudaTensor(torch.zeros((256, 64), dtype=torch.float32), ptr=16384)
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        lora_triton.fused_grouped_lora_bwd_dy_dh_db(
            dy_fp32_2,
            h_fp32_2,
            (wb_fp32_2, wb_fp32_2),
            (256, 256),
            (2.0, 2.0),
            (torch.float32, torch.float32),
            (True, True),
            lora_dtype=torch.float32,
            compute_dh=True,
            return_batched_dh=True,
        )
    pkw_fp32 = packed_b2_calls[-1]["kwargs"]
    assert pkw_fp32["G_N"] == 1 and pkw_fp32["R_PAD"] == 64 and pkw_fp32["BLOCK_M"] == 32
    assert pkw_fp32["num_stages"] == 1
    packed_b2_calls.clear()
    reduce_b2_calls.clear()

    # 2. Packed 3-branch wide-dY fusion (QKV: (4096, 1024, 1024), R=64) reusing cached packed_wb_runs with zero concat!
    dy_qkv = _FakeCudaTensor(torch.zeros((1024, 6144), dtype=torch.bfloat16), ptr=4096)
    h_qkv = _FakeCudaTensor(torch.zeros((3, 1024, 64), dtype=torch.bfloat16), ptr=8192)
    wb_q = _FakeCudaTensor(torch.zeros((4096, 64), dtype=torch.bfloat16), ptr=16384)
    wb_kv = _FakeCudaTensor(torch.zeros((2, 1024, 64), dtype=torch.bfloat16), ptr=65536)
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        dh_qkv, db_qkv = lora_triton.fused_grouped_lora_bwd_dy_dh_db(
            dy_qkv,
            h_qkv,
            (wb_q, wb_kv[0], wb_kv[1]),
            (4096, 1024, 1024),
            (2.0, 2.0, 2.0),
            (torch.float32, torch.float32, torch.float32),
            (True, True, True),
            lora_dtype=torch.bfloat16,
            compute_dh=True,
            packed_wb_runs=(wb_q, wb_kv),
            return_batched_dh=True,
        )
    assert len(packed_b2_calls) == 1
    pkw = packed_b2_calls[-1]["kwargs"]
    assert pkw["N_LORA"] == 3 and pkw["H_BATCHED"] is True and pkw["G_N"] == 2 and pkw["BLOCK_M"] == 32
    assert pkw["ALIGNED_COLS"] is True and pkw["ALIGNED_DYM"] is True
    assert pkw["ALIGNED_BN"] is True and pkw["ALIGNED_R8"] is True
    assert packed_b2_calls[-1]["args"][2] is wb_q
    assert packed_b2_calls[-1]["args"][3].data_ptr() == wb_kv[0].data_ptr()
    assert packed_b2_calls[-1]["args"][4].data_ptr() == wb_kv[1].data_ptr()
    assert reduce_b2_calls[-1]["kwargs"]["RETURN_BATCHED_DH"] is True
    assert dh_qkv is not None and dh_qkv.shape == (3, 1024, 64)
    assert [t.shape for t in db_qkv] == [(4096, 64), (1024, 64), (1024, 64)]

    # 3. Capture safety + 32k dh_part VRAM cap + toggle OFF.
    lora_triton._packed_bwd_tile_meta_cache.clear()
    capturing["active"] = True
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        assert (
            lora_triton.supports_lorafusion_bwd_dy_dh_db(
                dy_qkv,
                h_qkv,
                (wb_q, wb_kv[0], wb_kv[1]),
                (4096, 1024, 1024),
                (2.0, 2.0, 2.0),
                (torch.float32, torch.float32, torch.float32),
                (True, True, True),
                lora_dtype=torch.bfloat16,
            )
            is False
        )
    capturing["active"] = False
    lora_triton._warm_packed_bwd_tile_meta((4096, 1024, 1024), 64, torch.device("cpu"))
    capturing["active"] = True
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        assert (
            lora_triton.supports_lorafusion_bwd_dy_dh_db(
                dy_qkv,
                h_qkv,
                (wb_q, wb_kv[0], wb_kv[1]),
                (4096, 1024, 1024),
                (2.0, 2.0, 2.0),
                (torch.float32, torch.float32, torch.float32),
                (True, True, True),
                lora_dtype=torch.bfloat16,
            )
            is True
        )
    capturing["active"] = False

    dy_1k = _FakeCudaTensor(torch.empty((1024, 1), dtype=torch.bfloat16), ptr=4096)
    dy_2k = _FakeCudaTensor(torch.empty((2048, 1), dtype=torch.bfloat16), ptr=4096)
    dy_4k = _FakeCudaTensor(torch.empty((4096, 1), dtype=torch.bfloat16), ptr=4096)
    dy_8k = _FakeCudaTensor(torch.empty((8192, 1), dtype=torch.bfloat16), ptr=4096)
    dy_16k = _FakeCudaTensor(torch.empty((16384, 1), dtype=torch.bfloat16), ptr=4096)
    dy_32k = _FakeCudaTensor(torch.empty((32768, 1), dtype=torch.bfloat16), ptr=4096)
    wb_gu = _FakeCudaTensor(torch.empty((9728, 64), dtype=torch.bfloat16), ptr=16384)
    wb_gu_r16 = _FakeCudaTensor(torch.empty((9728, 16), dtype=torch.bfloat16), ptr=16384)
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        # Equal-width gate_up=(9728, 9728) at r=64 stays on fused B2 at 1k/2k (dh_part <= 64 MB) and routes cleanly
        # to batched cuBLAS at 4k/8k/16k/32k (dh_part >= 79.7 MB > 64 MB L2 budget).
        for dy_ok in (dy_1k, dy_2k):
            assert (
                lora_triton.supports_lorafusion_bwd_dy_dh_db(
                    dy_ok,
                    h_qkv,
                    (wb_gu, wb_gu),
                    (9728, 9728),
                    (2.0, 2.0),
                    (torch.float32, torch.float32),
                    (True, True),
                    lora_dtype=torch.bfloat16,
                )
                is True
            )
        for dy_wide in (dy_4k, dy_8k, dy_16k, dy_32k):
            assert (
                lora_triton.supports_lorafusion_bwd_dy_dh_db(
                    dy_wide,
                    h_qkv,
                    (wb_gu, wb_gu),
                    (9728, 9728),
                    (2.0, 2.0),
                    (torch.float32, torch.float32),
                    (True, True),
                    lora_dtype=torch.bfloat16,
                )
                is False
            )
        # Low-rank gate_up (r=16, 8k -> dh_part=39.8 MB <= 64 MB) and unequal-width QKV (r=64, 16k -> 100.7 MB <= 512 MB)
        # stay on fused B2 cleanly.
        assert (
            lora_triton.supports_lorafusion_bwd_dy_dh_db(
                dy_8k,
                h_qkv,
                (wb_gu_r16, wb_gu_r16),
                (9728, 9728),
                (2.0, 2.0),
                (torch.float32, torch.float32),
                (True, True),
                lora_dtype=torch.bfloat16,
            )
            is True
        )
        assert (
            lora_triton.supports_lorafusion_bwd_dy_dh_db(
                dy_16k,
                h_qkv,
                (wb_q, wb_kv[0], wb_kv[1]),
                (4096, 1024, 1024),
                (2.0, 2.0, 2.0),
                (torch.float32, torch.float32, torch.float32),
                (True, True, True),
                lora_dtype=torch.bfloat16,
            )
            is True
        )
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "0"):
        assert (
            lora_triton.supports_lorafusion_bwd_dy_dh_db(
                dy_qkv,
                h_qkv,
                (wb_q, wb_kv[0], wb_kv[1]),
                (4096, 1024, 1024),
                (2.0, 2.0, 2.0),
                (torch.float32, torch.float32, torch.float32),
                (True, True, True),
                lora_dtype=torch.bfloat16,
            )
            is False
        )

    # 4. Aligned wide-x/dX_base fusion + BLOCK_C=32 split reduction (M=1024 -> BLOCK_K=64 and M=2048 -> BLOCK_K=128).
    for m_rows, expected_bk in ((1024, 64), (2048, 128)):
        x_b3 = _FakeCudaTensor(torch.zeros((m_rows, 2560), dtype=torch.bfloat16), ptr=4096)
        dx_b3 = _FakeCudaTensor(torch.zeros((m_rows, 2560), dtype=torch.bfloat16), ptr=8192)
        dh_b3 = _FakeCudaTensor(torch.zeros((m_rows, 64), dtype=torch.bfloat16), ptr=16384)
        wa_b3 = _FakeCudaTensor(torch.zeros((64, 2560), dtype=torch.bfloat16), ptr=32768)
        with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
            da_b3, dx_out = lora_triton.fused_lora_bwd_da_dx(
                x_b3, dx_b3, dh_b3, wa_b3, 1.0, inplace=True, da_dtype=torch.float32
            )
        assert da_b3 is not None and da_b3.shape == (64, 2560) and da_b3.dtype == torch.float32
        assert dx_out is dx_b3
        assert b3_calls[-1]["kwargs"]["BLOCK_K"] == expected_bk
        assert b3_calls[-1]["kwargs"]["ALIGNED_K8"] is True
        assert b3_calls[-1]["kwargs"]["ALIGNED_R8"] is True
        assert reduce_2d_calls[-1]["kwargs"]["BLOCK_C"] == 32

    # 5. 128-bit Philox-dropout fwd + fused dX GEMM alignment hints and 1-flag A/B toggle.
    x_p = _FakeCudaTensor(torch.zeros((128, 2560), dtype=torch.bfloat16), ptr=4096)
    seed_t = torch.tensor([7], dtype=torch.int32)
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        lora_triton._philox_dropout_multi(
            x_p, (0.05, 0.05), out_dtype=torch.bfloat16, seed_source=seed_t, save_seed_snap=True
        )
    assert philox_fwd_calls[-1]["kwargs"]["ALIGNED_N8"] is True
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "0"):
        lora_triton._philox_dropout_multi(
            x_p, (0.05, 0.05), out_dtype=torch.bfloat16, seed_source=seed_t, save_seed_snap=True
        )
    assert philox_fwd_calls[-1]["kwargs"]["ALIGNED_N8"] is False

    dh_p = _FakeCudaTensor(torch.zeros((2, 128, 64), dtype=torch.bfloat16), ptr=8192)
    wa_p = _FakeCudaTensor(torch.zeros((2, 64, 2560), dtype=torch.bfloat16), ptr=16384)
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
        lora_triton.fused_grouped_lora_bwd_dx_add(
            x_p, dh_p, (wa_p[0], wa_p[1]), (0.05, 0.05), seed_snap=seed_t, packed_wa=wa_p
        )
    assert philox_dx_gemm_calls[-1]["kwargs"]["ALIGNED_K8"] is True
    assert philox_dx_gemm_calls[-1]["kwargs"]["ALIGNED_R8"] is True
    assert philox_dx_gemm_calls[-1]["kwargs"]["num_warps"] == 8
    with env_pinned("HALO_QWEN3_LORAFUSION_BWD", "0"):
        lora_triton.fused_grouped_lora_bwd_dx_add(
            x_p, dh_p, (wa_p[0], wa_p[1]), (0.05, 0.05), seed_snap=seed_t, packed_wa=wa_p
        )
    assert philox_dx_gemm_calls[-1]["kwargs"]["ALIGNED_K8"] is False
    assert philox_dx_gemm_calls[-1]["kwargs"]["ALIGNED_R8"] is False
    assert philox_dx_gemm_calls[-1]["kwargs"]["num_warps"] == 4


def test_lora_triton_kernels_multiple_of_on_extsi_and_do_not_specialize_contract():
    """Guard against MLIR ``0 + x`` folding stripping ``tt.divisibility`` from ``tl.multiple_of`` and against
    Triton ``equal_to_1`` specialization errors on ``<param>.to(...)`` across all ``lora_triton`` JIT kernels."""
    src = inspect.getsource(lora_triton)
    tree = ast.parse(src)
    multiple_of_count = 0
    checked_kernels = 0

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        jit_dec = None
        for dec in node.decorator_list:
            if (isinstance(dec, ast.Attribute) and dec.attr == "jit") or (
                isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "jit"
            ):
                jit_dec = dec
        if jit_dec is None:
            continue
        checked_kernels += 1
        do_not_spec: set[str] = set()
        if isinstance(jit_dec, ast.Call):
            for kw in jit_dec.keywords:
                if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            do_not_spec.add(elt.value)
        param_names = {arg.arg for arg in node.args.args}
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "to"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in param_names
            ):
                pname = sub.func.value.id
                assert pname in do_not_spec, (
                    f"{node.name} calls `{pname}.to(...)` without listing `{pname}` in do_not_specialize"
                )
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "multiple_of"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "tl"
            ):
                multiple_of_count += 1
                arg0 = sub.args[0]
                assert (
                    isinstance(arg0, ast.Call)
                    and isinstance(arg0.func, ast.Attribute)
                    and arg0.func.attr == "to"
                    and isinstance(arg0.func.value, ast.Name)
                    and len(arg0.args) == 1
                    and isinstance(arg0.args[0], ast.Attribute)
                    and arg0.args[0].attr == "int64"
                ), f"{node.name} must pass `<var>.to(tl.int64)` directly to tl.multiple_of, got {ast.unparse(sub)}"

    assert checked_kernels >= 10
    assert multiple_of_count >= 18
    assert lora_triton._LORAFUSION_REDUCE_BLOCK_C == 32


def test_warm_fused_lora_triton_kernels_covers_reachable_block_k_split_m_and_rank(monkeypatch):
    """Load-time warmup must key its cache by compile-time ``(rank, BLOCK_K, SPLIT_M, dtype, device)`` parameters
    and precompile every reachable ``M < 2048`` (``BLOCK_K=64``) and ``M >= 2048`` (``BLOCK_K=128``) plus split-M
    reduction specialization before CUDA Graph capture."""
    dy_single_calls: list[dict] = []
    dy_packed_calls: list[dict] = []
    reduce_dy_calls: list[dict] = []
    da_dx_calls: list[dict] = []
    reduce_2d_calls: list[dict] = []

    class _FakeKernel:
        def __init__(self, sink: list[dict]):
            self._sink = sink

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self._sink.append({"grid": grid, "args": args, "kwargs": kwargs})

            return _launch

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeCudaDevice) and other.index == self.index

        def __hash__(self) -> int:
            return hash((self.type, self.index))

    fake_dev = _FakeCudaDevice()
    orig_zeros = torch.zeros
    orig_empty = torch.empty
    orig_tensor = torch.tensor
    orig_cat = torch.cat
    orig_mm = torch.mm
    orig_bmm = torch.bmm

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor, *, ptr: int = 4096):
            self._t = t
            self._ptr = ptr
            self.shape = t.shape
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.device = fake_dev
            self.is_cuda = True

        def contiguous(self):
            return self

        def is_contiguous(self) -> bool:
            return self._t.is_contiguous()

        def numel(self) -> int:
            return self._t.numel()

        def element_size(self) -> int:
            return self._t.element_size()

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self, dim: int | None = None):
            return self._t.stride() if dim is None else self._t.stride(dim)

        def to(self, dtype):
            if dtype == self.dtype:
                return self
            return _FakeCudaTensor(self._t.to(dtype), ptr=self._ptr)

        def clone(self):
            return _FakeCudaTensor(self._t.clone(), ptr=self._ptr)

        def __getitem__(self, idx):
            sub = self._t[idx]
            return _FakeCudaTensor(sub, ptr=self._ptr + sub.storage_offset() * sub.element_size())

    def _fake_zeros(shape, *, dtype=torch.float32, device=None):
        return _FakeCudaTensor(orig_zeros(shape, dtype=dtype), ptr=4096)

    def _fake_empty(shape, *, dtype=torch.float32, device=None):
        return _FakeCudaTensor(orig_empty(shape, dtype=dtype), ptr=8192)

    def _fake_tensor(data, *, dtype=None, device=None):
        return _FakeCudaTensor(orig_tensor(data, dtype=dtype), ptr=16384)

    def _fake_cat(tensors, dim=0):
        raw = [t._t if isinstance(t, _FakeCudaTensor) else t for t in tensors]
        return _FakeCudaTensor(orig_cat(raw, dim=dim), ptr=32768)

    def _fake_mm(a, b, *, out=None):
        at = a._t if isinstance(a, _FakeCudaTensor) else a
        bt = b._t if isinstance(b, _FakeCudaTensor) else b
        res = orig_mm(at, bt)
        return _FakeCudaTensor(res, ptr=4096)

    def _fake_bmm(a, b, *, out=None):
        at = a._t if isinstance(a, _FakeCudaTensor) else a
        bt = b._t if isinstance(b, _FakeCudaTensor) else b
        res = orig_bmm(at, bt)
        return _FakeCudaTensor(res, ptr=4096)

    def _fake_split(self_t, split_size_or_sections, dim=0):
        parts = self_t._t.split(split_size_or_sections, dim=dim)
        return tuple(_FakeCudaTensor(p, ptr=self_t._ptr) for p in parts)

    _FakeCudaTensor.split = _fake_split  # type: ignore[attr-defined]
    _FakeCudaTensor.t = lambda self: _FakeCudaTensor(self._t.t(), ptr=self._ptr)  # type: ignore[attr-defined]
    _FakeCudaTensor.transpose = lambda self, d0, d1: _FakeCudaTensor(self._t.transpose(d0, d1), ptr=self._ptr)  # type: ignore[attr-defined]
    _FakeCudaTensor.reshape = lambda self, *s: _FakeCudaTensor(self._t.reshape(*s), ptr=self._ptr)  # type: ignore[attr-defined]
    _FakeCudaTensor.unflatten = lambda self, d, s: _FakeCudaTensor(self._t.unflatten(d, s), ptr=self._ptr)  # type: ignore[attr-defined]
    _FakeCudaTensor.addmm_ = lambda self, m1, m2, *, beta=1.0, alpha=1.0: self  # type: ignore[attr-defined]
    _FakeCudaTensor.baddbmm_ = lambda self, m1, m2, *, beta=1.0, alpha=1.0: self  # type: ignore[attr-defined]
    _FakeCudaTensor.add_ = lambda self, other, *, alpha=1.0: self  # type: ignore[attr-defined]
    _FakeCudaTensor.mul_ = lambda self, other: self  # type: ignore[attr-defined]
    _FakeCudaTensor.__mul__ = lambda self, other: _FakeCudaTensor(self._t * other, ptr=self._ptr)  # type: ignore[attr-defined]
    _FakeCudaTensor.copy_ = lambda self, other: self  # type: ignore[attr-defined]

    saved_sigs = set(lora_triton._warmed_lora_triton_sigs)
    saved_meta = dict(lora_triton._packed_bwd_tile_meta_cache)
    lora_triton._warmed_lora_triton_sigs.clear()
    lora_triton._packed_bwd_tile_meta_cache.clear()
    try:
        monkeypatch.setattr(lora_triton, "_HAS_TRITON", True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch, "zeros", _fake_zeros)
        monkeypatch.setattr(torch, "empty", _fake_empty)
        monkeypatch.setattr(torch, "tensor", _fake_tensor)
        monkeypatch.setattr(torch, "cat", _fake_cat)
        monkeypatch.setattr(torch, "mm", _fake_mm)
        monkeypatch.setattr(torch, "bmm", _fake_bmm)
        monkeypatch.setattr(lora_triton, "_lora_bwd_dy_dh_db_single_kernel", _FakeKernel(dy_single_calls), raising=False)
        monkeypatch.setattr(lora_triton, "_lora_bwd_dy_dh_db_packed_kernel", _FakeKernel(dy_packed_calls), raising=False)
        monkeypatch.setattr(lora_triton, "_reduce_dh_db_fused_kernel", _FakeKernel(reduce_dy_calls), raising=False)
        monkeypatch.setattr(lora_triton, "_lora_bwd_da_dx_kernel", _FakeKernel(da_dx_calls), raising=False)
        monkeypatch.setattr(lora_triton, "_reduce_splits_2d_kernel", _FakeKernel(reduce_2d_calls), raising=False)
        monkeypatch.setattr(lora_triton, "_pack_cast_2d_kernel", _FakeKernel([]), raising=False)
        monkeypatch.setattr(lora_triton, "_philox_dropout_multi_fwd_kernel", _FakeKernel([]), raising=False)
        monkeypatch.setattr(lora_triton, "_philox_dropout_bwd_dx_fused_gemm_kernel", _FakeKernel([]), raising=False)
        monkeypatch.setattr(lora_triton, "_get_lora_dropout_seed_counter", lambda dev: _fake_tensor([1], dtype=torch.int32))

        dev = fake_dev
        with env_pinned("HALO_QWEN3_FUSED_LORA_DROPOUT", "1"), env_pinned("HALO_QWEN3_LORAFUSION_BWD", "1"):
            # 1. Qwen3-4B QKV geometry (in_features=2560, out_splits=(4096, 1024, 1024), rank=64, dropout=False).
            dy_spec_64, da_variants_64 = lora_triton._reachable_lorafusion_bwd_specs(
                2560, (4096, 1024, 1024), 64, use_dropout=False
            )
            expected_dy_splits = set(dy_spec_64[5])
            expected_da_specs = {(bk, rc, rp, sm) for bk, rc, rp, sm in da_variants_64}
            assert {bk for bk, _, _, _ in expected_da_specs} == {64, 128}
            assert 1 in expected_dy_splits and any(sm > 1 for sm in expected_dy_splits)

            assert lora_triton.warm_fused_lora_triton_kernels(
                device=dev,
                base_dtype=torch.bfloat16,
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.float32,
                rank=64,
                n_branches=3,
                in_features=2560,
                out_splits=(4096, 1024, 1024),
                has_b_biases=(False, False, False),
                use_dropout=False,
            )

            warmed_dy_splits = {c["grid"][0] for c in dy_packed_calls}
            assert expected_dy_splits.issubset(warmed_dy_splits), (
                f"Missing wide-dY SPLIT_M warmup: expected {expected_dy_splits}, got {warmed_dy_splits}"
            )
            # Intermediate M=1920 produces split_m=12 for QKV (total_g=24, BLOCK_M=32); verify it is warmed at load time.
            assert dy_spec_64[6] == 32
            assert all(c["kwargs"]["BLOCK_M"] == 32 for c in dy_packed_calls)
            sm_1920, _ = lora_triton._choose_split_m(
                1920, dy_spec_64[6], 24, target_ctas=288, max_splits=24
            )
            assert sm_1920 == 12 and sm_1920 in warmed_dy_splits
            warmed_da_specs = {
                (c["kwargs"]["BLOCK_K"], c["args"][9], c["kwargs"]["R_PAD"], c["grid"][0]) for c in da_dx_calls
            }
            assert expected_da_specs.issubset(warmed_da_specs), (
                f"Missing (BLOCK_K, rank, R_PAD, SPLIT_M) warmup: expected {expected_da_specs}, got {warmed_da_specs}"
            )
            warmed_reduce_splits = {c["args"][4] for c in reduce_2d_calls}
            expected_reduce_splits = {sm for _, _, _, sm in expected_da_specs if sm > 1}
            assert expected_reduce_splits.issubset(warmed_reduce_splits)
            assert all(c["kwargs"]["BLOCK_C"] == 32 for c in reduce_2d_calls)

            # 2. Identical layer geometry hits cache in O(1) with zero extra launches.
            n_dy_before, n_da_before = len(dy_packed_calls), len(da_dx_calls)
            assert lora_triton.warm_fused_lora_triton_kernels(
                device=dev,
                base_dtype=torch.bfloat16,
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.float32,
                rank=64,
                n_branches=3,
                in_features=2560,
                out_splits=(4096, 1024, 1024),
                has_b_biases=(False, False, False),
                use_dropout=False,
            )
            assert len(dy_packed_calls) == n_dy_before and len(da_dx_calls) == n_da_before

            # 3. Different rank (16 vs 64) must NOT collide with rank=64 cache entry and must warm rank=16 variants!
            assert lora_triton.warm_fused_lora_triton_kernels(
                device=dev,
                base_dtype=torch.bfloat16,
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.float32,
                rank=16,
                n_branches=3,
                in_features=2560,
                out_splits=(4096, 1024, 1024),
                has_b_biases=(False, False, False),
                use_dropout=False,
            )
            assert len(dy_packed_calls) > n_dy_before
            assert any(c["kwargs"]["R_PAD"] == 16 and c["kwargs"]["BLOCK_M"] == 64 for c in dy_packed_calls[n_dy_before:])
            assert any(c["args"][9] == 48 and c["kwargs"]["BLOCK_K"] == 128 for c in da_dx_calls[n_da_before:])

            # 4. Different in_features (down_proj K=9728 vs o_proj K=2560) changes reachable SPLIT_M and warms both!
            n_single_before = len(dy_single_calls)
            assert lora_triton.warm_fused_lora_triton_kernels(
                device=dev,
                base_dtype=torch.bfloat16,
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.float32,
                rank=64,
                n_branches=1,
                in_features=2560,
                out_splits=(2560,),
                has_b_biases=(False,),
                use_dropout=False,
            )
            n_da_after_2560 = len(da_dx_calls)
            assert lora_triton.warm_fused_lora_triton_kernels(
                device=dev,
                base_dtype=torch.bfloat16,
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.float32,
                rank=64,
                n_branches=1,
                in_features=9728,
                out_splits=(2560,),
                has_b_biases=(False,),
                use_dropout=False,
            )
            assert len(dy_single_calls) > n_single_before
            assert len(da_dx_calls) > n_da_after_2560
            # in_features=9728 with BLOCK_K=128 gives n_k_blocks=76 -> SPLIT_M=4 (distinct from K=2560's SPLIT_M=8).
            assert any(
                c["kwargs"]["BLOCK_K"] == 128 and c["grid"][0] == 4 for c in da_dx_calls[n_da_after_2560:]
            )

            # 5. use_dropout=True must not collide with use_dropout=False and must warm wide-dY SPLIT_M variants.
            n_dy_before_drop = len(dy_packed_calls)
            n_red_before_drop = len(reduce_dy_calls)
            assert lora_triton.warm_fused_lora_triton_kernels(
                device=dev,
                base_dtype=torch.bfloat16,
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.float32,
                rank=64,
                n_branches=3,
                in_features=2560,
                out_splits=(4096, 1024, 1024),
                has_b_biases=(False, False, False),
                use_dropout=True,
            )
            drop_dy_splits = {c["grid"][0] for c in dy_packed_calls[n_dy_before_drop:]}
            assert expected_dy_splits.issubset(drop_dy_splits)
            assert any(c["kwargs"]["RETURN_BATCHED_DH"] is True for c in reduce_dy_calls[n_red_before_drop:])

            # 6. Single-branch width=192, rank=64 must preserve BOTH G_N=2 and DIRECT_DH=True during warmup.
            n_single_before_192 = len(dy_single_calls)
            assert lora_triton.warm_fused_lora_triton_kernels(
                device=dev,
                base_dtype=torch.bfloat16,
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.float32,
                rank=64,
                n_branches=1,
                in_features=2560,
                out_splits=(192,),
                has_b_biases=(False,),
                use_dropout=False,
            )
            calls_192 = dy_single_calls[n_single_before_192:]
            assert calls_192
            assert all(
                c["kwargs"]["G_N"] == 2
                and c["kwargs"]["DIRECT_DH"] is True
                and c["kwargs"]["BLOCK_M"] == 32
                and c["kwargs"]["num_stages"] == 1
                for c in calls_192
            )

            # 7. Equal-width gate_up=(9728, 9728), rank=64 warms both BLOCK_M=32 fused B2 and batched cuBLAS fallback.
            n_dy_before_gu = len(dy_packed_calls)
            bmm_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

            def _tracking_bmm(a, b, *, out=None):
                bmm_calls.append((tuple(a.shape), tuple(b.shape)))
                return _fake_bmm(a, b, out=out)

            monkeypatch.setattr(torch, "bmm", _tracking_bmm)
            assert lora_triton.warm_fused_lora_triton_kernels(
                device=dev,
                base_dtype=torch.bfloat16,
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.float32,
                rank=64,
                n_branches=2,
                in_features=2560,
                out_splits=(9728, 9728),
                has_b_biases=(False, False),
                use_dropout=True,
            )
            calls_gu = dy_packed_calls[n_dy_before_gu:]
            assert calls_gu and all(c["kwargs"]["BLOCK_M"] == 32 and c["kwargs"]["G_N"] == 2 for c in calls_gu)
            # Both dH ([2, M, W] @ [2, W, R]) and dB ([2, W, M] @ [2, M, R]) batched cuBLAS fallbacks are pre-warmed.
            assert any(lhs[0] == 2 and lhs[1] == 128 and rhs[2] == 64 for lhs, rhs in bmm_calls)
            assert any(lhs[0] == 2 and lhs[2] == 128 and rhs[2] == 64 for lhs, rhs in bmm_calls)
    finally:
        lora_triton._warmed_lora_triton_sigs.clear()
        lora_triton._warmed_lora_triton_sigs.update(saved_sigs)
        lora_triton._packed_bwd_tile_meta_cache.clear()
        lora_triton._packed_bwd_tile_meta_cache.update(saved_meta)


def test_reachable_lorafusion_bwd_specs_covers_every_m_1_to_32768():
    """Every row count M in 1..32768 (including intermediate values such as M=1920) must produce a wide-dY SPLIT_M
    and dropout-free dA/dX (BLOCK_K, r_chunk, R_PAD, SPLIT_M) specialization contained in the load-time warmed set."""
    geometries = (
        (2560, (4096, 1024, 1024), 64),  # Qwen3-4B QKV
        (2560, (4096, 1024, 1024), 16),  # QKV low-rank
        (2560, (9728, 9728), 64),        # Gate/Up
        (4096, (2560,), 64),             # O_proj
        (9728, (2560,), 64),             # Down_proj
        (2560, (128,), 32),              # Single-group DIRECT_DH
    )
    block_m = lora_triton._LORAFUSION_BLOCK_M
    for in_features, out_splits, rank in geometries:
        dy_spec, da_variants = lora_triton._reachable_lorafusion_bwd_specs(
            in_features, out_splits, rank, use_dropout=False
        )
        warmed_dy_splits = set(dy_spec[5])
        warmed_da_specs = set(da_variants)

        r_single = min(max(rank, 1), lora_triton._LORAFUSION_MAX_RANK)
        r_pad_dy = max(16, lora_triton._next_power_of_2(r_single))
        g_n_dy, group_n = lora_triton._resolve_dy_group_n(r_pad_dy, out_splits)
        dy_block_m = lora_triton._resolve_dy_block_m(r_pad_dy, g_n_dy)
        assert dy_spec[6] == dy_block_m
        total_g = sum(math.ceil(w / group_n) for w in out_splits)
        n_branches = len(out_splits)
        target_dy = 256 if n_branches == 1 else 288
        max_splits_dy = 32 if n_branches == 1 else 24

        r_tot = n_branches * rank
        chunk_ranks = tuple(
            sorted(
                {
                    min(lora_triton._LORAFUSION_MAX_RANK, r_tot - r0)
                    for r0 in range(0, r_tot, lora_triton._LORAFUSION_MAX_RANK)
                }
            )
        )

        # Sweep every single integer M from 1..32768 (including M=1920).
        observed_dy_splits: set[int] = set()
        observed_da_specs: set[tuple[int, int, int, int]] = set()
        for m in range(1, 32769):
            sm_dy, _ = lora_triton._choose_split_m(
                m, dy_block_m, total_g, target_ctas=target_dy, max_splits=max_splits_dy
            )
            observed_dy_splits.add(sm_dy)

            block_k = 128 if m >= 2048 else 64
            n_k_blocks = math.ceil(in_features / block_k)
            for r_chunk in chunk_ranks:
                r_pad = max(16, lora_triton._next_power_of_2(r_chunk))
                max_splits_da = 12 if r_pad <= 32 else 8
                sm_da, _ = lora_triton._choose_split_m(
                    m, block_m, n_k_blocks, target_ctas=288, max_splits=max_splits_da
                )
                observed_da_specs.add((block_k, r_chunk, r_pad, sm_da))

        missing_dy = observed_dy_splits - warmed_dy_splits
        missing_da = observed_da_specs - warmed_da_specs
        assert not missing_dy, (
            f"Unwarmed wide-dY SPLIT_M for K={in_features}, splits={out_splits}, r={rank}: {missing_dy}"
        )
        assert not missing_da, (
            f"Unwarmed dA/dX specs for K={in_features}, splits={out_splits}, r={rank}: {missing_da}"
        )

    # Confirm reduction loop bounds remain runtime (non-constexpr) and excluded from Triton integer specialization.
    src = pathlib.Path(lora_triton.__file__).read_text()
    tree = ast.parse(src)
    checked = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_reduce_dh_db_fused_kernel",
            "_reduce_splits_2d_kernel",
        ):
            constexprs = {
                a.arg for a in node.args.args if a.annotation is not None and "constexpr" in ast.unparse(a.annotation)
            }
            dns: set[str] = set()
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize":
                            dns.update(ast.literal_eval(kw.value))
            checked[node.name] = (constexprs, dns)
    assert "SPLIT_M" not in checked["_reduce_dh_db_fused_kernel"][0]
    assert "SPLIT_M" in checked["_reduce_dh_db_fused_kernel"][1]
    assert "SPLITS" not in checked["_reduce_splits_2d_kernel"][0]
    assert "SPLITS" in checked["_reduce_splits_2d_kernel"][1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
