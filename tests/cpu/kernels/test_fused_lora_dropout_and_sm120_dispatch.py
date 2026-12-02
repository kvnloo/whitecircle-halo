"""CPU parity, gradient, packed-doc safety, and CUDA-gated tests for fused Philox-dropout LoRA kernels,
fused NVFP4 per-tensor amax scaling, and SM120 cuDNN SDPA priority dispatch."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.nn.attention import SDPBackend
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import (
    env_pinned,
    qwen3_fused_lora_dropout_enabled,
    sm120_cudnn_sdpa_enabled,
    sm120_fused_nvfp4_amax_enabled,
)
from halo.kernels import fused_lora, lora_triton, sm120_dense_lowp
from halo.kernels.fused_lora import (
    _FusedGroupedLoraLinearFunction,
    extract_vanilla_lora_parts_with_dropout,
    fused_lora_linear,
)
from halo.kernels.fused_transformer import fused_packed_swiglu_down_proj, fused_swiglu_down_proj
from halo.kernels.lora_triton import (
    _cpu_philox_mask,
    lora_dropout_checkpoint_rng_context,
    resolve_lora_dropout_seed,
)
from halo.kernels.sm120_dense_lowp import compute_nvfp4_per_tensor_scale
from halo.models.families import qwen3 as qwen3_mod
from halo.models.families.qwen3 import _should_prioritize_sm120_cudnn_sdpa, apply_qwen3_patches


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
        env_pinned("HALO_SM120_FUSED_NVFP4_AMAX", ""),
        env_pinned("HALO_SM120_CUDNN_SDPA", ""),
    ):
        assert qwen3_fused_lora_dropout_enabled() is True
        assert sm120_fused_nvfp4_amax_enabled() is True
        assert sm120_cudnn_sdpa_enabled() is True

    with (
        env_pinned("HALO_QWEN3_FUSED_LORA_DROPOUT", "0"),
        env_pinned("HALO_SM120_FUSED_NVFP4_AMAX", "0"),
        env_pinned("HALO_SM120_CUDNN_SDPA", "0"),
    ):
        assert qwen3_fused_lora_dropout_enabled() is False
        assert sm120_fused_nvfp4_amax_enabled() is False
        assert sm120_cudnn_sdpa_enabled() is False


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


# ---------------------------------------------------------------------------
# SM120 cuDNN SDPA priority dispatch & packed-doc safety
# ---------------------------------------------------------------------------


def test_sm120_cudnn_sdpa_priority_predicate_and_packed_doc_safety(monkeypatch):
    class _FakeCudaTensor:
        def __init__(self, shape=(1, 32, 1024, 128), dtype=torch.bfloat16, is_cuda=True):
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = is_cuda

    attn = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="sdpa"),
        head_dim=128,
        sliding_window=None,
    )
    q = _FakeCudaTensor()

    monkeypatch.setattr(qwen3_mod, "is_workstation_blackwell_gpu", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: True)
    monkeypatch.setattr(qwen3_mod, "flash_attention_deterministic", lambda: False)

    # Default on for SM120 single-document causal SDPA.
    assert _should_prioritize_sm120_cudnn_sdpa(attn, q, None, {}) is True

    # Env toggle disables cleanly.
    with env_pinned("HALO_SM120_CUDNN_SDPA", "0"):
        assert _should_prioritize_sm120_cudnn_sdpa(attn, q, None, {}) is False

    # Packed-document 4D attention mask or varlen cu_seq_lens must NOT override priority.
    assert _should_prioritize_sm120_cudnn_sdpa(attn, q, torch.ones((1, 1, 16, 16)), {}) is False
    assert _should_prioritize_sm120_cudnn_sdpa(attn, q, None, {"cu_seq_lens_q": torch.tensor([0, 8, 16])}) is False
    assert _should_prioritize_sm120_cudnn_sdpa(attn, q, None, {"cu_seq_lens_k": torch.tensor([0, 8, 16])}) is False

    # Non-SDPA, wide head_dim, sliding window, fp32, decode seq=1, non-SM120, disabled cuDNN, or deterministic refuse.
    attn_fa2 = copy.deepcopy(attn)
    attn_fa2.config._attn_implementation = "flash_attention_2"
    assert _should_prioritize_sm120_cudnn_sdpa(attn_fa2, q, None, {}) is False
    assert _should_prioritize_sm120_cudnn_sdpa(SimpleNamespace(**{**vars(attn), "head_dim": 256}), q, None, {}) is False
    assert (
        _should_prioritize_sm120_cudnn_sdpa(SimpleNamespace(**{**vars(attn), "sliding_window": 1024}), q, None, {})
        is False
    )
    assert _should_prioritize_sm120_cudnn_sdpa(attn, _FakeCudaTensor(dtype=torch.float32), None, {}) is False
    assert _should_prioritize_sm120_cudnn_sdpa(attn, _FakeCudaTensor(shape=(1, 32, 1, 128)), None, {}) is False
    assert _should_prioritize_sm120_cudnn_sdpa(attn, _FakeCudaTensor(is_cuda=False), None, {}) is False

    monkeypatch.setattr(qwen3_mod, "is_workstation_blackwell_gpu", lambda: False)
    assert _should_prioritize_sm120_cudnn_sdpa(attn, q, None, {}) is False
    monkeypatch.setattr(qwen3_mod, "is_workstation_blackwell_gpu", lambda: True)

    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)
    assert _should_prioritize_sm120_cudnn_sdpa(attn, q, None, {}) is False
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: True)

    monkeypatch.setattr(qwen3_mod, "flash_attention_deterministic", lambda: True)
    assert _should_prioritize_sm120_cudnn_sdpa(attn, q, None, {}) is False


def test_qwen3_attention_applies_and_restores_cudnn_sdpa_priority(monkeypatch):
    apply_qwen3_patches()
    model = _tiny_qwen3(seed=19)
    attn = model.model.layers[0].self_attn
    seen_orders: list[list[int]] = []

    orig_iface = qwen3_mod.ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)

    def spy_sdpa(module, q, k, v, attention_mask, **kwargs):
        seen_orders.append(list(torch._C._get_sdp_priority_order()))
        return orig_iface(module, q, k, v, attention_mask, **kwargs)

    monkeypatch.setattr(qwen3_mod, "_should_prioritize_sm120_cudnn_sdpa", lambda *a, **kw: True)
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
    assert seen_orders[0][0] == int(SDPBackend.CUDNN_ATTENTION)
    assert order_after == order_before


# ---------------------------------------------------------------------------
# Live CUDA Triton & Static CUDA Graph verification (skipped on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Triton kernel verification")
@pytest.mark.parametrize("n_branches", [1, 2, 3])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
def test_cuda_triton_fused_lora_and_graph_replay(n_branches, dropout_p):
    device = torch.device("cuda")
    m_rows, k_dim, rank = 128, 256, 64
    out_splits = tuple(128 * (i + 1) for i in range(n_branches))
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
