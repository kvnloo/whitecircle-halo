#!/usr/bin/env python
"""CPU and CUDA-gated tests for fused backward residual addition in Muse Glimmer centered RMSNorm and packed frozen
BF16 ``k_proj + v_proj`` base GEMMs with independent LoRA branches."""

from __future__ import annotations

import copy
import gc
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_model, save_model
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

from halo import env as halo_env
from halo.env import env_pinned
from halo.kernels import fused_lora, sm120_dense_lowp
from halo.kernels import muse_glimmer as muse_mod
from halo.kernels.coat_actcomp import COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE, coat_actcomp_context
from halo.kernels.lora_dropout import reset_lora_dropout_seed_counter
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.models.peft_adapters import patch_peft_lora_linear

try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
except Exception:  # pragma: no cover - optional on CPU-only hosts without Triton
    triton = None
    GPUTarget = None
    ASTSource = None


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    if actual.dtype in (torch.bfloat16, torch.float16):
        assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)), label
    elif actual.dtype == torch.float32:
        assert torch.equal(actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)), label
    else:
        assert torch.equal(actual, expected), label


def _tiny_decoder_layer(*, width: int = 256, with_lora: bool = True, dropout_p: float = 0.0) -> nn.Module:
    cfg = MuseGlimmerTextConfig(
        vocab_size=512,
        hidden_size=width,
        intermediate_size=width * 2,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["sliding_attention"],
        layer_rope_theta=[10000.0],
        sliding_window=32,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-6,
        qk_norm_eps=1e-6,
    )
    cfg._attn_implementation = "eager"
    layer = MuseGlimmerTextDecoderLayer(cfg, layer_idx=0).to(torch.bfloat16)
    if with_lora:
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=dropout_p,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        layer = get_peft_model(layer, lora_cfg).base_model.model
        patch_peft_lora_linear()
    return layer.train()


class _TinyKVContainer(nn.Module):
    def __init__(
        self,
        hidden: int = 256,
        dk: int = 64,
        dv: int = 64,
        *,
        dtype: torch.dtype = torch.bfloat16,
        bias: bool = False,
        lora_k: bool = True,
        lora_v: bool = True,
        dropout_p: float = 0.0,
        rank: int = 8,
    ):
        super().__init__()
        self.k_proj = nn.Linear(hidden, dk, bias=bias, dtype=dtype)
        self.v_proj = nn.Linear(hidden, dv, bias=bias, dtype=dtype)
        self.k_proj.weight.requires_grad_(False)
        self.v_proj.weight.requires_grad_(False)
        if bias:
            self.k_proj.bias.requires_grad_(False)
            self.v_proj.bias.requires_grad_(False)
        targets = []
        if lora_k:
            targets.append("k_proj")
        if lora_v:
            targets.append("v_proj")
        if targets:
            lora_cfg = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=dropout_p, target_modules=targets)
            wrapped = get_peft_model(self, lora_cfg).base_model.model
            self.k_proj = wrapped.k_proj
            self.v_proj = wrapped.v_proj
            for mod in (self.k_proj, self.v_proj):
                if hasattr(mod, "lora_B"):
                    nn.init.normal_(mod.lora_B["default"].weight, std=0.05)
            patch_peft_lora_linear()


class _FakeCudaTensor:
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16, dev_idx: int = 0):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type="cuda", index=dev_idx)
        self.is_cuda = True

    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n

    def contiguous(self):
        return self

    def to(self, dtype: torch.dtype):
        return _FakeCudaTensor(self.shape, dtype, self.device.index)


class _KernelLaunchRecorder:
    def __init__(self, name: str, log: list[tuple[str, tuple[int, ...], dict]]):
        self._name = name
        self._log = log

    def __getitem__(self, grid):
        def _call(*_args, **kwargs):
            self._log.append((self._name, tuple(grid), dict(kwargs)))

        return _call


def test_env_knobs_default_on_and_toggle(monkeypatch):
    monkeypatch.delenv("HALO_MUSE_BWD_RESIDUAL_ADD_NORM", raising=False)
    monkeypatch.delenv("HALO_MUSE_PACK_KV_BASE", raising=False)
    assert halo_env.muse_bwd_residual_add_norm_enabled() is True
    assert halo_env.muse_pack_kv_base_enabled() is True
    with env_pinned("HALO_MUSE_BWD_RESIDUAL_ADD_NORM", "0"), env_pinned("HALO_MUSE_PACK_KV_BASE", "0"):
        assert halo_env.muse_bwd_residual_add_norm_enabled() is False
        assert halo_env.muse_pack_kv_base_enabled() is False


def test_centered_norm_bwd_launcher_dispatches_has_grad_residual(monkeypatch):
    launches: list[tuple[str, tuple[int, ...], dict]] = []
    for kname in (
        "_centered_norm_bwd_1pass_kernel",
        "_centered_norm_bwd_amax_1pass_kernel",
        "_centered_norm_bwd_coat_fp8_1pass_kernel",
        "_centered_norm_bwd_coat_fp8_amax_1pass_kernel",
    ):
        monkeypatch.setattr(muse_mod, kname, _KernelLaunchRecorder(kname, launches))
    monkeypatch.setattr(torch, "empty_like", lambda t: _FakeCudaTensor(t.shape, t.dtype, t.device.index))
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, device=None, dtype=torch.float32: _FakeCudaTensor(
            (shape,) if isinstance(shape, int) else shape, dtype, getattr(device, "index", 0)
        ),
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=torch.int32, device=None: _FakeCudaTensor(
            (shape,) if isinstance(shape, int) else shape, dtype, getattr(device, "index", 0)
        ),
    )
    monkeypatch.setattr(muse_mod, "attach_nvfp4_amax_bits", lambda _t, _b: None)
    monkeypatch.delenv("HALO_MUSE_1PASS_NORM", raising=False)
    monkeypatch.delenv("HALO_MUSE_PERSISTENT_BWD_AMAX", raising=False)

    grad = _FakeCudaTensor((512, 6656), torch.bfloat16)
    grad_res = _FakeCudaTensor((512, 6656), torch.bfloat16)
    weight = _FakeCudaTensor((6656,), torch.bfloat16)
    rstd = _FakeCudaTensor((512,), torch.float32)
    q_x = _FakeCudaTensor((512 * 208, 32), torch.float8_e4m3fn)
    s_x = _FakeCudaTensor((512 * 208,), torch.float32)

    muse_mod._launch_centered_norm_backward(grad, grad, weight, rstd, False, grad_residual=None)
    muse_mod._launch_centered_norm_backward(grad, grad, weight, rstd, False, grad_residual=grad_res)
    muse_mod._launch_centered_norm_backward(grad, grad, weight, rstd, False, emit_amax=True, grad_residual=grad_res)
    muse_mod._launch_centered_norm_backward_coat_fp8(
        grad, q_x, s_x, (512, 6656), 32, weight, rstd, False, grad_residual=None
    )
    muse_mod._launch_centered_norm_backward_coat_fp8(
        grad, q_x, s_x, (512, 6656), 32, weight, rstd, False, grad_residual=grad_res
    )
    muse_mod._launch_centered_norm_backward_coat_fp8(
        grad, q_x, s_x, (512, 6656), 32, weight, rstd, False, emit_amax=True, grad_residual=grad_res
    )

    assert [(n, g, kw.get("HAS_GRAD_RESIDUAL")) for n, g, kw in launches] == [
        ("_centered_norm_bwd_1pass_kernel", (512,), False),
        ("_centered_norm_bwd_1pass_kernel", (512,), True),
        ("_centered_norm_bwd_amax_1pass_kernel", (512,), True),
        ("_centered_norm_bwd_coat_fp8_1pass_kernel", (512,), False),
        ("_centered_norm_bwd_coat_fp8_1pass_kernel", (512,), True),
        ("_centered_norm_bwd_coat_fp8_amax_1pass_kernel", (512,), True),
    ]


@pytest.mark.parametrize("use_coat", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_centered_rms_norm_with_residual_parity_and_edge_cases(use_coat: bool, dtype: torch.dtype):
    if use_coat and dtype != torch.bfloat16:
        pytest.skip("COAT FP8 activation compression applies to BF16 tensors")
    torch.manual_seed(11)
    x_init = torch.randn(3, 5, 128, dtype=dtype)
    w_init = torch.randn(128, dtype=dtype)
    g_y = torch.randn(3, 5, 128, dtype=dtype)
    g_res = torch.randn(3, 128, 5, dtype=dtype).transpose(1, 2)  # non-contiguous grad_residual
    assert not g_res.is_contiguous()

    def _run_pair(*, with_res: bool, with_y: bool, ckpt_mode: str | None = None):
        x_ref = x_init.clone().requires_grad_(True)
        w_ref = w_init.clone().requires_grad_(True)
        x_fused = x_init.clone().requires_grad_(True)
        w_fused = w_init.clone().requires_grad_(True)

        def _ref_fn(x, w):
            y = muse_mod.centered_rms_norm(x, w, 1e-6)
            return y, x

        def _fused_fn(x, w):
            return muse_mod.centered_rms_norm_with_residual(x, w, 1e-6)

        with coat_actcomp_context(None, enabled=use_coat, group_size=32, min_numel=1, min_last_dim=16):
            if ckpt_mode is None:
                y_ref, r_ref = _ref_fn(x_ref, w_ref)
                y_fused, r_fused = _fused_fn(x_fused, w_fused)
            else:
                reentrant = ckpt_mode == "reentrant"
                y_ref, r_ref = checkpoint(_ref_fn, x_ref, w_ref, use_reentrant=reentrant)
                y_fused, r_fused = checkpoint(_fused_fn, x_fused, w_fused, use_reentrant=reentrant)

            if with_y and with_res:
                torch.autograd.backward((y_ref, r_ref), (g_y, g_res))
                torch.autograd.backward((y_fused, r_fused), (g_y, g_res))
            elif with_y:
                y_ref.backward(g_y)
                y_fused.backward(g_y)
            else:
                r_ref.backward(g_res)
                r_fused.backward(g_res)

        _assert_bits_equal(y_fused.detach(), y_ref.detach(), "forward y")
        _assert_bits_equal(r_fused.detach(), r_ref.detach(), "forward residual view")
        _assert_bits_equal(x_fused.grad, x_ref.grad, "backward dx")
        if with_y:
            _assert_bits_equal(w_fused.grad, w_ref.grad, "backward dweight")
        else:
            assert w_fused.grad is None

    _run_pair(with_res=True, with_y=True, ckpt_mode=None)
    _run_pair(with_res=False, with_y=True, ckpt_mode=None)
    _run_pair(with_res=True, with_y=False, ckpt_mode=None)
    _run_pair(with_res=True, with_y=True, ckpt_mode="non_reentrant")
    _run_pair(with_res=True, with_y=True, ckpt_mode="reentrant")


def test_centered_rms_norm_with_residual_removes_autograd_fanout_add_and_zero_copy():
    torch.manual_seed(19)
    x = torch.randn(2, 4, 128, dtype=torch.bfloat16, requires_grad=True)
    w_pre = torch.randn(128, dtype=torch.bfloat16)
    w_post = torch.randn(128, dtype=torch.bfloat16)

    y_pre, res_view = muse_mod.centered_rms_norm_with_residual(x, w_pre, 1e-6)
    assert res_view.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    out = muse_mod.centered_rms_norm(y_pre * 2.0, w_post, 1e-6, residual=res_view)

    visited = set()
    stack = [out.grad_fn]
    node_names = []
    while stack:
        fn = stack.pop()
        if fn is None or fn in visited:
            continue
        visited.add(fn)
        node_names.append(type(fn).__name__)
        for nxt, _ in fn.next_functions:
            stack.append(nxt)
    assert "AddBackward0" not in node_names
    assert "_CenteredRMSNormWithResidualBackward" in node_names


@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("bias", [False, True])
def test_packed_kv_linear_parity_and_independent_lora_grads(dropout_p: float, bias: bool):
    torch.manual_seed(23)
    ref = _TinyKVContainer(hidden=256, dk=64, dv=64, dtype=torch.bfloat16, bias=bias, dropout_p=dropout_p)
    packed = copy.deepcopy(ref)

    x_init = torch.randn(2, 7, 256, dtype=torch.bfloat16)
    gk = torch.randn(2, 7, 64, dtype=torch.bfloat16)
    gv = torch.randn(2, 7, 64, dtype=torch.bfloat16)

    # Reference separate k_proj + v_proj
    torch.manual_seed(777)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 777)
    x_ref = x_init.clone().requires_grad_(True)
    k_ref = ref.k_proj(x_ref)
    v_ref = ref.v_proj(x_ref)
    torch.autograd.backward((k_ref, v_ref), (gk, gv))

    # Packed k_proj + v_proj
    torch.manual_seed(777)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 777)
    x_p = x_init.clone().requires_grad_(True)
    res = fused_lora.packed_kv_linear(packed, packed.k_proj, packed.v_proj, x_p)
    assert res is not None
    k_p, v_p = res
    torch.autograd.backward((k_p, v_p), (gk, gv))

    # Forward & backward parity (single BF16 GEMM vs two BF16 GEMMs)
    torch.testing.assert_close(k_p.float(), k_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v_p.float(), v_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_p.grad.float(), x_ref.grad.float(), rtol=2e-2, atol=5e-2)
    for name in ("k_proj", "v_proj"):
        m_ref = getattr(ref, name)
        m_p = getattr(packed, name)
        for part in ("lora_A", "lora_B"):
            g_ref = getattr(m_ref, part)["default"].weight.grad.float()
            g_p = getattr(m_p, part)["default"].weight.grad.float()
            torch.testing.assert_close(g_p, g_ref, rtol=2e-2, atol=2e-2, msg=f"{name}.{part}")

    # Verify FP32 precision reaches <= 1e-5 max abs diff
    ref_f32 = _TinyKVContainer(hidden=256, dk=64, dv=64, dtype=torch.float32, bias=bias, dropout_p=dropout_p)
    packed_f32 = copy.deepcopy(ref_f32)
    x_f32_init = torch.randn(2, 5, 256, dtype=torch.float32)
    gk_f32 = torch.randn(2, 5, 64, dtype=torch.float32)
    gv_f32 = torch.randn(2, 5, 64, dtype=torch.float32)

    torch.manual_seed(99)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 1234)
    xr = x_f32_init.clone().requires_grad_(True)
    kr, vr = ref_f32.k_proj(xr), ref_f32.v_proj(xr)
    torch.autograd.backward((kr, vr), (gk_f32, gv_f32))

    torch.manual_seed(99)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 1234)
    xp = x_f32_init.clone().requires_grad_(True)
    out_p = fused_lora.packed_kv_linear(packed_f32, packed_f32.k_proj, packed_f32.v_proj, xp)
    assert out_p is not None
    kp, vp = out_p
    torch.autograd.backward((kp, vp), (gk_f32, gv_f32))

    assert (kp - kr).abs().max().item() <= 1e-5
    assert (vp - vr).abs().max().item() <= 1e-5
    assert (xp.grad - xr.grad).abs().max().item() <= 1e-5
    for name in ("k_proj", "v_proj"):
        m_ref = getattr(ref_f32, name)
        m_p = getattr(packed_f32, name)
        for part in ("lora_A", "lora_B"):
            g_ref = getattr(m_ref, part)["default"].weight.grad
            g_p = getattr(m_p, part)["default"].weight.grad
            assert (g_p - g_ref).abs().max().item() <= 1e-5, f"fp32 {name}.{part}"


def test_packed_kv_zero_extra_storage_state_dict_safetensors_and_peft(tmp_path: Path):
    torch.manual_seed(31)
    mod = _TinyKVContainer(hidden=128, dk=32, dv=64, dtype=torch.bfloat16, lora_k=True, lora_v=True)
    k_orig = mod.k_proj.base_layer.weight.detach().clone()
    v_orig = mod.v_proj.base_layer.weight.detach().clone()
    expected_bytes = (32 + 64) * 128 * 2

    packed = fused_lora.pack_frozen_kv_base_weights(mod, mod.k_proj, mod.v_proj)
    assert packed is not None
    w_kv, k_base, v_base = packed
    assert w_kv.shape == (96, 128)
    assert w_kv.untyped_storage().nbytes() == expected_bytes
    assert k_base.weight.untyped_storage().data_ptr() == w_kv.untyped_storage().data_ptr()
    assert v_base.weight.untyped_storage().data_ptr() == w_kv.untyped_storage().data_ptr()
    assert k_base.weight.storage_offset() == 0
    assert v_base.weight.storage_offset() == 32 * 128
    _assert_bits_equal(k_base.weight.detach(), k_orig, "packed k_base")
    _assert_bits_equal(v_base.weight.detach(), v_orig, "packed v_base")

    # state_dict and safetensors save/load succeed with standalone tensors
    sd = mod.state_dict()
    assert "_halo_packed_kv_weight" not in sd
    assert sd["k_proj.base_layer.weight"].untyped_storage().nbytes() == 32 * 128 * 2
    assert sd["v_proj.base_layer.weight"].untyped_storage().nbytes() == 64 * 128 * 2
    sf_path = tmp_path / "kv_packed.safetensors"
    save_model(mod, str(sf_path))

    mod_reloaded = _TinyKVContainer(hidden=128, dk=32, dv=64, dtype=torch.bfloat16, lora_k=True, lora_v=True)
    load_model(mod_reloaded, str(sf_path))
    _assert_bits_equal(mod_reloaded.k_proj.base_layer.weight.detach(), k_orig, "safetensors k")
    _assert_bits_equal(mod_reloaded.v_proj.base_layer.weight.detach(), v_orig, "safetensors v")

    # In-place load_state_dict preserves shared w_kv storage and updates values
    kv_ptr = w_kv.untyped_storage().data_ptr()
    new_sd = {k: v.clone() for k, v in sd.items()}
    new_sd["k_proj.base_layer.weight"] = k_orig + 0.5
    new_sd["v_proj.base_layer.weight"] = v_orig - 0.5
    mod.load_state_dict(new_sd)
    assert mod.k_proj.base_layer.weight.untyped_storage().data_ptr() == kv_ptr
    assert mod.v_proj.base_layer.weight.untyped_storage().data_ptr() == kv_ptr
    _assert_bits_equal(w_kv[:32], k_orig + 0.5, "in-place reload k")
    _assert_bits_equal(w_kv[32:], v_orig - 0.5, "in-place reload v")

    # PEFT merge_adapter / unmerge_adapter keeps w_kv synchronized
    x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    k_before, v_before = fused_lora.packed_kv_linear(mod, mod.k_proj, mod.v_proj, x)
    mod.k_proj.merge()
    mod.v_proj.merge()
    k_merged, v_merged = fused_lora.packed_kv_linear(mod, mod.k_proj, mod.v_proj, x)
    torch.testing.assert_close(k_merged.float(), k_before.float(), rtol=3e-2, atol=8e-2)
    torch.testing.assert_close(v_merged.float(), v_before.float(), rtol=3e-2, atol=8e-2)
    mod.k_proj.unmerge()
    mod.v_proj.unmerge()

    # assign=True replacement triggers clean automatic repack
    mod.load_state_dict(sd, assign=True)
    k_after, v_after = fused_lora.packed_kv_linear(mod, mod.k_proj, mod.v_proj, x)
    assert (
        mod.k_proj.base_layer.weight.untyped_storage().data_ptr()
        == mod.v_proj.base_layer.weight.untyped_storage().data_ptr()
    )
    assert k_after.shape == (2, 4, 32) and v_after.shape == (2, 4, 64)


def test_packed_kv_mixed_plain_partial_grads_and_guards(monkeypatch):
    torch.manual_seed(41)
    # Mixed: k_proj plain frozen Linear, v_proj LoRA
    mod = _TinyKVContainer(hidden=128, dk=32, dv=32, dtype=torch.float32, lora_k=False, lora_v=True)
    x_init = torch.randn(2, 3, 128, dtype=torch.float32)

    # Partial backward: only grad_k provided (grad_v is None)
    x1 = x_init.clone().requires_grad_(True)
    k1, _ = fused_lora.packed_kv_linear(mod, mod.k_proj, mod.v_proj, x1)
    k1.sum().backward()
    assert x1.grad is not None and mod.v_proj.lora_A["default"].weight.grad is None

    # Partial backward: only grad_v provided (grad_k is None)
    x2 = x_init.clone().requires_grad_(True)
    _, v2 = fused_lora.packed_kv_linear(mod, mod.k_proj, mod.v_proj, x2)
    v2.sum().backward()
    assert x2.grad is not None and mod.v_proj.lora_A["default"].weight.grad is not None

    # Guard: trainable base weight is skipped
    mod_train = _TinyKVContainer(hidden=128, dk=32, dv=32, dtype=torch.bfloat16, lora_k=False, lora_v=False)
    mod_train.k_proj.weight.requires_grad_(True)
    assert fused_lora.pack_frozen_kv_base_weights(mod_train, mod_train.k_proj, mod_train.v_proj) is None

    # Guard: SM120-offloaded weight is skipped
    mod_off = _TinyKVContainer(hidden=128, dk=32, dv=32, dtype=torch.bfloat16, lora_k=False, lora_v=False)
    monkeypatch.setattr(fused_lora, "is_offloaded_sm120_weight", lambda w: w is mod_off.k_proj.weight)
    assert fused_lora.pack_frozen_kv_base_weights(mod_off, mod_off.k_proj, mod_off.v_proj) is None

    # Guard: never mutate/free parameter storages mid-COAT context when unpacked
    mod_coat = _TinyKVContainer(hidden=128, dk=32, dv=32, dtype=torch.bfloat16, lora_k=False, lora_v=False)
    with coat_actcomp_context(mod_coat, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        assert fused_lora.pack_frozen_kv_base_weights(mod_coat, mod_coat.k_proj, mod_coat.v_proj) is None
    # Pre-packed weights remain active inside COAT context
    assert fused_lora.pack_frozen_kv_base_weights(mod_coat, mod_coat.k_proj, mod_coat.v_proj) is not None
    with coat_actcomp_context(mod_coat, enabled=True, group_size=32, min_numel=1, min_last_dim=16):
        assert fused_lora.pack_frozen_kv_base_weights(mod_coat, mod_coat.k_proj, mod_coat.v_proj) is not None


@pytest.mark.parametrize("use_ckpt", [False, True])
@pytest.mark.parametrize("use_coat", [False, True])
def test_muse_decoder_layer_full_parity_with_env_fallback(use_ckpt: bool, use_coat: bool):
    torch.manual_seed(53)
    base_layer = _tiny_decoder_layer(width=256, with_lora=True, dropout_p=0.05)
    for mod in base_layer.modules():
        if hasattr(mod, "lora_B"):
            nn.init.normal_(mod.lora_B["default"].weight, std=0.02)
    ref_layer = copy.deepcopy(base_layer)
    fused_layer = copy.deepcopy(base_layer)
    apply_muse_glimmer_pointwise(ref_layer)
    apply_muse_glimmer_pointwise(fused_layer)

    if use_ckpt:
        install_recompute_scopes(ref_layer)
        install_recompute_scopes(fused_layer)

    # Pre-pack frozen KV base weights before opening coat_actcomp_context (matching post-PEFT warmup)
    assert fused_lora.pack_model_frozen_kv_base_weights(fused_layer) == 1

    x_init = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    cos = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    sin = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    grad_out = torch.randn(2, 8, 256, dtype=torch.bfloat16)

    def _run_layer(layer: nn.Module, *, bwd_res: str, pack_kv: str):
        torch.manual_seed(123)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 555)
        x = x_init.clone().requires_grad_(True)
        with (
            env_pinned("HALO_MUSE_BWD_RESIDUAL_ADD_NORM", bwd_res),
            env_pinned("HALO_MUSE_PACK_KV_BASE", pack_kv),
            coat_actcomp_context(None, enabled=use_coat, group_size=32, min_numel=1, min_last_dim=16),
        ):
            if use_ckpt:
                out = checkpoint(
                    lambda h: layer(h, position_embeddings=(cos, sin)),
                    x,
                    use_reentrant=False,
                )
            else:
                out = layer(x, position_embeddings=(cos, sin))
            out.backward(grad_out)
        grads = {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.grad is not None}
        return out.detach(), x.grad.detach(), grads

    out_ref, dx_ref, grads_ref = _run_layer(ref_layer, bwd_res="0", pack_kv="0")
    out_fused, dx_fused, grads_fused = _run_layer(fused_layer, bwd_res="1", pack_kv="1")

    torch.testing.assert_close(out_fused.float(), out_ref.float(), rtol=2e-2, atol=3e-2)
    dx_rel_l2 = (dx_fused.float() - dx_ref.float()).norm() / dx_ref.float().norm().clamp_min(1e-8)
    assert dx_rel_l2.item() <= 5e-3, f"dx relL2 too large: {dx_rel_l2.item()}"
    torch.testing.assert_close(dx_fused.float(), dx_ref.float(), rtol=3e-2, atol=0.3)
    assert set(grads_fused) == set(grads_ref)
    for name in grads_ref:
        g_rel_l2 = (grads_fused[name].float() - grads_ref[name].float()).norm() / grads_ref[
            name
        ].float().norm().clamp_min(1e-8)
        assert g_rel_l2.item() <= 5e-3, f"grad mismatch on {name}: relL2={g_rel_l2.item()}"

    # Verify env-off fallback leaves k_proj and v_proj unpacked
    assert getattr(ref_layer.self_attn, "_halo_packed_kv_storage_ref", None) is None
    assert getattr(fused_layer.self_attn, "_halo_packed_kv_storage_ref", None) is not None


def test_packed_kv_falls_back_when_adapters_merged_and_disabled():
    torch.manual_seed(81)
    mod = _TinyKVContainer(hidden=128, dk=32, dv=32, dtype=torch.bfloat16, lora_k=True, lora_v=True)
    x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    base_k_ref = mod.k_proj.base_layer(x).detach()
    mod.k_proj.merge()
    mod.v_proj.merge()
    mod.k_proj.enable_adapters(False)
    mod.v_proj.enable_adapters(False)
    assert mod.k_proj.merged and mod.k_proj.disable_adapters
    assert fused_lora.packed_kv_linear(mod, mod.k_proj, mod.v_proj, x) is None
    # Stock PEFT fallback unmerges cleanly when adapters are disabled.
    out_k = mod.k_proj(x)
    assert not mod.k_proj.merged
    torch.testing.assert_close(out_k.float(), base_k_ref.float(), rtol=2e-2, atol=2e-2)


def test_packed_kv_releases_old_storage_on_dtype_or_device_move():
    torch.manual_seed(83)
    mod = _TinyKVContainer(hidden=128, dk=32, dv=32, dtype=torch.bfloat16, lora_k=False, lora_v=False)
    packed = fused_lora.pack_frozen_kv_base_weights(mod, mod.k_proj, mod.v_proj)
    assert packed is not None
    storage_ref = getattr(mod, "_halo_packed_kv_storage_ref", None)
    assert storage_ref is not None and storage_ref() is not None
    del packed
    gc.collect()
    assert storage_ref() is not None
    # Moving/casting parameters drops the old storage immediately without waiting for another forward call.
    mod.float()
    gc.collect()
    assert storage_ref() is None
    x_f32 = torch.randn(2, 3, 128, dtype=torch.float32)
    out = fused_lora.packed_kv_linear(mod, mod.k_proj, mod.v_proj, x_f32)
    assert out is not None and out[0].dtype == torch.float32
    new_ref = getattr(mod, "_halo_packed_kv_storage_ref", None)
    assert new_ref is not None and new_ref() is not None


@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
def test_packed_kv_no_dropout_matches_stock_peft_forward_rounding(lora_dtype: torch.dtype):
    torch.manual_seed(89)
    ref = _TinyKVContainer(hidden=256, dk=64, dv=64, dtype=torch.bfloat16, bias=True, dropout_p=0.0, rank=8)
    if lora_dtype == torch.bfloat16:
        ref.to(torch.bfloat16)
    packed = copy.deepcopy(ref)
    x = torch.randn(2, 6, 256, dtype=torch.bfloat16)
    with torch.no_grad():
        k_ref = ref.k_proj(x)
        v_ref = ref.v_proj(x)
        out_p = fused_lora.packed_kv_linear(packed, packed.k_proj, packed.v_proj, x)
        assert out_p is not None
        k_p, v_p = out_p
        # Check the LoRA epilogue matches stock PEFT's exact rounding order bitwise.
        x_2d = x.reshape(-1, 256)
        w_kv = torch.cat((ref.k_proj.base_layer.weight, ref.v_proj.base_layer.weight), dim=0)
        kv_base = torch.mm(x_2d, w_kv.t())
        k_base = (kv_base[:, :64].contiguous() + ref.k_proj.base_layer.bias).view(2, 6, 64)
        v_base = (kv_base[:, 64:].contiguous() + ref.v_proj.base_layer.bias).view(2, 6, 64)
        x_l = x.to(lora_dtype)
        k_expected = (
            k_base.to(lora_dtype)
            + ref.k_proj.lora_B["default"](ref.k_proj.lora_A["default"](x_l)) * ref.k_proj.scaling["default"]
        ).to(torch.bfloat16)
        v_expected = (
            v_base.to(lora_dtype)
            + ref.v_proj.lora_B["default"](ref.v_proj.lora_A["default"](x_l)) * ref.v_proj.scaling["default"]
        ).to(torch.bfloat16)
    _assert_bits_equal(k_p, k_expected, f"no-dropout k stock PEFT rounding ({lora_dtype})")
    _assert_bits_equal(v_p, v_expected, f"no-dropout v stock PEFT rounding ({lora_dtype})")
    torch.testing.assert_close(k_p.float(), k_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v_p.float(), v_ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("with_lora", [True, False])
def test_packed_kv_zero_copy_slices_and_strided_downstream_parity(dtype: torch.dtype, bias: bool, with_lora: bool):
    """Packed KV forward returns disjoint zero-copy strided views of ``kv_base`` (no ``.contiguous()`` copies) across
    both standalone and grouped paths, and downstream ``qk_norm_rope`` + backward match contiguous outputs."""
    torch.manual_seed(97)
    batch, seq, hidden, dk, dv, head_dim = 2, 7, 256, 64, 64, 32
    dropout_p = 0.05 if with_lora else 0.0
    mod = _TinyKVContainer(
        hidden=hidden,
        dk=dk,
        dv=dv,
        dtype=dtype,
        bias=bias,
        lora_k=with_lora,
        lora_v=with_lora,
        dropout_p=dropout_p,
        rank=8,
    )
    if with_lora and dtype == torch.bfloat16:
        mod.to(torch.bfloat16)
    ref = copy.deepcopy(mod)
    x_init = torch.randn(batch, seq, hidden, dtype=dtype)
    q_init = torch.randn(batch, 2, seq, head_dim, dtype=dtype)
    cos = torch.randn(batch, seq, head_dim, dtype=dtype)
    sin = torch.randn(batch, seq, head_dim, dtype=dtype)

    # 1. Standalone packed_kv_linear returns zero-copy views sharing one kv_base storage.
    torch.manual_seed(401)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 401)
    x_p = x_init.clone().requires_grad_(True)
    res = fused_lora.packed_kv_linear(mod, mod.k_proj, mod.v_proj, x_p)
    assert res is not None
    k_p, v_p = res
    assert k_p.untyped_storage().data_ptr() == v_p.untyped_storage().data_ptr()
    assert k_p.storage_offset() == 0 and v_p.storage_offset() == dk
    assert k_p.stride() == (seq * (dk + dv), dk + dv, 1)
    assert v_p.stride() == (seq * (dk + dv), dk + dv, 1)
    assert not k_p.is_contiguous() and not v_p.is_contiguous()

    k4_p = k_p.view(batch, seq, -1, head_dim).transpose(1, 2)
    v4_p = v_p.view(batch, seq, -1, head_dim).transpose(1, 2)
    assert k4_p.untyped_storage().data_ptr() == k_p.untyped_storage().data_ptr()
    assert v4_p.untyped_storage().data_ptr() == v_p.untyped_storage().data_ptr()
    q_in_p = q_init.clone().requires_grad_(True)
    q_p, k_norm_p = muse_mod.qk_norm_rope(q_in_p, k4_p, cos, sin, 1.0, 1e-6)
    loss_p = (q_p.float() * k_norm_p.float()).sum() + v4_p.float().sum()
    loss_p.backward()

    # Reference separate projections (contiguous k/v).
    torch.manual_seed(401)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 401)
    x_r = x_init.clone().requires_grad_(True)
    k_r, v_r = ref.k_proj(x_r), ref.v_proj(x_r)
    k4_r = k_r.view(batch, seq, -1, head_dim).transpose(1, 2)
    v4_r = v_r.view(batch, seq, -1, head_dim).transpose(1, 2)
    q_in_r = q_init.clone().requires_grad_(True)
    q_r, k_norm_r = muse_mod.qk_norm_rope(q_in_r, k4_r, cos, sin, 1.0, 1e-6)
    loss_r = (q_r.float() * k_norm_r.float()).sum() + v4_r.float().sum()
    loss_r.backward()

    tol = {"rtol": 1e-5, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 5e-2}
    torch.testing.assert_close(k_p.float(), k_r.float(), **tol)
    torch.testing.assert_close(v_p.float(), v_r.float(), **tol)
    torch.testing.assert_close(k_norm_p.float(), k_norm_r.float(), **tol)
    torch.testing.assert_close(x_p.grad.float(), x_r.grad.float(), **tol)
    torch.testing.assert_close(q_in_p.grad.float(), q_in_r.grad.float(), **tol)

    # 2. Grouped fused_grouped_lora_linear with packed_kv_pair returns zero-copy views too.
    mod.zero_grad(set_to_none=True)
    w_kv = fused_lora.resolve_packed_kv_for_grouped(mod, mod.k_proj, mod.v_proj, x_init)
    assert w_kv is not None
    if with_lora:
        specs = fused_lora.extract_grouped_projection_specs((mod.k_proj, mod.v_proj), x_init)
        assert specs is not None
    else:
        specs = (
            fused_lora.GroupedProjectionSpec(mod.k_proj.weight, mod.k_proj.bias, None, None, None, 1.0, 0.0, False),
            fused_lora.GroupedProjectionSpec(mod.v_proj.weight, mod.v_proj.bias, None, None, None, 1.0, 0.0, False),
        )
    torch.manual_seed(401)
    reset_lora_dropout_seed_counter(torch.device("cpu"), 401)
    x_g = x_init.clone().requires_grad_(True)
    k_g, v_g = fused_lora.fused_grouped_lora_linear(x_g, specs, packed_kv_pair=(0, 1, w_kv))
    assert k_g.untyped_storage().data_ptr() == v_g.untyped_storage().data_ptr()
    assert k_g.storage_offset() == 0 and v_g.storage_offset() == dk
    assert k_g.stride() == (seq * (dk + dv), dk + dv, 1)
    assert v_g.stride() == (seq * (dk + dv), dk + dv, 1)
    assert not k_g.is_contiguous() and not v_g.is_contiguous()
    k4_g = k_g.view(batch, seq, -1, head_dim).transpose(1, 2)
    v4_g = v_g.view(batch, seq, -1, head_dim).transpose(1, 2)
    q_in_g = q_init.clone().requires_grad_(True)
    q_g, k_norm_g = muse_mod.qk_norm_rope(q_in_g, k4_g, cos, sin, 1.0, 1e-6)
    ((q_g.float() * k_norm_g.float()).sum() + v4_g.float().sum()).backward()
    torch.testing.assert_close(k_g.float(), k_r.float(), **tol)
    torch.testing.assert_close(v_g.float(), v_r.float(), **tol)
    torch.testing.assert_close(x_g.grad.float(), x_r.grad.float(), **tol)
    torch.testing.assert_close(q_in_g.grad.float(), q_in_r.grad.float(), **tol)


def _find_cuobjdump() -> str | None:
    return shutil.which("cuobjdump")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_centered_norm_bwd_residual_bitwise_parity_and_regs(tmp_path: Path):
    device = torch.device("cuda")
    torch.manual_seed(61)
    rows, width = 512, 6656
    x = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
    w = torch.randn(width, device=device, dtype=torch.bfloat16)
    g_y = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
    g_res = torch.randn(rows, width, device=device, dtype=torch.bfloat16)

    for use_coat in (False, True):
        x_ref = x.clone().requires_grad_(True)
        w_ref = w.clone().requires_grad_(True)
        x_f = x.clone().requires_grad_(True)
        w_f = w.clone().requires_grad_(True)
        with coat_actcomp_context(None, enabled=use_coat, group_size=32, min_numel=1, min_last_dim=16):
            y_ref = muse_mod.centered_rms_norm(x_ref, w_ref, 1e-6)
            torch.autograd.backward((y_ref, x_ref), (g_y, g_res))

            y_f, r_f = muse_mod.centered_rms_norm_with_residual(x_f, w_f, 1e-6)
            torch.autograd.backward((y_f, r_f), (g_y, g_res))
        _assert_bits_equal(y_f.detach(), y_ref.detach(), f"cuda fwd y coat={use_coat}")
        _assert_bits_equal(x_f.grad, x_ref.grad, f"cuda bwd dx coat={use_coat}")
        _assert_bits_equal(w_f.grad, w_ref.grad, f"cuda bwd dw coat={use_coat}")

    # Verify SM120 register count <= 64 and STACK:0 / LOCAL:0 via cuobjdump when available
    cuobjdump = _find_cuobjdump()
    if triton is not None and ASTSource is not None and GPUTarget is not None and cuobjdump is not None:
        block_h = 8192
        nw = muse_mod._norm_1pass_num_warps(block_h)
        for idx, (kernel, constexprs, fp32_ptrs, fp8_ptrs) in enumerate(
            [
                (
                    muse_mod._centered_norm_bwd_1pass_kernel,
                    {"BLOCK_H": block_h, "HAS_GRAD_RESIDUAL": True},
                    {"rstd_ptr"},
                    set(),
                ),
                (
                    muse_mod._centered_norm_bwd_coat_fp8_1pass_kernel,
                    {"GROUP_SIZE": COAT_DEFAULT_GROUP_SIZE, "BLOCK_H": block_h, "HAS_GRAD_RESIDUAL": True},
                    {"rstd_ptr", "s_ptr"},
                    {"q_ptr"},
                ),
                (
                    muse_mod._centered_norm_bwd_coat_fp8_1pass_kernel,
                    {"GROUP_SIZE": COAT_FALLBACK_GROUP_SIZE, "BLOCK_H": block_h, "HAS_GRAD_RESIDUAL": True},
                    {"rstd_ptr", "s_ptr"},
                    {"q_ptr"},
                ),
            ]
        ):
            sig = {}
            for name in kernel.arg_names:
                if name in constexprs:
                    sig[name] = "constexpr"
                elif name in fp8_ptrs:
                    sig[name] = "*fp8e4nv"
                elif name in fp32_ptrs:
                    sig[name] = "*fp32"
                elif name.endswith("_ptr"):
                    sig[name] = "*bf16"
                else:
                    sig[name] = "i32"
            compiled = triton.compile(
                ASTSource(fn=kernel, signature=sig, constexprs=constexprs),
                target=GPUTarget("cuda", 120, 32),
                options={"num_warps": nw, "num_stages": 1},
            )
            ptx = compiled.asm["ptx"]
            assert "ld.local" not in ptx and "st.local" not in ptx
            assert compiled.metadata.global_scratch_size == 0
            cubin = compiled.asm.get("cubin", b"")
            if cubin:
                cubin_path = tmp_path / f"bwd_res_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                out = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True)
                reg_matches = [int(m) for m in re.findall(r"REG:(\d+)", out)]
                stack_matches = [int(m) for m in re.findall(r"STACK:(\d+)", out)]
                local_matches = [int(m) for m in re.findall(r"LOCAL:(\d+)", out)]
                assert reg_matches and max(reg_matches) <= 64, out
                assert all(v == 0 for v in stack_matches), out
                assert all(v == 0 for v in local_matches), out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_packed_kv_zero_vram_delta_and_microbench():
    device = torch.device("cuda")
    torch.manual_seed(71)
    mod = _TinyKVContainer(hidden=6656, dk=256, dv=256, dtype=torch.bfloat16, dropout_p=0.05, rank=64).to(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before_bytes = torch.cuda.memory_allocated(device)
    packed = fused_lora.pack_frozen_kv_base_weights(mod, mod.k_proj, mod.v_proj)
    gc.collect()
    torch.cuda.synchronize()
    after_bytes = torch.cuda.memory_allocated(device)
    assert packed is not None
    assert after_bytes <= before_bytes, f"Expected <= 0 extra VRAM bytes, got {after_bytes - before_bytes}"

    # Verify 104-call norm-bwd microbench executes cleanly with CUDA events
    x = torch.randn(512, 6656, device=device, dtype=torch.bfloat16)
    w = torch.randn(6656, device=device, dtype=torch.bfloat16)
    g = torch.randn(512, 6656, device=device, dtype=torch.bfloat16)
    gr = torch.randn(512, 6656, device=device, dtype=torch.bfloat16)
    _, x_c, rstd = muse_mod._launch_centered_norm(x, w, 1e-6)
    # Warmup
    muse_mod._launch_centered_norm_backward(g, x_c, w, rstd, False, grad_residual=gr)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(104):
        muse_mod._launch_centered_norm_backward(g, x_c, w, rstd, False, grad_residual=gr)
    end.record()
    torch.cuda.synchronize()
    assert start.elapsed_time(end) > 0.0
    assert sm120_dense_lowp.is_offloaded_sm120_weight(mod.k_proj.base_layer.weight) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
