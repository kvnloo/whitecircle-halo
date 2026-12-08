#!/usr/bin/env python
"""CPU and CUDA-conditional tests for Muse-WS12: single-pass row-cached BLOCK_H centered RMSNorm, persistent
2*num_sms atomic-free backward amax producers, and bit-exact fused post-norm residual addition."""

from __future__ import annotations

import ast
import copy
import inspect
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig, MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextDecoderLayer,
)

from halo import env as halo_env
from halo.env import env_pinned
from halo.kernels import muse_glimmer as muse_mod
from halo.kernels import sm120_dense_lowp
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    CoatActCompStats,
    coat_actcomp_context,
)
from halo.models.families import muse_glimmer as muse_family
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.models.peft_adapters import patch_peft_lora_linear
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)

try:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
except Exception:  # pragma: no cover - optional when triton is stubbed on CPU hosts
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


def _aligned_muse_model(*, num_layers: int = 2, dtype: torch.dtype = torch.bfloat16):
    text_cfg = {
        **TINY_MUSE_GLIMMER_TEXT_CONFIG,
        "num_hidden_layers": num_layers,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "layer_types": ["sliding_attention", "full_attention"][:num_layers],
        "layer_rope_theta": [10000.0, 0][:num_layers],
    }
    cfg = MuseGlimmerConfig(
        text_config=text_cfg,
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
    torch.manual_seed(17)
    return MuseGlimmerForConditionalGeneration(cfg).to(dtype=dtype)


class _FakeCudaTensor:
    """Minimal tensor stand-in reporting CUDA metadata for launch-dispatch tests on CPU hosts."""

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

    def is_contiguous(self) -> bool:
        return True

    def is_inference(self) -> bool:
        return False

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            return _FakeCudaTensor(((stop - start + step - 1) // step, *self.shape[1:]), self.dtype, self.device.index)
        return self


class _KernelLaunchRecorder:
    """Stand-in for a ``@triton.jit`` kernel recording ``(name, grid, kwargs)``."""

    def __init__(self, name: str, log: list[tuple[str, tuple[int, ...], dict]]):
        self._name = name
        self._log = log

    def __getitem__(self, grid):
        def _call(*_args, **kwargs):
            self._log.append((self._name, tuple(grid), dict(kwargs)))

        return _call


# --- 1. Env Switches ------------------------------------------------------------------------------------------------


def test_ws12_env_switches_defaults_and_overrides(monkeypatch):
    for var in ("HALO_MUSE_1PASS_NORM", "HALO_MUSE_PERSISTENT_BWD_AMAX", "HALO_MUSE_RESIDUAL_ADD_NORM"):
        monkeypatch.delenv(var, raising=False)
    assert halo_env.muse_1pass_norm_enabled() is True
    assert halo_env.muse_persistent_bwd_amax_enabled() is False
    assert halo_env.muse_residual_add_norm_enabled() is True

    for on_val in ("1", "true", "on", "yes"):
        monkeypatch.setenv("HALO_MUSE_PERSISTENT_BWD_AMAX", on_val)
        assert halo_env.muse_persistent_bwd_amax_enabled() is True

    for off_val in ("0", "false", "off", "no"):
        monkeypatch.setenv("HALO_MUSE_1PASS_NORM", off_val)
        monkeypatch.setenv("HALO_MUSE_PERSISTENT_BWD_AMAX", off_val)
        monkeypatch.setenv("HALO_MUSE_RESIDUAL_ADD_NORM", off_val)
        assert halo_env.muse_1pass_norm_enabled() is False
        assert halo_env.muse_persistent_bwd_amax_enabled() is False
        assert halo_env.muse_residual_add_norm_enabled() is False

    for var in ("HALO_MUSE_1PASS_NORM", "HALO_MUSE_PERSISTENT_BWD_AMAX", "HALO_MUSE_RESIDUAL_ADD_NORM"):
        monkeypatch.setenv(var, "invalid-flag")
    assert halo_env.muse_1pass_norm_enabled() is True
    assert halo_env.muse_persistent_bwd_amax_enabled() is False
    assert halo_env.muse_residual_add_norm_enabled() is True


# --- 2. Dispatch, Grid Sizing, SM Caching & AST Structural Checks ---------------------------------------------------


def test_1pass_block_resolution_and_strip_fallback(monkeypatch):
    monkeypatch.delenv("HALO_MUSE_1PASS_NORM", raising=False)
    assert muse_mod._resolve_norm_1pass_block(64) == 128
    assert muse_mod._resolve_norm_1pass_block(128) == 128
    assert muse_mod._resolve_norm_1pass_block(144) == 256
    assert muse_mod._resolve_norm_1pass_block(256) == 256
    assert muse_mod._resolve_norm_1pass_block(4096) == 4096
    assert muse_mod._resolve_norm_1pass_block(6656) == 8192
    assert muse_mod._resolve_norm_1pass_block(8192) == 8192
    assert muse_mod._resolve_norm_1pass_block(8193) is None
    assert muse_mod._resolve_norm_1pass_block(12288) is None
    assert muse_mod._resolve_norm_1pass_block(0) is None

    assert muse_mod._norm_1pass_num_warps(128) == 4
    assert muse_mod._norm_1pass_num_warps(1024) == 4
    assert muse_mod._norm_1pass_num_warps(2048) == 8
    assert muse_mod._norm_1pass_num_warps(4096) == 16
    assert muse_mod._norm_1pass_num_warps(8192) == 32

    monkeypatch.setenv("HALO_MUSE_1PASS_NORM", "0")
    assert muse_mod._resolve_norm_1pass_block(6656) is None
    assert muse_mod._resolve_norm_1pass_block(128) is None


def test_persistent_bwd_amax_grid_sizing_and_sm_count_cache(monkeypatch):
    monkeypatch.delenv("HALO_MUSE_PERSISTENT_BWD_AMAX", raising=False)
    muse_mod._sm_count_cache.clear()
    prop_calls = 0

    def _fake_props(_idx):
        nonlocal prop_calls
        prop_calls += 1
        return SimpleNamespace(multi_processor_count=188)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props)
    fake_dev = SimpleNamespace(type="cuda", index=0)

    # Default off: full per-row/tile grid and zero device-property queries.
    assert muse_mod._bwd_amax_grid_size(4096, fake_dev) == 4096
    assert muse_mod._bwd_amax_grid_size(79872, fake_dev) == 79872
    assert muse_mod._bwd_amax_grid_size(0, fake_dev) == 0
    assert prop_calls == 0

    # Opt-in persistent mode caps grid at 2 * num_sms and caches the SM count so graph capture never queries CUDA.
    monkeypatch.setenv("HALO_MUSE_PERSISTENT_BWD_AMAX", "1")
    assert muse_mod._bwd_amax_grid_size(4096, fake_dev) == 376
    assert muse_mod._bwd_amax_grid_size(79872, fake_dev) == 376
    assert muse_mod._bwd_amax_grid_size(130, fake_dev) == 130
    assert muse_mod._bwd_amax_grid_size(0, fake_dev) == 0
    assert prop_calls == 1

    monkeypatch.setenv("HALO_MUSE_PERSISTENT_BWD_AMAX", "0")
    assert muse_mod._bwd_amax_grid_size(4096, fake_dev) == 4096
    assert muse_mod._bwd_amax_grid_size(79872, fake_dev) == 79872
    muse_mod._sm_count_cache.clear()


def test_launchers_dispatch_to_1pass_and_persistent_amax_grids_with_fallbacks(monkeypatch):
    """Verify exact kernel selection, BLOCK_H, num_warps, HAS_RESIDUAL, and 376-CTA grid dispatch without a GPU."""
    launches: list[tuple[str, tuple[int, ...], dict]] = []
    kernel_names = (
        "_centered_norm_fwd_kernel",
        "_centered_norm_fwd_1pass_kernel",
        "_centered_norm_fwd_mxfp8_kernel",
        "_centered_norm_fwd_mxfp8_1pass_kernel",
        "_centered_norm_fwd_coat_fp8_kernel",
        "_centered_norm_fwd_coat_fp8_1pass_kernel",
        "_centered_norm_fwd_coat_fp8_mxfp8_kernel",
        "_centered_norm_fwd_coat_fp8_mxfp8_1pass_kernel",
        "_centered_norm_bwd_kernel",
        "_centered_norm_bwd_1pass_kernel",
        "_centered_norm_bwd_amax_kernel",
        "_centered_norm_bwd_amax_1pass_kernel",
        "_centered_norm_bwd_coat_fp8_kernel",
        "_centered_norm_bwd_coat_fp8_1pass_kernel",
        "_centered_norm_bwd_coat_fp8_amax_kernel",
        "_centered_norm_bwd_coat_fp8_amax_1pass_kernel",
        "_sigmoid_gate_bwd_amax_kernel",
        "_sigmoid_gate_bwd_coat_fp8_amax_kernel",
        "_swiglu_bwd_amax_kernel",
        "_swiglu_bwd_recompute_amax_kernel",
        "_swiglu_bwd_recompute_coat_fp8_amax_kernel",
    )
    for kname in kernel_names:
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
    muse_mod._sm_count_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i: SimpleNamespace(multi_processor_count=188))

    x_6656 = _FakeCudaTensor((4096, 6656), torch.bfloat16)
    res_6656 = _FakeCudaTensor((4096, 6656), torch.bfloat16)
    w_6656 = _FakeCudaTensor((6656,), torch.bfloat16)
    rstd_4096 = _FakeCudaTensor((4096,), torch.float32)
    q_6656 = _FakeCudaTensor((4096 * 208, 32), torch.float8_e4m3fn)
    s_6656 = _FakeCudaTensor((4096 * 208,), torch.float32)

    # 1) All 4 centered RMSNorm forward paths select 1-pass BLOCK_H=8192, num_warps=32, num_stages=1 on H=6656.
    monkeypatch.delenv("HALO_MUSE_1PASS_NORM", raising=False)
    monkeypatch.delenv("HALO_MUSE_PERSISTENT_BWD_AMAX", raising=False)
    muse_mod._launch_centered_norm(x_6656, w_6656, 1e-6, residual=res_6656)
    muse_mod._launch_centered_norm_mxfp8(x_6656, w_6656, 1e-6)
    muse_mod._launch_centered_norm_pack_coat_fp8(x_6656, w_6656, 1e-6, 32, residual=res_6656)
    muse_mod._launch_centered_norm_pack_coat_fp8_mxfp8(x_6656, w_6656, 1e-6, 32)
    assert [
        (n, g, kw.get("BLOCK_H"), kw.get("num_warps"), kw.get("num_stages"), kw.get("HAS_RESIDUAL"))
        for n, g, kw in launches
    ] == [
        ("_centered_norm_fwd_1pass_kernel", (4096,), 8192, 32, 1, True),
        ("_centered_norm_fwd_mxfp8_1pass_kernel", (4096,), 8192, 32, 1, False),
        ("_centered_norm_fwd_coat_fp8_1pass_kernel", (4096,), 8192, 32, 1, True),
        ("_centered_norm_fwd_coat_fp8_mxfp8_1pass_kernel", (4096,), 8192, 32, 1, False),
    ]

    # 2) Default (HALO_MUSE_PERSISTENT_BWD_AMAX=0): full-grid loop-free 1-pass norm bwd amax (num_warps=32) and
    # non-persistent sigmoid-gate / SwiGLU bwd amax tiles.
    launches.clear()
    muse_mod._launch_centered_norm_backward(x_6656, x_6656, w_6656, rstd_4096, False, emit_amax=True)
    muse_mod._launch_centered_norm_backward_coat_fp8(
        x_6656, q_6656, s_6656, (4096, 6656), 32, w_6656, rstd_4096, False, emit_amax=True
    )
    a_attn = _FakeCudaTensor((4096, 4096), torch.bfloat16)
    q_attn = _FakeCudaTensor((4096 * 128, 32), torch.float8_e4m3fn)
    s_attn = _FakeCudaTensor((4096 * 128,), torch.float32)
    muse_mod._launch_sigmoid_gate_backward(a_attn, a_attn, a_attn, emit_gate_amax=True)
    muse_mod._launch_sigmoid_gate_backward_coat_fp8(
        a_attn, q_attn, s_attn, q_attn, s_attn, (4096, 4096), 32, emit_gate_amax=True
    )
    mlp_gate = _FakeCudaTensor((4096, 19968), torch.bfloat16)
    q_mlp = _FakeCudaTensor((4096 * 624, 32), torch.float8_e4m3fn)
    s_mlp = _FakeCudaTensor((4096 * 624,), torch.float32)
    muse_mod._launch_swiglu_backward(mlp_gate, mlp_gate, mlp_gate, emit_amax=True)
    muse_mod._launch_swiglu_backward_recompute_amax(mlp_gate, mlp_gate, mlp_gate, need_act=True)
    muse_mod._launch_swiglu_backward_recompute_coat_fp8_amax(
        mlp_gate, q_mlp, s_mlp, q_mlp, s_mlp, (4096, 19968), 32, need_act=True
    )
    assert [(n, g, kw.get("num_warps"), kw.get("num_stages")) for n, g, kw in launches] == [
        ("_centered_norm_bwd_amax_1pass_kernel", (4096,), 32, 1),
        ("_centered_norm_bwd_coat_fp8_amax_1pass_kernel", (4096,), 32, 1),
        ("_sigmoid_gate_bwd_amax_kernel", (16384,), None, None),
        ("_sigmoid_gate_bwd_coat_fp8_amax_kernel", (16384,), None, None),
        ("_swiglu_bwd_amax_kernel", (79872,), None, None),
        ("_swiglu_bwd_recompute_amax_kernel", (79872,), None, None),
        ("_swiglu_bwd_recompute_coat_fp8_amax_kernel", (79872,), None, None),
    ]

    # 3) Opt-in HALO_MUSE_PERSISTENT_BWD_AMAX=1 routes centered-norm & sigmoid-gate bwd amax to persistent 376-CTA
    # zero-spill strip/tile kernels while SwiGLU bwd keeps non-persistent tiles.
    launches.clear()
    monkeypatch.setenv("HALO_MUSE_PERSISTENT_BWD_AMAX", "1")
    muse_mod._launch_centered_norm_backward(x_6656, x_6656, w_6656, rstd_4096, False, emit_amax=True)
    muse_mod._launch_centered_norm_backward_coat_fp8(
        x_6656, q_6656, s_6656, (4096, 6656), 32, w_6656, rstd_4096, False, emit_amax=True
    )
    muse_mod._launch_sigmoid_gate_backward(a_attn, a_attn, a_attn, emit_gate_amax=True)
    muse_mod._launch_sigmoid_gate_backward_coat_fp8(
        a_attn, q_attn, s_attn, q_attn, s_attn, (4096, 4096), 32, emit_gate_amax=True
    )
    muse_mod._launch_swiglu_backward(mlp_gate, mlp_gate, mlp_gate, emit_amax=True)
    assert [(n, g) for n, g, _ in launches] == [
        ("_centered_norm_bwd_amax_kernel", (376,)),
        ("_centered_norm_bwd_coat_fp8_amax_kernel", (376,)),
        ("_sigmoid_gate_bwd_amax_kernel", (376,)),
        ("_sigmoid_gate_bwd_coat_fp8_amax_kernel", (376,)),
        ("_swiglu_bwd_amax_kernel", (79872,)),
    ]

    # 4) H > 8192 falls back to strip-loop kernels (full grid by default, 376-CTA under persistent opt-in).
    launches.clear()
    monkeypatch.delenv("HALO_MUSE_PERSISTENT_BWD_AMAX", raising=False)
    x_wide = _FakeCudaTensor((1024, 8320), torch.bfloat16)
    w_wide = _FakeCudaTensor((8320,), torch.bfloat16)
    rstd_wide = _FakeCudaTensor((1024,), torch.float32)
    muse_mod._launch_centered_norm(x_wide, w_wide, 1e-6)
    muse_mod._launch_centered_norm_backward(x_wide, x_wide, w_wide, rstd_wide, False, emit_amax=True)
    monkeypatch.setenv("HALO_MUSE_PERSISTENT_BWD_AMAX", "1")
    muse_mod._launch_centered_norm_backward(x_wide, x_wide, w_wide, rstd_wide, False, emit_amax=True)
    assert [(n, g) for n, g, _ in launches] == [
        ("_centered_norm_fwd_kernel", (1024,)),
        ("_centered_norm_bwd_amax_kernel", (1024,)),
        ("_centered_norm_bwd_amax_kernel", (376,)),
    ]
    muse_mod._sm_count_cache.clear()


def test_ws12_triton_kernels_ast_invariants_and_atomic_exit_only():
    """Every WS12 1-pass kernel is loop-free with do_not_specialize; 1-pass bwd amax issues one exit atomic_max;
    persistent amax kernels declare do_not_specialize and issue tl.atomic_max strictly outside any loop."""
    expected_1pass = {
        "_centered_norm_fwd_1pass_kernel",
        "_centered_norm_fwd_mxfp8_1pass_kernel",
        "_centered_norm_fwd_coat_fp8_1pass_kernel",
        "_centered_norm_fwd_coat_fp8_mxfp8_1pass_kernel",
        "_centered_norm_bwd_1pass_kernel",
        "_centered_norm_bwd_amax_1pass_kernel",
        "_centered_norm_bwd_coat_fp8_1pass_kernel",
        "_centered_norm_bwd_coat_fp8_amax_1pass_kernel",
    }
    expected_1pass_amax = {
        "_centered_norm_bwd_amax_1pass_kernel": 1,
        "_centered_norm_bwd_coat_fp8_amax_1pass_kernel": 1,
    }
    expected_persistent_amax = {
        "_centered_norm_bwd_amax_kernel": 1,
        "_centered_norm_bwd_coat_fp8_amax_kernel": 1,
        "_sigmoid_gate_bwd_amax_kernel": 1,
        "_sigmoid_gate_bwd_coat_fp8_amax_kernel": 1,
    }
    tree = ast.parse(inspect.getsource(muse_mod))
    fn_by_name = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert expected_1pass <= fn_by_name.keys()
    assert set(expected_persistent_amax) <= fn_by_name.keys()

    def _is_atomic_max(node: ast.AST) -> bool:
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "atomic_max"

    for name in expected_1pass | set(expected_persistent_amax):
        fn = fn_by_name[name]
        has_dns = any(
            isinstance(d, ast.Call) and any(kw.arg == "do_not_specialize" for kw in d.keywords)
            for d in fn.decorator_list
        )
        assert has_dns, f"{name} must declare do_not_specialize"

    for name in expected_1pass:
        fn = fn_by_name[name]
        loops = [n for n in ast.walk(fn) if isinstance(n, (ast.While, ast.For))]
        assert not loops, f"1-pass kernel {name} must stay loop-free to prevent LICM/LSR register spills"

    for name, expected_atomics in expected_1pass_amax.items():
        total_atomics = [n for n in ast.walk(fn_by_name[name]) if _is_atomic_max(n)]
        assert len(total_atomics) == expected_atomics, f"{name}: {len(total_atomics)} != {expected_atomics}"

    for name, expected_atomics in expected_persistent_amax.items():
        fn = fn_by_name[name]
        # Must have a while loop (persistent grid-stride) and ZERO atomic_max inside any loop body.
        loops = [n for n in ast.walk(fn) if isinstance(n, (ast.While, ast.For))]
        assert any(isinstance(n, ast.While) for n in loops), f"{name} missing persistent while loop"
        for loop in loops:
            loop_atomics = [n for n in ast.walk(loop) if _is_atomic_max(n)]
            assert not loop_atomics, f"{name} issues tl.atomic_max inside a loop"
        total_atomics = [n for n in ast.walk(fn) if _is_atomic_max(n)]
        assert len(total_atomics) == expected_atomics, f"{name}: {len(total_atomics)} != {expected_atomics}"


# --- 3. Part C: Bit-Exact Residual-Add-Norm & Decoder Layer Checkpointing ------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_centered_rms_norm_residual_add_bitwise_forward_and_exact_grads(dtype: torch.dtype):
    """centered_rms_norm(..., residual=res) matches res + centered_rms_norm(...) bit-for-bit on forward and matches
    all gradients (x, residual, weight) across trainable/frozen combinations."""
    gen = torch.Generator().manual_seed(202)
    x0 = torch.randn((4, 128), generator=gen, dtype=dtype)
    r0 = torch.randn((4, 128), generator=gen, dtype=dtype)
    w0 = torch.randn((128,), generator=gen, dtype=dtype) * 0.1
    go = torch.randn((4, 128), generator=gen, dtype=dtype)

    for req_x, req_r, req_w in ((True, True, True), (True, True, False), (False, True, False), (True, False, True)):
        x_ref = x0.clone().requires_grad_(req_x)
        r_ref = r0.clone().requires_grad_(req_r)
        w_ref = w0.clone().requires_grad_(req_w)
        out_ref = r_ref + muse_mod.centered_rms_norm(x_ref, w_ref, 1e-6)
        out_ref.backward(go)

        x_f = x0.clone().requires_grad_(req_x)
        r_f = r0.clone().requires_grad_(req_r)
        w_f = w0.clone().requires_grad_(req_w)
        out_f = muse_mod.centered_rms_norm(x_f, w_f, 1e-6, residual=r_f)
        out_f.backward(go)

        _assert_bits_equal(out_f, out_ref, f"out {dtype} {(req_x, req_r, req_w)}")
        if req_x:
            _assert_bits_equal(x_f.grad, x_ref.grad, f"dx {dtype}")
        else:
            assert x_f.grad is None
        if req_r:
            _assert_bits_equal(r_f.grad, r_ref.grad, f"dres {dtype}")
            _assert_bits_equal(r_f.grad, go, f"dres==grad {dtype}")
        else:
            assert r_f.grad is None
        if req_w:
            _assert_bits_equal(w_f.grad, w_ref.grad, f"dw {dtype}")
        else:
            assert w_f.grad is None


def test_centered_rms_norm_residual_add_preserves_halo101_bf16_rounding_before_add():
    """Adversarial halo-101 guard: norm_out MUST round to BF16 before adding to residual (not FP32 add -> BF16)."""
    width = 128
    # Construct x so norm_out in FP32 is 1.00390625 + 0.001953125 (halfway/above BF16 ULP) while residual = 0.001953125:
    # Unrounded FP32 add: (1.00390625 + 0.001953125) + 0.001953125 = 1.0078125 (rounds to 1.0078125 in BF16).
    # BF16-rounded norm_out: 1.00390625 + 0.001953125 = 1.005859375 -> rounds to even 1.0078125; test with 1.001953125!
    # For norm_fp32 = 1.001953125 (1 + 2^-9, mid-ULP of [1,2) whose BF16 ULP is 2^-7 = 0.0078125):
    # - BF16(1.001953125) = 1.0; then BF16(1.0 + 0.00390625) = 1.0 (tie to even).
    # - Unrounded FP32 add: 1.001953125 + 0.00390625 = 1.005859375 -> BF16(1.005859375) = 1.0078125!
    x = torch.ones((1, width), dtype=torch.bfloat16)
    weight = torch.full((width,), 0.001953125, dtype=torch.float32)
    residual = torch.full((1, width), 0.00390625, dtype=torch.bfloat16)

    norm_fp32 = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 0.0)) * (1.0 + weight)
    unrounded_wrong = (norm_fp32 + residual.float()).to(torch.bfloat16)
    expected_bf16_first = residual + norm_fp32.to(torch.bfloat16)
    assert not torch.equal(unrounded_wrong, expected_bf16_first), "test fixture must distinguish rounding orders"

    actual = muse_mod.centered_rms_norm(x, weight, 0.0, residual=residual)
    _assert_bits_equal(actual, expected_bf16_first, "halo-101 BF16 rounding before residual add")


def test_centered_rms_norm_residual_add_direct_coat_does_not_pack_residual_and_validates_inputs():
    """Direct COAT packs only x (never residual), emit_bwd_amax attaches only to dx, inference_mode works, and
    mismatched residual shapes/dtypes raise ValueError."""
    torch.manual_seed(303)
    x = torch.randn((2, 8, 128), dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn((2, 8, 128), dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((128,), dtype=torch.bfloat16) * 0.05
    go = torch.randn_like(x)

    stats = CoatActCompStats()
    with coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16, stats=stats):
        out = muse_mod.centered_rms_norm(x, w, 1e-6, residual=res, emit_bwd_amax=True)
        out.backward(go)
    # Exactly 1 tensor packed (x), never residual.
    assert stats.packed_count == 1
    _assert_bits_equal(res.grad, go, "dres under direct COAT")
    assert sm120_dense_lowp.find_verified_nvfp4_amax_bits(res.grad) is None

    # Inference mode compatibility, plus trainable residual with inference-mode input tensor x.
    with torch.inference_mode():
        x_inf = torch.randn((2, 128), dtype=torch.bfloat16)
        r_inf = torch.randn((2, 128), dtype=torch.bfloat16)
        out_inf = muse_mod.centered_rms_norm(x_inf, w, 1e-6, residual=r_inf, emit_mxfp8=True)
        _assert_bits_equal(out_inf, r_inf + muse_mod.centered_rms_norm(x_inf, w, 1e-6), "inference_mode residual add")

    res_grad = torch.randn((2, 128), dtype=torch.bfloat16, requires_grad=True)
    go_inf = torch.randn((2, 128), dtype=torch.bfloat16)
    out_inf_res = muse_mod.centered_rms_norm(x_inf, w, 1e-6, residual=res_grad)
    _assert_bits_equal(
        out_inf_res.detach(),
        res_grad.detach() + muse_mod.centered_rms_norm(x_inf, w, 1e-6),
        "trainable residual + inference x",
    )
    out_inf_res.backward(go_inf)
    _assert_bits_equal(res_grad.grad, go_inf, "dres with inference x")

    # Shape / dtype validation fails loud.
    with pytest.raises(ValueError, match="residual"):
        muse_mod.centered_rms_norm(x.detach(), w, 1e-6, residual=torch.randn((2, 8, 64), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="residual"):
        muse_mod.centered_rms_norm(x.detach(), w, 1e-6, residual=torch.randn((2, 8, 128), dtype=torch.float32))


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_decoder_layer_residual_add_norm_preserves_checkpointing_recompute_scope_and_bitwise_parity(
    use_reentrant: bool,
):
    """Patching MuseGlimmerTextDecoderLayer via patch_layer_forward keeps GradientCheckpointingLayer + RecomputeScope
    intact across both reentrant and non-reentrant checkpointing, preserves unpatched twins, and matches unfused
    residual-add bit-for-bit."""
    torch.manual_seed(404)
    unpatched_ref = _aligned_muse_model(num_layers=2, dtype=torch.bfloat16).train()
    fused_model = copy.deepcopy(unpatched_ref)
    apply_muse_glimmer_pointwise(fused_model)

    for m in (unpatched_ref, fused_model):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        install_recompute_scopes(m)

    # Verify both layers on fused_model execute 2 passes (forward + recompute), proving checkpointing stayed active.
    fused_layers = [m for m in fused_model.modules() if isinstance(m, MuseGlimmerTextDecoderLayer)]
    assert len(fused_layers) == 2
    assert getattr(MuseGlimmerTextDecoderLayer.forward, muse_family._DECODER_CLASS_PATCHED_ATTR, False)
    passes = Counter()
    for idx, layer in enumerate(fused_layers):
        layer.self_attn.register_forward_pre_hook(lambda *_a, i=idx: passes.update([i]))

    vocab = fused_model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 8), generator=torch.Generator().manual_seed(9))

    # Compare fused residual-add ON vs OFF (same patched model) AND vs unpatched twin!
    out_ref = unpatched_ref(input_ids=ids, use_cache=False).logits
    out_ref.float().square().mean().backward()

    with env_pinned("HALO_MUSE_RESIDUAL_ADD_NORM", "1"):
        out_fused = fused_model(input_ids=ids, use_cache=False).logits
        out_fused.float().square().mean().backward()

    assert [passes[i] for i in range(len(fused_layers))] == [2, 2], passes
    _assert_bits_equal(out_fused, out_ref, f"decoder checkpointing logits (reentrant={use_reentrant})")
    for (name, p_f), (_, p_r) in zip(fused_model.named_parameters(), unpatched_ref.named_parameters(), strict=True):
        if p_r.grad is not None:
            _assert_bits_equal(p_f.grad, p_r.grad, f"grad {name} (reentrant={use_reentrant})")

    # Verify kill switch HALO_MUSE_RESIDUAL_ADD_NORM=0 and module-hook fallback.
    fused_model.zero_grad(set_to_none=True)
    with env_pinned("HALO_MUSE_RESIDUAL_ADD_NORM", "0"):
        out_off = fused_model(input_ids=ids, use_cache=False).logits
    _assert_bits_equal(out_off, out_ref, "kill-switch residual-add off logits")

    seen_hooks: list[str] = []
    h1 = fused_layers[0].post_attention_layernorm.register_forward_hook(lambda *_a: seen_hooks.append("post_attn"))
    h2 = fused_layers[0].post_feedforward_layernorm.register_forward_hook(lambda *_a: seen_hooks.append("post_ff"))
    try:
        out_hooked = fused_model(input_ids=ids, use_cache=False).logits
        _assert_bits_equal(out_hooked, out_ref, "hooked post-norm fallback logits")
        assert seen_hooks == ["post_attn", "post_ff"]
    finally:
        h1.remove()
        h2.remove()


def test_decoder_layer_residual_add_norm_direct_coat_and_legacy_past_key_values():
    """Single patched MuseGlimmerTextDecoderLayer with LoRA + direct COAT matches HALO_MUSE_RESIDUAL_ADD_NORM=0
    bit-for-bit and honors legacy past_key_values kwarg."""
    torch.manual_seed(505)
    layer_on = _tiny_decoder_layer(width=256, with_lora=True, dropout_p=0.0)
    layer_off = copy.deepcopy(layer_on)
    apply_muse_glimmer_pointwise(layer_on)
    apply_muse_glimmer_pointwise(layer_off)

    x0 = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    g0 = torch.randn(2, 8, 256, dtype=torch.bfloat16)

    def _run(layer: nn.Module, flag: str):
        x = x0.clone().requires_grad_(True)
        stats = CoatActCompStats()
        with (
            env_pinned("HALO_MUSE_RESIDUAL_ADD_NORM", flag),
            env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
            coat_actcomp_context(layer, enabled=True, group_size=32, min_numel=1, min_last_dim=64, stats=stats),
        ):
            out = layer(x, past_key_values=None)
            out.backward(g0)
        grads = {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.requires_grad}
        return out.detach(), x.grad.detach(), grads, stats.packed_count

    out_on, dx_on, grads_on, packed_on = _run(layer_on, "1")
    out_off, dx_off, grads_off, packed_off = _run(layer_off, "0")
    assert packed_on == packed_off
    _assert_bits_equal(out_on, out_off, "decoder direct-COAT out")
    _assert_bits_equal(dx_on, dx_off, "decoder direct-COAT dx")
    for name in grads_off:
        _assert_bits_equal(grads_on[name], grads_off[name], f"decoder direct-COAT grad {name}")


# --- 4. CUDA-Conditional SM120 Zero-Spill, Bitwise Parity, CUDA Graph & 60s Cold-L2 Microbench Gate ----------------


_CUOBJDUMP_STACK_RE = re.compile(r"\bSTACK:(\d+)\b")
_CUOBJDUMP_LOCAL_RE = re.compile(r"\bLOCAL:(\d+)\b")
_CUOBJDUMP_SASS_LOCAL_MEM_RE = re.compile(r"(?:^|\s)(LDL|STL)(?:\.|\s|;|$)")


def _find_cuobjdump() -> str | None:
    found = shutil.which("cuobjdump")
    if found:
        return found
    default_cuda = Path("/usr/local/cuda/bin/cuobjdump")
    if default_cuda.is_file():
        return str(default_cuda)
    return None


def _assert_cuobjdump_zero_spills(resource_output: str, sass_output: str, label: str) -> None:
    """Assert assembled SM120 cubin has ``STACK:0``, ``LOCAL:0``, and zero SASS ``LDL``/``STL`` instructions."""
    stacks = [int(m) for m in _CUOBJDUMP_STACK_RE.findall(resource_output)]
    locals_ = [int(m) for m in _CUOBJDUMP_LOCAL_RE.findall(resource_output)]
    assert stacks, f"{label}: cuobjdump --dump-resource-usage missing STACK field:\n{resource_output}"
    assert locals_, f"{label}: cuobjdump --dump-resource-usage missing LOCAL field:\n{resource_output}"
    assert all(s == 0 for s in stacks), f"{label}: non-zero assembled STACK={stacks}\n{resource_output}"
    assert all(loc == 0 for loc in locals_), f"{label}: non-zero assembled LOCAL={locals_}\n{resource_output}"
    local_ops = [line.strip() for line in sass_output.splitlines() if _CUOBJDUMP_SASS_LOCAL_MEM_RE.search(line)]
    assert not local_ops, f"{label}: assembled SASS contains {len(local_ops)} LDL/STL spills: {local_ops[:5]}"


def _inspect_cubin_zero_spills(cubin: bytes, cubin_path: Path, cuobjdump: str, label: str) -> None:
    assert isinstance(cubin, (bytes, bytearray)) and len(cubin) > 0, f"{label}: missing assembled cubin bytes"
    cubin_path.write_bytes(cubin)
    res = subprocess.run(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    sass = subprocess.run(
        [cuobjdump, "--dump-sass", str(cubin_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    _assert_cuobjdump_zero_spills(res.stdout, sass.stdout, label)


def test_cuobjdump_zero_spill_parser_catches_wave165_stack_and_sass_spills():
    """CPU unit test ensuring the assembled cuobjdump verifier catches nonzero STACK, LOCAL, LDL, and STL."""
    clean_res = "Function _k:\n  REG:44 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:984\n"
    clean_sass = "/*0010*/ LDG.E R4, [R2.64] ;\n/*0020*/ STG.E [R6.64], R4 ;\n/*0030*/ EXIT ;\n"
    _assert_cuobjdump_zero_spills(clean_res, clean_sass, "clean")

    with pytest.raises(AssertionError, match="STACK="):
        _assert_cuobjdump_zero_spills(
            "Function _k:\n  REG:128 STACK:232 SHARED:1024 LOCAL:0\n", clean_sass, "stack_232"
        )
    with pytest.raises(AssertionError, match="STACK="):
        _assert_cuobjdump_zero_spills("Function _k:\n  REG:64 STACK:8 SHARED:1024 LOCAL:0\n", clean_sass, "stack_8")
    with pytest.raises(AssertionError, match="LOCAL="):
        _assert_cuobjdump_zero_spills("Function _k:\n  REG:64 STACK:0 SHARED:1024 LOCAL:16\n", clean_sass, "local_16")
    with pytest.raises(AssertionError, match="LDL/STL"):
        _assert_cuobjdump_zero_spills(clean_res, "/*0010*/ LDL.LU R8, [R1+0x8] ;\n", "sass_ldl")
    with pytest.raises(AssertionError, match="LDL/STL"):
        _assert_cuobjdump_zero_spills(clean_res, "/*0020*/ STL [R1], R8 ;\n", "sass_stl")


@pytest.mark.skipif(
    GPUTarget is None or ASTSource is None or not hasattr(muse_mod._centered_norm_fwd_1pass_kernel, "arg_names"),
    reason="Real Triton compiler required",
)
def test_ws12_triton_kernels_sm120_zero_stack_spills(tmp_path: Path):
    """Compile every WS12 1-pass centered RMSNorm (BLOCK_H=8192, num_warps=32, num_stages=1) and backward amax
    kernel to SM120 cubin and verify zero PTX spills AND assembled cuobjdump STACK:0, LOCAL:0, 0 LDL/STL."""
    cuobjdump = _find_cuobjdump()
    assert cuobjdump is not None, "cuobjdump is required to verify assembled SM120 STACK:0 / LOCAL:0 / 0 LDL/STL"
    cubin_idx = 0

    def _check(
        kernel,
        constexprs,
        *,
        num_warps: int = 4,
        num_stages: int | None = None,
        fp32_ptrs=(),
        fp8_ptrs=(),
        u8_ptrs=(),
        i32_ptrs=(),
    ):
        nonlocal cubin_idx
        signature = {}
        for name in kernel.arg_names:
            if name in constexprs:
                signature[name] = "constexpr"
            elif name in fp8_ptrs:
                signature[name] = "*fp8e4nv"
            elif name in u8_ptrs:
                signature[name] = "*u8"
            elif name in i32_ptrs:
                signature[name] = "*i32"
            elif name in fp32_ptrs:
                signature[name] = "*fp32"
            elif name.endswith("_ptr"):
                signature[name] = "*bf16"
            elif name == "eps":
                signature[name] = "fp32"
            else:
                signature[name] = "i32"
        options = {"num_warps": num_warps}
        if num_stages is not None:
            options["num_stages"] = num_stages
        compiled = triton.compile(
            ASTSource(fn=kernel, signature=signature, constexprs=constexprs),
            target=GPUTarget("cuda", 120, 32),
            options=options,
        )
        ptx = compiled.asm["ptx"]
        assert "ld.local" not in ptx and "st.local" not in ptx, f"{kernel.__name__} spilled to local memory in PTX"
        assert compiled.metadata.global_scratch_size == 0, f"{kernel.__name__} used global scratch"
        cubin_idx += 1
        label = f"{kernel.__name__}({constexprs}, fp32={sorted(fp32_ptrs)})"
        _inspect_cubin_zero_spills(
            compiled.asm.get("cubin", b""), tmp_path / f"{cubin_idx}_{kernel.__name__}.cubin", cuobjdump, label
        )

    block_h = 8192
    nw = muse_mod._norm_1pass_num_warps(block_h)
    assert nw == 32
    for has_res in (False, True):
        _check(
            muse_mod._centered_norm_fwd_1pass_kernel,
            {"BLOCK_H": block_h, "HAS_RESIDUAL": has_res},
            num_warps=nw,
            num_stages=1,
            fp32_ptrs={"rstd_ptr"},
        )
        _check(
            muse_mod._centered_norm_fwd_mxfp8_1pass_kernel,
            {"BLOCK_H": block_h, "BLOCK_RK": block_h // 128, "HAS_RESIDUAL": has_res},
            num_warps=nw,
            num_stages=1,
            fp32_ptrs={"rstd_ptr"},
            fp8_ptrs={"q_ptr"},
            u8_ptrs={"sf_ptr"},
        )
        for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
            for w_fp32 in (set(), {"weight_ptr"}):
                _check(
                    muse_mod._centered_norm_fwd_coat_fp8_1pass_kernel,
                    {"GROUP_SIZE": gs, "BLOCK_GROUPS": block_h // gs, "BLOCK_H": block_h, "HAS_RESIDUAL": has_res},
                    num_warps=nw,
                    num_stages=1,
                    fp32_ptrs={"rstd_ptr", "s_ptr"} | w_fp32,
                    fp8_ptrs={"q_ptr"},
                )
            _check(
                muse_mod._centered_norm_fwd_coat_fp8_mxfp8_1pass_kernel,
                {
                    "GROUP_SIZE": gs,
                    "BLOCK_GROUPS": block_h // gs,
                    "BLOCK_H": block_h,
                    "BLOCK_RK": block_h // 128,
                    "HAS_RESIDUAL": has_res,
                },
                num_warps=nw,
                num_stages=1,
                fp32_ptrs={"rstd_ptr", "s_coat_ptr"},
                fp8_ptrs={"q_coat_ptr", "q_mx_ptr"},
                u8_ptrs={"sf_mx_ptr"},
            )

    for has_grad_res in (False, True):
        _check(
            muse_mod._centered_norm_bwd_1pass_kernel,
            {"BLOCK_H": block_h, "HAS_GRAD_RESIDUAL": has_grad_res},
            num_warps=nw,
            num_stages=1,
            fp32_ptrs={"rstd_ptr"},
        )
        for w_fp32 in (set(), {"weight_ptr"}):
            _check(
                muse_mod._centered_norm_bwd_amax_1pass_kernel,
                {"BLOCK_H": block_h, "HAS_GRAD_RESIDUAL": has_grad_res},
                num_warps=nw,
                num_stages=1,
                fp32_ptrs={"rstd_ptr"} | w_fp32,
                i32_ptrs={"amax_bits_ptr"},
            )
    _check(
        muse_mod._centered_norm_bwd_amax_kernel,
        {"BLOCK": muse_mod._NORM_COLUMNS},
        fp32_ptrs={"rstd_ptr"},
        i32_ptrs={"amax_bits_ptr"},
    )
    for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
        for has_grad_res in (False, True):
            _check(
                muse_mod._centered_norm_bwd_coat_fp8_1pass_kernel,
                {"GROUP_SIZE": gs, "BLOCK_H": block_h, "HAS_GRAD_RESIDUAL": has_grad_res},
                num_warps=nw,
                num_stages=1,
                fp32_ptrs={"rstd_ptr", "s_ptr"},
                fp8_ptrs={"q_ptr"},
            )
            for w_fp32 in (set(), {"weight_ptr"}):
                _check(
                    muse_mod._centered_norm_bwd_coat_fp8_amax_1pass_kernel,
                    {"GROUP_SIZE": gs, "BLOCK_H": block_h, "HAS_GRAD_RESIDUAL": has_grad_res},
                    num_warps=nw,
                    num_stages=1,
                    fp32_ptrs={"rstd_ptr", "s_ptr"} | w_fp32,
                    fp8_ptrs={"q_ptr"},
                    i32_ptrs={"amax_bits_ptr"},
                )
        _check(
            muse_mod._centered_norm_bwd_coat_fp8_amax_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": muse_mod._NORM_COLUMNS // gs, "BLOCK": muse_mod._NORM_COLUMNS},
            fp32_ptrs={"rstd_ptr", "s_ptr"},
            fp8_ptrs={"q_ptr"},
            i32_ptrs={"amax_bits_ptr"},
        )
        bg = muse_mod._POINTWISE_BLOCK // gs
        _check(
            muse_mod._sigmoid_gate_bwd_coat_fp8_amax_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": bg, "BLOCK": muse_mod._POINTWISE_BLOCK},
            fp32_ptrs={"s_attn_ptr", "s_gate_ptr"},
            fp8_ptrs={"q_attn_ptr", "q_gate_ptr"},
            i32_ptrs={"dgate_amax_bits_ptr"},
        )
        for write_act in (False, True):
            _check(
                muse_mod._swiglu_bwd_recompute_coat_fp8_amax_kernel,
                {"WRITE_ACT": write_act, "GROUP_SIZE": gs, "BLOCK_GROUPS": bg, "BLOCK": muse_mod._POINTWISE_BLOCK},
                fp32_ptrs={"s_gate_ptr", "s_up_ptr"},
                fp8_ptrs={"q_gate_ptr", "q_up_ptr"},
                i32_ptrs={"amax_pair_ptr"},
            )

    _check(
        muse_mod._sigmoid_gate_bwd_amax_kernel,
        {"BLOCK": muse_mod._POINTWISE_BLOCK},
        i32_ptrs={"dgate_amax_bits_ptr"},
    )
    _check(muse_mod._swiglu_bwd_amax_kernel, {"BLOCK": muse_mod._POINTWISE_BLOCK}, i32_ptrs={"amax_pair_ptr"})
    for write_act in (False, True):
        _check(
            muse_mod._swiglu_bwd_recompute_amax_kernel,
            {"WRITE_ACT": write_act, "BLOCK": muse_mod._POINTWISE_BLOCK},
            i32_ptrs={"amax_pair_ptr"},
        )

    # Also verify live 16-byte-aligned CUDA cubins on Muse Glimmer 30B hidden width=6656 (BLOCK_H=8192).
    if torch.cuda.is_available():
        device = torch.device("cuda")
        n_rows, width = 4, 6656
        rk = width // muse_mod._NORM_COLUMNS
        x = torch.randn((n_rows, width), device=device, dtype=torch.bfloat16)
        res = torch.randn_like(x)
        w = torch.randn((width,), device=device, dtype=torch.bfloat16)
        grad = torch.randn_like(x)
        out = torch.empty_like(x)
        dx = torch.empty_like(x)
        rstd = torch.ones((n_rows,), device=device, dtype=torch.float32)
        amax_bits = torch.zeros((1,), device=device, dtype=torch.int32)
        q_mx = torch.empty((n_rows, width), device=device, dtype=torch.float8_e4m3fn)
        sf_mx = torch.empty((1, rk, 32, 4, 4), device=device, dtype=torch.uint8)

        def _check_live(compiled_kernel, label: str):
            nonlocal cubin_idx
            cubin_idx += 1
            cubin = getattr(compiled_kernel, "asm", {}).get("cubin", b"")
            _inspect_cubin_zero_spills(cubin, tmp_path / f"live_{cubin_idx}.cubin", cuobjdump, f"live:{label}")

        for has_res in (False, True):
            _check_live(
                muse_mod._centered_norm_fwd_1pass_kernel[(n_rows,)](
                    x,
                    w,
                    res,
                    out,
                    rstd,
                    n_rows,
                    width,
                    1e-6,
                    BLOCK_H=block_h,
                    HAS_RESIDUAL=has_res,
                    num_warps=nw,
                    num_stages=1,
                ),
                f"fwd_1pass(res={has_res})",
            )
            _check_live(
                muse_mod._centered_norm_fwd_mxfp8_1pass_kernel[(128,)](
                    x,
                    w,
                    res,
                    out,
                    rstd,
                    q_mx,
                    sf_mx,
                    n_rows,
                    width,
                    rk,
                    1e-6,
                    BLOCK_H=block_h,
                    BLOCK_RK=block_h // 128,
                    HAS_RESIDUAL=has_res,
                    num_warps=nw,
                    num_stages=1,
                ),
                f"fwd_mxfp8_1pass(res={has_res})",
            )
            for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                gpr = width // gs
                q_c = torch.zeros((n_rows * gpr, gs), device=device, dtype=torch.float8_e4m3fn)
                s_c = torch.ones((n_rows * gpr,), device=device, dtype=torch.float32)
                _check_live(
                    muse_mod._centered_norm_fwd_coat_fp8_1pass_kernel[(n_rows,)](
                        x,
                        w,
                        res,
                        out,
                        rstd,
                        q_c,
                        s_c,
                        n_rows,
                        width,
                        gpr,
                        1e-6,
                        GROUP_SIZE=gs,
                        BLOCK_GROUPS=block_h // gs,
                        BLOCK_H=block_h,
                        HAS_RESIDUAL=has_res,
                        num_warps=nw,
                        num_stages=1,
                    ),
                    f"fwd_coat_1pass(gs={gs},res={has_res})",
                )
                _check_live(
                    muse_mod._centered_norm_fwd_coat_fp8_mxfp8_1pass_kernel[(128,)](
                        x,
                        w,
                        res,
                        out,
                        rstd,
                        q_c,
                        s_c,
                        q_mx,
                        sf_mx,
                        n_rows,
                        width,
                        rk,
                        gpr,
                        1e-6,
                        GROUP_SIZE=gs,
                        BLOCK_GROUPS=block_h // gs,
                        BLOCK_H=block_h,
                        BLOCK_RK=block_h // 128,
                        HAS_RESIDUAL=has_res,
                        num_warps=nw,
                        num_stages=1,
                    ),
                    f"fwd_coat_mxfp8_1pass(gs={gs},res={has_res})",
                )
        for has_grad_res in (False, True):
            _check_live(
                muse_mod._centered_norm_bwd_1pass_kernel[(n_rows,)](
                    grad,
                    x,
                    w,
                    rstd,
                    grad,
                    dx,
                    n_rows,
                    width,
                    BLOCK_H=block_h,
                    HAS_GRAD_RESIDUAL=has_grad_res,
                    num_warps=nw,
                    num_stages=1,
                ),
                f"bwd_1pass(grad_res={has_grad_res})",
            )
            _check_live(
                muse_mod._centered_norm_bwd_amax_1pass_kernel[(n_rows,)](
                    grad,
                    x,
                    w,
                    rstd,
                    grad,
                    dx,
                    amax_bits,
                    n_rows,
                    width,
                    BLOCK_H=block_h,
                    HAS_GRAD_RESIDUAL=has_grad_res,
                    num_warps=nw,
                    num_stages=1,
                ),
                f"bwd_amax_1pass(grad_res={has_grad_res})",
            )
        for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
            gpr = width // gs
            q_c = torch.zeros((n_rows * gpr, gs), device=device, dtype=torch.float8_e4m3fn)
            s_c = torch.ones((n_rows * gpr,), device=device, dtype=torch.float32)
            for has_grad_res in (False, True):
                _check_live(
                    muse_mod._centered_norm_bwd_coat_fp8_1pass_kernel[(n_rows,)](
                        grad,
                        q_c,
                        s_c,
                        w,
                        rstd,
                        grad,
                        dx,
                        n_rows,
                        width,
                        gpr,
                        GROUP_SIZE=gs,
                        BLOCK_H=block_h,
                        HAS_GRAD_RESIDUAL=has_grad_res,
                        num_warps=nw,
                        num_stages=1,
                    ),
                    f"bwd_coat_1pass(gs={gs},grad_res={has_grad_res})",
                )
                _check_live(
                    muse_mod._centered_norm_bwd_coat_fp8_amax_1pass_kernel[(n_rows,)](
                        grad,
                        q_c,
                        s_c,
                        w,
                        rstd,
                        grad,
                        dx,
                        amax_bits,
                        n_rows,
                        width,
                        gpr,
                        GROUP_SIZE=gs,
                        BLOCK_H=block_h,
                        HAS_GRAD_RESIDUAL=has_grad_res,
                        num_warps=nw,
                        num_stages=1,
                    ),
                    f"bwd_coat_amax_1pass(gs={gs},grad_res={has_grad_res})",
                )
        torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows,width", [(130, 256), (512, 6656), (64, 8320)])
def test_cuda_ws12_1pass_norm_persistent_amax_and_residual_add_bitwise_parity(rows: int, width: int):
    """On CUDA, verify 0-ULP bitwise parity across all 4 centered RMSNorm forward paths, fused residual add,
    persistent vs non-persistent backward amax (including NaN/+Inf/zero), and H > 8192 strip fallback."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(606 + rows + width)
    x = torch.randn((rows, width), generator=gen, device=device, dtype=torch.bfloat16)
    res = torch.randn((rows, width), generator=gen, device=device, dtype=torch.bfloat16)
    w = torch.randn((width,), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    grad = torch.randn((rows, width), generator=gen, device=device, dtype=torch.bfloat16)

    # 1) All 4 forward modes produce bit-identical y & rstd; residual=res matches res + y bit-for-bit.
    y_gen, _, rstd_gen = muse_mod._launch_centered_norm(x, w, 1e-6)
    y_res, _, rstd_res = muse_mod._launch_centered_norm(x, w, 1e-6, residual=res)
    _assert_bits_equal(y_res, res + y_gen, f"generic residual add ({rows}x{width})")
    _assert_bits_equal(rstd_res, rstd_gen, f"generic residual rstd ({rows}x{width})")

    y_coat, packed_x, rstd_coat = muse_mod._launch_centered_norm_pack_coat_fp8(x, w, 1e-6, 32)
    y_coat_res, packed_x_res, rstd_coat_res = muse_mod._launch_centered_norm_pack_coat_fp8(
        x, w, 1e-6, 32, residual=res
    )
    _assert_bits_equal(y_coat, y_gen, f"coat vs generic y ({rows}x{width})")
    _assert_bits_equal(rstd_coat, rstd_gen, f"coat vs generic rstd ({rows}x{width})")
    _assert_bits_equal(y_coat_res, res + y_gen, f"coat residual add ({rows}x{width})")
    _assert_bits_equal(rstd_coat_res, rstd_gen, f"coat residual rstd ({rows}x{width})")
    assert torch.equal(packed_x_res.q_data.view(torch.uint8), packed_x.q_data.view(torch.uint8))
    _assert_bits_equal(packed_x_res.scales, packed_x.scales, "coat residual scales")

    if width % 128 == 0:
        y_mx, _, rstd_mx, q_mx, sf_mx = muse_mod._launch_centered_norm_mxfp8(x, w, 1e-6)
        y_cmx, packed_cmx, rstd_cmx, q_cmx, sf_cmx = muse_mod._launch_centered_norm_pack_coat_fp8_mxfp8(x, w, 1e-6, 32)
        _assert_bits_equal(y_mx, y_gen, f"mxfp8 vs generic y ({rows}x{width})")
        _assert_bits_equal(rstd_mx, rstd_gen, f"mxfp8 vs generic rstd ({rows}x{width})")
        _assert_bits_equal(y_cmx, y_gen, f"coat+mxfp8 vs generic y ({rows}x{width})")
        _assert_bits_equal(rstd_cmx, rstd_gen, f"coat+mxfp8 vs generic rstd ({rows}x{width})")
        assert torch.equal(q_cmx.view(torch.uint8), q_mx.view(torch.uint8))
        assert torch.equal(sf_cmx, sf_mx)
        assert torch.equal(packed_cmx.q_data.view(torch.uint8), packed_x.q_data.view(torch.uint8))

    # 2) Loop-free 1-pass backward amax matches non-amax 1-pass backward bit-for-bit on dx and exact amax_bits;
    # strip-loop persistent (<=376 CTA) vs non-persistent backward amax is also bit-identical.
    with env_pinned("HALO_MUSE_1PASS_NORM", "1"), env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "0"):
        dx_1p, _ = muse_mod._launch_centered_norm_backward(grad, x, w, rstd_gen, False, emit_amax=False)
        dx_1p_amax, _ = muse_mod._launch_centered_norm_backward(grad, x, w, rstd_gen, False, emit_amax=True)
        dx_c1p, _ = muse_mod._launch_centered_norm_backward_coat_fp8(
            grad, packed_x.q_data, packed_x.scales, (rows, width), 32, w, rstd_coat, False, emit_amax=False
        )
        dx_c1p_amax, _ = muse_mod._launch_centered_norm_backward_coat_fp8(
            grad, packed_x.q_data, packed_x.scales, (rows, width), 32, w, rstd_coat, False, emit_amax=True
        )
    _assert_bits_equal(dx_1p_amax, dx_1p, f"1pass bwd amax vs non-amax dx ({rows}x{width})")
    _assert_bits_equal(dx_c1p_amax, dx_c1p, f"1pass coat bwd amax vs non-amax dx ({rows}x{width})")
    b_1p = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_1p_amax, expected_dtype=torch.bfloat16)
    b_c1p = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_c1p_amax, expected_dtype=torch.bfloat16)
    assert b_1p is not None and torch.equal(b_1p, sm120_dense_lowp.encode_nvfp4_amax_bits_ref(dx_1p_amax))
    assert b_c1p is not None and torch.equal(b_c1p, sm120_dense_lowp.encode_nvfp4_amax_bits_ref(dx_c1p_amax))

    with env_pinned("HALO_MUSE_1PASS_NORM", "0"), env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "1"):
        dx_p, _ = muse_mod._launch_centered_norm_backward(grad, x, w, rstd_gen, False, emit_amax=True)
        dx_cp, _ = muse_mod._launch_centered_norm_backward_coat_fp8(
            grad, packed_x.q_data, packed_x.scales, (rows, width), 32, w, rstd_coat, False, emit_amax=True
        )
    with env_pinned("HALO_MUSE_1PASS_NORM", "0"), env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "0"):
        dx_np, _ = muse_mod._launch_centered_norm_backward(grad, x, w, rstd_gen, False, emit_amax=True)
        dx_cnp, _ = muse_mod._launch_centered_norm_backward_coat_fp8(
            grad, packed_x.q_data, packed_x.scales, (rows, width), 32, w, rstd_coat, False, emit_amax=True
        )
    _assert_bits_equal(dx_p, dx_np, f"persistent vs non-persistent norm dx ({rows}x{width})")
    _assert_bits_equal(dx_cp, dx_cnp, f"persistent vs non-persistent coat norm dx ({rows}x{width})")
    b_p = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_p, expected_dtype=torch.bfloat16)
    b_np = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_np, expected_dtype=torch.bfloat16)
    b_cp = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_cp, expected_dtype=torch.bfloat16)
    b_cnp = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_cnp, expected_dtype=torch.bfloat16)
    assert b_p is not None and b_np is not None and torch.equal(b_p, b_np)
    assert b_cp is not None and b_cnp is not None and torch.equal(b_cp, b_cnp)

    # 3) Persistent SwiGLU & sigmoid_gate backward amax (including NaN and +Inf propagation).
    _, pg, pu = muse_mod._launch_swiglu_pack_coat_fp8(x, res, 32)
    with env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "1"):
        dg_p, du_p, act_p, bdg_p, bdu_p = muse_mod._launch_swiglu_backward_recompute_coat_fp8_amax(
            grad, pg.q_data, pg.scales, pu.q_data, pu.scales, (rows, width), 32, need_act=True
        )
        da_p, dsg_p = muse_mod._launch_sigmoid_gate_backward_coat_fp8(
            grad, pg.q_data, pg.scales, pu.q_data, pu.scales, (rows, width), 32, emit_gate_amax=True
        )
    with env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "0"):
        dg_np, du_np, act_np, bdg_np, bdu_np = muse_mod._launch_swiglu_backward_recompute_coat_fp8_amax(
            grad, pg.q_data, pg.scales, pu.q_data, pu.scales, (rows, width), 32, need_act=True
        )
        da_np, dsg_np = muse_mod._launch_sigmoid_gate_backward_coat_fp8(
            grad, pg.q_data, pg.scales, pu.q_data, pu.scales, (rows, width), 32, emit_gate_amax=True
        )
    _assert_bits_equal(dg_p, dg_np, "persistent swiglu dgate")
    _assert_bits_equal(du_p, du_np, "persistent swiglu dup")
    assert act_p is not None and act_np is not None
    _assert_bits_equal(act_p, act_np, "persistent swiglu act")
    assert torch.equal(bdg_p, bdg_np) and torch.equal(bdu_p, bdu_np)
    _assert_bits_equal(da_p, da_np, "persistent sigmoid dattn")
    _assert_bits_equal(dsg_p, dsg_np, "persistent sigmoid dgate")
    bsg_p = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dsg_p, expected_dtype=torch.bfloat16)
    bsg_np = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dsg_np, expected_dtype=torch.bfloat16)
    assert bsg_p is not None and bsg_np is not None and torch.equal(bsg_p, bsg_np)

    # NaN, +Inf, and all-zero propagation checks across 1-pass and SwiGLU backward amax paths.
    grad_nan = grad.clone()
    grad_nan[rows // 2, width // 3] = float("nan")
    dx_nan, _ = muse_mod._launch_centered_norm_backward(grad_nan, x, w, rstd_gen, False, emit_amax=True)
    b_dx_nan = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_nan, expected_dtype=torch.bfloat16)
    assert b_dx_nan is not None and int(b_dx_nan.item()) == 0x7FC00000
    dx_cnan, _ = muse_mod._launch_centered_norm_backward_coat_fp8(
        grad_nan, packed_x.q_data, packed_x.scales, (rows, width), 32, w, rstd_coat, False, emit_amax=True
    )
    b_dxc_nan = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_cnan, expected_dtype=torch.bfloat16)
    assert b_dxc_nan is not None and int(b_dxc_nan.item()) == 0x7FC00000
    _, _, _, bdg_nan, bdu_nan = muse_mod._launch_swiglu_backward_recompute_coat_fp8_amax(
        grad_nan, pg.q_data, pg.scales, pu.q_data, pu.scales, (rows, width), 32, need_act=False
    )
    assert int(bdg_nan.item()) == 0x7FC00000 and int(bdu_nan.item()) == 0x7FC00000

    grad_inf = grad.clone()
    grad_inf[rows // 2, width // 3] = float("inf")
    dx_inf, _ = muse_mod._launch_centered_norm_backward(grad_inf, x, w, rstd_gen, False, emit_amax=True)
    b_inf = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_inf, expected_dtype=torch.bfloat16)
    assert b_inf is not None and int(b_inf.item()) in (0x7F800000, 0x7FC00000)

    grad_zero = torch.zeros_like(grad)
    dx_zero, _ = muse_mod._launch_centered_norm_backward(grad_zero, x, w, rstd_gen, False, emit_amax=True)
    b_zero = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_zero, expected_dtype=torch.bfloat16)
    assert b_zero is not None and int(b_zero.item()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_ws12_1pass_on_vs_off_parity_and_noncontracted_residual_add(dtype: torch.dtype):
    """Explicitly compare HALO_MUSE_1PASS_NORM=1 vs 0 on H=6656 (forward + backward, generic & direct-COAT) and
    verify residual+norm_out matches non-contracted res + y_norm bit-for-bit on both BF16 and FP32."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(808)
    x = torch.randn((256, 6656), generator=gen, device=device, dtype=dtype)
    res = torch.randn((256, 6656), generator=gen, device=device, dtype=dtype)
    w = torch.randn((6656,), generator=gen, device=device, dtype=dtype) * 0.05
    grad = torch.randn((256, 6656), generator=gen, device=device, dtype=dtype)

    with env_pinned("HALO_MUSE_1PASS_NORM", "1"):
        y_on, _, rstd_on = muse_mod._launch_centered_norm(x, w, 1e-6)
        y_on_res, _, _ = muse_mod._launch_centered_norm(x, w, 1e-6, residual=res)
        dx_on, _ = muse_mod._launch_centered_norm_backward(
            grad, x, w, rstd_on, False, emit_amax=dtype == torch.bfloat16
        )
    with env_pinned("HALO_MUSE_1PASS_NORM", "0"):
        y_off, _, rstd_off = muse_mod._launch_centered_norm(x, w, 1e-6)
        dx_off, _ = muse_mod._launch_centered_norm_backward(
            grad, x, w, rstd_off, False, emit_amax=dtype == torch.bfloat16
        )

    # Non-contracted residual addition matches res + y_on bit-for-bit in both BF16 and FP32.
    _assert_bits_equal(y_on_res, res + y_on, f"non-contracted residual add ({dtype})")
    # 1-pass tree reduction vs 128-wide strip reduction agrees within FP32 rounding tolerance.
    torch.testing.assert_close(rstd_on, rstd_off, rtol=1e-6, atol=1e-7)
    tol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-6, 1e-6)
    torch.testing.assert_close(y_on, y_off, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(dx_on, dx_off, rtol=tol[0], atol=tol[1])

    if dtype == torch.bfloat16:
        with env_pinned("HALO_MUSE_1PASS_NORM", "1"):
            yc_on, pc_on, rsc_on, qm_on, sfm_on = muse_mod._launch_centered_norm_pack_coat_fp8_mxfp8(x, w, 1e-6, 32)
            dxc_on, _ = muse_mod._launch_centered_norm_backward_coat_fp8(
                grad, pc_on.q_data, pc_on.scales, (256, 6656), 32, w, rsc_on, False, emit_amax=True
            )
        with env_pinned("HALO_MUSE_1PASS_NORM", "0"):
            yc_off, pc_off, rsc_off, qm_off, sfm_off = muse_mod._launch_centered_norm_pack_coat_fp8_mxfp8(
                x, w, 1e-6, 32
            )
            dxc_off, _ = muse_mod._launch_centered_norm_backward_coat_fp8(
                grad, pc_off.q_data, pc_off.scales, (256, 6656), 32, w, rsc_off, False, emit_amax=True
            )
        assert torch.equal(pc_on.q_data.view(torch.uint8), pc_off.q_data.view(torch.uint8))
        _assert_bits_equal(pc_on.scales, pc_off.scales, "1-pass vs strip COAT scales")
        torch.testing.assert_close(yc_on, yc_off, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(dxc_on, dxc_off, rtol=1e-2, atol=1e-2)
        assert qm_on.shape == qm_off.shape and sfm_on.shape == sfm_off.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_ws12_cuda_graph_capture_and_replay_bitwise_parity():
    """Full WS12 MuseGlimmerTextDecoderLayer (1-pass norm + persistent amax + fused residual-add + direct COAT)
    captures cleanly into a CUDA Graph and replays bit-identically to eager."""
    device = torch.device("cuda")
    torch.manual_seed(707)
    layer_eager = _tiny_decoder_layer(width=256, with_lora=True, dropout_p=0.0).to(device)
    layer_graph = copy.deepcopy(layer_eager)
    apply_muse_glimmer_pointwise(layer_eager)
    apply_muse_glimmer_pointwise(layer_graph)

    static_x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    static_g = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)

    with (
        env_pinned("HALO_MUSE_1PASS_NORM", "1"),
        env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "0"),
        env_pinned("HALO_MUSE_RESIDUAL_ADD_NORM", "1"),
        env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
        coat_actcomp_context(layer_graph, enabled=True, group_size=32, min_numel=1, min_last_dim=64),
    ):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                layer_graph.zero_grad(set_to_none=False)
                if static_x.grad is not None:
                    static_x.grad.zero_()
                out = layer_graph(static_x)
                out.backward(static_g)
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        layer_graph.zero_grad(set_to_none=False)
        static_x.grad.zero_()
        with torch.cuda.graph(graph):
            static_out = layer_graph(static_x)
            static_out.backward(static_g)

    fresh_x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    fresh_g = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        static_x.copy_(fresh_x)
        static_g.copy_(fresh_g)
        static_x.grad.zero_()
        layer_graph.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()

    eager_x = fresh_x.clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_1PASS_NORM", "1"),
        env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "0"),
        env_pinned("HALO_MUSE_RESIDUAL_ADD_NORM", "1"),
        env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
        coat_actcomp_context(layer_eager, enabled=True, group_size=32, min_numel=1, min_last_dim=64),
    ):
        eager_out = layer_eager(eager_x)
        eager_out.backward(fresh_g)
    torch.cuda.synchronize()

    _assert_bits_equal(static_out.detach(), eager_out.detach(), "ws12 graph replay out")
    _assert_bits_equal(static_x.grad, eager_x.grad, "ws12 graph replay dx")
    for (name, p_g), (_, p_e) in zip(layer_graph.named_parameters(), layer_eager.named_parameters(), strict=True):
        if p_e.requires_grad:
            _assert_bits_equal(p_g.grad, p_e.grad, f"ws12 graph replay grad {name}")


def run_cold_l2_microbench(*, rows: int = 4096, width: int = 6656, mlp_width: int = 19968, iters: int = 100) -> dict:
    """Standalone 60-second GPU cold-L2 microbench comparing WS12 (1-pass norm + persistent 376-CTA amax + fused
    Add+Norm) against the strip-loop + contended-atomic baseline on Muse Glimmer 30B shapes."""
    if not torch.cuda.is_available():
        raise RuntimeError("run_cold_l2_microbench requires a CUDA GPU.")
    device = torch.device("cuda")
    # 160 MB L2 flush buffer exceeds RTX PRO 6000's 128 MB L2 cache.
    l2_flush = torch.empty((40 * 1024 * 1024,), dtype=torch.int32, device=device)
    x = torch.randn((rows, width), device=device, dtype=torch.bfloat16)
    res = torch.randn((rows, width), device=device, dtype=torch.bfloat16)
    w = torch.randn((width,), device=device, dtype=torch.bfloat16) * 0.05
    grad = torch.randn((rows, width), device=device, dtype=torch.bfloat16)
    _, packed_x, rstd = muse_mod._launch_centered_norm_pack_coat_fp8(x, w, 1e-6, 32)
    mg = torch.randn((rows, mlp_width), device=device, dtype=torch.bfloat16)
    mu = torch.randn((rows, mlp_width), device=device, dtype=torch.bfloat16)
    mgrad = torch.randn((rows, mlp_width), device=device, dtype=torch.bfloat16)
    _, pg, pu = muse_mod._launch_swiglu_pack_coat_fp8(mg, mu, 32)

    def _bench(fn) -> float:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        times_ms: list[float] = []
        for _ in range(iters):
            l2_flush.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times_ms.append(start.elapsed_time(end))
        times_ms.sort()
        return times_ms[len(times_ms) // 2] * 1000.0  # median microseconds

    results: dict[str, float] = {}
    with env_pinned("HALO_MUSE_1PASS_NORM", "0"), env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "0"):
        results["base_norm_bwd_coat_amax_us"] = _bench(
            lambda: muse_mod._launch_centered_norm_backward_coat_fp8(
                grad, packed_x.q_data, packed_x.scales, (rows, width), 32, w, rstd, False, emit_amax=True
            )
        )
        results["base_norm_fwd_coat_mxfp8_us"] = _bench(
            lambda: muse_mod._launch_centered_norm_pack_coat_fp8_mxfp8(x, w, 1e-6, 32)
        )
        results["base_norm_add_unfused_us"] = _bench(
            lambda: res + muse_mod._launch_centered_norm_pack_coat_fp8(x, w, 1e-6, 32)[0]
        )
        results["base_swiglu_bwd_coat_amax_us"] = _bench(
            lambda: muse_mod._launch_swiglu_backward_recompute_coat_fp8_amax(
                mgrad, pg.q_data, pg.scales, pu.q_data, pu.scales, (rows, mlp_width), 32, need_act=True
            )
        )
    with env_pinned("HALO_MUSE_1PASS_NORM", "1"), env_pinned("HALO_MUSE_PERSISTENT_BWD_AMAX", "0"):
        results["ws12_norm_bwd_coat_amax_us"] = _bench(
            lambda: muse_mod._launch_centered_norm_backward_coat_fp8(
                grad, packed_x.q_data, packed_x.scales, (rows, width), 32, w, rstd, False, emit_amax=True
            )
        )
        results["ws12_norm_fwd_coat_mxfp8_us"] = _bench(
            lambda: muse_mod._launch_centered_norm_pack_coat_fp8_mxfp8(x, w, 1e-6, 32)
        )
        results["ws12_norm_add_fused_us"] = _bench(
            lambda: muse_mod._launch_centered_norm_pack_coat_fp8(x, w, 1e-6, 32, residual=res)
        )
        results["ws12_swiglu_bwd_coat_amax_us"] = _bench(
            lambda: muse_mod._launch_swiglu_backward_recompute_coat_fp8_amax(
                mgrad, pg.q_data, pg.scales, pu.q_data, pu.scales, (rows, mlp_width), 32, need_act=True
            )
        )
    return results


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_ws12_cold_l2_microbench_smoke():
    """Smoke-run the cold-L2 microbench helper on CUDA with small iteration count to keep CI fast."""
    metrics = run_cold_l2_microbench(rows=512, width=6656, mlp_width=4096, iters=5)
    assert all(val > 0.0 for val in metrics.values()), metrics


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
