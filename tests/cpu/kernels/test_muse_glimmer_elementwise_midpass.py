#!/usr/bin/env python
"""CPU and CUDA-conditional tests for Muse Glimmer's elementwise MLP mid-pass, non-persistent 4096-element SwiGLU
backward Philox4x32-7 + amax recompute, and fused attention sigmoid-gate + o_proj MXFP8/Philox4x32-7 kernels."""

from __future__ import annotations

import ast
import copy
import inspect
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import triton
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

from halo import env as halo_env
from halo.env import env_pinned
from halo.kernels import muse_glimmer as muse_mod
from halo.kernels import sm120_dense_lowp as lowp_mod
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    CoatActCompStats,
    coat_actcomp_context,
)
from halo.kernels.fused_lora import fused_lora_linear
from halo.kernels.lora_dropout import (
    philox_dropout_fwd,
    reset_lora_dropout_seed_counter,
)
from halo.models.families import muse_glimmer as family_mod
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.models.peft_adapters import patch_peft_lora_linear

try:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
except Exception:  # pragma: no cover - CPU-only hosts without real Triton backend
    GPUTarget = None
    ASTSource = None


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, (
        f"shape/dtype mismatch ({label}): {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
    )
    if actual.dtype in (torch.bfloat16, torch.float16):
        assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)), label
    elif actual.dtype == torch.float32:
        assert torch.equal(actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)), label
    else:
        assert torch.equal(actual, expected), label


class _FakeCudaTensor:
    """Minimal tensor stand-in reporting CUDA metadata for launch-grid verification on CPU hosts."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16, dev_idx: int = 0):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type="cuda", index=dev_idx)
        self.is_cuda = True

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def contiguous(self):
        return self

    def is_contiguous(self) -> bool:
        return True

    def is_inference(self) -> bool:
        return False

    def copy_(self, _other):
        return self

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


def _tiny_muse_lora_layer(*, width: int = 256, inter: int = 512, dropout_p: float = 0.05) -> nn.Module:
    cfg = MuseGlimmerTextConfig(
        vocab_size=256,
        hidden_size=width,
        intermediate_size=inter,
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
    for param in layer.parameters():
        param.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=dropout_p,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    layer = get_peft_model(layer, lora_cfg).base_model.model
    layer.config = cfg
    patch_peft_lora_linear()
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.02)
    apply_muse_glimmer_pointwise(layer)
    return layer.train()


# --- 1. Env Switches ------------------------------------------------------------------------------------------------


def test_elementwise_midpass_and_oproj_env_switches(monkeypatch):
    for var in ("HALO_MUSE_MLP_MIDPASS_FUSION", "HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ"):
        monkeypatch.delenv(var, raising=False)
    assert halo_env.muse_mlp_midpass_fusion_enabled() is True
    assert halo_env.muse_sigmoid_gate_fuse_oproj_enabled() is True

    for off_val in ("0", "false", "off", "no"):
        monkeypatch.setenv("HALO_MUSE_MLP_MIDPASS_FUSION", off_val)
        monkeypatch.setenv("HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ", off_val)
        assert halo_env.muse_mlp_midpass_fusion_enabled() is False
        assert halo_env.muse_sigmoid_gate_fuse_oproj_enabled() is False

    for on_val in ("1", "true", "on", "yes"):
        monkeypatch.setenv("HALO_MUSE_MLP_MIDPASS_FUSION", on_val)
        monkeypatch.setenv("HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ", on_val)
        assert halo_env.muse_mlp_midpass_fusion_enabled() is True
        assert halo_env.muse_sigmoid_gate_fuse_oproj_enabled() is True

    for var in ("HALO_MUSE_MLP_MIDPASS_FUSION", "HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ"):
        monkeypatch.setenv(var, "invalid-value")
    assert halo_env.muse_mlp_midpass_fusion_enabled() is True
    assert halo_env.muse_sigmoid_gate_fuse_oproj_enabled() is True


# --- 2. AST & Structural Invariants (Zero tl.dot, Non-Persistent Exit-Only Amax, Full 4-Lane Philox) ---------------


def test_triton_kernels_ast_zero_dot_and_exit_only_amax():
    tree = ast.parse(inspect.getsource(muse_mod))
    fn_by_name = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    fwd_kernels = (
        "_swiglu_midpass_chunk",
        "_swiglu_midpass_fwd_kernel",
        "_sigmoid_gate_oproj_chunk",
        "_sigmoid_gate_fwd_oproj_kernel",
    )
    bwd_4096_kernels = {
        "_swiglu_bwd_recompute_4096_kernel": 2,
        "_swiglu_bwd_recompute_coat_fp8_4096_kernel": 2,
        "_sigmoid_gate_bwd_recompute_4096_kernel": 1,
        "_sigmoid_gate_bwd_recompute_coat_fp8_4096_kernel": 1,
    }

    def _is_attr_call(node: ast.AST, attr: str) -> bool:
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attr

    for name in fwd_kernels:
        fn = fn_by_name[name]
        dot_calls = [n for n in ast.walk(fn) if _is_attr_call(n, "dot")]
        assert not dot_calls, f"{name} must stay zero-tl.dot elementwise"

    for name in ("_swiglu_midpass_fwd_kernel", "_sigmoid_gate_fwd_oproj_kernel"):
        fn = fn_by_name[name]
        has_dns = any(
            isinstance(d, ast.Call) and any(kw.arg == "do_not_specialize" for kw in d.keywords)
            for d in fn.decorator_list
        )
        assert has_dns, f"{name} must declare do_not_specialize"
        # Verify all four Philox lanes k0..k3 are consumed (none discarded).
        kernel_obj = getattr(muse_mod, name)
        src = kernel_obj.src if isinstance(getattr(kernel_obj, "src", None), str) else inspect.getsource(kernel_obj)
        for lane in ("k0", "k1", "k2", "k3"):
            assert f"tl.where({lane}," in src, f"{name} must consume all 4 Philox lanes ({lane} missing)"

    for name, expected_atomics in bwd_4096_kernels.items():
        fn = fn_by_name[name]
        has_dns = any(
            isinstance(d, ast.Call) and any(kw.arg == "do_not_specialize" for kw in d.keywords)
            for d in fn.decorator_list
        )
        assert has_dns, f"{name} must declare do_not_specialize"
        loops = [n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))]
        assert any(isinstance(n, ast.For) for n in loops), f"{name} must iterate over SUB_TILES non-persistently"
        assert not any(isinstance(n, ast.While) for n in loops), f"{name} must be non-persistent (no while loop)"
        for loop in loops:
            assert not [n for n in ast.walk(loop) if _is_attr_call(n, "atomic_max")], (
                f"{name} must issue tl.atomic_max strictly outside its loop"
            )
        atomics = [n for n in ast.walk(fn) if _is_attr_call(n, "atomic_max")]
        assert len(atomics) == expected_atomics, f"{name}: {len(atomics)} != {expected_atomics}"


# --- 3. Launch Grid & Dispatch Verification (Zero GPU Required) ----------------------------------------------------


def test_launchers_grid_sizing_for_256_col_midpass_and_4096_bwd(monkeypatch):
    # Fail-loud guard on prequantized MXFP8 GEMM when weight has no MXFP8 cache (before monkeypatching torch.zeros).
    with pytest.raises(RuntimeError, match="sm120_dense_linear_fwd_prequantized"):
        lowp_mod.sm120_dense_linear_fwd_prequantized(
            torch.zeros((4, 128), dtype=torch.float8_e4m3fn),
            torch.zeros((1, 1, 32, 4, 4), dtype=torch.uint8),
            torch.zeros((128, 128), dtype=torch.bfloat16),
        )

    launches: list[tuple[str, tuple[int, ...], dict]] = []
    for kname in (
        "_swiglu_midpass_fwd_kernel",
        "_swiglu_bwd_recompute_4096_kernel",
        "_swiglu_bwd_recompute_coat_fp8_4096_kernel",
        "_sigmoid_gate_fwd_oproj_kernel",
        "_sigmoid_gate_bwd_recompute_4096_kernel",
        "_sigmoid_gate_bwd_recompute_coat_fp8_4096_kernel",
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

    seed = _FakeCudaTensor((1,), torch.int32)

    # 1) MLP mid-pass forward: aligned 256-col + non-multiple-of-256 tail (N=384, M=129) with MXFP8 & COAT.
    g_4k = _FakeCudaTensor((4096, 19968), torch.bfloat16)
    muse_mod._launch_swiglu_midpass_fwd(
        g_4k,
        g_4k,
        coat_group_size=32,
        emit_mxfp8=True,
        need_act_drop=True,
        lora_dtype=torch.bfloat16,
        dropout_p=0.05,
        seed_source=seed,
        save_seed_snap=True,
    )
    g_tail = _FakeCudaTensor((129, 384), torch.bfloat16)
    muse_mod._launch_swiglu_midpass_fwd(
        g_tail,
        g_tail,
        coat_group_size=32,
        emit_mxfp8=True,
        need_act_drop=True,
        lora_dtype=torch.bfloat16,
        dropout_p=0.0,
        seed_source=None,
        save_seed_snap=False,
    )
    assert [(n, g, kw["BLOCK_M"], kw["num_warps"], kw["num_stages"], kw["WRITE_ACT"]) for n, g, kw in launches] == [
        ("_swiglu_midpass_fwd_kernel", (512, 78), 8, 4, 1, False),
        ("_swiglu_midpass_fwd_kernel", (32, 2), 8, 4, 1, False),
    ]

    # 2) SwiGLU 4096-element backward recompute: 4x fewer CTAs than 1024-element tiles (19968 vs 79872).
    launches.clear()
    q_mlp = _FakeCudaTensor((4096 * 624, 32), torch.float8_e4m3fn)
    s_mlp = _FakeCudaTensor((4096 * 624,), torch.float32)
    muse_mod._launch_swiglu_backward_recompute_4096(
        g_4k,
        g_4k,
        g_4k,
        need_act=True,
        dropout_p=0.05,
        seed_snap=seed,
        act_dtype=torch.bfloat16,
        emit_amax=True,
    )
    muse_mod._launch_swiglu_backward_recompute_coat_fp8_4096(
        g_4k,
        q_mlp,
        s_mlp,
        q_mlp,
        s_mlp,
        (4096, 19968),
        32,
        need_act=True,
        dropout_p=0.05,
        seed_snap=seed,
        act_dtype=torch.bfloat16,
        emit_amax=True,
    )
    assert [(n, g, kw["SUB_BLOCK"], kw["SUB_TILES"], kw["num_warps"]) for n, g, kw in launches] == [
        ("_swiglu_bwd_recompute_4096_kernel", (19968,), 1024, 4, 4),
        ("_swiglu_bwd_recompute_coat_fp8_4096_kernel", (19968,), 1024, 4, 4),
    ]

    # 3) SigmoidGate o_proj forward (256-col) & 4096-element backward (4096 CTAs vs 16384).
    launches.clear()
    a_4k = _FakeCudaTensor((4096, 4096), torch.bfloat16)
    q_attn = _FakeCudaTensor((4096 * 128, 32), torch.float8_e4m3fn)
    s_attn = _FakeCudaTensor((4096 * 128,), torch.float32)
    muse_mod._launch_sigmoid_gate_fwd_oproj(
        a_4k,
        a_4k,
        coat_group_size=32,
        emit_mxfp8=True,
        need_drop=True,
        lora_dtype=torch.bfloat16,
        dropout_p=0.05,
        seed_source=seed,
        save_seed_snap=True,
    )
    muse_mod._launch_sigmoid_gate_backward_recompute_4096(
        a_4k,
        a_4k,
        a_4k,
        need_out=True,
        dropout_p=0.05,
        seed_snap=seed,
        out_dtype=torch.bfloat16,
        emit_gate_amax=True,
    )
    muse_mod._launch_sigmoid_gate_backward_recompute_coat_fp8_4096(
        a_4k,
        q_attn,
        s_attn,
        q_attn,
        s_attn,
        (4096, 4096),
        32,
        need_out=True,
        dropout_p=0.05,
        seed_snap=seed,
        out_dtype=torch.bfloat16,
        emit_gate_amax=True,
    )
    assert [(n, g, kw["num_warps"]) for n, g, kw in launches] == [
        ("_sigmoid_gate_fwd_oproj_kernel", (512, 16), 4),
        ("_sigmoid_gate_bwd_recompute_4096_kernel", (4096,), 4),
        ("_sigmoid_gate_bwd_recompute_coat_fp8_4096_kernel", (4096,), 4),
    ]


# --- 4. CPU Bit-Exact Parity: MLP Mid-Pass, SwiGLU Backward, & SigmoidGate o_proj ----------------------------------


@pytest.mark.parametrize("coat_gs", [None, COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("has_lora", [True, False])
@pytest.mark.parametrize("shape", [(7, 256), (5, 300), (9, 144), (1, 512), (0, 256)])
@pytest.mark.parametrize("split_flag", ["0", "1"])
def test_cpu_fused_swiglu_down_proj_midpass_bitwise_parity(
    coat_gs: int | None,
    dropout_p: float,
    has_lora: bool,
    shape: tuple[int, int],
    split_flag: str,
):
    m_rows, n_dim = shape
    if not has_lora and dropout_p > 0.0:
        pytest.skip("dropout only applies with LoRA")
    if coat_gs is not None and (n_dim % coat_gs != 0 or m_rows == 0):
        pytest.skip("shape incompatible with COAT group size")

    torch.manual_seed(101)
    hidden = 64
    rank = 72  # Deliberately > 64 to prove zero-tl.dot mid-pass has no rank<=64 ceiling.
    gate_0 = torch.randn((m_rows, n_dim), dtype=torch.bfloat16)
    up_0 = torch.randn((m_rows, n_dim), dtype=torch.bfloat16)
    w_down_0 = torch.randn((hidden, n_dim), dtype=torch.bfloat16) * 0.05
    b_down_0 = torch.randn((hidden,), dtype=torch.bfloat16) * 0.01
    w_a_0 = torch.randn((rank, n_dim), dtype=torch.bfloat16) * 0.05 if has_lora else None
    w_b_0 = torch.randn((hidden, rank), dtype=torch.bfloat16) * 0.05 if has_lora else None
    b_b_0 = torch.randn((hidden,), dtype=torch.bfloat16) * 0.01 if has_lora else None
    grad_out = torch.randn((m_rows, hidden), dtype=torch.bfloat16)

    def _run(midpass_flag: str):
        torch.manual_seed(777)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 4242)
        gate = gate_0.clone().requires_grad_(True)
        up = up_0.clone().requires_grad_(True)
        dg_bits_seen: list[torch.Tensor | None] = []
        du_bits_seen: list[torch.Tensor | None] = []
        gate.register_hook(lambda g: dg_bits_seen.append(lowp_mod.find_verified_nvfp4_amax_bits(g)))
        up.register_hook(lambda g: du_bits_seen.append(lowp_mod.find_verified_nvfp4_amax_bits(g)))
        w_down = nn.Parameter(w_down_0.clone(), requires_grad=not has_lora)
        b_down = nn.Parameter(b_down_0.clone(), requires_grad=not has_lora)
        w_a = nn.Parameter(w_a_0.clone(), requires_grad=True) if w_a_0 is not None else None
        w_b = nn.Parameter(w_b_0.clone(), requires_grad=True) if w_b_0 is not None else None
        b_b = nn.Parameter(b_b_0.clone(), requires_grad=True) if b_b_0 is not None else None
        protected = frozenset(
            p.untyped_storage().data_ptr()
            for p in (w_down, b_down, w_a, w_b, b_b)
            if p is not None and p.untyped_storage().data_ptr() != 0
        )
        with (
            env_pinned("HALO_MUSE_MLP_MIDPASS_FUSION", midpass_flag),
            env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", split_flag),
            coat_actcomp_context(
                None,
                enabled=coat_gs is not None,
                group_size=coat_gs or COAT_DEFAULT_GROUP_SIZE,
                min_numel=1,
                min_last_dim=16,
                protected_storage_ptrs=protected,
            ),
        ):
            out = muse_mod.fused_swiglu_down_proj(
                gate,
                up,
                w_down,
                b_down,
                w_a,
                w_b,
                b_b,
                scaling=2.0 if has_lora else 1.0,
                dropout_p=dropout_p,
                emit_bwd_amax=True,
            )
            out.backward(grad_out)
        dg_bits = dg_bits_seen[0] if dg_bits_seen else None
        du_bits = du_bits_seen[0] if du_bits_seen else None
        return (
            out.detach(),
            gate.grad,
            up.grad,
            w_down.grad,
            b_down.grad,
            w_a.grad if w_a is not None else None,
            w_b.grad if w_b is not None else None,
            b_b.grad if b_b is not None else None,
            dg_bits,
            du_bits,
        )

    ref = _run("0")
    cand = _run("1")
    for idx, label in enumerate(("out", "dgate", "dup", "dw_down", "db_down", "dw_a", "dw_b", "db_b")):
        if ref[idx] is None:
            assert cand[idx] is None, label
        else:
            _assert_bits_equal(cand[idx], ref[idx], label)
    if m_rows > 0:
        assert cand[8] is not None and cand[9] is not None
        _assert_bits_equal(cand[8], lowp_mod.encode_nvfp4_amax_bits_ref(cand[1]), "dgate amax bits")
        _assert_bits_equal(cand[9], lowp_mod.encode_nvfp4_amax_bits_ref(cand[2]), "dup amax bits")


def test_cpu_swiglu_down_proj_trainable_base_plus_lora_dropout_parity():
    """When both base weight and LoRA-A require grad with dropout > 0, base dW uses un-dropped act while LoRA dW_A
    uses Philox-dropped act (never conflating the two)."""
    torch.manual_seed(202)
    gate_0 = torch.randn((8, 256), dtype=torch.bfloat16)
    up_0 = torch.randn((8, 256), dtype=torch.bfloat16)
    w_d_0 = torch.randn((64, 256), dtype=torch.bfloat16) * 0.05
    w_a_0 = torch.randn((16, 256), dtype=torch.bfloat16) * 0.05
    w_b_0 = torch.randn((64, 16), dtype=torch.bfloat16) * 0.05
    grad_out = torch.randn((8, 64), dtype=torch.bfloat16)

    def _run(flag: str):
        torch.manual_seed(909)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 1337)
        gate = gate_0.clone().requires_grad_(True)
        up = up_0.clone().requires_grad_(True)
        dg_bits_seen: list[torch.Tensor | None] = []
        du_bits_seen: list[torch.Tensor | None] = []
        gate.register_hook(lambda g: dg_bits_seen.append(lowp_mod.find_verified_nvfp4_amax_bits(g)))
        up.register_hook(lambda g: du_bits_seen.append(lowp_mod.find_verified_nvfp4_amax_bits(g)))
        w_d = nn.Parameter(w_d_0.clone(), requires_grad=True)
        w_a = nn.Parameter(w_a_0.clone(), requires_grad=True)
        w_b = nn.Parameter(w_b_0.clone(), requires_grad=True)
        with env_pinned("HALO_MUSE_MLP_MIDPASS_FUSION", flag):
            out = muse_mod.fused_swiglu_down_proj(gate, up, w_d, None, w_a, w_b, None, 2.0, 0.1)
            out.backward(grad_out)
        return out.detach(), gate.grad, up.grad, w_d.grad, w_a.grad, w_b.grad

    for c, r in zip(_run("1"), _run("0"), strict=True):
        _assert_bits_equal(c, r, "trainable base + lora dropout")


@pytest.mark.parametrize("coat_gs", [None, COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("has_lora", [True, False])
@pytest.mark.parametrize("shape", [(7, 256), (5, 300), (0, 256)])
@pytest.mark.parametrize("freeze_inputs", [False, True])
def test_cpu_fused_sigmoid_gate_oproj_parity(
    coat_gs: int | None,
    dropout_p: float,
    has_lora: bool,
    shape: tuple[int, int],
    freeze_inputs: bool,
):
    m_rows, k_dim = shape
    if not has_lora and dropout_p > 0.0:
        pytest.skip("dropout only applies with LoRA")
    if dropout_p > 0.0 and k_dim % 256 != 0:
        pytest.skip("fused o_proj dropout requires K % 256 == 0")
    if coat_gs is not None and (k_dim % coat_gs != 0 or m_rows == 0):
        pytest.skip("shape incompatible with COAT group size")

    torch.manual_seed(303)
    out_dim = 64
    rank = 16
    attn_0 = torch.randn((m_rows, k_dim), dtype=torch.bfloat16)
    gate_0 = torch.randn((m_rows, k_dim), dtype=torch.bfloat16)
    w_o_0 = torch.randn((out_dim, k_dim), dtype=torch.bfloat16) * 0.05
    b_o_0 = torch.randn((out_dim,), dtype=torch.bfloat16) * 0.01
    w_a_0 = torch.randn((rank, k_dim), dtype=torch.bfloat16) * 0.05 if has_lora else None
    w_b_0 = torch.randn((out_dim, rank), dtype=torch.bfloat16) * 0.05 if has_lora else None
    b_b_0 = torch.randn((out_dim,), dtype=torch.bfloat16) * 0.01 if has_lora else None
    grad_out = torch.randn((m_rows, out_dim), dtype=torch.bfloat16)

    def _run_fused():
        torch.manual_seed(555)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 5150)
        attn = attn_0.clone().requires_grad_(not freeze_inputs)
        gate = gate_0.clone().requires_grad_(not freeze_inputs)
        dg_bits_seen: list[torch.Tensor | None] = []
        if not freeze_inputs:
            gate.register_hook(lambda g: dg_bits_seen.append(lowp_mod.find_verified_nvfp4_amax_bits(g)))
        w_o = nn.Parameter(w_o_0.clone(), requires_grad=not has_lora)
        b_o = nn.Parameter(b_o_0.clone(), requires_grad=not has_lora)
        w_a = nn.Parameter(w_a_0.clone(), requires_grad=True) if w_a_0 is not None else None
        w_b = nn.Parameter(w_b_0.clone(), requires_grad=True) if w_b_0 is not None else None
        b_b = nn.Parameter(b_b_0.clone(), requires_grad=True) if b_b_0 is not None else None
        protected = frozenset(
            p.untyped_storage().data_ptr()
            for p in (w_o, b_o, w_a, w_b, b_b)
            if p is not None and p.untyped_storage().data_ptr() != 0
        )
        stats = CoatActCompStats()
        with coat_actcomp_context(
            None,
            enabled=coat_gs is not None,
            group_size=coat_gs or COAT_DEFAULT_GROUP_SIZE,
            min_numel=1,
            min_last_dim=64,
            protected_storage_ptrs=protected,
            stats=stats,
        ):
            out = muse_mod.fused_sigmoid_gate_o_proj(
                attn,
                gate,
                w_o,
                b_o,
                w_a,
                w_b,
                b_b,
                scaling=2.0 if has_lora else 1.0,
                dropout_p=dropout_p,
                emit_gate_bwd_amax=True,
            )
            out.backward(grad_out)
        dg_bits = dg_bits_seen[0] if dg_bits_seen else None
        return (
            out.detach(),
            attn.grad,
            gate.grad,
            w_o.grad,
            b_o.grad,
            w_a.grad if w_a is not None else None,
            w_b.grad if w_b is not None else None,
            b_b.grad if b_b is not None else None,
            dg_bits,
            stats,
        )

    def _run_unfused():
        torch.manual_seed(555)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 5150)
        attn = attn_0.clone().requires_grad_(not freeze_inputs)
        gate = gate_0.clone().requires_grad_(not freeze_inputs)
        w_o = nn.Parameter(w_o_0.clone(), requires_grad=not has_lora)
        b_o = nn.Parameter(b_o_0.clone(), requires_grad=not has_lora)
        w_a = nn.Parameter(w_a_0.clone(), requires_grad=True) if w_a_0 is not None else None
        w_b = nn.Parameter(w_b_0.clone(), requires_grad=True) if w_b_0 is not None else None
        b_b = nn.Parameter(b_b_0.clone(), requires_grad=True) if b_b_0 is not None else None
        protected = frozenset(
            p.untyped_storage().data_ptr()
            for p in (w_o, b_o, w_a, w_b, b_b)
            if p is not None and p.untyped_storage().data_ptr() != 0
        )
        with coat_actcomp_context(
            None,
            enabled=coat_gs is not None,
            group_size=coat_gs or COAT_DEFAULT_GROUP_SIZE,
            min_numel=1,
            min_last_dim=64,
            protected_storage_ptrs=protected,
        ):
            gated = muse_mod.sigmoid_gate(attn, gate, emit_gate_bwd_amax=True)
            if has_lora:
                assert w_a is not None and w_b is not None and b_b is not None
                out = fused_lora_linear(gated, w_o, b_o, w_a, w_b, b_b, 2.0, dropout_p=dropout_p)
            else:
                out = torch.nn.functional.linear(gated, w_o, b_o)
            out.backward(grad_out)
        return (
            out.detach(),
            attn.grad,
            gate.grad,
            w_o.grad,
            b_o.grad,
            w_a.grad if w_a is not None else None,
            w_b.grad if w_b is not None else None,
            b_b.grad if b_b is not None else None,
        )

    fused = _run_fused()
    ref = _run_unfused()

    # Forward output, dattn, dgate, db_o, dw_b, db_b are ALWAYS bit-exact (even under COAT!).
    _assert_bits_equal(fused[0], ref[0], "o_proj out")
    if not freeze_inputs:
        _assert_bits_equal(fused[1], ref[1], "o_proj dattn")
        _assert_bits_equal(fused[2], ref[2], "o_proj dgate")
        if m_rows > 0:
            assert fused[8] is not None
            _assert_bits_equal(fused[8], lowp_mod.encode_nvfp4_amax_bits_ref(fused[2]), "dgate amax bits")
    else:
        assert fused[1] is None and fused[2] is None
    if has_lora:
        _assert_bits_equal(fused[6], ref[6], "o_proj dw_b")
        _assert_bits_equal(fused[7], ref[7], "o_proj db_b")
    else:
        _assert_bits_equal(fused[4], ref[4], "o_proj db_o")

    # Under COAT=OFF, dw_a / dw_o are bit-exact; under COAT=ON, fused recomputes o_in from direct-COAT (attn, gate)
    # without saving a redundant third COAT pack of o_in (so stats.packed_count == 2, cosine > 0.999).
    if coat_gs is None:
        if has_lora:
            _assert_bits_equal(fused[5], ref[5], "o_proj dw_a (non-COAT)")
        else:
            _assert_bits_equal(fused[3], ref[3], "o_proj dw_o (non-COAT)")
    else:
        assert fused[9].packed_count == 2
        if has_lora:
            cos = torch.nn.functional.cosine_similarity(
                fused[5].float().flatten(), ref[5].float().flatten(), dim=0
            ).item()
            assert cos > 0.999, f"o_proj dw_a COAT cosine too low: {cos}"
        else:
            cos = torch.nn.functional.cosine_similarity(
                fused[3].float().flatten(), ref[3].float().flatten(), dim=0
            ).item()
            assert cos > 0.999, f"o_proj dw_o COAT cosine too low: {cos}"


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_cpu_decoder_layer_dropout_recompute_scope_and_kill_switches(use_checkpoint: bool):
    """Full MuseGlimmerTextDecoderLayer with LoRA dropout=0.05 matches kill-switch OFF bit-for-bit both with and
    without non-reentrant RecomputeScope activation checkpointing."""
    torch.manual_seed(404)
    base_layer = _tiny_muse_lora_layer(width=256, inter=512, dropout_p=0.05)
    x_0 = torch.randn((2, 8, 256), dtype=torch.bfloat16)
    g_0 = torch.randn((2, 8, 256), dtype=torch.bfloat16)
    cos = torch.ones((1, 8, 64), dtype=torch.bfloat16)
    sin = torch.zeros((1, 8, 64), dtype=torch.bfloat16)

    def _run(flags_on: str):
        layer = copy.deepcopy(base_layer)
        apply_muse_glimmer_pointwise(layer)
        if use_checkpoint:
            install_recompute_scopes(layer)
        torch.manual_seed(888)
        reset_lora_dropout_seed_counter(torch.device("cpu"), 2026)
        x = x_0.clone().requires_grad_(True)
        with (
            env_pinned("HALO_MUSE_MLP_MIDPASS_FUSION", flags_on),
            env_pinned("HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ", flags_on),
        ):
            if use_checkpoint:
                out = checkpoint(lambda inp: layer(inp, position_embeddings=(cos, sin)), x, use_reentrant=False)
            else:
                out = layer(x, position_embeddings=(cos, sin))
            out.backward(g_0)
        grads = {name: p.grad.detach().clone() for name, p in layer.named_parameters() if p.requires_grad}
        return out.detach(), x.grad.detach(), grads

    out_off, dx_off, grads_off = _run("0")
    out_on, dx_on, grads_on = _run("1")

    _assert_bits_equal(out_on, out_off, "decoder layer out")
    _assert_bits_equal(dx_on, dx_off, "decoder layer dx")
    for name in grads_off:
        _assert_bits_equal(grads_on[name], grads_off[name], f"decoder layer grad {name}")


def test_cpu_midpass_autocast_fp32_weight_reuses_checked_cast_in_output_plan(monkeypatch):
    """Under BF16 autocast with a frozen FP32 down_proj weight, _down_proj_prepare_forward must carry the exact cast
    tensor validated by is_sm120_mxfp8_fwd_ready into _down_proj_compute_output so a second lookup cannot miss."""
    torch.manual_seed(515)
    gate = torch.randn((8, 256), dtype=torch.bfloat16)
    up = torch.randn((8, 256), dtype=torch.bfloat16)
    down_w_fp32 = torch.randn((64, 256), dtype=torch.float32)
    lora_a = torch.randn((8, 256), dtype=torch.bfloat16, requires_grad=True)
    lora_b = torch.randn((64, 8), dtype=torch.bfloat16, requires_grad=True)

    checked_weights: list[torch.Tensor] = []
    prequant_weights: list[torch.Tensor] = []

    def _fake_ready(_device, _dtype, _m, _n, weight, _bias):
        checked_weights.append(weight)
        return True

    def _fake_prequant(q_f8, _sf_u8, weight, _bias, *, out_dtype=torch.bfloat16):
        prequant_weights.append(weight)
        assert weight is checked_weights[-1], "output plan must reuse the exact cast tensor validated for MXFP8"
        return torch.zeros((q_f8.shape[0], weight.shape[0]), dtype=out_dtype, device=q_f8.device)

    monkeypatch.setattr(muse_mod, "is_sm120_mxfp8_fwd_ready", _fake_ready)
    monkeypatch.setattr(muse_mod, "sm120_dense_linear_fwd_prequantized", _fake_prequant)

    with env_pinned("HALO_MUSE_MLP_MIDPASS_FUSION", "1"), torch.autocast("cpu", dtype=torch.bfloat16):
        out = muse_mod.fused_swiglu_down_proj(gate, up, down_w_fp32, None, lora_a, lora_b, None, 1.0, 0.0)

    assert out.shape == (8, 64)
    assert len(checked_weights) == 1
    assert len(prequant_weights) == 1
    assert prequant_weights[0] is checked_weights[0]
    assert checked_weights[0].dtype == torch.bfloat16


def test_cpu_oproj_plain_linear_skips_fused_fast_path_when_weight_trainable(monkeypatch):
    """Plain wrapped o_proj only enters fused_sigmoid_gate_o_proj when its base parameters are frozen."""
    torch.manual_seed(616)
    cfg = MuseGlimmerTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=64,
        layer_types=["full_attention"],
        attention_bias=False,
    )
    layer = MuseGlimmerTextDecoderLayer(cfg, layer_idx=0).to(dtype=torch.bfloat16)
    apply_muse_glimmer_pointwise(layer)
    attn = layer.self_attn
    attn.train()

    fused_calls: list[bool] = []
    orig_fused = family_mod.fused_sigmoid_gate_o_proj

    def _spy_fused(*args, **kwargs):
        fused_calls.append(True)
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(family_mod, "is_sm120_plain_linear_wrapped", lambda mod: mod is attn.o_proj)
    monkeypatch.setattr(family_mod, "fused_sigmoid_gate_o_proj", _spy_fused)

    x = torch.randn((1, 4, 256), dtype=torch.bfloat16, requires_grad=True)
    cos = torch.ones((1, 4, 64), dtype=torch.bfloat16)
    sin = torch.zeros((1, 4, 64), dtype=torch.bfloat16)

    with env_pinned("HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ", "1"):
        attn.o_proj.weight.requires_grad_(True)
        attn(x, position_embeddings=(cos, sin), attention_mask=None)
        assert len(fused_calls) == 0, "trainable plain o_proj must stay on the existing wrapper"

        attn.o_proj.weight.requires_grad_(False)
        attn(x, position_embeddings=(cos, sin), attention_mask=None)
        assert len(fused_calls) == 1, "frozen wrapped plain o_proj must use fused_sigmoid_gate_o_proj"


def test_cpu_coat_on_routes_fwd_to_coat_pack_and_keeps_fused_fwd_for_coat_off(monkeypatch):
    """COAT=OFF uses the fused elementwise MLP mid-pass and o_proj forward kernels; COAT=ON keeps the lower-register
    COAT-pack forward kernels while still running the 4096-element COAT recompute backward kernels."""
    torch.manual_seed(717)
    g = torch.randn((8, 256), dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn((8, 256), dtype=torch.bfloat16, requires_grad=True)
    dw = nn.Parameter(torch.randn((64, 256), dtype=torch.bfloat16), requires_grad=False)
    wa = nn.Parameter(torch.randn((8, 256), dtype=torch.bfloat16))
    wb = nn.Parameter(torch.randn((64, 8), dtype=torch.bfloat16))
    grad_out = torch.randn((8, 64), dtype=torch.bfloat16)

    mlp_fwd_calls = 0
    oproj_fwd_calls = 0
    orig_mlp_fwd = muse_mod._swiglu_midpass_fwd_cpu
    orig_oproj_fwd = muse_mod._sigmoid_gate_fwd_oproj_cpu

    def _spy_mlp_fwd(*args, **kwargs):
        nonlocal mlp_fwd_calls
        mlp_fwd_calls += 1
        return orig_mlp_fwd(*args, **kwargs)

    def _spy_oproj_fwd(*args, **kwargs):
        nonlocal oproj_fwd_calls
        oproj_fwd_calls += 1
        return orig_oproj_fwd(*args, **kwargs)

    monkeypatch.setattr(muse_mod, "_swiglu_midpass_fwd_cpu", _spy_mlp_fwd)
    monkeypatch.setattr(muse_mod, "_sigmoid_gate_fwd_oproj_cpu", _spy_oproj_fwd)

    with (
        env_pinned("HALO_MUSE_MLP_MIDPASS_FUSION", "1"),
        env_pinned("HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ", "1"),
    ):
        # COAT=OFF -> both fused elementwise forward kernels run.
        muse_mod.fused_swiglu_down_proj(g, u, dw, None, wa, wb, None, 1.0, 0.05).backward(grad_out)
        muse_mod.fused_sigmoid_gate_o_proj(g, u, dw, None, wa, wb, None, 1.0, 0.05).backward(grad_out)
        assert mlp_fwd_calls == 1
        assert oproj_fwd_calls == 1

        # COAT=ON -> forward falls back to the lower-register COAT-pack path (0 fused-fwd calls), while backward
        # still executes the COAT recompute path cleanly.
        stats = CoatActCompStats()
        with coat_actcomp_context(group_size=COAT_DEFAULT_GROUP_SIZE, min_numel=0, min_last_dim=16, stats=stats):
            muse_mod.fused_swiglu_down_proj(g, u, dw, None, wa, wb, None, 1.0, 0.05).backward(grad_out)
            muse_mod.fused_sigmoid_gate_o_proj(g, u, dw, None, wa, wb, None, 1.0, 0.05).backward(grad_out)
        assert mlp_fwd_calls == 1
        assert oproj_fwd_calls == 1
        assert stats.packed_count == 4


# --- 5. CUDA-Gated Parity, CUDA Graph 2-Replay & SM120 Register Budget (<=96 regs, STACK:0, LOCAL:0) ---------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("coat_gs", [None, COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("shape", [(129, 256), (33, 512), (7, 384)])
def test_cuda_elementwise_midpass_and_bwd_4096_bitwise_parity(
    coat_gs: int | None, dropout_p: float, shape: tuple[int, int]
):
    device = torch.device("cuda")
    m_rows, n_dim = shape
    if dropout_p > 0.0 and n_dim % 256 != 0:
        pytest.skip("fused dropout requires N % 256 == 0")
    if coat_gs is not None and n_dim % coat_gs != 0:
        pytest.skip("shape incompatible with COAT group size")

    torch.manual_seed(601)
    gate = torch.randn((m_rows, n_dim), device=device, dtype=torch.bfloat16)
    up = torch.randn((m_rows, n_dim), device=device, dtype=torch.bfloat16)
    grad = torch.randn((m_rows, n_dim), device=device, dtype=torch.bfloat16)
    seed_src = torch.tensor([9911], dtype=torch.int32, device=device)

    act_bf16, act_drop, act_mxfp8, packed_g, packed_u, seed_snap = muse_mod._launch_swiglu_midpass_fwd(
        gate,
        up,
        coat_group_size=coat_gs,
        emit_mxfp8=True,
        need_act_drop=True,
        lora_dtype=torch.bfloat16,
        dropout_p=dropout_p,
        seed_source=seed_src if dropout_p > 0.0 else None,
        save_seed_snap=dropout_p > 0.0,
    )
    assert act_bf16 is None and act_mxfp8 is not None and act_drop is not None

    ref_act = muse_mod._swiglu_forward_2d(gate, up)
    ref_q, ref_sf = lowp_mod.quantize_mxfp8_blocked_ref(ref_act)
    _assert_bits_equal(act_mxfp8[0], ref_q, "midpass MXFP8 q")
    _assert_bits_equal(act_mxfp8[1], ref_sf, "midpass MXFP8 sf (incl. padding rows)")

    if dropout_p > 0.0:
        assert seed_snap is not None
        ref_drop, _ = philox_dropout_fwd(
            ref_act, dropout_p, out_dtype=torch.bfloat16, seed_source=seed_src, save_seed_snap=False
        )
        _assert_bits_equal(act_drop, ref_drop, "midpass Philox4x act_drop")
    else:
        _assert_bits_equal(act_drop, ref_act, "midpass act_drop (p=0)")

    # Verify 4096-element backward recompute + Philox + amax matches reference bitwise.
    if coat_gs is not None:
        assert packed_g is not None and packed_u is not None
        dg, du, act_bwd, dg_bits, du_bits = muse_mod._launch_swiglu_backward_recompute_coat_fp8_4096(
            grad,
            packed_g.q_data,
            packed_g.scales,
            packed_u.q_data,
            packed_u.scales,
            (m_rows, n_dim),
            coat_gs,
            need_act=True,
            dropout_p=dropout_p,
            seed_snap=seed_snap,
            act_dtype=torch.bfloat16,
            emit_amax=True,
        )
        ref_dg, ref_du, ref_act_bwd, ref_dg_bits, ref_du_bits = (
            muse_mod._launch_swiglu_backward_recompute_coat_fp8_amax(
                grad,
                packed_g.q_data,
                packed_g.scales,
                packed_u.q_data,
                packed_u.scales,
                (m_rows, n_dim),
                coat_gs,
                need_act=True,
            )
        )
    else:
        dg, du, act_bwd, dg_bits, du_bits = muse_mod._launch_swiglu_backward_recompute_4096(
            grad,
            gate,
            up,
            need_act=True,
            dropout_p=dropout_p,
            seed_snap=seed_snap,
            act_dtype=torch.bfloat16,
            emit_amax=True,
        )
        ref_dg, ref_du, ref_act_bwd, ref_dg_bits, ref_du_bits = muse_mod._launch_swiglu_backward_recompute_amax(
            grad, gate, up, need_act=True
        )
    _assert_bits_equal(dg, ref_dg, "bwd 4096 dgate")
    _assert_bits_equal(du, ref_du, "bwd 4096 dup")
    assert dg_bits is not None and du_bits is not None
    _assert_bits_equal(dg_bits, ref_dg_bits, "bwd 4096 dgate amax")
    _assert_bits_equal(du_bits, ref_du_bits, "bwd 4096 dup amax")
    assert act_bwd is not None and ref_act_bwd is not None
    if dropout_p > 0.0:
        ref_bwd_drop, _ = philox_dropout_fwd(
            ref_act_bwd, dropout_p, out_dtype=torch.bfloat16, seed_source=seed_src, save_seed_snap=False
        )
        _assert_bits_equal(act_bwd, ref_bwd_drop, "bwd 4096 Philox4x act_drop")
    else:
        _assert_bits_equal(act_bwd, ref_act_bwd, "bwd 4096 act")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_2_replay_determinism_with_dropout():
    """Two consecutive CUDA Graph replays advance Philox device seeds cleanly and match eager 2-step execution
    bit-for-bit on both MLP mid-pass and fused sigmoid-gate o_proj."""
    device = torch.device("cuda")
    torch.manual_seed(707)
    layer_eager = _tiny_muse_lora_layer(width=256, inter=512, dropout_p=0.05).to(device)
    layer_graph = copy.deepcopy(layer_eager)
    apply_muse_glimmer_pointwise(layer_graph)

    x_step1 = torch.randn((2, 16, 256), device=device, dtype=torch.bfloat16)
    g_step1 = torch.randn((2, 16, 256), device=device, dtype=torch.bfloat16)
    x_step2 = torch.randn((2, 16, 256), device=device, dtype=torch.bfloat16)
    g_step2 = torch.randn((2, 16, 256), device=device, dtype=torch.bfloat16)
    cos = torch.ones((1, 16, 64), device=device, dtype=torch.bfloat16)
    sin = torch.zeros((1, 16, 64), device=device, dtype=torch.bfloat16)

    static_x = x_step1.clone().requires_grad_(True)
    static_g = g_step1.clone()

    # Side-stream warmup before capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            layer_graph.zero_grad(set_to_none=False)
            if static_x.grad is not None:
                static_x.grad.zero_()
            out = layer_graph(static_x, position_embeddings=(cos, sin))
            out.backward(static_g)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    reset_lora_dropout_seed_counter(device, 31415)
    layer_graph.zero_grad(set_to_none=False)
    static_x.grad.zero_()
    with torch.cuda.graph(graph):
        static_out = layer_graph(static_x, position_embeddings=(cos, sin))
        static_out.backward(static_g)

    reset_lora_dropout_seed_counter(device, 31415)
    graph_outputs = []
    for x_in, g_in in ((x_step1, g_step1), (x_step2, g_step2)):
        with torch.no_grad():
            static_x.copy_(x_in)
            static_g.copy_(g_in)
            static_x.grad.zero_()
            layer_graph.zero_grad(set_to_none=False)
        graph.replay()
        torch.cuda.synchronize()
        graph_outputs.append(
            (
                static_out.detach().clone(),
                static_x.grad.detach().clone(),
                {n: p.grad.detach().clone() for n, p in layer_graph.named_parameters() if p.requires_grad},
            )
        )

    reset_lora_dropout_seed_counter(device, 31415)
    for step_idx, (x_in, g_in) in enumerate(((x_step1, g_step1), (x_step2, g_step2))):
        layer_eager.zero_grad(set_to_none=True)
        ex = x_in.clone().requires_grad_(True)
        eout = layer_eager(ex, position_embeddings=(cos, sin))
        eout.backward(g_in)
        torch.cuda.synchronize()
        g_out_step, g_dx_step, g_grads_step = graph_outputs[step_idx]
        _assert_bits_equal(g_out_step, eout.detach(), f"graph replay step {step_idx} out")
        _assert_bits_equal(g_dx_step, ex.grad.detach(), f"graph replay step {step_idx} dx")
        for n, p in layer_eager.named_parameters():
            if p.requires_grad:
                _assert_bits_equal(g_grads_step[n], p.grad.detach(), f"graph replay step {step_idx} grad {n}")

    # Replays 1 and 2 used distinct inputs + advanced Philox counters.
    assert not torch.equal(graph_outputs[0][0], graph_outputs[1][0])


@pytest.mark.skipif(
    GPUTarget is None or ASTSource is None or not hasattr(muse_mod._swiglu_midpass_fwd_kernel, "arg_names"),
    reason="Real Triton compiler required",
)
def test_sm120_ptx_and_cubin_register_budget_and_zero_spills():
    """Compile all active COAT=OFF elementwise mid-pass forward, 4096-element SwiGLU backward (COAT=OFF and COAT=ON),
    and fused sigmoid-gate o_proj Triton kernels to SM120 PTX/cubin and enforce <= 96 regs, STACK:0, LOCAL:0."""
    cuobjdump = shutil.which("cuobjdump")

    def _compile_and_check(kernel, constexprs, *, fp32_ptrs=(), fp8_ptrs=(), u8_ptrs=(), i32_ptrs=()):
        signature = {}
        for name in kernel.arg_names:
            if name in constexprs:
                signature[name] = "constexpr"
            elif name in fp8_ptrs:
                signature[name] = "*fp8e4nv"
            elif name in fp32_ptrs:
                signature[name] = "*fp32"
            elif name in u8_ptrs:
                signature[name] = "*u8"
            elif name in i32_ptrs:
                signature[name] = "*i32"
            elif name.endswith("_ptr"):
                signature[name] = "*bf16"
            elif name in ("drop_p", "drop_ik"):
                signature[name] = "fp32"
            else:
                signature[name] = "i32"
        compiled = triton.compile(
            ASTSource(fn=kernel, signature=signature, constexprs=constexprs),
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "num_stages": 1},
        )
        ptx = compiled.asm["ptx"]
        assert "ld.local" not in ptx and "st.local" not in ptx, f"{kernel.__name__} spilled to local memory in PTX"
        assert compiled.metadata.global_scratch_size == 0, f"{kernel.__name__} allocated global scratch"
        cubin = compiled.asm.get("cubin")
        if cuobjdump and cubin:
            with tempfile.NamedTemporaryFile(suffix=".cubin") as tmp:
                tmp.write(cubin)
                tmp.flush()
                res = subprocess.run(
                    [cuobjdump, "--dump-resource-usage", tmp.name],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            reg_m = re.search(r"REG:(\d+)", res)
            stack_m = re.search(r"STACK:(\d+)", res)
            local_m = re.search(r"LOCAL:(\d+)", res)
            assert reg_m and int(reg_m.group(1)) <= 96, f"{kernel.__name__} exceeded 96 regs: {res}"
            assert not stack_m or int(stack_m.group(1)) == 0, f"{kernel.__name__} has stack spill: {res}"
            assert not local_m or int(local_m.group(1)) == 0, f"{kernel.__name__} has local mem: {res}"

    for emit_mx in (False, True):
        for use_drop in (False, True):
            _compile_and_check(
                muse_mod._swiglu_midpass_fwd_kernel,
                {
                    "BLOCK_M": 8,
                    "GROUP_SIZE": 32,
                    "SAVE_COAT": False,
                    "WRITE_ACT": not emit_mx,
                    "WRITE_UNMODIFIED_DROP": emit_mx and not use_drop,
                    "EMIT_MXFP8": emit_mx,
                    "USE_DROPOUT": use_drop,
                    "SAVE_SEED_SNAP": use_drop,
                },
                fp32_ptrs={"s_gate_ptr", "s_up_ptr"},
                fp8_ptrs={"q_gate_ptr", "q_up_ptr", "q_act_ptr"},
                u8_ptrs={"sf_act_ptr"},
                i32_ptrs={"seed_src_ptr", "seed_snap_ptr"},
            )
            _compile_and_check(
                muse_mod._sigmoid_gate_fwd_oproj_kernel,
                {
                    "BLOCK_M": 8,
                    "GROUP_SIZE": 32,
                    "SAVE_COAT": False,
                    "WRITE_OUT": not emit_mx,
                    "WRITE_UNMODIFIED_DROP": emit_mx and not use_drop,
                    "EMIT_MXFP8": emit_mx,
                    "USE_DROPOUT": use_drop,
                    "SAVE_SEED_SNAP": use_drop,
                },
                fp32_ptrs={"s_attn_ptr", "s_gate_ptr"},
                fp8_ptrs={"q_attn_ptr", "q_gate_ptr", "q_out_ptr"},
                u8_ptrs={"sf_out_ptr"},
                i32_ptrs={"seed_src_ptr", "seed_snap_ptr"},
            )

    for drop_flag in (False, True):
        for emit_amax in (False, True):
            _compile_and_check(
                muse_mod._swiglu_bwd_recompute_4096_kernel,
                {
                    "WRITE_ACT": True,
                    "DROP_ACT": drop_flag,
                    "EMIT_AMAX": emit_amax,
                    "SUB_BLOCK": 1024,
                    "SUB_TILES": 4,
                },
                i32_ptrs={"amax_pair_ptr", "seed_snap_ptr"},
            )
            _compile_and_check(
                muse_mod._swiglu_bwd_recompute_coat_fp8_4096_kernel,
                {
                    "WRITE_ACT": True,
                    "DROP_ACT": drop_flag,
                    "EMIT_AMAX": emit_amax,
                    "GROUP_SIZE": 32,
                    "BLOCK_GROUPS": 32,
                    "SUB_BLOCK": 1024,
                    "SUB_TILES": 4,
                },
                fp32_ptrs={"s_gate_ptr", "s_up_ptr"},
                fp8_ptrs={"q_gate_ptr", "q_up_ptr"},
                i32_ptrs={"amax_pair_ptr", "seed_snap_ptr"},
            )
            _compile_and_check(
                muse_mod._sigmoid_gate_bwd_recompute_4096_kernel,
                {
                    "WRITE_OUT": True,
                    "DROP_OUT": drop_flag,
                    "EMIT_AMAX": emit_amax,
                    "SUB_BLOCK": 1024,
                    "SUB_TILES": 4,
                },
                i32_ptrs={"dgate_amax_bits_ptr", "seed_snap_ptr"},
            )
            _compile_and_check(
                muse_mod._sigmoid_gate_bwd_recompute_coat_fp8_4096_kernel,
                {
                    "WRITE_OUT": True,
                    "DROP_OUT": drop_flag,
                    "EMIT_AMAX": emit_amax,
                    "GROUP_SIZE": 32,
                    "BLOCK_GROUPS": 32,
                    "SUB_BLOCK": 1024,
                    "SUB_TILES": 4,
                },
                fp32_ptrs={"s_attn_ptr", "s_gate_ptr"},
                fp8_ptrs={"q_attn_ptr", "q_gate_ptr"},
                i32_ptrs={"dgate_amax_bits_ptr", "seed_snap_ptr"},
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
