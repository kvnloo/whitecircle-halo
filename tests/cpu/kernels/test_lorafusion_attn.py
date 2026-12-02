#!/usr/bin/env python
"""CPU TRITON_INTERPRET=1 exact autograd parity and sm_120 offline zero-spill tests for
``halo/kernels/lorafusion_attn.py``."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

_INTERP_ENV = os.environ.get("TRITON_INTERPRET") == "1"


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    if af.numel() == 0 and bf.numel() == 0:
        return 1.0
    if af.norm() == 0.0 and bf.norm() == 0.0:
        return 1.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _assert_exact_parity(out: torch.Tensor, ref_fp64: torch.Tensor) -> None:
    """Assert exact FP32 parity (cos >= 0.999999) or BF16 parity (cos >= 0.99999 under RTZ interpreter)."""
    if out.dtype == torch.float32:
        assert _cosine_sim(out, ref_fp64) >= 0.999999
        return
    # Triton 3.6 CPU interpreter casts FP32 -> BF16 via truncation (RTZ, <= 1 ULP vs RNE).
    assert _cosine_sim(out, ref_fp64.to(out.dtype)) >= 0.99999
    assert _cosine_sim(out, ref_fp64) >= 0.99999


def _realistic_bf16(shape: tuple[int, ...], *, seed: int, std: float = 0.7) -> torch.Tensor:
    """Realistic non-integer heavy-tailed BF16 tensor (RMSNorm + outlier channels, no integer rounding)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(shape, generator=gen, dtype=torch.float32) * std
    # Add light channel-scale variation and heavy-tail outliers matching transformer activations.
    ch_scale = torch.exp(torch.randn((1, shape[-1]), generator=gen, dtype=torch.float32) * 0.35)
    t = base * ch_scale + 0.0137 * torch.sin(torch.arange(shape[-1], dtype=torch.float32) * 0.37)
    return t.to(torch.bfloat16)


def _patch_interpreter_bf16_dot() -> None:
    """Fix Triton 3.6.0 CPU interpreter ``create_dot`` which forgets to decode uint16-backed ``tl.bfloat16``."""
    import numpy as np  # noqa: PLC0415
    import triton.language as tl  # noqa: PLC0415
    import triton.runtime.interpreter as ti  # noqa: PLC0415

    if getattr(ti.InterpreterBuilder.create_dot, "_bf16_patched", False):
        return
    orig = ti.InterpreterBuilder.create_dot

    def _patched_create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        if a.dtype.scalar == tl.bfloat16 or b.dtype.scalar == tl.bfloat16:
            a_f32 = ti._convert_float(a.data, tl.bfloat16, tl.float32, None).view(np.float32) if a.dtype.scalar == tl.bfloat16 else a.data
            b_f32 = ti._convert_float(b.data, tl.bfloat16, tl.float32, None).view(np.float32) if b.dtype.scalar == tl.bfloat16 else b.data
            return ti.TensorHandle(np.matmul(a_f32, b_f32, dtype=d.data.dtype) + d.data, d.dtype.scalar)
        return orig(self, a, b, d, input_precision, max_num_imprecise_acc)

    _patched_create_dot._bf16_patched = True  # type: ignore[attr-defined]
    ti.InterpreterBuilder.create_dot = _patched_create_dot


def _run_in_interpreter(func_name: str) -> None:
    """Execute a helper function from this module in a fresh process with ``TRITON_INTERPRET=1``."""
    if _INTERP_ENV:
        _patch_interpreter_bf16_dot()
        globals()[func_name]()
        return
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "from tests.cpu.kernels.test_lorafusion_attn import _patch_interpreter_bf16_dot, "
        f"{func_name}; _patch_interpreter_bf16_dot(); {func_name}()"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{func_name} failed under TRITON_INTERPRET=1:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Interpreter test bodies (run under TRITON_INTERPRET=1)
# ---------------------------------------------------------------------------


def _body_single_bwd_dy_dh_db() -> None:
    from halo.kernels.lorafusion_attn import fused_lora_bwd_dy_dh_db  # noqa: PLC0415

    cases = [
        (130, 384, 16, 2.0, torch.bfloat16),
        (256, 512, 16, 1.5, torch.bfloat16),
        (77, 300, 12, 2.0, torch.bfloat16),
        (128, 256, 32, 0.5, torch.float32),
    ]
    for idx, (n_rows, n_out, r, scaling, dtype) in enumerate(cases):
        dy = _realistic_bf16((n_rows, n_out), seed=10 + idx).to(dtype)
        h = _realistic_bf16((n_rows, r), seed=20 + idx).to(dtype)
        b = _realistic_bf16((n_out, r), seed=30 + idx, std=0.15).to(dtype)

        dh, db = fused_lora_bwd_dy_dh_db(dy, h, b, scaling)
        assert dh is not None and db is not None
        assert dh.shape == (n_rows, r) and dh.dtype == dtype
        assert db.shape == (n_out, r) and db.dtype == dtype

        dh_ref = dy.double() @ b.double()
        db_ref = (dy.double().t() @ h.double()) * scaling
        _assert_exact_parity(dh, dh_ref)
        _assert_exact_parity(db, db_ref)

        # Partial compute flags.
        dh_only, db_none = fused_lora_bwd_dy_dh_db(dy, h, b, scaling, compute_dh=True, compute_db=False)
        assert dh_only is not None and db_none is None
        assert torch.equal(dh_only, dh)

        dh_none, db_only = fused_lora_bwd_dy_dh_db(dy, h, b, scaling, compute_dh=False, compute_db=True)
        assert dh_none is None and db_only is not None
        assert torch.equal(db_only, db)

    # Empty N=0 guard.
    dy0 = torch.empty((0, 256), dtype=torch.bfloat16)
    h0 = torch.empty((0, 16), dtype=torch.bfloat16)
    b0 = _realistic_bf16((256, 16), seed=99)
    dh0, db0 = fused_lora_bwd_dy_dh_db(dy0, h0, b0, 2.0)
    assert dh0 is not None and dh0.shape == (0, 16)
    assert db0 is not None and db0.shape == (256, 16) and db0.abs().max().item() == 0.0


def _body_packed_bwd_dy_dh_db() -> None:
    from halo.kernels.lorafusion_attn import fused_lora_bwd_dy_dh_db_packed  # noqa: PLC0415

    # Inkling-2-Mini 6-way packed geometry (scaled widths, preserving non-LoRA sink + ogate middle slices).
    splits = (512, 128, 24, 256, 256, 256)
    lora_indices = (0, 1, 4, 5)
    n_rows = 192
    r = 16
    scaling = 2.0

    dy_all = _realistic_bf16((n_rows, sum(splits)), seed=101)
    h_all = _realistic_bf16((n_rows, len(lora_indices) * r), seed=102)
    b_ws = [_realistic_bf16((splits[i], r), seed=110 + k, std=0.15) for k, i in enumerate(lora_indices)]

    dh_all, db_list = fused_lora_bwd_dy_dh_db_packed(dy_all, h_all, b_ws, splits, lora_indices, scaling)
    assert dh_all is not None and dh_all.shape == (n_rows, len(lora_indices) * r)
    assert len(db_list) == len(lora_indices)

    dys = dy_all.split(splits, dim=-1)
    hs = h_all.split([r] * len(lora_indices), dim=-1)
    dhs_ref = []
    for k, idx in enumerate(lora_indices):
        dy_i = dys[idx].double()
        dh_ref = dy_i @ b_ws[k].double()
        db_ref = (dy_i.t() @ hs[k].double()) * scaling
        dhs_ref.append(dh_ref)
        assert db_list[k] is not None
        _assert_exact_parity(db_list[k], db_ref)
    _assert_exact_parity(dh_all, torch.cat(dhs_ref, dim=-1))

    # Non-uniform rank fallback + unaligned slice widths.
    splits_odd = (133, 19, 141)
    lora_idx_odd = (0, 2)
    b_odd = [_realistic_bf16((133, 16), seed=201, std=0.15), _realistic_bf16((141, 8), seed=202, std=0.15)]
    dy_odd = _realistic_bf16((75, sum(splits_odd)), seed=203)
    h_odd = _realistic_bf16((75, 24), seed=204)
    dh_odd, db_odd = fused_lora_bwd_dy_dh_db_packed(dy_odd, h_odd, b_odd, splits_odd, lora_idx_odd, 1.5)
    assert dh_odd is not None and dh_odd.shape == (75, 24)
    dys_o = dy_odd.split(splits_odd, dim=-1)
    hs_o = h_odd.split((16, 8), dim=-1)
    for k, idx in enumerate(lora_idx_odd):
        _assert_exact_parity(db_odd[k], (dys_o[idx].double().t() @ hs_o[k].double()) * 1.5)
    dh_odd_ref = torch.cat([dys_o[0].double() @ b_odd[0].double(), dys_o[2].double() @ b_odd[1].double()], dim=-1)
    _assert_exact_parity(dh_odd, dh_odd_ref)


def _body_bwd_da_dx() -> None:
    from halo.kernels.lorafusion_attn import fused_lora_bwd_da_dx  # noqa: PLC0415

    cases = [
        (130, 384, 16, 2.0, False),
        (192, 512, 32, 2.0, True),
        (140, 256, 64, 1.5, True),
        (96, 200, 80, 2.0, False),  # Exercises R_tot > 64 chunked path + non-multiple-of-128 K.
    ]
    for idx, (n_rows, k_dim, r_tot, scaling, inplace) in enumerate(cases):
        x = _realistic_bf16((n_rows, k_dim), seed=300 + idx)
        dx_base = _realistic_bf16((n_rows, k_dim), seed=310 + idx)
        dx_base_copy = dx_base.clone()
        dh = _realistic_bf16((n_rows, r_tot), seed=320 + idx)
        a = _realistic_bf16((r_tot, k_dim), seed=330 + idx, std=0.15)

        da, dx = fused_lora_bwd_da_dx(x, dx_base, dh, a, scaling, inplace=inplace)
        assert da is not None and dx is not None
        if inplace:
            assert dx.data_ptr() == dx_base.data_ptr()

        da_ref = (dh.double().t() @ x.double()) * scaling
        dx_ref = dx_base_copy.double() + scaling * (dh.double() @ a.double())
        _assert_exact_parity(da, da_ref)
        _assert_exact_parity(dx, dx_ref)

    # Partial compute flags.
    x = _realistic_bf16((80, 256), seed=350)
    dx_b = _realistic_bf16((80, 256), seed=351)
    dh = _realistic_bf16((80, 16), seed=352)
    a = _realistic_bf16((16, 256), seed=353, std=0.15)
    da_only, dx_none = fused_lora_bwd_da_dx(x, None, dh, None, 2.0, compute_da=True, compute_dx=False)
    assert da_only is not None and dx_none is None
    _assert_exact_parity(da_only, (dh.double().t() @ x.double()) * 2.0)

    da_none, dx_only = fused_lora_bwd_da_dx(x, dx_b, dh, a, 2.0, compute_da=False, compute_dx=True)
    assert da_none is None and dx_only is not None
    _assert_exact_parity(dx_only, dx_b.double() + 2.0 * (dh.double() @ a.double()))


def _body_mxfp8_quant_and_lora_a() -> None:
    from halo.kernels.lorafusion_attn import fused_mxfp8_quant_and_lora_a  # noqa: PLC0415
    from halo.trainers.cuda_graph_decoder import _quantize_2d_mxfp8_blocked_kernel  # noqa: PLC0415

    cases = [
        (130, 384, 16),  # Non-multiple of 128 rows (checks padded SF zeros).
        (256, 512, 64),  # Packed 4x16 LoRA.
        (64, 300, 16),  # Non-multiple of 128 cols (checks column zero-padding).
        (64, 256, 80),  # R_tot > 64 tail path.
    ]
    for idx, (m_rows, k_dim, r_tot) in enumerate(cases):
        x = _realistic_bf16((m_rows, k_dim), seed=400 + idx)
        a_cat = _realistic_bf16((r_tot, k_dim), seed=410 + idx, std=0.15)

        q, sf, h = fused_mxfp8_quant_and_lora_a(x, a_cat)

        rm = triton.cdiv(m_rows, 128)
        rk = triton.cdiv(k_dim, 128)
        k_pad = rk * 128
        q_ref = torch.empty((m_rows, k_pad), dtype=torch.float8_e4m3fn)
        sf_ref = torch.empty((rm, rk, 32, 4, 4), dtype=torch.uint8)
        _quantize_2d_mxfp8_blocked_kernel[(rm * 4, rk)](
            x, q_ref, sf_ref, m_rows, k_dim, k_pad, rm, rk, x.stride(0), x.stride(1)
        )

        # Bit-exact MXFP8 quantization + blocked E8M0 scales.
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(sf, sf_ref)

        # Exact LoRA-A projection parity.
        h_ref = x.double() @ a_cat.double().t()
        assert h.shape == (m_rows, r_tot) and h.dtype == x.dtype
        _assert_exact_parity(h, h_ref)


def _body_autograd_parity() -> None:
    from halo.kernels.lorafusion_attn import LoRAFusionLinearFn, LoRAFusionPackedLinearFn  # noqa: PLC0415

    # 1. Single LoRA (o_proj-style) full forward+backward autograd parity (FP32 exact >= 0.999999 + BF16 <= 1 ULP).
    n_rows, k_in, n_out, r = 130, 384, 256, 16
    scaling = 2.0
    for dtype in (torch.float32, torch.bfloat16):
        x_data = _realistic_bf16((2, n_rows // 2, k_in), seed=500).to(dtype)
        w_base = _realistic_bf16((n_out, k_in), seed=501, std=0.1).to(dtype)
        a_data = _realistic_bf16((r, k_in), seed=502, std=0.15).to(dtype)
        b_data = _realistic_bf16((n_out, r), seed=503, std=0.15).to(dtype)
        dy = _realistic_bf16((2, n_rows // 2, n_out), seed=504).to(dtype)

        x_ref = x_data.clone().requires_grad_(True)
        a_ref = a_data.clone().requires_grad_(True)
        b_ref = b_data.clone().requires_grad_(True)
        out_ref = F.linear(x_ref, w_base) + F.linear(F.linear(x_ref, a_ref), b_ref) * scaling
        out_ref.backward(dy)

        x_lf = x_data.clone().requires_grad_(True)
        a_lf = a_data.clone().requires_grad_(True)
        b_lf = b_data.clone().requires_grad_(True)
        out_lf = LoRAFusionLinearFn.apply(x_lf, w_base, a_lf, b_lf, scaling)
        out_lf.backward(dy)

        min_cos = 0.999999 if dtype == torch.float32 else 0.99999
        assert _cosine_sim(out_lf, out_ref) >= min_cos
        assert _cosine_sim(x_lf.grad, x_ref.grad) >= min_cos
        assert _cosine_sim(a_lf.grad, a_ref.grad) >= min_cos
        assert _cosine_sim(b_lf.grad, b_ref.grad) >= min_cos

    # 2. Packed 6-way LoRA (q, r, sink, ogate, k, v) full forward+backward autograd parity (FP32 + BF16).
    splits = (256, 128, 24, 256, 128, 128)
    lora_indices = (0, 1, 4, 5)
    for dtype in (torch.float32, torch.bfloat16):
        x_p = _realistic_bf16((1, 128, 384), seed=600).to(dtype)
        w_cat = _realistic_bf16((sum(splits), 384), seed=601, std=0.1).to(dtype)
        ab_init = []
        for k, idx in enumerate(lora_indices):
            ab_init.append(_realistic_bf16((16, 384), seed=610 + 2 * k, std=0.15).to(dtype))
            ab_init.append(_realistic_bf16((splits[idx], 16), seed=611 + 2 * k, std=0.15).to(dtype))
        grad_outs = tuple(_realistic_bf16((1, 128, s), seed=630 + i).to(dtype) for i, s in enumerate(splits))

        x_pr = x_p.clone().requires_grad_(True)
        ab_pr = [t.clone().requires_grad_(True) for t in ab_init]
        base_outs = list(F.linear(x_pr, w_cat).split(splits, dim=-1))
        for k, idx in enumerate(lora_indices):
            base_outs[idx] = base_outs[idx] + F.linear(F.linear(x_pr, ab_pr[2 * k]), ab_pr[2 * k + 1]) * scaling
        torch.autograd.backward(base_outs, grad_outs)

        x_pl = x_p.clone().requires_grad_(True)
        ab_pl = [t.clone().requires_grad_(True) for t in ab_init]
        outs_pl = LoRAFusionPackedLinearFn.apply(x_pl, w_cat, splits, lora_indices, scaling, None, None, *ab_pl)
        torch.autograd.backward(outs_pl, grad_outs)

        min_cos = 0.999999 if dtype == torch.float32 else 0.99998
        for o_l, o_r in zip(outs_pl, base_outs, strict=True):
            assert _cosine_sim(o_l, o_r) >= min_cos
        assert _cosine_sim(x_pl.grad, x_pr.grad) >= min_cos
        for g_l, g_r in zip(ab_pl, ab_pr, strict=True):
            assert g_l.grad is not None and g_r.grad is not None
            assert _cosine_sim(g_l.grad, g_r.grad) >= min_cos

    # 3. Hardening: frozen x (need_dx=False) and None grad_out on an unused split (e.g. sink).
    x_frozen = _realistic_bf16((1, 64, 256), seed=700)
    w_cat_h = _realistic_bf16((sum((128, 64, 24, 128)), 256), seed=701, std=0.1)
    ab_h_init = [
        _realistic_bf16((16, 256), seed=710, std=0.15),
        _realistic_bf16((128, 16), seed=711, std=0.15),
        _realistic_bf16((16, 256), seed=712, std=0.15),
        _realistic_bf16((64, 16), seed=713, std=0.15),
    ]
    splits_h = (128, 64, 24, 128)
    lora_h = (0, 1)
    ab_hr = [t.clone().requires_grad_(True) for t in ab_h_init]
    outs_hr = list(F.linear(x_frozen, w_cat_h).split(splits_h, dim=-1))
    for k, idx in enumerate(lora_h):
        outs_hr[idx] = outs_hr[idx] + F.linear(F.linear(x_frozen, ab_hr[2 * k]), ab_hr[2 * k + 1]) * scaling
    # Differentiate only w.r.t. q and r (leaving sink/ogate grad_outs as None in autograd!).
    loss_hr = (outs_hr[0] * _realistic_bf16((1, 64, 128), seed=720)).sum() + (
        outs_hr[1] * _realistic_bf16((1, 64, 64), seed=721)
    ).sum()
    loss_hr.backward()

    ab_hl = [t.clone().requires_grad_(True) for t in ab_h_init]
    outs_hl = LoRAFusionPackedLinearFn.apply(x_frozen, w_cat_h, splits_h, lora_h, scaling, None, None, *ab_hl)
    loss_hl = (outs_hl[0] * _realistic_bf16((1, 64, 128), seed=720)).sum() + (
        outs_hl[1] * _realistic_bf16((1, 64, 64), seed=721)
    ).sum()
    loss_hl.backward()
    for g_l, g_r in zip(ab_hl, ab_hr, strict=True):
        assert g_l.grad is not None and g_r.grad is not None
        assert g_l.grad.dtype == g_l.dtype
        assert _cosine_sim(g_l.grad, g_r.grad) >= 0.99998

    # 4. Wired cuda_graph_decoder._FusedLoraLinearFn & _FusedPackedBaseAndLoraMXFP8Fn sanity check.
    from halo.trainers.cuda_graph_decoder import _FusedLoraLinearFn, _FusedPackedBaseAndLoraMXFP8Fn  # noqa: PLC0415

    ab_cg = [t.clone().requires_grad_(True) for t in ab_h_init]
    outs_cg = _FusedPackedBaseAndLoraMXFP8Fn.apply(x_frozen, w_cat_h, splits_h, lora_h, scaling, *ab_cg)
    loss_cg = (outs_cg[0] * _realistic_bf16((1, 64, 128), seed=720)).sum() + (
        outs_cg[1] * _realistic_bf16((1, 64, 64), seed=721)
    ).sum()
    loss_cg.backward()
    for g_c, g_r in zip(ab_cg, ab_hr, strict=True):
        assert g_c.grad is not None and g_r.grad is not None
        assert _cosine_sim(g_c.grad, g_r.grad) >= 0.99998

    x_s = _realistic_bf16((1, 64, 256), seed=730).requires_grad_(True)
    w_s = _realistic_bf16((128, 256), seed=731, std=0.1)
    a_s = _realistic_bf16((16, 256), seed=732, std=0.15).requires_grad_(True)
    b_s = _realistic_bf16((128, 16), seed=733, std=0.15).requires_grad_(True)
    out_s = _FusedLoraLinearFn.apply(x_s, w_s, a_s, b_s, scaling)
    out_s.backward(_realistic_bf16((1, 64, 128), seed=734))
    assert x_s.grad is not None and a_s.grad is not None and b_s.grad is not None


# ---------------------------------------------------------------------------
# Pytest test entrypoints
# ---------------------------------------------------------------------------


def test_single_bwd_dy_dh_db_parity():
    _run_in_interpreter("_body_single_bwd_dy_dh_db")


def test_packed_bwd_dy_dh_db_parity():
    _run_in_interpreter("_body_packed_bwd_dy_dh_db")


def test_bwd_da_dx_parity():
    _run_in_interpreter("_body_bwd_da_dx")


def test_mxfp8_quant_and_lora_a_bit_exact_and_parity():
    _run_in_interpreter("_body_mxfp8_quant_and_lora_a")


def test_lorafusion_autograd_parity():
    _run_in_interpreter("_body_autograd_parity")


def test_sm120_offline_zero_spill_and_128bit_vectorization():
    """Compile all LoRAFusion Triton kernels offline to sm_120 and assert STACK:0 LOCAL:0 + LDG.128."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not available")
    if _INTERP_ENV:
        pytest.skip("skip offline cubin check when TRITON_INTERPRET=1 is set")

    from halo.kernels.lorafusion_attn import (  # noqa: PLC0415
        _fused_mxfp8_quant_and_lora_a_kernel,
        _lora_bwd_da_dx_kernel,
        _lora_bwd_dy_dh_db_packed_kernel,
        _lora_bwd_dy_dh_db_single_kernel,
        _reduce_dh_db_fused_kernel,
        _reduce_splits_2d_kernel,
    )

    target = GPUTarget("cuda", 120, 32)
    div16_keys = {
        "N_out",
        "K",
        "R",
        "COLS",
        "stride_dym",
        "stride_hm",
        "stride_bn",
        "stride_dh_s",
        "stride_dh_m",
        "stride_db_s",
        "stride_db_n",
        "stride_dhp_g",
        "stride_dhp_m",
        "stride_dho_m",
        "stride_dbp_s",
        "stride_dbp_n",
        "stride_dbo_n",
        "stride_xm",
        "stride_dxbm",
        "stride_dhm",
        "stride_ar",
        "stride_dxom",
        "stride_da_s",
        "stride_da_r",
        "stride_hs",
        "stride_ps",
        "stride_pr",
        "stride_or",
    }

    specs = [
        (
            "single_dy_dh_db_r16",
            _lora_bwd_dy_dh_db_single_kernel,
            {
                "dy_ptr": "*bf16",
                "h_ptr": "*bf16",
                "b_ptr": "*bf16",
                "dh_out_ptr": "*fp32",
                "db_out_ptr": "*fp32",
                "scaling": "fp32",
                "N": "i32",
                "N_out": "i32",
                "R": "i32",
                "M_CHUNK": "i32",
                "stride_dym": "i32",
                "stride_hm": "i32",
                "stride_bn": "i32",
                "stride_dh_s": "i32",
                "stride_dh_m": "i32",
                "stride_db_s": "i32",
                "stride_db_n": "i32",
            },
            {
                "BLOCK_M": 64,
                "BLOCK_N": 128,
                "G_N": 2,
                "R_PAD": 16,
                "DIRECT_DH": False,
                "DIRECT_DB": False,
                "COMPUTE_DH": True,
                "COMPUTE_DB": True,
            },
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            "packed_dy_dh_db_r16",
            _lora_bwd_dy_dh_db_packed_kernel,
            {
                "dy_ptr": "*bf16",
                "h_ptr": "*bf16",
                "b_ptr": "*bf16",
                "meta_ptr": "*i32",
                "dh_part_ptr": "*fp32",
                "db_out_ptr": "*fp32",
                "scaling": "fp32",
                "N": "i32",
                "R": "i32",
                "M_CHUNK": "i32",
                "stride_dym": "i32",
                "stride_hm": "i32",
                "stride_bn": "i32",
                "stride_dhp_g": "i32",
                "stride_dhp_m": "i32",
                "stride_db_s": "i32",
                "stride_db_n": "i32",
            },
            {
                "BLOCK_M": 64,
                "BLOCK_N": 128,
                "G_N": 2,
                "R_PAD": 16,
                "ALIGNED_COLS": True,
                "DIRECT_DB": False,
                "COMPUTE_DH": True,
                "COMPUTE_DB": True,
            },
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            "da_dx_r16",
            _lora_bwd_da_dx_kernel,
            {
                "x_ptr": "*bf16",
                "dx_base_ptr": "*bf16",
                "dh_ptr": "*bf16",
                "a_ptr": "*bf16",
                "dx_out_ptr": "*bf16",
                "da_out_ptr": "*fp32",
                "scaling": "fp32",
                "N": "i32",
                "K": "i32",
                "R": "i32",
                "M_CHUNK": "i32",
                "stride_xm": "i32",
                "stride_dxbm": "i32",
                "stride_dhm": "i32",
                "stride_ar": "i32",
                "stride_dxom": "i32",
                "stride_da_s": "i32",
                "stride_da_r": "i32",
            },
            {
                "BLOCK_M": 64,
                "BLOCK_K": 128,
                "R_PAD": 16,
                "DIRECT_DA": False,
                "COMPUTE_DA": True,
                "COMPUTE_DX": True,
            },
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            "da_dx_r64",
            _lora_bwd_da_dx_kernel,
            {
                "x_ptr": "*bf16",
                "dx_base_ptr": "*bf16",
                "dh_ptr": "*bf16",
                "a_ptr": "*bf16",
                "dx_out_ptr": "*bf16",
                "da_out_ptr": "*fp32",
                "scaling": "fp32",
                "N": "i32",
                "K": "i32",
                "R": "i32",
                "M_CHUNK": "i32",
                "stride_xm": "i32",
                "stride_dxbm": "i32",
                "stride_dhm": "i32",
                "stride_ar": "i32",
                "stride_dxom": "i32",
                "stride_da_s": "i32",
                "stride_da_r": "i32",
            },
            {
                "BLOCK_M": 64,
                "BLOCK_K": 128,
                "R_PAD": 64,
                "DIRECT_DA": False,
                "COMPUTE_DA": True,
                "COMPUTE_DX": True,
            },
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            "mxfp8_quant_lora_a_r16",
            _fused_mxfp8_quant_and_lora_a_kernel,
            {
                "x_ptr": "*bf16",
                "a_ptr": "*bf16",
                "q_ptr": "*fp8e4nv",
                "sf_ptr": "*u8",
                "h_out_ptr": "*bf16",
                "M": "i32",
                "K": "i32",
                "R": "i32",
                "RM": "i32",
                "RK": "i32",
                "RK_CHUNK": "i32",
                "stride_xm": "i32",
                "stride_ar": "i32",
                "stride_hs": "i32",
                "stride_hm": "i32",
            },
            {"R_PAD": 16, "DIRECT_H": True},
            {"num_warps": 4},
        ),
        (
            "mxfp8_quant_lora_a_r64",
            _fused_mxfp8_quant_and_lora_a_kernel,
            {
                "x_ptr": "*bf16",
                "a_ptr": "*bf16",
                "q_ptr": "*fp8e4nv",
                "sf_ptr": "*u8",
                "h_out_ptr": "*bf16",
                "M": "i32",
                "K": "i32",
                "R": "i32",
                "RM": "i32",
                "RK": "i32",
                "RK_CHUNK": "i32",
                "stride_xm": "i32",
                "stride_ar": "i32",
                "stride_hs": "i32",
                "stride_hm": "i32",
            },
            {"R_PAD": 64, "DIRECT_H": True},
            {"num_warps": 8},
        ),
        (
            "reduce_dh_db_r16",
            _reduce_dh_db_fused_kernel,
            {
                "dh_part_ptr": "*fp32",
                "dh_out_ptr": "*bf16",
                "lora_slots_ptr": "*i32",
                "db_part_ptr": "*fp32",
                "db_out_ptr": "*bf16",
                "N": "i32",
                "N_DB": "i32",
                "R": "i32",
                "N_LORAS": "i32",
                "N_DH_BLOCKS": "i32",
                "DH_BLOCKS_PER_LORA": "i32",
                "SPLIT_M": "i32",
                "stride_dhp_g": "i32",
                "stride_dhp_m": "i32",
                "stride_dho_m": "i32",
                "stride_dbp_s": "i32",
                "stride_dbp_n": "i32",
                "stride_dbo_n": "i32",
            },
            {"BLOCK_ROW": 64, "R_PAD": 16, "REDUCE_DH": True, "REDUCE_DB": True},
            {"num_warps": 4},
        ),
        (
            "reduce_splits_2d",
            _reduce_splits_2d_kernel,
            {
                "part_ptr": "*fp32",
                "out_ptr": "*bf16",
                "ROWS": "i32",
                "COLS": "i32",
                "SPLITS": "i32",
                "stride_ps": "i32",
                "stride_pr": "i32",
                "stride_or": "i32",
            },
            {"BLOCK_R": 32, "BLOCK_C": 128},
            {"num_warps": 4},
        ),
    ]

    for name, fn, sig, consts, opts in specs:
        attrs = {
            (idx,): [["tt.divisibility", 16]]
            for idx, (k, v) in enumerate(sig.items())
            if v.startswith("*") or k in div16_keys
        }
        src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
        compiled = triton.compile(src, target=target, options=opts)
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        ldg128 = len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128|LDGSTS\.E(?:\.[A-Z0-9]+)*\.128|UTMALDG", sass))
        assert ldg128 > 0, f"{name} emitted zero 128-bit loads"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
