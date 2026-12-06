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
            a_f32 = (
                ti._convert_float(a.data, tl.bfloat16, tl.float32, None).view(np.float32)
                if a.dtype.scalar == tl.bfloat16
                else a.data
            )
            b_f32 = (
                ti._convert_float(b.data, tl.bfloat16, tl.float32, None).view(np.float32)
                if b.dtype.scalar == tl.bfloat16
                else b.data
            )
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
    assert proc.returncode == 0, (
        f"{func_name} failed under TRITON_INTERPRET=1:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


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
                "ALIGNED_DYM": True,
                "ALIGNED_BN": True,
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
                "ALIGNED_K8": True,
                "K_DIV_BK": True,
                "R_EXACT": True,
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
                "ALIGNED_K8": True,
                "K_DIV_BK": True,
                "R_EXACT": True,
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
            {"R_PAD": 16, "DIRECT_H": True, "ALIGNED_8": True, "K_DIV_128": True, "R_EXACT": True},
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
            {"R_PAD": 64, "DIRECT_H": True, "ALIGNED_8": True, "K_DIV_128": True, "R_EXACT": True},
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


def _interp_test_sigmoid_mxfp8_quant_and_lora_a() -> None:
    from halo.kernels.lorafusion_attn import (  # noqa: PLC0415
        _mxfp8_quant_only_blocked_kernel,
        fused_sigmoid_mxfp8_quant_and_lora_a,
    )
    from halo.models.families.inkling2 import _sigmoid_gate_fwd_kernel  # noqa: PLC0415

    for m_rows, k_dim, r_dim in ((64, 256, 16), (37, 192, 24), (0, 256, 16)):
        o = _realistic_bf16((m_rows, k_dim), seed=101 + m_rows)
        ogate = _realistic_bf16((m_rows, k_dim), seed=202 + k_dim)
        a_w = _realistic_bf16((r_dim, k_dim), seed=303 + r_dim, std=0.05)

        q_out, sf_out, h_out = fused_sigmoid_mxfp8_quant_and_lora_a(o, ogate, a_w, return_operand=False)
        rm = triton.cdiv(m_rows, 128)
        rk = triton.cdiv(k_dim, 128)
        assert q_out.shape == (m_rows, rk * 128)
        assert sf_out.shape == (rm, rk, 32, 4, 4)
        assert h_out.shape == (m_rows, r_dim)
        if m_rows == 0:
            continue

        gated_ref = torch.empty_like(o)
        n_el = o.numel()
        _sigmoid_gate_fwd_kernel[(triton.cdiv(n_el, 1024),)](o, ogate, gated_ref, n_el, BLOCK=1024, num_warps=4)
        q_ref = torch.empty_like(q_out)
        sf_ref = torch.empty_like(sf_out)
        _mxfp8_quant_only_blocked_kernel[(rm * 4, rk)](
            gated_ref, q_ref, sf_ref, m_rows, k_dim, rm, rk, gated_ref.stride(0), num_warps=4
        )
        assert torch.equal(q_out.view(torch.uint8), q_ref.view(torch.uint8)), "MXFP8 qdata not 0-ULP bit-exact"
        assert torch.equal(sf_out, sf_ref), "MXFP8 blocked SF not 0-ULP bit-exact"
        h_ref = gated_ref.double() @ a_w.double().t()
        _assert_exact_parity(h_out, h_ref)


def _interp_test_lora_da_dx_sigmoid_bwd() -> None:
    from halo.kernels.lorafusion_attn import fused_lora_da_dx_sigmoid_bwd  # noqa: PLC0415

    scaling = 2.0
    for m_rows, k_dim, r_dim, use_packed in (
        (48, 256, 16, True),
        (37, 192, 24, False),
        (16, 256, 72, True),
        (0, 256, 16, True),
    ):
        o = _realistic_bf16((m_rows, k_dim), seed=401 + m_rows + r_dim)
        ogate = _realistic_bf16((m_rows, k_dim), seed=501 + k_dim + r_dim)
        dx_base = _realistic_bf16((m_rows, k_dim), seed=601 + m_rows)
        dh = _realistic_bf16((m_rows, r_dim), seed=701 + r_dim, std=0.2)
        lora_a = _realistic_bf16((r_dim, k_dim), seed=801 + k_dim, std=0.05)

        if m_rows > 0:
            s_ref = torch.sigmoid(ogate.double())
            gated_ref = (o.double() * s_ref).to(torch.bfloat16).double()
            d_gated_ref = (dx_base.double() + (dh.double() @ lora_a.double()) * scaling).to(torch.bfloat16).double()
            do_ref = d_gated_ref * s_ref
            dg_ref = d_gated_ref * o.double() * s_ref * (1.0 - s_ref)
            da_ref = (dh.double().t() @ gated_ref) * scaling

        for c_do, c_dg, c_da in ((True, True, True), (True, True, False), (False, False, True), (True, False, True)):
            dg_slice = None
            if use_packed and c_dg:
                packed_buf = torch.zeros((m_rows, k_dim * 3), dtype=torch.bfloat16)
                dg_slice = packed_buf[:, k_dim : 2 * k_dim]
            do_out, dg_out, da_out = fused_lora_da_dx_sigmoid_bwd(
                o,
                ogate,
                dx_base if (c_do or c_dg) else None,
                dh,
                lora_a if (c_do or c_dg) else None,
                scaling,
                dg_out=dg_slice,
                compute_do=c_do,
                compute_dg=c_dg,
                compute_da=c_da,
            )
            assert (do_out is not None) == c_do
            assert (dg_out is not None) == c_dg
            assert (da_out is not None) == c_da
            if dg_slice is not None:
                assert dg_out is dg_slice
            if m_rows == 0:
                continue
            if c_do:
                assert do_out is not None
                _assert_exact_parity(do_out, do_ref)
            if c_dg:
                assert dg_out is not None
                _assert_exact_parity(dg_out, dg_ref)
            if c_da:
                assert da_out is not None
                _assert_exact_parity(da_out, da_ref)


def _interp_test_sigmoid_gate_lora_autograd_and_packed_reuse() -> None:
    from halo.models.families.inkling2 import _FusedSigmoidGateLoraLinearFn  # noqa: PLC0415

    b_sz, s_len, k_dim, n_out, r_dim = 2, 16, 256, 192, 16
    scaling = 2.0
    w_tot = 3 * k_dim
    off_g = k_dim

    o = _realistic_bf16((b_sz, s_len, k_dim), seed=901).requires_grad_(True)
    ogate = _realistic_bf16((b_sz, s_len, k_dim), seed=902).requires_grad_(True)
    base_w = _realistic_bf16((n_out, k_dim), seed=903, std=0.04)
    lora_a = _realistic_bf16((r_dim, k_dim), seed=904, std=0.05).requires_grad_(True)
    lora_b = _realistic_bf16((n_out, r_dim), seed=905, std=0.05).requires_grad_(True)
    grad_y = _realistic_bf16((b_sz, s_len, n_out), seed=906)

    y_fused = _FusedSigmoidGateLoraLinearFn.apply(o, ogate, base_w, lora_a, lora_b, scaling, (w_tot, off_g))
    # Capture the exact gradient tensor passed back to ogate (before AccumulateGrad copies/accumulates).
    captured: list[torch.Tensor] = []
    ogate.register_hook(lambda g: captured.append(g) or g)
    y_fused.backward(grad_y)

    assert len(captured) == 1
    dg_view = captured[0]
    dg_base = getattr(dg_view, "_base", None)
    assert dg_base is not None and dg_base.is_contiguous()
    assert dg_base.shape == (b_sz, s_len, w_tot)
    assert dg_view.shape == (b_sz, s_len, k_dim)
    assert dg_view.stride() == (s_len * w_tot, w_tot, 1)
    assert dg_view.storage_offset() == off_g

    # Reference pure PyTorch autograd in FP64
    o_ref = o.detach().double().requires_grad_(True)
    g_ref = ogate.detach().double().requires_grad_(True)
    a_ref = lora_a.detach().double().requires_grad_(True)
    b_ref = lora_b.detach().double().requires_grad_(True)
    gated = o_ref * torch.sigmoid(g_ref)
    y_ref = gated @ base_w.double().t() + scaling * ((gated @ a_ref.t()) @ b_ref.t())
    y_ref.backward(grad_y.double())

    _assert_exact_parity(y_fused.detach(), y_ref.detach())
    assert o.grad is not None and ogate.grad is not None and lora_a.grad is not None and lora_b.grad is not None
    _assert_exact_parity(o.grad, o_ref.grad)
    _assert_exact_parity(ogate.grad, g_ref.grad)
    _assert_exact_parity(lora_a.grad, a_ref.grad)
    _assert_exact_parity(lora_b.grad, b_ref.grad)


def test_fused_sigmoid_mxfp8_quant_and_lora_a_parity() -> None:
    """M1a fused SigmoidGate + MXFP8 quant + LoRA-A matches unfused to 0 ULP on quant + exact h."""
    _run_in_interpreter("_interp_test_sigmoid_mxfp8_quant_and_lora_a")


def test_fused_lora_da_dx_sigmoid_bwd_parity() -> None:
    """M1c fused LoRA dA/dX + SigmoidGate backward matches FP64 reference across packed/unpacked & grad masks."""
    _run_in_interpreter("_interp_test_lora_da_dx_sigmoid_bwd")


def test_fused_sigmoid_gate_lora_autograd_and_packed_reuse() -> None:
    """_FusedSigmoidGateLoraLinearFn autograd parity + zero-copy packed dy_all _base handoff."""
    _run_in_interpreter("_interp_test_sigmoid_gate_lora_autograd_and_packed_reuse")


def test_sm120_offline_zero_spill_m1_vertical_mega() -> None:
    """M1a & M1c Triton kernels compile cleanly for sm_120 with STACK:0 LOCAL:0 STL:0 LDL:0 and LDG/STG.E.128."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not available")

    from halo.kernels.lorafusion_attn import (  # noqa: PLC0415
        _fused_lora_da_dx_sigmoid_bwd_kernel,
        _fused_sigmoid_mxfp8_quant_and_lora_a_kernel,
    )

    target = GPUTarget("cuda", 120, 32)
    specs = [
        (
            "m1a_sigmoid_mxfp8_lora_a",
            _fused_sigmoid_mxfp8_quant_and_lora_a_kernel,
            {
                "o_ptr": "*bf16",
                "g_ptr": "*bf16",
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
                "stride_om": "i32",
                "stride_gm": "i32",
                "stride_ar": "i32",
                "stride_hs": "i32",
                "stride_hm": "i32",
            },
            {"R_PAD": 16, "COMPUTE_LORA_A": True, "DIRECT_H": True, "ALIGNED_8": True, "K_DIV_128": True},
            {"num_warps": 4, "num_stages": 1},
        ),
        (
            "m1c_lora_da_dx_sigmoid_bwd",
            _fused_lora_da_dx_sigmoid_bwd_kernel,
            {
                "o_ptr": "*bf16",
                "g_ptr": "*bf16",
                "dx_base_ptr": "*bf16",
                "dh_ptr": "*bf16",
                "a_ptr": "*bf16",
                "do_out_ptr": "*bf16",
                "dg_out_ptr": "*bf16",
                "da_out_ptr": "*fp32",
                "scaling": "fp32",
                "N": "i32",
                "K": "i32",
                "R": "i32",
                "M_CHUNK": "i32",
                "stride_om": "i32",
                "stride_gm": "i32",
                "stride_dxm": "i32",
                "stride_dhm": "i32",
                "stride_ar": "i32",
                "stride_dom": "i32",
                "stride_dgm": "i32",
                "stride_da_s": "i32",
                "stride_da_r": "i32",
            },
            {
                "BLOCK_M": 32,
                "BLOCK_K": 128,
                "R_PAD": 16,
                "DIRECT_DA": False,
                "COMPUTE_DO": True,
                "COMPUTE_DG": True,
                "COMPUTE_DA": True,
                "ALIGNED_8": True,
                "K_DIV_BK": True,
                "R_ALIGNED_8": True,
            },
            {"num_warps": 8, "num_stages": 1},
        ),
        (
            "m1c_lora_da_dx_sigmoid_bwd_r32",
            _fused_lora_da_dx_sigmoid_bwd_kernel,
            {
                "o_ptr": "*bf16",
                "g_ptr": "*bf16",
                "dx_base_ptr": "*bf16",
                "dh_ptr": "*bf16",
                "a_ptr": "*bf16",
                "do_out_ptr": "*bf16",
                "dg_out_ptr": "*bf16",
                "da_out_ptr": "*fp32",
                "scaling": "fp32",
                "N": "i32",
                "K": "i32",
                "R": "i32",
                "M_CHUNK": "i32",
                "stride_om": "i32",
                "stride_gm": "i32",
                "stride_dxm": "i32",
                "stride_dhm": "i32",
                "stride_ar": "i32",
                "stride_dom": "i32",
                "stride_dgm": "i32",
                "stride_da_s": "i32",
                "stride_da_r": "i32",
            },
            {
                "BLOCK_M": 32,
                "BLOCK_K": 128,
                "R_PAD": 32,
                "DIRECT_DA": False,
                "COMPUTE_DO": True,
                "COMPUTE_DG": True,
                "COMPUTE_DA": True,
                "ALIGNED_8": True,
                "K_DIV_BK": True,
                "R_ALIGNED_8": True,
            },
            {"num_warps": 8, "num_stages": 2},
        ),
    ]
    div16_m1 = {"K", "R", "stride_dhm", "stride_ar", "stride_da_s", "stride_da_r"}
    for name, fn, sig, consts, opts in specs:
        attrs = {
            (idx,): [["tt.divisibility", 16]]
            for idx, (k, v) in enumerate(sig.items())
            if v.startswith("*") or k in div16_m1
        }
        src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
        compiled = triton.compile(src, target=target, options=opts)
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        stl = sum(1 for ln in sass.splitlines() if " STL" in ln or "\tSTL" in ln)
        ldl = sum(1 for ln in sass.splitlines() if " LDL" in ln or "\tLDL" in ln)
        assert stl == 0 and ldl == 0, f"{name} spilled STL={stl} LDL={ldl}"
        ldg128 = len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128|LDGSTS\.E(?:\.[A-Z0-9]+)*\.128", sass))
        stg128 = len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.128", sass))
        assert ldg128 > 0 and stg128 > 0, f"{name} missing 128-bit ops: ldg128={ldg128} stg128={stg128}"
        if name.startswith("m1c_"):
            u16 = len(re.findall(r"(?:LDG|STG)\.E(?:\.[A-Z0-9]+)*\.U?16", sass))
            assert u16 == 0, f"{name} emitted scalar U16 ops: {u16}"


def test_sigmoid_gate_m1a_nvfp4_bwd_stacking(monkeypatch):
    """Verify Iter 46 NVFP4 ``o_proj`` backward stacks cleanly with M1a forward at M>=4096 (BF16 at M=1024)."""
    from halo.kernels.sm120_nvfp4_dense import DenseLowpWeightPair  # noqa: PLC0415
    from halo.models.families import inkling2 as ink2  # noqa: PLC0415
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    monkeypatch.delenv("HALO_DENSE_NVFP4_PROJ", raising=False)
    monkeypatch.delenv("HALO_DENSE_NVFP4_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_DENSE_MXFP8", raising=False)
    monkeypatch.delenv("HALO_DENSE_MXFP8_MIN_TOKENS", raising=False)
    monkeypatch.setattr(cgd, "_dense_mxfp8_enabled", lambda: True)

    calls: list[str] = []
    fake_op_fwd = object()
    fake_op_bwd = object()
    fake_pair = DenseLowpWeightPair(
        mode="mxfp8_fwd_nvfp4_bwd",
        fwd_fmt="mxfp8",
        bwd_fmt="nvfp4",
        n_out=2048,
        k_in=3072,
        op_w_fwd=fake_op_fwd,
        op_wt_bwd=fake_op_bwd,
        n_pad=2048,
    )

    def _fake_get_pair(w, *, mode, min_free_vram_bytes):
        calls.append(f"get_pair:{mode}")
        return fake_pair

    def _fake_m1a(o_2d, g_2d, lora_a_w, *, return_operand=False):
        calls.append(f"m1a:{o_2d.shape[0]}:{return_operand}")
        return object(), torch.zeros((o_2d.shape[0], lora_a_w.shape[0]), dtype=o_2d.dtype)

    def _fake_mx_mm_from_op(op_x, op_w_t):
        calls.append(f"mx_mm_from_op:{op_w_t is fake_op_fwd}")
        return torch.zeros((4096, 2048), dtype=torch.bfloat16)

    def _fake_nvfp4_bwd(dy_2d, pair):
        calls.append(f"nvfp4_bwd:{pair.bwd_fmt}:{pair.op_wt_bwd is fake_op_bwd}")
        return torch.zeros((dy_2d.shape[0], 3072), dtype=dy_2d.dtype)

    monkeypatch.setattr(cgd, "get_dense_lowp_weight_pair", _fake_get_pair)
    monkeypatch.setattr(cgd, "fused_sigmoid_mxfp8_quant_and_lora_a", _fake_m1a)
    monkeypatch.setattr(cgd, "_dense_mxfp8_mm_from_operand", _fake_mx_mm_from_op)
    monkeypatch.setattr(cgd, "dense_lowp_mm_bwd", _fake_nvfp4_bwd)

    o_4k = torch.zeros((4096, 3072), dtype=torch.bfloat16)
    g_4k = torch.zeros((4096, 3072), dtype=torch.bfloat16)
    base_w = torch.zeros((2048, 3072), dtype=torch.bfloat16)
    lora_a = torch.zeros((16, 3072), dtype=torch.bfloat16)
    lora_b = torch.zeros((2048, 16), dtype=torch.bfloat16)

    out, h, bwd_spec = cgd._sigmoid_gate_lora_mxfp8_fwd_raw(o_4k, g_4k, base_w, lora_a, lora_b, 2.0)
    assert out.shape == (4096, 2048) and h.shape == (4096, 16)
    assert bwd_spec is fake_pair
    dx_base = cgd._sigmoid_gate_lora_mxfp8_bwd_dx_base(
        torch.zeros((4096, 2048), dtype=torch.bfloat16), base_w, bwd_spec
    )
    assert dx_base.shape == (4096, 3072)
    assert calls == [
        "get_pair:mxfp8_fwd_nvfp4_bwd",
        "m1a:4096:True",
        "mx_mm_from_op:True",
        "nvfp4_bwd:nvfp4:True",
    ]

    # M=1024 must stay on exact BF16 forward & BF16 backward (no lowp quant).
    calls.clear()
    monkeypatch.setattr(
        ink2,
        "_sigmoid_gate_lora_fwd_raw_bf16",
        lambda o_2d, g_2d, bw, la, lb, sc: (
            calls.append(f"bf16_fwd:{o_2d.shape[0]}")
            or (
                torch.zeros((o_2d.shape[0], bw.shape[0]), dtype=o_2d.dtype),
                torch.zeros((o_2d.shape[0], la.shape[0]), dtype=o_2d.dtype),
                None,
            )
        ),
    )
    out_1k, h_1k, bwd_1k = cgd._sigmoid_gate_lora_mxfp8_fwd_raw(
        torch.zeros((1024, 3072), dtype=torch.bfloat16),
        torch.zeros((1024, 3072), dtype=torch.bfloat16),
        base_w,
        lora_a,
        lora_b,
        2.0,
    )
    assert out_1k.shape == (1024, 2048) and h_1k.shape == (1024, 16) and bwd_1k is None
    dx_1k = cgd._sigmoid_gate_lora_mxfp8_bwd_dx_base(torch.zeros((1024, 2048), dtype=torch.bfloat16), base_w, bwd_1k)
    assert dx_1k.shape == (1024, 3072)
    assert calls == ["bf16_fwd:1024"]


def _body_fused_lora_fwd_b_add_inplace_packed() -> None:
    from halo.kernels.lorafusion_attn import fused_lora_fwd_b_add_inplace_packed  # noqa: PLC0415

    cases = [
        # Rows of: m_rows, splits, lora_indices, ranks, scaling.
        (48, (128, 64, 24, 128, 64, 64), (0, 1, 4, 5), (16, 16, 16, 16), 2.0),  # 4-LoRA aligned
        (72, (128, 64, 24, 128), (0, 1), (16, 16), 1.5),  # 2-LoRA aligned
        (37, (70, 35, 19, 53), (0, 1, 3), (12, 12, 12), 0.75),  # 3-LoRA unaligned
        (29, (96, 48, 32), (1,), (16,), 2.0),  # 1-LoRA
        (32, (64, 64, 64), (0, 2), (64, 64), 0.5),  # R=64 boundary
        (16, (64, 64), (0, 1), (8, 16), 2.0),  # non-uniform rank fallback
        (16, (64, 64), (0, 1), (72, 72), 1.0),  # R > 64 fallback
        (0, (64, 32, 64), (0, 2), (16, 16), 2.0),  # M=0 edge
    ]
    for ci, (m_rows, splits, lora_indices, ranks, scaling) in enumerate(cases):
        w_tot = sum(splits)
        base_orig = (
            _realistic_bf16((m_rows, w_tot), seed=610 + ci)
            if m_rows > 0
            else torch.empty((0, w_tot), dtype=torch.bfloat16)
        )
        r_tot = sum(ranks)
        h_all = (
            _realistic_bf16((m_rows, r_tot), seed=620 + ci)
            if m_rows > 0
            else torch.empty((0, r_tot), dtype=torch.bfloat16)
        )
        b_ws = [
            _realistic_bf16((splits[idx], rk), seed=630 + ci * 10 + k, std=0.25)
            for k, (idx, rk) in enumerate(zip(lora_indices, ranks, strict=True))
        ]

        # Reference FP64 and out-of-place BF16.
        ref_outs_f64 = [t.double() for t in base_orig.split(splits, dim=-1)]
        h_list = h_all.split(ranks, dim=-1) if len(lora_indices) > 1 else (h_all,)
        for idx, h_i, b_i in zip(lora_indices, h_list, b_ws, strict=True):
            if m_rows > 0:
                ref_outs_f64[idx] = ref_outs_f64[idx] + scaling * (h_i.double() @ b_i.double().t())

        for use_triton in (True, False):
            base_copy = base_orig.clone()
            outs = fused_lora_fwd_b_add_inplace_packed(
                base_copy, h_all, b_ws, splits, lora_indices, scaling, use_triton=use_triton
            )
            assert len(outs) == len(splits)
            for s_idx, (out_t, ref_t) in enumerate(zip(outs, ref_outs_f64, strict=True)):
                assert out_t.shape == (m_rows, splits[s_idx])
                if m_rows == 0:
                    continue
                if s_idx in lora_indices:
                    _assert_exact_parity(out_t, ref_t)
                else:
                    # Non-LoRA slices must be bit-exact untouched.
                    assert torch.equal(out_t, base_orig.split(splits, dim=-1)[s_idx])


def test_fused_lora_fwd_b_add_inplace_packed_parity():
    """Verify Triton & addmm_ in-place packed LoRA-B epilogue parity across aligned/unaligned/fallback/M=0 cases."""
    _run_in_interpreter("_body_fused_lora_fwd_b_add_inplace_packed")


def test_sm120_offline_zero_spill_w8_lorafusion_v2():
    """Offline sm_120 SASS audit for W8 LoRAFusion v2 (in-place fwd_b, 128-bit B2 v2 LDG16=0, aligned B3 v2, BLOCK_C=32)."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not available")
    from halo.kernels.lorafusion_attn import (  # noqa: PLC0415
        _lora_bwd_da_dx_kernel,
        _lora_bwd_dy_dh_db_packed_kernel,
        _lora_fwd_b_add_inplace_packed_kernel,
        _reduce_splits_2d_kernel,
    )

    target = GPUTarget("cuda", 120, 32)
    fwd_b_sig = {
        "base_ptr": "*bf16",
        "h_ptr": "*bf16",
        "b0_ptr": "*bf16",
        "b1_ptr": "*bf16",
        "b2_ptr": "*bf16",
        "b3_ptr": "*bf16",
        "meta_ptr": "*i32",
        "scaling": "fp32",
        "M": "i32",
        "R": "i32",
        "stride_ym": "i32",
        "stride_hm": "i32",
        "stride_b0n": "i32",
        "stride_b1n": "i32",
        "stride_b2n": "i32",
        "stride_b3n": "i32",
    }
    bwd_dy_sig = {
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
    }
    bwd_da_sig = {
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
    }
    red_sig = {
        "part_ptr": "*fp32",
        "out_ptr": "*bf16",
        "ROWS": "i32",
        "COLS": "i32",
        "SPLITS": "i32",
        "stride_ps": "i32",
        "stride_pr": "i32",
        "stride_or": "i32",
    }

    specs = [
        (
            "fwd_b_4lora_inplace",
            _lora_fwd_b_add_inplace_packed_kernel,
            fwd_b_sig,
            {"BLOCK_M": 64, "BLOCK_N": 64, "R_PAD": 16, "N_LORA": 4, "ALIGNED_YM": True, "ALIGNED_HM": True},
            {"num_warps": 8, "num_stages": 2},
            True,
            False,
        ),
        (
            "fwd_b_2lora_inplace",
            _lora_fwd_b_add_inplace_packed_kernel,
            fwd_b_sig,
            {"BLOCK_M": 64, "BLOCK_N": 64, "R_PAD": 16, "N_LORA": 2, "ALIGNED_YM": True, "ALIGNED_HM": True},
            {"num_warps": 8, "num_stages": 2},
            True,
            False,
        ),
        (
            "bwd_dy_packed_v2_aligned",
            _lora_bwd_dy_dh_db_packed_kernel,
            bwd_dy_sig,
            {
                "BLOCK_M": 64,
                "BLOCK_N": 128,
                "G_N": 2,
                "R_PAD": 16,
                "ALIGNED_COLS": True,
                "DIRECT_DB": False,
                "COMPUTE_DH": True,
                "COMPUTE_DB": True,
                "ALIGNED_DYM": True,
                "ALIGNED_BN": True,
            },
            {"num_warps": 8, "num_stages": 2},
            True,
            True,
        ),
        (
            "bwd_da_dx_v2_bk64",
            _lora_bwd_da_dx_kernel,
            bwd_da_sig,
            {
                "BLOCK_M": 64,
                "BLOCK_K": 64,
                "R_PAD": 16,
                "DIRECT_DA": False,
                "COMPUTE_DA": True,
                "COMPUTE_DX": True,
                "ALIGNED_K8": True,
                "K_DIV_BK": True,
                "R_EXACT": True,
            },
            {"num_warps": 8, "num_stages": 2},
            True,
            False,
        ),
        (
            "bwd_da_dx_v2_bk128",
            _lora_bwd_da_dx_kernel,
            bwd_da_sig,
            {
                "BLOCK_M": 64,
                "BLOCK_K": 128,
                "R_PAD": 64,
                "DIRECT_DA": False,
                "COMPUTE_DA": True,
                "COMPUTE_DX": True,
                "ALIGNED_K8": True,
                "K_DIV_BK": True,
                "R_EXACT": True,
            },
            {"num_warps": 8, "num_stages": 2},
            True,
            False,
        ),
        (
            "reduce_splits_2d_bc32",
            _reduce_splits_2d_kernel,
            red_sig,
            {"BLOCK_R": 16, "BLOCK_C": 32},
            {"num_warps": 4},
            False,
            False,
        ),
    ]
    div16_keys = {
        "K",
        "R",
        "COLS",
        "stride_hm",
        "stride_dhp_g",
        "stride_dhp_m",
        "stride_db_s",
        "stride_db_n",
        "stride_dhm",
        "stride_da_s",
        "stride_da_r",
        "stride_ps",
        "stride_pr",
        "stride_or",
    }
    for name, fn, sig, consts, opts, check_vec128, check_no_ldg16 in specs:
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
        stl = sum(1 for ln in sass.splitlines() if " STL" in ln or "\tSTL" in ln)
        ldl = sum(1 for ln in sass.splitlines() if " LDL" in ln or "\tLDL" in ln)
        assert stl == 0 and ldl == 0, f"{name} spilled STL={stl} LDL={ldl}"
        if check_vec128:
            ldg128 = len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128|LDGSTS\.E(?:\.[A-Z0-9]+)*\.128", sass))
            stg128 = len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.128", sass))
            assert ldg128 > 0 and stg128 > 0, f"{name} missing 128-bit ops: ldg128={ldg128} stg128={stg128}"
        if check_no_ldg16:
            ldg16 = len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.U?16", sass))
            assert ldg16 == 0, f"{name} emitted scalar LDG.E.U16={ldg16}"


def _body_strided_ogate_zero_copy() -> None:
    from halo.kernels.lorafusion_attn import (  # noqa: PLC0415
        fused_lora_da_dx_sigmoid_bwd,
        fused_sigmoid_mxfp8_quant_and_lora_a,
    )
    from halo.models.families.inkling2 import _launch_sigmoid_gate_fwd  # noqa: PLC0415

    m_rows, k_dim, r_dim, w_tot, off3 = 40, 256, 16, 640, 288
    o = _realistic_bf16((m_rows, k_dim), seed=801)
    a_cat = _realistic_bf16((r_dim, k_dim), seed=802, std=0.15)
    packed = torch.full((m_rows, w_tot), 7.5, dtype=torch.bfloat16)
    g_true = _realistic_bf16((m_rows, k_dim), seed=803)
    packed[:, off3 : off3 + k_dim].copy_(g_true)
    g_strided = packed[:, off3 : off3 + k_dim]
    assert not g_strided.is_contiguous() and g_strided.stride() == (w_tot, 1)

    q_s, sf_s, h_s = fused_sigmoid_mxfp8_quant_and_lora_a(o, g_strided, a_cat)
    q_c, sf_c, h_c = fused_sigmoid_mxfp8_quant_and_lora_a(o, g_true, a_cat)
    assert torch.equal(q_s.view(torch.uint8), q_c.view(torch.uint8))
    assert torch.equal(sf_s, sf_c)
    assert torch.equal(h_s, h_c)

    gated_s = torch.empty_like(o)
    gated_c = torch.empty_like(o)
    _launch_sigmoid_gate_fwd(o, g_strided, gated_s)
    _launch_sigmoid_gate_fwd(o, g_true, gated_c)
    assert torch.equal(gated_s, gated_c)

    dx_base = _realistic_bf16((m_rows, k_dim), seed=804)
    dh = _realistic_bf16((m_rows, r_dim), seed=805)
    do_s, dg_s, da_s = fused_lora_da_dx_sigmoid_bwd(o, g_strided, dx_base, dh, a_cat, 2.0)
    do_c, dg_c, da_c = fused_lora_da_dx_sigmoid_bwd(o, g_true, dx_base, dh, a_cat, 2.0)
    assert torch.equal(do_s, do_c)
    assert torch.equal(dg_s, dg_c)
    assert torch.equal(da_s, da_c)


def test_strided_ogate_zero_copy_parity():
    _run_in_interpreter("_body_strided_ogate_zero_copy")


def test_sm120_offline_zero_scalar_u16_quant_and_moe_unpermute_bwd():
    """Verify aligned MXFP8+LoRA-A, MXFP8-only, and MoE unpermute-bwd emit 128-bit ops with zero scalar vector U16."""
    if shutil.which("cuobjdump") is None or _INTERP_ENV:
        pytest.skip("cuobjdump unavailable or TRITON_INTERPRET active")

    from halo.kernels.lorafusion_attn import (  # noqa: PLC0415
        _fused_mxfp8_quant_and_lora_a_kernel,
        _mxfp8_quant_only_blocked_kernel,
    )
    from halo.kernels.moe_permute import _weighted_unpermute_bwd_kernel  # noqa: PLC0415

    target = GPUTarget("cuda", 120, 32)
    mxfp8_lora_sig = {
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
    }
    specs = [
        (
            "mxfp8_quant_lora_a_r64_vec128",
            _fused_mxfp8_quant_and_lora_a_kernel,
            mxfp8_lora_sig,
            {"R_PAD": 64, "DIRECT_H": False, "ALIGNED_8": True, "K_DIV_128": True, "R_EXACT": True},
            {"num_warps": 8, "num_stages": 2},
            0,
            0,
        ),
        (
            "mxfp8_quant_lora_a_r16_vec128",
            _fused_mxfp8_quant_and_lora_a_kernel,
            mxfp8_lora_sig,
            {"R_PAD": 16, "DIRECT_H": True, "ALIGNED_8": True, "K_DIV_128": True, "R_EXACT": True},
            {"num_warps": 4, "num_stages": 2},
            0,
            0,
        ),
        (
            "mxfp8_quant_only_vec128",
            _mxfp8_quant_only_blocked_kernel,
            {
                "x_ptr": "*bf16",
                "q_ptr": "*fp8e4nv",
                "sf_ptr": "*u8",
                "M": "i32",
                "K": "i32",
                "RM": "i32",
                "RK": "i32",
                "stride_xm": "i32",
            },
            {"ALIGNED_XM": True, "K_DIV_128": True},
            {"num_warps": 4, "num_stages": 2},
            0,
            0,
        ),
        (
            "moe_weighted_unpermute_bwd_vec128",
            _weighted_unpermute_bwd_kernel,
            {
                "grad_out_ptr": "*bf16",
                "expert_out_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "token_idx_ptr": "*i64",
                "grad_expert_ptr": "*bf16",
                "grad_weight_ptr": "*fp32",
                "hidden": "i32",
                "grad_out_stride": "i32",
                "weight_grad": "i1",
            },
            {"BLOCK_H": 1024, "ALIGNED_GO": True},
            {"num_warps": 4, "num_stages": 2},
            1,  # Single scalar bf16 weight load weight_ptr[row]
            0,
        ),
    ]
    div16_keys = {"R", "stride_xm", "stride_ar", "stride_hs", "stride_hm", "hidden"}
    for name, fn, sig, consts, opts, max_ldg16, max_stg16 in specs:
        dns = set(getattr(fn, "do_not_specialize", []) or [])
        attrs = {
            (idx,): [["tt.divisibility", 16]]
            for idx, (k, v) in enumerate(sig.items())
            if k not in dns and (v.startswith("*") or k in div16_keys)
        }
        compiled = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs), target=target, options=opts
        )
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        ldg128 = len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128|LDGSTS\.E(?:\.[A-Z0-9]+)*\.128", sass))
        stg128 = len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.128", sass))
        ldg16 = len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.U?16", sass))
        stg16 = len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.U?16", sass))
        assert ldg128 > 0 and stg128 > 0, f"{name} missing 128-bit ops: ldg128={ldg128} stg128={stg128}"
        assert ldg16 <= max_ldg16, f"{name} emitted scalar LDG.E.U16={ldg16} > {max_ldg16}"
        assert stg16 <= max_stg16, f"{name} emitted scalar STG.E.U16={stg16} > {max_stg16}"


def test_sm120_offline_w14c_sig_bwd_and_moe_cute_invmap(tmp_path):
    """Offline sm_120 SASS audit for W14-C: sig_bwd nw=8 ns=2 REG<=128, CuTe GatherReduceH2304 EF, & fused build_inv_map."""
    if shutil.which("cuobjdump") is None or _INTERP_ENV:
        pytest.skip("cuobjdump unavailable or TRITON_INTERPRET active")

    from halo.kernels import moe_permute as mp  # noqa: PLC0415
    from halo.kernels.lorafusion_attn import _fused_lora_da_dx_sigmoid_bwd_kernel  # noqa: PLC0415

    target = GPUTarget("cuda", 120, 32)
    sig_bwd_sig = {
        "o_ptr": "*bf16",
        "g_ptr": "*bf16",
        "dx_base_ptr": "*bf16",
        "dh_ptr": "*bf16",
        "a_ptr": "*bf16",
        "do_out_ptr": "*bf16",
        "dg_out_ptr": "*bf16",
        "da_out_ptr": "*fp32",
        "scaling": "fp32",
        "N": "i32",
        "K": "i32",
        "R": "i32",
        "M_CHUNK": "i32",
        "stride_om": "i32",
        "stride_gm": "i32",
        "stride_dxm": "i32",
        "stride_dhm": "i32",
        "stride_ar": "i32",
        "stride_dom": "i32",
        "stride_dgm": "i32",
        "stride_da_s": "i32",
        "stride_da_r": "i32",
    }
    div16 = {"K", "R", "stride_dhm", "stride_ar", "stride_da_s", "stride_da_r"}
    dns = set(_fused_lora_da_dx_sigmoid_bwd_kernel.do_not_specialize)
    attrs = {
        (idx,): [["tt.divisibility", 16]]
        for idx, (k, v) in enumerate(sig_bwd_sig.items())
        if k not in dns and (v.startswith("*") or k in div16)
    }
    comp = triton.compile(
        ASTSource(
            _fused_lora_da_dx_sigmoid_bwd_kernel,
            sig_bwd_sig,
            {
                "BLOCK_M": 32,
                "BLOCK_K": 128,
                "R_PAD": 16,
                "DIRECT_DA": False,
                "COMPUTE_DO": True,
                "COMPUTE_DG": True,
                "COMPUTE_DA": True,
                "ALIGNED_8": True,
                "K_DIV_BK": True,
                "R_ALIGNED_8": True,
            },
            attrs,
        ),
        target=target,
        options={"num_warps": 8, "num_stages": 2},
    )
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(comp.asm["cubin"])
        f.flush()
        res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
    assert "STACK:0" in res and "LOCAL:0" in res, f"sig_bwd_nw8_ns2 spilled:\n{res}"
    reg_m = re.search(r"REG:(\d+)", res)
    assert reg_m is not None and int(reg_m.group(1)) <= 128, f"sig_bwd_nw8_ns2 REG > 128:\n{res}"
    assert len(re.findall(r"(?:LDG|STG)\.E(?:\.[A-Z0-9]+)*\.U?16", sass)) == 0, "sig_bwd_nw8_ns2 emitted scalar U16"

    # Fused build_inv_map Triton kernels: zero spill.
    for name, fn, sig, consts in (
        (
            "build_inv_map_scatter",
            mp._build_inv_map_scatter_kernel,
            {
                "sorted_tok_ptr": "*i64",
                "counts_ptr": "*i32",
                "inv_map_ptr": "*i64",
                "n_sorted": "i32",
                "recv_N": "i32",
            },
            {"WIDTH": 8, "BLOCK": 256},
        ),
        (
            "sort_inv_map_w8",
            mp._sort_inv_map_w8_kernel,
            {"inv_map_ptr": "*i64", "counts_ptr": "*i32", "recv_N": "i32", "n_sorted": "i32"},
            {"BLOCK_R": 128},
        ),
    ):
        a = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
        c_inv = triton.compile(ASTSource(fn, sig, consts, a), target=target, options={"num_warps": 4})
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(c_inv.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"

    # CuTe-DSL _GatherReduceH2304Sm120 offline sm_120 cubin audit (REG<=40, STACK:0, 8x LDG.128, 1x STG.128).
    if mp._HAS_CUTE_GATHER_REDUCE:
        for has_w in (True, False):
            d_dir = tmp_path / f"gr_w{int(has_w)}"
            d_dir.mkdir()
            k_obj = mp._GatherReduceH2304Sm120(top_k=8, has_weight=has_w)
            sn, so = mp._cute.sym_int(), mp._cute.sym_int()
            mp._cute.compile(
                k_obj,
                mp._cute.runtime.make_fake_tensor(mp._CuteBF16, (sn, 2304), stride=(2304, 1), assumed_align=16),
                mp._cute.runtime.make_fake_tensor(mp._CuteBF16, (sn,), stride=(1,), assumed_align=16),
                mp._cute.runtime.make_fake_tensor(mp._CuteInt64, (so, 8), stride=(8, 1), assumed_align=16),
                mp._cute.runtime.make_fake_tensor(mp._CuteBF16, (so, 2304), stride=(2304, 1), assumed_align=16),
                mp._CuteInt64(0),
                mp._quack_make_fake_stream(),
                options=f"--enable-tvm-ffi --gpu-arch sm_120a --keep-cubin --dump-dir {d_dir}",
            )
            cubins = list(d_dir.glob("*.cubin"))
            assert len(cubins) == 1, f"expected 1 cubin in {d_dir}"
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cubins[0])], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", str(cubins[0])], text=True)
            assert "STACK:0" in res and "LOCAL:0" in res, f"GatherReduce has_w={has_w} spilled:\n{res}"
            reg_m = re.search(r"REG:(\d+)", res)
            assert reg_m is not None and int(reg_m.group(1)) <= 40, f"GatherReduce REG > 40:\n{res}"
            assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) == 8
            assert len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.128", sass)) == 1
            assert len(re.findall(r"\bBAR\.SYNC\b", sass)) == 1


def _body_moe_gather_reduce_cpu_skips_cute() -> None:
    from halo.kernels import moe_permute as mp  # noqa: PLC0415

    assert mp._is_sm120_device(0) is False
    n_out, top_k, hidden = 4, 8, 2304
    tok_idx = torch.arange(n_out, dtype=torch.long).repeat_interleave(top_k)
    inv_map = mp.build_inv_map(tok_idx, n_out, top_k)
    src = _realistic_bf16((n_out * top_k, hidden), seed=911)
    w = _realistic_bf16((n_out * top_k, 1), seed=912).squeeze(-1)
    got = mp._gather_reduce(src, inv_map, w)
    ref = mp.padded_gather_reduce(src, inv_map, w)
    assert got.shape == (n_out, hidden) and got.dtype == torch.bfloat16
    _assert_exact_parity(got, ref.double())


def test_moe_gather_reduce_cpu_skips_cute_safely():
    """Verify CPU BF16 (H=2304, top_k=8) skips CuTe-DSL safely without calling torch.cuda.current_device()."""
    _run_in_interpreter("_body_moe_gather_reduce_cpu_skips_cute")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
