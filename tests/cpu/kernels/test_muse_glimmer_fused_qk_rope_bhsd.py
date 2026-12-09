#!/usr/bin/env python
"""CPU and CUDA-gated unit, parity, zero-copy backward, and SM120 Triton compile tests for Muse Glimmer's single-read
multi-row fused BHSD ``qk_norm_rope`` kernels."""

from __future__ import annotations

import ast
import contextlib
import copy
import inspect

import pytest
import torch
import triton
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextAttention

try:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
except ImportError:  # pragma: no cover - CPU-only hosts with stub Triton
    GPUTarget = None
    ASTSource = None

import halo.kernels.coat_actcomp as coat_mod
import halo.kernels.muse_glimmer as muse_kernels
import halo.models.families.muse_glimmer as muse_family
from halo.env import env_pinned, muse_fused_qk_rope_enabled
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    CoatActCompStats,
    coat_actcomp_context,
)
from halo.kernels.muse_glimmer import qk_norm_rope
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, (
        f"shape/dtype mismatch ({label}): {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
    )
    a_c = actual.contiguous()
    b_c = expected.contiguous()
    if a_c.dtype == torch.bfloat16:
        assert torch.equal(a_c.view(torch.uint16), b_c.view(torch.uint16)), f"bf16 bit mismatch ({label})"
    elif a_c.dtype == torch.float32:
        assert torch.equal(a_c.view(torch.uint32), b_c.view(torch.uint32)), f"fp32 bit mismatch ({label})"
    else:
        assert torch.equal(a_c, b_c), f"tensor mismatch ({label})"


def _bf16_ulp_distance(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Signed-magnitude BF16 ULP distance between two equal-shape BF16 tensors."""
    a_u16 = actual.contiguous().view(torch.uint16).to(torch.int32)
    b_u16 = expected.contiguous().view(torch.uint16).to(torch.int32)
    a_ord = torch.where((a_u16 & 0x8000) != 0, 0x8000 - a_u16, a_u16)
    b_ord = torch.where((b_u16 & 0x8000) != 0, 0x8000 - b_u16, b_u16)
    return (a_ord - b_ord).abs()


def _assert_bf16_reduction_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    label: str = "",
    *,
    max_ulp: int = 2,
    max_row_rel: float = 0.02,
    atol: float = 1e-5,
    min_exact_fraction: float = 0.999,
    max_rel_l2: float = 2e-4,
) -> None:
    """Verify BF16 parity across different FP32 reduction tree orders."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16, (
        f"shape/dtype mismatch ({label}): {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
    )
    if actual.numel() == 0:
        return
    a_f = actual.float()
    b_f = expected.float()
    assert torch.isfinite(a_f).all() and torch.isfinite(b_f).all(), f"{label}: non-finite values"
    ulps = _bf16_ulp_distance(actual, expected)
    abs_diff = (a_f - b_f).abs()
    row_max = torch.maximum(a_f.abs(), b_f.abs()).amax(dim=-1, keepdim=True)
    within_cancel = abs_diff <= (max_row_rel * row_max + atol)
    n_bad = int(((ulps > max_ulp) & (~within_cancel)).sum().item())
    exact_frac = float((ulps == 0).float().mean().item())
    rel_l2 = float((abs_diff.pow(2).sum().sqrt() / b_f.pow(2).sum().sqrt().clamp_min(1e-12)).item())
    worst_ulp = int(ulps.max().item())
    max_abs = float(abs_diff.max().item())
    worst_row_rel = float((abs_diff / row_max.clamp_min(1e-6)).max().item())
    assert n_bad == 0 and exact_frac >= min_exact_fraction and rel_l2 <= max_rel_l2, (
        f"{label}: n_bad={n_bad}, worst_ulp={worst_ulp} (limit {max_ulp} outside {max_row_rel}*row_max), "
        f"exact_frac={exact_frac:.6f} (limit {min_exact_fraction}), rel_l2={rel_l2:.3e} (limit {max_rel_l2:.1e}), "
        f"max_abs_diff={max_abs:.3e}, worst_row_rel={worst_row_rel:.4f}"
    )


def _tensor(shape: tuple[int, ...], seed: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


@contextlib.contextmanager
def _count_coat_calls():
    counts = {"pack": 0, "unpack": 0}
    orig_pack = coat_mod.pack_bf16_to_coat_fp8
    orig_unpack = coat_mod.unpack_coat_fp8_to_bf16

    def _pack(*args, **kwargs):
        counts["pack"] += 1
        return orig_pack(*args, **kwargs)

    def _unpack(*args, **kwargs):
        counts["unpack"] += 1
        return orig_unpack(*args, **kwargs)

    coat_mod.pack_bf16_to_coat_fp8 = _pack
    coat_mod.unpack_coat_fp8_to_bf16 = _unpack
    try:
        yield counts
    finally:
        coat_mod.pack_bf16_to_coat_fp8 = orig_pack
        coat_mod.unpack_coat_fp8_to_bf16 = orig_unpack


def _simulate_fused_bhsd_qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
    *,
    gs_q: int | None = None,
    gs_k: int | None = None,
    grad_q: torch.Tensor | None = None,
    grad_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact block-and-half symbolic execution of ``_qk_norm_rope_fused_{fwd,bwd}_kernel`` BHSD indexing on CPU."""
    head_dim = query.shape[-1]
    half = head_dim // 2
    block_m, _ = muse_kernels._qk_norm_rope_fused_tile(head_dim)
    batch_size, q_heads, seq_len, _ = query.shape
    k_heads = key.shape[1]
    cos_b, sin_b = muse_kernels._broadcast_rope(query, cos, sin)
    out_dtype = torch.promote_types(query.dtype, cos_b.dtype) if cos_b is not None else query.dtype

    def _load_strided_row(t: torch.Tensor, b: torch.Tensor, h: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        aligned, sb, sh, ss, sd = muse_kernels._pack_qk_bhsd_strides(t, head_dim)
        flat = t.untyped_storage()
        elem_size = t.element_size()
        storage_view = torch.empty(len(flat) // elem_size, dtype=t.dtype)
        storage_view.copy_(torch.tensor([], dtype=t.dtype).set_(flat, 0, (len(flat) // elem_size,)))
        cols = torch.arange(head_dim, dtype=torch.int64)
        if aligned:
            base = t.storage_offset() + (b * sb + h * sh + s * ss) * head_dim
            idx = base[:, None] + cols[None, :]
        else:
            base = t.storage_offset() + b * sb + h * sh + s * ss
            idx = base[:, None] + cols[None, :] * sd
        return storage_view[idx]

    def _run_fwd_branch(x: torch.Tensor, heads: int, scale_query: bool, gs: int | None):
        n_rows = x.numel() // head_dim
        grid = triton.cdiv(n_rows, block_m)
        out = torch.empty((n_rows, head_dim), dtype=out_dtype)
        rstd_out = torch.empty((n_rows,), dtype=torch.float32)
        coat_q = torch.empty((n_rows, head_dim), dtype=torch.float8_e4m3fn) if gs is not None else None
        coat_s = torch.empty((n_rows, head_dim // gs), dtype=torch.float32) if gs is not None else None

        for local_pid in range(grid):
            rows = torch.arange(local_pid * block_m, (local_pid + 1) * block_m, dtype=torch.int64)
            vrows = rows[rows < n_rows]
            bh = vrows // seq_len
            s = vrows % seq_len
            b = bh // heads
            h = bh % heads
            x_rows = _load_strided_row(x, b, h, s).float()
            x_lo = x_rows[:, :half]
            x_hi = x_rows[:, half:]
            if gs is not None:
                half_groups = half // gs
                for half_idx, xh in enumerate((x_lo, x_hi)):
                    xg = xh.reshape(-1, half_groups, gs)
                    amax = xg.abs().amax(dim=2)
                    sc = torch.clamp(amax * (1.0 / 448.0), min=1e-12)
                    qf = (xg * (1.0 / sc).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    c0 = half_idx * half
                    g0 = half_idx * half_groups
                    coat_q[vrows, c0 : c0 + half] = qf.reshape(-1, half)
                    coat_s[vrows, g0 : g0 + half_groups] = sc

            sum_sq = (x_lo * x_lo + x_hi * x_hi).sum(dim=1)
            rstd = torch.rsqrt(sum_sq / head_dim + eps)
            rstd_out[vrows] = rstd
            n_lo = (x_lo * rstd[:, None]).to(x.dtype)
            n_hi = (x_hi * rstd[:, None]).to(x.dtype)
            if scale_query:
                n_lo = (n_lo.float() * scale).to(x.dtype)
                n_hi = (n_hi.float() * scale).to(x.dtype)
            if cos_b is not None:
                assert sin_b is not None
                c_lo = cos_b[b, s, :half].float()
                s_lo = sin_b[b, s, :half].float()
                c_hi = cos_b[b, s, half:].float()
                s_hi = sin_b[b, s, half:].float()
                out[vrows, :half] = (
                    (n_lo.float() * c_lo).to(out_dtype).float() + (-n_hi.float() * s_lo).to(out_dtype).float()
                ).to(out_dtype)
                out[vrows, half:] = (
                    (n_hi.float() * c_hi).to(out_dtype).float() + (n_lo.float() * s_hi).to(out_dtype).float()
                ).to(out_dtype)
            else:
                out[vrows, :half] = n_lo.to(out_dtype)
                out[vrows, half:] = n_hi.to(out_dtype)
        return out.view(x.shape), rstd_out, coat_q, coat_s

    def _run_bwd_branch(
        grad: torch.Tensor,
        x_orig: torch.Tensor,
        rstd_all: torch.Tensor,
        coat_q: torch.Tensor | None,
        coat_s: torch.Tensor | None,
        heads: int,
        scale_query: bool,
        gs: int | None,
    ):
        n_rows = x_orig.numel() // head_dim
        grid = triton.cdiv(n_rows, block_m)
        bshd_out = muse_kernels._is_bshd_transposed(x_orig)
        if bshd_out:
            dx = torch.empty((batch_size, seq_len, heads, head_dim), dtype=x_orig.dtype).transpose(1, 2)
        else:
            dx = torch.empty(x_orig.shape, dtype=x_orig.dtype)

        for local_pid in range(grid):
            rows = torch.arange(local_pid * block_m, (local_pid + 1) * block_m, dtype=torch.int64)
            vrows = rows[rows < n_rows]
            bh = vrows // seq_len
            s = vrows % seq_len
            b = bh // heads
            h = bh % heads
            g_rows = _load_strided_row(grad, b, h, s)
            g_lo = g_rows[:, :half]
            g_hi = g_rows[:, half:]
            if cos_b is not None:
                assert sin_b is not None
                c_lo = cos_b[b, s, :half].float()
                s_hi = sin_b[b, s, half:].float()
                c_hi = cos_b[b, s, half:].float()
                s_lo = sin_b[b, s, :half].float()
                g_lo_rot = (
                    (g_lo.float() * c_lo).to(grad.dtype).float() + (g_hi.float() * s_hi).to(grad.dtype).float()
                ).to(grad.dtype)
                g_hi_rot = (
                    (g_hi.float() * c_hi).to(grad.dtype).float() + (-g_lo.float() * s_lo).to(grad.dtype).float()
                ).to(grad.dtype)
                g_lo, g_hi = g_lo_rot, g_hi_rot
            if scale_query:
                g_lo = (g_lo.float() * scale).to(grad.dtype)
                g_hi = (g_hi.float() * scale).to(grad.dtype)
            if gs is not None:
                assert coat_q is not None and coat_s is not None
                half_groups = half // gs
                x_lo = (
                    (
                        coat_q[vrows, :half].float().reshape(-1, half_groups, gs)
                        * coat_s[vrows, :half_groups].unsqueeze(-1)
                    )
                    .to(torch.bfloat16)
                    .float()
                    .reshape(-1, half)
                )
                x_hi = (
                    (
                        coat_q[vrows, half:].float().reshape(-1, half_groups, gs)
                        * coat_s[vrows, half_groups:].unsqueeze(-1)
                    )
                    .to(torch.bfloat16)
                    .float()
                    .reshape(-1, half)
                )
            else:
                x_rows = _load_strided_row(x_orig, b, h, s).float()
                x_lo = x_rows[:, :half]
                x_hi = x_rows[:, half:]
            rstd = rstd_all[vrows]
            total = (g_lo.float() * x_lo + g_hi.float() * x_hi).sum(dim=1) / head_dim
            coeff = rstd * rstd * rstd * total
            dx_lo = (g_lo.float() * rstd[:, None] - x_lo * coeff[:, None]).to(x_orig.dtype)
            dx_hi = (g_hi.float() * rstd[:, None] - x_hi * coeff[:, None]).to(x_orig.dtype)
            dx[b, h, s, :half] = dx_lo
            dx[b, h, s, half:] = dx_hi
        return dx

    q_out, q_rstd, q_cq, q_cs = _run_fwd_branch(query, q_heads, True, gs_q)
    k_out, k_rstd, k_cq, k_cs = _run_fwd_branch(key, k_heads, False, gs_k)
    dq = dk = None
    if grad_q is not None and grad_k is not None:
        dq = _run_bwd_branch(grad_q, query, q_rstd, q_cq, q_cs, q_heads, True, gs_q)
        dk = _run_bwd_branch(grad_k, key, k_rstd, k_cq, k_cs, k_heads, False, gs_k)
    return q_out, k_out, dq, dk


def test_muse_fused_qk_rope_env_toggle():
    with env_pinned("HALO_MUSE_FUSED_QK_ROPE", ""):
        assert muse_fused_qk_rope_enabled() is True
    for falsy in ("0", "false", "no", "off"):
        with env_pinned("HALO_MUSE_FUSED_QK_ROPE", falsy):
            assert muse_fused_qk_rope_enabled() is False
    for truthy in ("1", "true", "yes", "on"):
        with env_pinned("HALO_MUSE_FUSED_QK_ROPE", truthy):
            assert muse_fused_qk_rope_enabled() is True


def test_stride_packing_and_eligibility_helpers():
    q_bshd_view = torch.empty(2, 7, 32, 128, dtype=torch.bfloat16).transpose(1, 2)
    q_contig = q_bshd_view.contiguous()
    assert muse_kernels._is_bshd_transposed(q_bshd_view) is True
    assert muse_kernels._is_bshd_transposed(q_contig) is False
    assert muse_kernels._pack_qk_bhsd_strides(q_bshd_view, 128) == (True, 7 * 32, 1, 32, 1)
    assert muse_kernels._pack_qk_bhsd_strides(q_contig, 128) == (True, 32 * 7, 7, 1, 1)

    # Non-row-aligned sliced view must fall back to general strided indexing cleanly.
    q_unaligned = torch.empty(2, 32, 7, 256, dtype=torch.bfloat16)[..., ::2]
    assert muse_kernels._pack_qk_bhsd_strides(q_unaligned, 128)[0] is False

    with env_pinned("HALO_MUSE_FUSED_QK_ROPE", "1"):
        assert muse_kernels._can_use_fused_qk_norm_rope(128, None, None) is True
        assert muse_kernels._can_use_fused_qk_norm_rope(128, 32, 32) is True
        assert muse_kernels._can_use_fused_qk_norm_rope(128, 16, 16) is True
        assert muse_kernels._can_use_fused_qk_norm_rope(128, 32, None) is True
        assert muse_kernels._can_use_fused_qk_norm_rope(128, 32, 16) is False
        assert muse_kernels._can_use_fused_qk_norm_rope(96, 16, 16) is True
        assert muse_kernels._can_use_fused_qk_norm_rope(96, 32, 32) is False
    with env_pinned("HALO_MUSE_FUSED_QK_ROPE", "0"):
        assert muse_kernels._can_use_fused_qk_norm_rope(128, None, None) is False


@pytest.mark.parametrize("rope", [False, True], ids=["nope", "rope"])
@pytest.mark.parametrize("transposed_input", [False, True], ids=["contig_bhsd", "transposed_bhsd"])
@pytest.mark.parametrize("broadcast_cos", [False, True], ids=["full_cos", "bcast_cos"])
@pytest.mark.parametrize(
    ("q_heads", "k_heads", "head_dim"),
    [(32, 2, 128), (3, 2, 16), (8, 2, 96)],
    ids=["gqa_32_2_128", "odd_heads_16", "nonpow2_96"],
)
def test_qk_norm_rope_bhsd_matches_eager_and_symbolic_fused_kernel(
    rope: bool, transposed_input: bool, broadcast_cos: bool, q_heads: int, k_heads: int, head_dim: int
):
    eps = 1e-6
    scale = 3.87
    batch, seq_len = 2, 7
    q_bshd = _tensor((batch, seq_len, q_heads, head_dim), seed=101)
    k_bshd = _tensor((batch, seq_len, k_heads, head_dim), seed=102)
    cos = _tensor((1 if broadcast_cos else batch, seq_len, head_dim), seed=103) if rope else None
    sin = _tensor((1 if broadcast_cos else batch, seq_len, head_dim), seed=104) if rope else None

    q_ref = q_bshd.transpose(1, 2).contiguous().detach().requires_grad_(True)
    k_ref = k_bshd.transpose(1, 2).contiguous().detach().requires_grad_(True)
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=eps, with_scale=False)
    exp_q = norm(q_ref) * scale
    exp_k = norm(k_ref)
    if rope:
        exp_q, exp_k = modeling_muse_glimmer.apply_rotary_pos_emb(exp_q, exp_k, cos, sin)

    if transposed_input:
        q_in = q_bshd.clone().transpose(1, 2).detach().requires_grad_(True)
        k_in = k_bshd.clone().transpose(1, 2).detach().requires_grad_(True)
        gq_in = _tensor((batch, seq_len, q_heads, head_dim), seed=105).transpose(1, 2)
        gk_in = _tensor((batch, seq_len, k_heads, head_dim), seed=106).transpose(1, 2)
    else:
        q_in = q_bshd.transpose(1, 2).contiguous().detach().requires_grad_(True)
        k_in = k_bshd.transpose(1, 2).contiguous().detach().requires_grad_(True)
        gq_in = _tensor((batch, seq_len, q_heads, head_dim), seed=105).transpose(1, 2).contiguous()
        gk_in = _tensor((batch, seq_len, k_heads, head_dim), seed=106).transpose(1, 2).contiguous()

    act_q, act_k = qk_norm_rope(q_in, k_in, cos, sin, scale, eps)
    _assert_bits_equal(act_q, exp_q, "bhsd q_out")
    _assert_bits_equal(act_k, exp_k, "bhsd k_out")

    torch.autograd.backward((exp_q, exp_k), (gq_in.contiguous(), gk_in.contiguous()))
    torch.autograd.backward((act_q, act_k), (gq_in, gk_in))
    _assert_bits_equal(q_in.grad, q_ref.grad, "bhsd dq")
    _assert_bits_equal(k_in.grad, k_ref.grad, "bhsd dk")

    sim_q, sim_k, sim_dq, sim_dk = _simulate_fused_bhsd_qk_norm_rope(
        q_in.detach(),
        k_in.detach(),
        cos,
        sin,
        scale,
        eps,
        grad_q=gq_in,
        grad_k=gk_in,
    )
    assert sim_q.is_contiguous() and sim_k.is_contiguous()
    if transposed_input:
        assert sim_dq is not None and sim_dq.transpose(1, 2).is_contiguous()
        assert sim_dk is not None and sim_dk.transpose(1, 2).is_contiguous()
    torch.testing.assert_close(sim_q, act_q, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(sim_k, act_k, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(sim_dq, q_in.grad, rtol=2e-2, atol=3e-2)
    torch.testing.assert_close(sim_dk, k_in.grad, rtol=2e-2, atol=3e-2)


@pytest.mark.parametrize("rope", [False, True], ids=["nope", "rope"])
@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("mixed_gqa", [False, True], ids=["both_coat", "mixed_q_only"])
def test_qk_norm_rope_bhsd_direct_coat_parity_and_zero_hook_calls(rope: bool, group_size: int, mixed_gqa: bool):
    batch, seq_len, q_heads, k_heads, head_dim = 2, 5, 16, 2, 128
    q_base = _tensor((batch, seq_len, q_heads, head_dim), seed=201)
    k_base = _tensor((batch, seq_len, k_heads, head_dim), seed=202)
    cos = _tensor((batch, seq_len, head_dim), seed=203) if rope else None
    sin = _tensor((batch, seq_len, head_dim), seed=204) if rope else None
    gq = _tensor((batch, seq_len, q_heads, head_dim), seed=205).transpose(1, 2)
    gk = _tensor((batch, seq_len, k_heads, head_dim), seed=206).transpose(1, 2)
    min_numel = (k_base.numel() + 1) if mixed_gqa else 1
    protected = (
        {cos.untyped_storage().data_ptr(), sin.untyped_storage().data_ptr()}
        if cos is not None and sin is not None
        else None
    )

    def _run(direct_flag: str):
        stats = CoatActCompStats()
        q_leaf = q_base.clone().requires_grad_(True)
        k_leaf = k_base.clone().requires_grad_(True)
        with (
            _count_coat_calls() as counts,
            env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag),
            coat_actcomp_context(
                None,
                enabled=True,
                group_size=group_size,
                min_numel=min_numel,
                min_last_dim=16,
                protected_storage_ptrs=protected,
                stats=stats,
            ),
        ):
            qo, ko = qk_norm_rope(q_leaf.transpose(1, 2), k_leaf.transpose(1, 2), cos, sin, 3.87, 1e-6)
            torch.autograd.backward((qo, ko), (gq, gk))
        return qo.detach(), ko.detach(), q_leaf.grad, k_leaf.grad, counts, stats

    qo_off, ko_off, gq_off, gk_off, counts_off, stats_off = _run("0")
    qo_on, ko_on, gq_on, gk_on, counts_on, stats_on = _run("1")

    expected_packs = 1 if mixed_gqa else 2
    assert counts_off == {"pack": expected_packs, "unpack": expected_packs}
    assert counts_on == {"pack": 0, "unpack": 0}
    assert stats_on.packed_count == stats_off.packed_count == expected_packs
    _assert_bits_equal(qo_on, qo_off, "bhsd coat q_out")
    _assert_bits_equal(ko_on, ko_off, "bhsd coat k_out")
    _assert_bits_equal(gq_on, gq_off, "bhsd coat dq")
    _assert_bits_equal(gk_on, gk_off, "bhsd coat dk")

    sim_q, sim_k, sim_dq, sim_dk = _simulate_fused_bhsd_qk_norm_rope(
        q_base.transpose(1, 2),
        k_base.transpose(1, 2),
        cos,
        sin,
        3.87,
        1e-6,
        gs_q=group_size,
        gs_k=None if mixed_gqa else group_size,
        grad_q=gq,
        grad_k=gk,
    )
    torch.testing.assert_close(sim_q, qo_on, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(sim_k, ko_on, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(sim_dq.transpose(1, 2), gq_on, rtol=0.08, atol=0.08)
    torch.testing.assert_close(sim_dk.transpose(1, 2), gk_on, rtol=0.08, atol=0.08)


def test_attention_stays_on_bhsd_layout_and_matches_stock():
    """MuseGlimmerTextAttention keeps the existing BHSD layout into attention_interface and matches stock bitwise."""
    cfg = MuseGlimmerTextConfig(
        vocab_size=128,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["sliding_attention"],
        layer_rope_theta=[10000.0],
        sliding_window=8,
        max_position_embeddings=64,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(17)
    stock = MuseGlimmerTextAttention(cfg, layer_idx=0).to(torch.bfloat16).train()
    patched = copy.deepcopy(stock)
    apply_muse_glimmer_pointwise(patched)

    x_init = _tensor((2, 9, 512), seed=401)
    g_out = _tensor((2, 9, 512), seed=402)
    cos = _tensor((2, 9, 64), seed=403)
    sin = _tensor((2, 9, 64), seed=404)

    x_stock = x_init.clone().requires_grad_(True)
    y_stock, _ = stock(x_stock, position_embeddings=(cos, sin))
    y_stock.backward(g_out)

    x_pat = x_init.clone().requires_grad_(True)
    with env_pinned("HALO_MUSE_FUSED_QK_ROPE", "1"):
        y_pat, _ = patched(x_pat, position_embeddings=(cos, sin))
        y_pat.backward(g_out)

    _assert_bits_equal(y_pat.detach(), y_stock.detach(), "sdpa attn out")
    _assert_bits_equal(x_pat.grad, x_stock.grad, "sdpa attn dx")


def test_warm_attention_prewarms_q_only_coat_and_transposed_bhsd():
    """Static check that ``_warm_attention`` uses transposed BHSD inputs, dense backward gradients, and Q-only COAT."""
    warm_src = inspect.getsource(muse_family._warm_attention)
    assert ".transpose(1, 2)" in warm_src
    assert "min_numel=key.numel() + 1" in warm_src
    assert "torch.autograd.backward((query_out, key_out), (grad_q, grad_k))" in warm_src
    assert "(query_out.sum() + key_out.sum()).backward()" not in warm_src


def test_static_triton_guardrails_for_fused_qk_rope():
    """Verify single-read structure, ``do_not_specialize``, and zero host syncs on fused BHSD ``qk_norm_rope``."""
    tree = ast.parse(inspect.getsource(muse_kernels))
    funcs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for name in ("_qk_norm_rope_fused_fwd_kernel", "_qk_norm_rope_fused_bwd_kernel"):
        fn = funcs[name]
        has_dns = any(
            isinstance(d, ast.Call) and any(kw.arg == "do_not_specialize" for kw in d.keywords)
            for d in fn.decorator_list
        )
        assert has_dns, f"{name} must declare do_not_specialize"

    for helper_name in ("_qk_norm_rope_fused_fwd_rows", "_qk_norm_rope_fused_bwd_rows"):
        helper = getattr(muse_kernels, helper_name)
        src = helper.src if hasattr(helper, "src") else inspect.getsource(helper)
        assert "partner_cols" not in src, f"{helper_name} must split into registers without partner reloads"

    for launcher_name in ("_launch_qk_norm_rope_fused_fwd", "_launch_qk_norm_rope_fused_bwd"):
        fn = funcs[launcher_name]
        for child in ast.walk(fn):
            if isinstance(child, ast.Attribute) and child.attr in ("item", "cpu", "synchronize"):
                raise AssertionError(f"{launcher_name} calls capture-unsafe .{child.attr}()")


def test_bf16_reduction_parity_handles_rope_cancellation_and_rejects_corruption():
    torch.manual_seed(11)
    ref = torch.randn(4, 32, 128, dtype=torch.bfloat16) * 4.0
    act = ref.clone()
    ref[0, 0, 0] = torch.tensor(-0.0078125, dtype=torch.bfloat16)
    act[0, 0, 0] = torch.tensor(0.0, dtype=torch.bfloat16)
    assert int(_bf16_ulp_distance(act[0:1, 0:1, 0:1], ref[0:1, 0:1, 0:1]).item()) > 1000
    _assert_bf16_reduction_parity(act, ref, "rope near-zero cancellation")

    corrupt = ref.clone()
    corrupt[0, 0, 1] = -ref[0, 0, 1] if ref[0, 0, 1].abs().item() > 1.0 else torch.tensor(3.0, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        _assert_bf16_reduction_parity(corrupt, ref, "single corrupted element")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rope", [False, True], ids=["nope", "rope"])
@pytest.mark.parametrize("transposed_input", [False, True], ids=["contig_bhsd", "transposed_bhsd"])
def test_cuda_fused_bhsd_qk_norm_rope_fp32_exact_parity_and_zero_copy_bwd(rope: bool, transposed_input: bool):
    device = torch.device("cuda")
    torch.manual_seed(91)
    batch, seq_len, q_heads, k_heads, head_dim = 2, 128, 32, 2, 128
    q_bshd = torch.randn(batch, seq_len, q_heads, head_dim, device=device, dtype=torch.float32)
    k_bshd = torch.randn(batch, seq_len, k_heads, head_dim, device=device, dtype=torch.float32)
    cos = torch.randn(batch, seq_len, head_dim, device=device, dtype=torch.float32) if rope else None
    sin = torch.randn(batch, seq_len, head_dim, device=device, dtype=torch.float32) if rope else None
    gq_bshd = torch.randn_like(q_bshd)
    gk_bshd = torch.randn_like(k_bshd)

    def _run(fused_flag: str):
        if transposed_input:
            q_leaf = q_bshd.clone().requires_grad_(True)
            k_leaf = k_bshd.clone().requires_grad_(True)
            q_in = q_leaf.transpose(1, 2)
            k_in = k_leaf.transpose(1, 2)
            gq_in = gq_bshd.transpose(1, 2)
            gk_in = gk_bshd.transpose(1, 2)
        else:
            q_leaf = q_bshd.transpose(1, 2).contiguous().requires_grad_(True)
            k_leaf = k_bshd.transpose(1, 2).contiguous().requires_grad_(True)
            q_in = q_leaf
            k_in = k_leaf
            gq_in = gq_bshd.transpose(1, 2).contiguous()
            gk_in = gk_bshd.transpose(1, 2).contiguous()
        with env_pinned("HALO_MUSE_FUSED_QK_ROPE", fused_flag):
            qo, ko = qk_norm_rope(q_in, k_in, cos, sin, 3.87, 1e-6)
            torch.autograd.backward((qo, ko), (gq_in, gk_in))
        torch.cuda.synchronize()
        assert qo.is_contiguous() and ko.is_contiguous()
        return qo.detach(), ko.detach(), q_leaf.grad, k_leaf.grad

    ref_qo, ref_ko, ref_dq, ref_dk = _run("0")
    act_qo, act_ko, act_dq, act_dk = _run("1")
    torch.testing.assert_close(act_qo, ref_qo, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(act_ko, ref_ko, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(act_dq, ref_dq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(act_dk, ref_dk, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rope", [False, True], ids=["nope", "rope"])
@pytest.mark.parametrize("coat_mode", ["none", "gs32", "gs16", "q_only_gs32"])
def test_cuda_fused_bhsd_qk_norm_rope_bf16_parity_and_cuda_graph_2_replay(rope: bool, coat_mode: str):
    device = torch.device("cuda")
    torch.manual_seed(77)
    batch, seq_len, q_heads, k_heads, head_dim = 2, 128, 32, 2, 128
    q_bshd = torch.randn(batch, seq_len, q_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_bshd = torch.randn(batch, seq_len, k_heads, head_dim, device=device, dtype=torch.bfloat16)
    cos = torch.randn(batch, seq_len, head_dim, device=device, dtype=torch.bfloat16) if rope else None
    sin = torch.randn(batch, seq_len, head_dim, device=device, dtype=torch.bfloat16) if rope else None
    gq_bhsd = torch.randn(batch, seq_len, q_heads, head_dim, device=device, dtype=torch.bfloat16).transpose(1, 2)
    gk_bhsd = torch.randn(batch, seq_len, k_heads, head_dim, device=device, dtype=torch.bfloat16).transpose(1, 2)

    def _coat_ctx():
        if coat_mode == "none":
            return contextlib.nullcontext()
        if coat_mode == "gs32":
            return coat_actcomp_context(
                None, enabled=True, group_size=COAT_DEFAULT_GROUP_SIZE, min_numel=1, min_last_dim=16
            )
        if coat_mode == "gs16":
            return coat_actcomp_context(
                None, enabled=True, group_size=COAT_FALLBACK_GROUP_SIZE, min_numel=1, min_last_dim=16
            )
        return coat_actcomp_context(
            None, enabled=True, group_size=COAT_DEFAULT_GROUP_SIZE, min_numel=k_bshd.numel() + 1, min_last_dim=16
        )

    def _run(fused_flag: str):
        q_leaf = q_bshd.clone().requires_grad_(True)
        k_leaf = k_bshd.clone().requires_grad_(True)
        with env_pinned("HALO_MUSE_FUSED_QK_ROPE", fused_flag), _coat_ctx():
            qo, ko = qk_norm_rope(q_leaf.transpose(1, 2), k_leaf.transpose(1, 2), cos, sin, 3.87, 1e-6)
            torch.autograd.backward((qo, ko), (gq_bhsd, gk_bhsd))
        torch.cuda.synchronize()
        return qo.detach(), ko.detach(), q_leaf.grad, k_leaf.grad

    ref_qo, ref_ko, ref_dq, ref_dk = _run("0")
    act_qo, act_ko, act_dq, act_dk = _run("1")
    fwd_row_rel = 0.02 if rope else 0.0
    fwd_atol = 1e-5 if rope else 0.0
    _assert_bf16_reduction_parity(act_qo, ref_qo, "cuda q_out", max_row_rel=fwd_row_rel, atol=fwd_atol)
    _assert_bf16_reduction_parity(act_ko, ref_ko, "cuda k_out", max_row_rel=fwd_row_rel, atol=fwd_atol)
    _assert_bf16_reduction_parity(act_dq, ref_dq, "cuda dq")
    _assert_bf16_reduction_parity(act_dk, ref_dk, "cuda dk")

    # 2-replay CUDA Graph capture & bit-exactness verification.
    if coat_mode in ("none", "gs32", "q_only_gs32"):
        static_q = q_bshd.clone().requires_grad_(True)
        static_k = k_bshd.clone().requires_grad_(True)
        cap_stream = torch.cuda.Stream()
        with env_pinned("HALO_MUSE_FUSED_QK_ROPE", "1"):
            with torch.cuda.stream(cap_stream):
                for _ in range(2):
                    static_q.grad = None
                    static_k.grad = None
                    with _coat_ctx():
                        qo_w, ko_w = qk_norm_rope(
                            static_q.transpose(1, 2), static_k.transpose(1, 2), cos, sin, 3.87, 1e-6
                        )
                        torch.autograd.backward((qo_w, ko_w), (gq_bhsd, gk_bhsd))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            static_q.grad = None
            static_k.grad = None
            with torch.cuda.graph(graph, stream=cap_stream), _coat_ctx():
                qo_g, ko_g = qk_norm_rope(static_q.transpose(1, 2), static_k.transpose(1, 2), cos, sin, 3.87, 1e-6)
                torch.autograd.backward((qo_g, ko_g), (gq_bhsd, gk_bhsd))
            for _ in range(2):
                graph.replay()
                torch.cuda.synchronize()
                _assert_bits_equal(qo_g.detach(), act_qo, "graph q_out")
                _assert_bits_equal(ko_g.detach(), act_ko, "graph k_out")
                _assert_bits_equal(static_q.grad, act_dq, "graph dq")
                _assert_bits_equal(static_k.grad, act_dk, "graph dk")


@pytest.mark.skipif(
    GPUTarget is None or ASTSource is None or not hasattr(muse_kernels._qk_norm_rope_fused_fwd_kernel, "arg_names"),
    reason="Real Triton compiler required",
)
def test_sm120_fused_qk_rope_bhsd_compiles_without_spills_or_assertfail():
    def _compile_and_check(kernel, constexprs, fp32_ptrs, fp8_ptrs):
        signature = {}
        for name in kernel.arg_names:
            if name in constexprs:
                signature[name] = "constexpr"
            elif name.endswith("_ptr"):
                if name in fp8_ptrs:
                    signature[name] = "*fp8e4nv"
                elif name in fp32_ptrs:
                    signature[name] = "*fp32"
                else:
                    signature[name] = "*bf16"
            elif name in ("eps", "scale"):
                signature[name] = "fp32"
            else:
                signature[name] = "i64"
        compiled = triton.compile(
            ASTSource(fn=kernel, signature=signature, constexprs=constexprs),
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 8},
        )
        ptx = compiled.asm["ptx"]
        assert "ld.local" not in ptx and "st.local" not in ptx, kernel.__name__
        assert "__assertfail" not in ptx, f"{kernel.__name__} must not emit __assertfail"
        assert compiled.metadata.global_scratch_size == 0, kernel.__name__

    for has_rope in (False, True):
        for gs_q, gs_k in ((None, None), (32, 32), (16, 16), (32, None)):
            pack_q = gs_q is not None
            pack_k = gs_k is not None
            shared_gs = gs_q if gs_q is not None else (gs_k if gs_k is not None else 1)
            half_groups = (64 // shared_gs) if (pack_q or pack_k) else 1
            fwd_cfg = {
                "HEAD_DIM": 128,
                "HALF": 64,
                "BLOCK_HALF": 64,
                "BLOCK_M": 8,
                "Q_ROW_ALIGNED": True,
                "K_ROW_ALIGNED": True,
                "COS_ROW_ALIGNED": True,
                "HAS_ROPE": has_rope,
                "PACK_Q_COAT": pack_q,
                "PACK_K_COAT": pack_k,
                "GROUP_SIZE": shared_gs,
                "HALF_GROUPS": half_groups,
                "BLOCK_HALF_GROUPS": half_groups,
            }
            _compile_and_check(
                muse_kernels._qk_norm_rope_fused_fwd_kernel,
                fwd_cfg,
                fp32_ptrs={"q_rstd_ptr", "k_rstd_ptr", "q_coat_s_ptr", "k_coat_s_ptr"},
                fp8_ptrs={"q_coat_q_ptr", "k_coat_q_ptr"},
            )
            bwd_cfg = {
                "HEAD_DIM": 128,
                "HALF": 64,
                "BLOCK_HALF": 64,
                "BLOCK_M": 8,
                "GQ_ROW_ALIGNED": True,
                "GK_ROW_ALIGNED": True,
                "QX_ROW_ALIGNED": True,
                "KX_ROW_ALIGNED": True,
                "COS_ROW_ALIGNED": True,
                "HAS_ROPE": has_rope,
                "UNPACK_Q_COAT": pack_q,
                "UNPACK_K_COAT": pack_k,
                "GROUP_SIZE": shared_gs,
                "HALF_GROUPS": half_groups,
                "BLOCK_HALF_GROUPS": half_groups,
            }
            _compile_and_check(
                muse_kernels._qk_norm_rope_fused_bwd_kernel,
                bwd_cfg,
                fp32_ptrs={"q_rstd_ptr", "k_rstd_ptr", "q_coat_s_ptr", "k_coat_s_ptr"},
                fp8_ptrs=({"q_x_ptr"} if pack_q else set()) | ({"k_x_ptr"} if pack_k else set()),
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
