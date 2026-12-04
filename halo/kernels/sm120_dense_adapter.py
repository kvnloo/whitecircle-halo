"""Model-agnostic SM120 frozen-base + LoRA dense accelerator for HF decoder layers.

Reuses ``sm120_nvfp4_dense`` and ``lorafusion_attn`` to accelerate packed ``QKV``/``QKV+Gate``,
gated ``o_proj`` (``M1a``/``M1c``), and dense SwiGLU/GeGLU MLPs with exact BF16 forward by default.
"""

from __future__ import annotations

import importlib
import types
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag, env_int
from halo.hardware import is_sm120_gpu
from halo.kernels.lorafusion_attn import (
    fused_lora_bwd_da_dx,
    fused_lora_bwd_dy_dh_db_packed,
    fused_lora_da_dx_sigmoid_bwd,
    fused_lora_fwd_b_add_inplace_packed,
    fused_mxfp8_quant_and_lora_a,
    fused_sigmoid_mxfp8_quant_and_lora_a,
)
from halo.kernels.sm120_nvfp4_dense import (
    DenseLowpWeightPair,
    dense_lowp_mm_bwd,
    dense_lowp_mm_fwd,
    dense_nvfp4_bwd_min_tokens,
    dense_nvfp4_min_tokens,
    dense_nvfp4_proj_mode,
    get_dense_lowp_weight_pair,
)

_DENSE_ADAPTER_MIN_DIM = 2048
_DENSE_ADAPTER_ALIGN = 128
_DENSE_ADAPTER_MIN_FREE_VRAM_BYTES = 4 * (1024**3)
_FUSED_MXFP8_LORA_A_MIN_TOKENS = 6144

_aux_stream_provider: Callable[[torch.device, int], torch.cuda.Stream | None] | None = None


def set_aux_stream_provider(provider: Callable[[torch.device, int], torch.cuda.Stream | None] | None) -> None:
    """Register an optional auxiliary CUDA stream provider for in-graph backward overlap."""
    global _aux_stream_provider
    _aux_stream_provider = provider


def _get_aux_stream(device: torch.device, m_rows: int) -> torch.cuda.Stream | None:
    if _aux_stream_provider is None:
        return None
    return _aux_stream_provider(device, m_rows)


def _mxfp8_gemm_from_operand(op_x: Any, op_w_t: Any) -> torch.Tensor:
    import quack.gemm_interface as gi  # noqa: PLC0415

    return gi.gemm(op_x, op_w_t, out_dtype=torch.bfloat16, tuned=False)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
        or hasattr(module, "_hf_hook")
    )


def _is_eligible_shape(n_out: int, k_in: int) -> bool:
    return n_out >= _DENSE_ADAPTER_ALIGN and k_in >= _DENSE_ADAPTER_ALIGN and (n_out % _DENSE_ADAPTER_ALIGN) == 0 and (k_in % _DENSE_ADAPTER_ALIGN) == 0


def _resolve_adapter_pair_mode(m_rows: int, n_out: int, k_in: int, *, exact_fwd: bool) -> str | None:
    """Resolve ``DenseLowpWeightPair`` mode for SM120 dense projections (exact BF16 fwd when ``exact_fwd=True``)."""
    if n_out < _DENSE_ADAPTER_MIN_DIM or k_in < _DENSE_ADAPTER_MIN_DIM:
        return None
    if (n_out % _DENSE_ADAPTER_ALIGN) != 0 or (k_in % _DENSE_ADAPTER_ALIGN) != 0:
        return None
    proj_mode = dense_nvfp4_proj_mode()
    fwd_min = dense_nvfp4_min_tokens()
    bwd_min = min(fwd_min, dense_nvfp4_bwd_min_tokens())
    mxfp8_on = env_flag("HALO_DENSE_MXFP8", True)
    mxfp8_min = env_int("HALO_DENSE_MXFP8_MIN_TOKENS", 4096)

    if exact_fwd:
        if proj_mode != "off" and m_rows >= bwd_min:
            return "bf16_fwd_nvfp4_bwd"
        if mxfp8_on and m_rows >= mxfp8_min:
            return "bf16_fwd_mxfp8_bwd"
        return None

    if proj_mode in ("all", "o_proj", "qkv", "o_proj_qkv_bwd") and m_rows >= fwd_min:
        return "nvfp4" if proj_mode == "all" else ("mxfp8_fwd_nvfp4_bwd" if mxfp8_on else "bf16_fwd_nvfp4_bwd")
    if proj_mode == "bwd" and m_rows >= fwd_min:
        return "mxfp8_fwd_nvfp4_bwd" if mxfp8_on else "bf16_fwd_nvfp4_bwd"
    if proj_mode != "off" and m_rows >= bwd_min:
        return "bf16_fwd_nvfp4_bwd"
    if mxfp8_on and m_rows >= mxfp8_min:
        return "mxfp8"
    return None


def _get_adapter_pair(w: torch.Tensor, m_rows: int, *, exact_fwd: bool) -> DenseLowpWeightPair | None:
    if not w.is_cuda or w.dtype != torch.bfloat16 or w.requires_grad or w.dim() != 2 or hasattr(w, "_local_tensor"):
        return None
    mode = _resolve_adapter_pair_mode(m_rows, w.shape[0], w.shape[1], exact_fwd=exact_fwd)
    if mode is None:
        return None
    return get_dense_lowp_weight_pair(w, mode=mode, min_free_vram_bytes=_DENSE_ADAPTER_MIN_FREE_VRAM_BYTES)


def _extract_frozen_base_linear(module: nn.Module) -> nn.Linear | None:
    """Return the frozen bias-free ``nn.Linear`` base of ``module`` (plain or PEFT ``LoraLinear``), else ``None``."""
    if _has_hooks(module):
        return None
    if type(module) is nn.Linear:
        base = module
    elif hasattr(module, "base_layer") and hasattr(module, "lora_A") and hasattr(module, "lora_B"):
        base = module.base_layer
        if type(base) is not nn.Linear or _has_hooks(base):
            return None
    else:
        return None
    if base.bias is not None or base.weight.requires_grad or base.weight.dim() != 2:
        return None
    if base.weight.dtype != torch.bfloat16 or hasattr(base.weight, "_local_tensor"):
        return None
    if not _is_eligible_shape(base.out_features, base.in_features):
        return None
    return base


def _active_lora_tensors(
    module: nn.Module, x_dtype: torch.dtype, *, allow_none: bool = True
) -> tuple[bool, tuple[torch.Tensor, torch.Tensor, float] | None]:
    """Return ``(eligible, (lora_a_w, lora_b_w, scaling) | None)`` for ``module`` at forward time."""
    if type(module) is nn.Linear:
        return (True, None) if allow_none else (False, None)
    if not (hasattr(module, "base_layer") and hasattr(module, "lora_A") and hasattr(module, "lora_B")):
        return False, None
    if getattr(module, "merged", False):
        return False, None
    if getattr(module, "disable_adapters", False):
        return (True, None) if allow_none else (False, None)
    active = getattr(module, "active_adapters", None)
    if not active or len(active) != 1:
        return False, None
    adapter = active[0]
    if adapter not in module.lora_A or adapter not in module.lora_B or adapter in getattr(module, "lora_variant", ()):
        return False, None
    dropout = module.lora_dropout[adapter]
    if getattr(dropout, "p", 0.0) != 0.0 and module.training:
        return False, None
    lora_a = module.lora_A[adapter]
    lora_b = module.lora_B[adapter]
    if type(lora_a) is not nn.Linear or type(lora_b) is not nn.Linear:
        return False, None
    if getattr(lora_a, "bias", None) is not None or getattr(lora_b, "bias", None) is not None:
        return False, None
    if _has_hooks(lora_a) or _has_hooks(lora_b):
        return False, None
    if hasattr(lora_a.weight, "_local_tensor") or hasattr(lora_b.weight, "_local_tensor"):
        return False, None
    if lora_a.weight.dtype != lora_b.weight.dtype or lora_a.weight.dtype not in (x_dtype, torch.float32):
        return False, None
    return True, (lora_a.weight, lora_b.weight, float(module.scaling[adapter]))


def _has_lora_module(module: nn.Module) -> bool:
    return hasattr(module, "base_layer") and hasattr(module, "lora_A") and hasattr(module, "lora_B")


def _pack_frozen_weights(bases: list[nn.Linear], *, share_storage: bool) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Concatenate frozen base weights into contiguous ``w_cat`` and optionally alias ``base.weight`` storage."""
    ws = [b.weight.detach() for b in bases]
    splits = tuple(w.shape[0] for w in ws)
    w_cat = torch.cat(ws, dim=0).contiguous()
    if share_storage:
        offset = 0
        for b, s in zip(bases, splits, strict=True):
            b.weight.data = w_cat[offset : offset + s]
            offset += s
    return w_cat, splits


def _base_bwd_mm(dy: torch.Tensor, w: torch.Tensor, pair: DenseLowpWeightPair | None) -> torch.Tensor:
    if pair is not None and pair.bwd_fmt != "bf16" and pair.op_wt_bwd is not None:
        return dense_lowp_mm_bwd(dy, pair)
    return torch.mm(dy, w)


class _DenseLoRALinearFn(torch.autograd.Function):
    """Exact BF16 (or low-p) frozen base + LoRA linear with NVFP4/MXFP8 backward and ``addmm`` epilogue."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        exact_fwd: bool = True,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        m_rows = x_2d.shape[0]
        pair = _get_adapter_pair(base_w, m_rows, exact_fwd=exact_fwd)
        x_lora = x_2d if lora_a_w.dtype == x_2d.dtype else x_2d.to(lora_a_w.dtype)
        if pair is not None and pair.fwd_fmt == "nvfp4" and pair.op_w_fwd is not None:
            base_out = dense_lowp_mm_fwd(x_2d, pair)
            h = torch.mm(x_lora, lora_a_w.t())
        elif pair is not None and pair.fwd_fmt == "mxfp8" and pair.op_w_fwd is not None:
            if m_rows >= _FUSED_MXFP8_LORA_A_MIN_TOKENS and lora_a_w.dtype == x_2d.dtype:
                op_x, h = fused_mxfp8_quant_and_lora_a(x_2d, lora_a_w, return_operand=True)
                base_out = _mxfp8_gemm_from_operand(op_x, pair.op_w_fwd)
            else:
                base_out = dense_lowp_mm_fwd(x_2d, pair)
                h = torch.mm(x_lora, lora_a_w.t())
        else:
            base_out = torch.mm(x_2d, base_w.t())
            h = torch.mm(x_lora, lora_a_w.t())

        if base_out.numel() > 0:
            if lora_b_w.dtype == base_out.dtype:
                out = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling)
            else:
                out = base_out.add_((torch.mm(h, lora_b_w.t()) * scaling).to(base_out.dtype))
        else:
            out = base_out
        ctx.save_for_backward(x_2d, h, base_w, lora_a_w, lora_b_w)
        ctx.x_shape = x_shape
        ctx.scaling = scaling
        ctx.pair = pair
        return out.reshape(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        scaling = ctx.scaling
        pair = ctx.pair
        dy = grad_out.reshape(-1, grad_out.shape[-1])
        if dy.shape[0] == 0:
            return (
                x_2d.new_zeros(ctx.x_shape) if ctx.needs_input_grad[0] else None,
                None,
                torch.zeros_like(lora_a_w) if ctx.needs_input_grad[2] else None,
                torch.zeros_like(lora_b_w) if ctx.needs_input_grad[3] else None,
                None,
                None,
            )
        z1 = dy[:1, :1]
        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[2]
        need_db = ctx.needs_input_grad[3]

        aux = _get_aux_stream(dy.device, dy.shape[0]) if (need_da and need_dx and x_2d.is_cuda) else None
        if aux is not None and x_2d.dtype == lora_b_w.dtype == lora_a_w.dtype:
            cur = torch.cuda.current_stream(dy.device)
            ev_fork = torch.cuda.Event()
            ev_fork.record(cur)
            aux.wait_event(ev_fork)
            with torch.cuda.stream(aux):
                d_lora_b = (
                    torch.addmm(z1.expand(lora_b_w.shape), dy.t(), h, beta=0.0, alpha=scaling) if need_db else None
                )
                d_h = torch.mm(dy, lora_b_w)
                ev_dh = torch.cuda.Event()
                ev_dh.record(aux)
            dx_base = _base_bwd_mm(dy, base_w, pair)
            cur.wait_event(ev_dh)
            d_h.record_stream(cur)
            if d_lora_b is not None:
                d_lora_b.record_stream(cur)
            d_lora_a, dx_2d = fused_lora_bwd_da_dx(
                x_2d, dx_base, d_h, lora_a_w, scaling, inplace=True, compute_da=True, compute_dx=True
            )
            assert dx_2d is not None
            return dx_2d.reshape(ctx.x_shape), None, d_lora_a, d_lora_b, None, None

        if lora_a_w.dtype != x_2d.dtype:
            dy_lora = dy.to(lora_b_w.dtype)
            d_lora_b = torch.mm(dy_lora.t(), h) * scaling if need_db else None
            d_lora_a = None
            dx = None
            if need_da or need_dx:
                d_h = torch.mm(dy_lora, lora_b_w)
                if need_da:
                    d_lora_a = torch.mm(d_h.t(), x_2d.to(d_h.dtype)) * scaling
                if need_dx:
                    dx_base = _base_bwd_mm(dy, base_w, pair)
                    dx = torch.addmm(
                        dx_base, d_h.to(dx_base.dtype), lora_a_w.to(dx_base.dtype), beta=1.0, alpha=scaling
                    ).reshape(ctx.x_shape)
            return dx, None, d_lora_a, d_lora_b, None, None

        d_lora_b = torch.addmm(z1.expand(lora_b_w.shape), dy.t(), h, beta=0.0, alpha=scaling) if need_db else None
        d_lora_a = None
        dx = None
        if need_da or need_dx:
            d_h = torch.mm(dy, lora_b_w)
            if x_2d.is_cuda and x_2d.dtype == d_h.dtype == lora_a_w.dtype:
                dx_base = _base_bwd_mm(dy, base_w, pair) if need_dx else None
                d_lora_a, dx_2d = fused_lora_bwd_da_dx(
                    x_2d, dx_base, d_h, lora_a_w, scaling, inplace=True, compute_da=need_da, compute_dx=need_dx
                )
                dx = dx_2d.reshape(ctx.x_shape) if dx_2d is not None else None
            else:
                if need_da:
                    d_lora_a = torch.addmm(z1.expand(lora_a_w.shape), d_h.t(), x_2d, beta=0.0, alpha=scaling)
                if need_dx:
                    dx_base = _base_bwd_mm(dy, base_w, pair)
                    dx = torch.addmm(dx_base, d_h, lora_a_w, beta=1.0, alpha=scaling).reshape(ctx.x_shape)
        return dx, None, d_lora_a, d_lora_b, None, None


class _PackedDenseLoRALinearFn(torch.autograd.Function):
    """Packed 2/3/4-way frozen base + LoRA linear with LoRAFusion packed epilogue & NVFP4/MXFP8 backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        splits: tuple[int, ...],
        lora_indices: tuple[int, ...],
        scaling: float,
        exact_fwd: bool,
        return_packed: bool,
        *ab_weights: torch.Tensor,
    ):
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        m_rows = x_2d.shape[0]
        n_lora = len(lora_indices)
        a_ws = ab_weights[0::2]
        b_ws = ab_weights[1::2]
        ranks = tuple(a.shape[0] for a in a_ws)

        pair = _get_adapter_pair(w_cat, m_rows, exact_fwd=exact_fwd)
        a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else (a_ws[0] if n_lora == 1 else None)
        x_lora = x_2d if (a_cat is None or a_cat.dtype == x_2d.dtype) else x_2d.to(a_cat.dtype)

        if pair is not None and pair.fwd_fmt == "nvfp4" and pair.op_w_fwd is not None:
            base_all = dense_lowp_mm_fwd(x_2d, pair)
            h_all = torch.mm(x_lora, a_cat.t()) if a_cat is not None else x_2d.new_empty(0)
        elif pair is not None and pair.fwd_fmt == "mxfp8" and pair.op_w_fwd is not None:
            if a_cat is not None and m_rows >= _FUSED_MXFP8_LORA_A_MIN_TOKENS and a_cat.dtype == x_2d.dtype:
                op_x, h_all = fused_mxfp8_quant_and_lora_a(x_2d, a_cat, return_operand=True)
                base_all = _mxfp8_gemm_from_operand(op_x, pair.op_w_fwd)
            else:
                base_all = dense_lowp_mm_fwd(x_2d, pair)
                h_all = torch.mm(x_lora, a_cat.t()) if a_cat is not None else x_2d.new_empty(0)
        else:
            base_all = torch.mm(x_2d, w_cat.t())
            h_all = torch.mm(x_lora, a_cat.t()) if a_cat is not None else x_2d.new_empty(0)

        if n_lora > 0:
            if all(b.dtype == base_all.dtype for b in b_ws) and h_all.dtype == base_all.dtype:
                outs = fused_lora_fwd_b_add_inplace_packed(base_all, h_all, b_ws, splits, lora_indices, scaling)
            else:
                outs = list(base_all.split(splits, dim=-1))
                h_list = h_all.split(ranks, dim=-1) if n_lora > 1 else (h_all,)
                for idx, h_i, b_i in zip(lora_indices, h_list, b_ws, strict=True):
                    delta = (torch.mm(h_i, b_i.t()) * scaling).to(outs[idx].dtype)
                    outs[idx].add_(delta)
        else:
            outs = list(base_all.split(splits, dim=-1))

        ctx.save_for_backward(x_2d, w_cat, h_all, *ab_weights)
        ctx.meta = (x_shape, splits, lora_indices, ranks, scaling, return_packed)
        ctx.pair = pair
        if return_packed:
            packed_out = base_all if (n_lora == 0 or base_all.stride(-1) == 1) else torch.cat(outs, dim=-1)
            return packed_out.reshape(*x_shape[:-1], w_cat.shape[0])
        return tuple(o.reshape(*x_shape[:-1], s) for o, s in zip(outs, splits, strict=True))

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        saved = ctx.saved_tensors
        x_2d, w_cat, h_all = saved[0], saved[1], saved[2]
        ab_weights = saved[3:]
        x_shape, splits, lora_indices, ranks, scaling, return_packed = ctx.meta
        pair = ctx.pair
        n_rows = x_2d.shape[0]
        n_lora = len(lora_indices)
        a_ws = ab_weights[0::2]
        b_ws = ab_weights[1::2]

        if return_packed:
            g0 = grad_outs[0]
            dy_all = g0.reshape(-1, w_cat.shape[0]) if g0 is not None else x_2d.new_zeros((n_rows, w_cat.shape[0]))
        else:
            dys = [
                g.reshape(-1, s) if g is not None else x_2d.new_zeros((n_rows, s))
                for g, s in zip(grad_outs, splits, strict=True)
            ]
            dy_all = torch.cat(dys, dim=-1)

        need_dx = ctx.needs_input_grad[0]
        need_das = tuple(ctx.needs_input_grad[7 + 2 * k] for k in range(n_lora))
        need_dbs = tuple(ctx.needs_input_grad[7 + 2 * k + 1] for k in range(n_lora))
        ab_grads: list[torch.Tensor | None] = [None] * (2 * n_lora)

        if n_rows == 0:
            dx_zero = x_2d.new_zeros(x_shape) if need_dx else None
            for k in range(n_lora):
                if need_das[k]:
                    ab_grads[2 * k] = torch.zeros_like(a_ws[k])
                if need_dbs[k]:
                    ab_grads[2 * k + 1] = torch.zeros_like(b_ws[k])
            return (dx_zero, None, None, None, None, None, None, *ab_grads)

        if n_lora > 0:
            any_da = any(need_das)
            any_db = any(need_dbs)
            need_dh = any_da or need_dx
            if (
                n_lora >= 2
                and dy_all.is_cuda
                and dy_all.dtype == x_2d.dtype == h_all.dtype
                and all(a.dtype == x_2d.dtype for a in a_ws)
                and all(b.dtype == dy_all.dtype for b in b_ws)
            ):
                aux = _get_aux_stream(dy_all.device, n_rows) if (need_dx and (need_dh or any_db)) else None
                if aux is not None:
                    cur = torch.cuda.current_stream(dy_all.device)
                    ev_fork = torch.cuda.Event()
                    ev_fork.record(cur)
                    aux.wait_event(ev_fork)
                    with torch.cuda.stream(aux):
                        dh_all, db_list = fused_lora_bwd_dy_dh_db_packed(
                            dy_all, h_all, b_ws, splits, lora_indices, scaling, compute_dh=need_dh, compute_db=any_db
                        )
                        ev_aux = torch.cuda.Event()
                        ev_aux.record(aux)
                    dx = _base_bwd_mm(dy_all, w_cat, pair)
                    cur.wait_event(ev_aux)
                    if dh_all is not None:
                        dh_all.record_stream(cur)
                    for db in db_list:
                        if db is not None:
                            db.record_stream(cur)
                else:
                    dx = _base_bwd_mm(dy_all, w_cat, pair) if need_dx else None
                    dh_all, db_list = fused_lora_bwd_dy_dh_db_packed(
                        dy_all, h_all, b_ws, splits, lora_indices, scaling, compute_dh=need_dh, compute_db=any_db
                    )
                for k in range(n_lora):
                    if need_dbs[k]:
                        ab_grads[2 * k + 1] = db_list[k]
                if need_dh and dh_all is not None:
                    a_cat = torch.cat(a_ws, dim=0)
                    da_all, dx = fused_lora_bwd_da_dx(
                        x_2d, dx, dh_all, a_cat, scaling, inplace=True, compute_da=any_da, compute_dx=need_dx
                    )
                    if any_da and da_all is not None:
                        for k, da_k in enumerate(da_all.split(ranks, dim=0)):
                            if need_das[k]:
                                ab_grads[2 * k] = da_k
            else:
                dx = _base_bwd_mm(dy_all, w_cat, pair) if need_dx else None
                dys_sp = dy_all.split(splits, dim=-1)
                h_list = h_all.split(ranks, dim=-1) if n_lora > 1 else (h_all,)
                dh_list: list[torch.Tensor] = []
                for k, idx in enumerate(lora_indices):
                    dy_i = dys_sp[idx]
                    b_k = b_ws[k]
                    a_k = a_ws[k]
                    dy_k = dy_i if dy_i.dtype == b_k.dtype else dy_i.to(b_k.dtype)
                    if need_dbs[k]:
                        ab_grads[2 * k + 1] = torch.mm(dy_k.t(), h_list[k]) * scaling
                    if need_das[k] or need_dx:
                        dh_i = torch.mm(dy_k, b_k)
                        if need_das[k] and not (dy_all.is_cuda and x_2d.dtype == dh_i.dtype == a_k.dtype):
                            x_k = x_2d if x_2d.dtype == dh_i.dtype else x_2d.to(dh_i.dtype)
                            ab_grads[2 * k] = torch.mm(dh_i.t(), x_k) * scaling
                        dh_list.append(dh_i)
                if need_dh and dh_list:
                    a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
                    dh_all = torch.cat(dh_list, dim=-1) if n_lora > 1 else dh_list[0]
                    if dy_all.is_cuda and x_2d.dtype == dh_all.dtype == a_cat.dtype:
                        da_all, dx = fused_lora_bwd_da_dx(
                            x_2d, dx, dh_all, a_cat, scaling, inplace=True, compute_da=any_da, compute_dx=need_dx
                        )
                        if any_da and da_all is not None:
                            for k, da_k in enumerate(da_all.split(ranks, dim=0)):
                                if need_das[k]:
                                    ab_grads[2 * k] = da_k
                    elif need_dx:
                        dx = torch.addmm(
                            dx, dh_all.to(dx.dtype), a_cat.to(dx.dtype), beta=1.0, alpha=scaling
                        )
        else:
            dx = _base_bwd_mm(dy_all, w_cat, pair) if need_dx else None

        dx_out = dx.reshape(x_shape) if dx is not None else None
        return (dx_out, None, None, None, None, None, None, *ab_grads)


class _SigmoidGateDenseLoRALinearFn(torch.autograd.Function):
    """Fuses ``o * sigmoid(gate) -> o_proj`` without saving ``gated``; uses ``M1a`` (when MXFP8) and ``M1c`` bwd."""

    @staticmethod
    def forward(
        ctx,
        o: torch.Tensor,
        ogate: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor | None,
        lora_b_w: torch.Tensor | None,
        scaling: float,
        exact_fwd: bool = True,
    ) -> torch.Tensor:
        o_shape = o.shape
        k_dim = o_shape[-1]
        o_2d = o.reshape(-1, k_dim)
        if not o_2d.is_contiguous():
            o_2d = o_2d.contiguous()
        g_2d = ogate.reshape(-1, k_dim)
        if not g_2d.is_contiguous():
            g_2d = g_2d.contiguous()

        m_rows = o_2d.shape[0]
        pair = _get_adapter_pair(base_w, m_rows, exact_fwd=exact_fwd)
        has_lora = lora_a_w is not None and lora_b_w is not None
        h: torch.Tensor | None = None

        if pair is not None and pair.fwd_fmt == "mxfp8" and pair.op_w_fwd is not None and has_lora and lora_a_w.dtype == o_2d.dtype:
            op_x, h = fused_sigmoid_mxfp8_quant_and_lora_a(o_2d, g_2d, lora_a_w, return_operand=True)
            base_out = _mxfp8_gemm_from_operand(op_x, pair.op_w_fwd)
            out_2d = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling) if base_out.numel() > 0 else base_out
        else:
            # Exact BF16 product matches `attn_output * torch.sigmoid(gate)` with 0 ULP drift and never saves `gated`.
            gated = o_2d * torch.sigmoid(g_2d)
            if pair is not None and pair.fwd_fmt in ("nvfp4", "mxfp8") and pair.op_w_fwd is not None:
                base_out = dense_lowp_mm_fwd(gated, pair)
            else:
                base_out = torch.mm(gated, base_w.t())
            if has_lora:
                g_in = gated if lora_a_w.dtype == gated.dtype else gated.to(lora_a_w.dtype)
                h = torch.mm(g_in, lora_a_w.t())
                if base_out.numel() > 0:
                    if lora_b_w.dtype == base_out.dtype:
                        out_2d = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling)
                    else:
                        out_2d = base_out.add_((torch.mm(h, lora_b_w.t()) * scaling).to(base_out.dtype))
                else:
                    out_2d = base_out
            else:
                out_2d = base_out

        saved_h = h if h is not None else o_2d.new_empty(0)
        saved_a = lora_a_w if lora_a_w is not None else o_2d.new_empty(0)
        saved_b = lora_b_w if lora_b_w is not None else o_2d.new_empty(0)
        ctx.save_for_backward(o_2d, g_2d, saved_h, base_w, saved_a, saved_b)
        ctx.meta = (o_shape, float(scaling), has_lora)
        ctx.pair = pair
        return out_2d.reshape(*o_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        o_2d, g_2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        o_shape, scaling, has_lora = ctx.meta
        pair = ctx.pair
        dy = grad_out.reshape(-1, grad_out.shape[-1])
        if dy.stride(-1) != 1:
            dy = dy.contiguous()

        need_do = ctx.needs_input_grad[0]
        need_dg = ctx.needs_input_grad[1]
        need_da = has_lora and ctx.needs_input_grad[3]
        need_db = has_lora and ctx.needs_input_grad[4]

        if dy.shape[0] == 0:
            return (
                o_2d.new_zeros(o_shape) if need_do else None,
                g_2d.new_zeros(o_shape) if need_dg else None,
                None,
                torch.zeros_like(lora_a_w) if need_da else None,
                torch.zeros_like(lora_b_w) if need_db else None,
                None,
                None,
            )

        d_lora_b = None
        if need_db:
            dy_b = dy if dy.dtype == h.dtype else dy.to(h.dtype)
            d_lora_b = torch.mm(dy_b.t(), h) * scaling

        do_out: torch.Tensor | None = None
        dg_out: torch.Tensor | None = None
        d_lora_a: torch.Tensor | None = None

        if has_lora and (need_do or need_dg or need_da):
            dy_h = dy if dy.dtype == lora_b_w.dtype else dy.to(lora_b_w.dtype)
            d_h = torch.mm(dy_h, lora_b_w)
            dx_base = _base_bwd_mm(dy, base_w, pair) if (need_do or need_dg) else None
            if o_2d.is_cuda and o_2d.dtype == g_2d.dtype == d_h.dtype == lora_a_w.dtype:
                do_2d, dg_2d, d_lora_a = fused_lora_da_dx_sigmoid_bwd(
                    o_2d,
                    g_2d,
                    dx_base,
                    d_h,
                    lora_a_w,
                    scaling,
                    compute_do=need_do,
                    compute_dg=need_dg,
                    compute_da=need_da,
                )
                if do_2d is not None:
                    do_out = do_2d.reshape(o_shape)
                if dg_2d is not None:
                    dg_out = dg_2d.reshape(o_shape)
            else:
                s = torch.sigmoid(g_2d)
                if (need_do or need_dg) and dx_base is not None:
                    d_gated = torch.addmm(
                        dx_base, d_h.to(dx_base.dtype), lora_a_w.to(dx_base.dtype), beta=1.0, alpha=scaling
                    )
                    if need_do:
                        do_out = (d_gated * s).reshape(o_shape)
                    if need_dg:
                        dg_out = (d_gated * o_2d * s * (1.0 - s)).reshape(o_shape)
                if need_da:
                    gated_q = (o_2d * s).to(d_h.dtype)
                    d_lora_a = torch.mm(d_h.t(), gated_q) * scaling
        elif (not has_lora) and (need_do or need_dg):
            dx_base = _base_bwd_mm(dy, base_w, pair)
            s = torch.sigmoid(g_2d)
            if need_do:
                do_out = (dx_base * s).reshape(o_shape)
            if need_dg:
                dg_out = (dx_base * o_2d * s * (1.0 - s)).reshape(o_shape)

        return do_out, dg_out, None, d_lora_a, d_lora_b, None, None


def _apply_packed_dense_lora(
    x: torch.Tensor,
    w_cat: torch.Tensor,
    splits: tuple[int, ...],
    projs: tuple[nn.Module, ...],
    *,
    exact_fwd: bool,
    return_packed: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
    """Run ``_PackedDenseLoRALinearFn`` if all projections have compatible active LoRA state, else ``None``."""
    lora_indices: list[int] = []
    ab_weights: list[torch.Tensor] = []
    scalings: list[float] = []
    for idx, proj in enumerate(projs):
        ok, spec = _active_lora_tensors(proj, x.dtype, allow_none=True)
        if not ok:
            return None
        if spec is not None:
            lora_a_w, lora_b_w, scale = spec
            lora_indices.append(idx)
            ab_weights.extend((lora_a_w, lora_b_w))
            scalings.append(scale)
    if scalings and any(s != scalings[0] for s in scalings):
        return None
    if ab_weights and any(w.dtype != ab_weights[0].dtype for w in ab_weights):
        return None
    eff_scale = scalings[0] if scalings else 0.0
    return _PackedDenseLoRALinearFn.apply(
        x,
        w_cat,
        splits,
        tuple(lora_indices),
        eff_scale,
        exact_fwd,
        return_packed,
        *ab_weights,
    )


def _wrap_dense_lora_linear(module: nn.Module, *, exact_fwd: bool) -> bool:
    """Wrap an eligible PEFT ``LoraLinear`` with ``_DenseLoRALinearFn`` (or slot lookup if paired)."""
    if getattr(module, "_halo_sm120_dense_installed", False):
        return False
    base = _extract_frozen_base_linear(module)
    if base is None or not _has_lora_module(module):
        return False
    orig_forward = module.forward

    def fused_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not args and not kwargs and x.is_cuda and x.numel() > 0 and not torch.compiler.is_compiling():
            ok, spec = _active_lora_tensors(self, x.dtype, allow_none=False)
            if ok and spec is not None:
                lora_a_w, lora_b_w, scale = spec
                return _DenseLoRALinearFn.apply(x, base.weight, lora_a_w, lora_b_w, scale, exact_fwd)
        return orig_forward(x, *args, **kwargs)

    module.forward = types.MethodType(fused_forward, module)
    module._halo_sm120_dense_installed = True
    return True


def _wrap_slot_consumer(module: nn.Module, attn: nn.Module, slot_idx: int, *, exact_fwd: bool) -> None:
    """Intercept ``module(hidden_states)`` inside ``attn.forward`` when ``attn._halo_packed_qkv_slot`` is populated."""
    if getattr(module, "_halo_sm120_slot_installed", False):
        return
    base = _extract_frozen_base_linear(module)
    has_lora = _has_lora_module(module)
    orig_forward = module.forward

    def slot_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        slot = getattr(attn, "_halo_packed_qkv_slot", None)
        if slot is not None and not args and not kwargs and x is slot[0]:
            return slot[1][slot_idx]
        if (
            has_lora
            and base is not None
            and not args
            and not kwargs
            and x.is_cuda
            and x.numel() > 0
            and not torch.compiler.is_compiling()
        ):
            ok, spec = _active_lora_tensors(self, x.dtype, allow_none=False)
            if ok and spec is not None:
                lora_a_w, lora_b_w, scale = spec
                return _DenseLoRALinearFn.apply(x, base.weight, lora_a_w, lora_b_w, scale, exact_fwd)
        return orig_forward(x, *args, **kwargs)

    module.forward = types.MethodType(slot_forward, module)
    module._halo_sm120_slot_installed = True
    module._halo_sm120_dense_installed = True


def _is_glimmer_gated_attn(module: nn.Module) -> bool:
    """True for ``MuseGlimmerTextAttention``-style layers (``qk_norm``, ``qk_scale_factor``, ``gate_proj``, no ``o_norm``)."""
    required = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "qk_norm", "qk_scale_factor", "head_dim", "num_key_value_groups", "scaling", "sliding_window")
    return all(hasattr(module, attr) for attr in required) and not hasattr(module, "o_norm")


def _wrap_attention_module(
    module: nn.Module, *, exact_fwd: bool, share_packed_storage: bool
) -> tuple[bool, bool]:
    """Install packed QKV(/Gate) and optionally fused SigmoidGate+``o_proj`` on an HF attention module."""
    if getattr(module, "_halo_sm120_dense_installed", False) or _has_hooks(module):
        return False, False
    if not all(hasattr(module, name) for name in ("q_proj", "k_proj", "v_proj", "o_proj")):
        return False, False

    has_gate = hasattr(module, "gate_proj")
    projs = (module.q_proj, module.k_proj, module.v_proj, module.gate_proj) if has_gate else (module.q_proj, module.k_proj, module.v_proj)
    bases = [_extract_frozen_base_linear(p) for p in projs]
    if any(b is None for b in bases):
        return False, False
    bases_ok: list[nn.Linear] = [b for b in bases if b is not None]
    in_dim = bases_ok[0].in_features
    device = bases_ok[0].weight.device
    if any(b.in_features != in_dim or b.weight.device != device for b in bases_ok):
        return False, False
    if not any(_has_lora_module(p) for p in projs):
        return False, False

    o_base = _extract_frozen_base_linear(module.o_proj)
    w_cat, splits = _pack_frozen_weights(bases_ok, share_storage=share_packed_storage)
    module._halo_packed_qkv_w_cat = w_cat
    module._halo_packed_qkv_slot = None
    orig_forward = module.forward

    # Glimmer-style output gate without o_norm: fuse attn_output * sigmoid(gate) -> o_proj (M1a/M1c).
    if has_gate and _is_glimmer_gated_attn(module) and o_base is not None:
        attn_mod = importlib.import_module(type(module).__module__)
        apply_rope = getattr(attn_mod, "apply_rotary_pos_emb", None)
        attn_funcs = getattr(attn_mod, "ALL_ATTENTION_FUNCTIONS", None)
        eager_attn = getattr(attn_mod, "eager_attention_forward", None)
        if callable(apply_rope) and attn_funcs is not None and callable(eager_attn):

            def gated_attn_forward(
                self,
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                attention_mask: torch.Tensor | None = None,
                cache: Any = None,
                **kwargs,
            ):
                if (
                    cache is None
                    and kwargs.get("past_key_values") is None
                    and not kwargs.get("output_attentions", False)
                    and hidden_states.is_cuda
                    and hidden_states.numel() > 0
                    and not torch.compiler.is_compiling()
                ):
                    packed = _apply_packed_dense_lora(
                        hidden_states, w_cat, splits, projs, exact_fwd=exact_fwd, return_packed=False
                    )
                    o_ok, o_spec = _active_lora_tensors(self.o_proj, hidden_states.dtype, allow_none=True)
                    if packed is not None and o_ok:
                        q_raw, k_raw, v_raw, g_raw = packed
                        input_shape = hidden_states.shape[:-1]
                        hidden_shape = (*input_shape, -1, self.head_dim)
                        query_states = (self.qk_norm(q_raw.view(hidden_shape).transpose(1, 2)) * self.qk_scale_factor)
                        key_states = self.qk_norm(k_raw.view(hidden_shape).transpose(1, 2))
                        value_states = v_raw.view(hidden_shape).transpose(1, 2)
                        if position_embeddings is not None:
                            cos, sin = position_embeddings
                            query_states, key_states = apply_rope(query_states, key_states, cos, sin)
                        attn_iface = attn_funcs.get_interface(self.config._attn_implementation, eager_attn)
                        attn_output, attn_weights = attn_iface(
                            self,
                            query_states,
                            key_states,
                            value_states,
                            attention_mask,
                            dropout=self.attention_dropout if self.training else 0.0,
                            scaling=self.scaling,
                            sliding_window=self.sliding_window,
                            **kwargs,
                        )
                        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                        a_w, b_w, o_scale = o_spec if o_spec is not None else (None, None, 0.0)
                        out = _SigmoidGateDenseLoRALinearFn.apply(
                            attn_output, g_raw, o_base.weight, a_w, b_w, o_scale, exact_fwd
                        )
                        return out, attn_weights
                return orig_forward(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    cache=cache,
                    **kwargs,
                )

            module.forward = types.MethodType(gated_attn_forward, module)
            module._halo_sm120_dense_installed = True
            for idx, proj in enumerate(projs):
                _wrap_slot_consumer(proj, module, idx, exact_fwd=exact_fwd)
            _wrap_dense_lora_linear(module.o_proj, exact_fwd=exact_fwd)
            return True, True

    # Generic HF attention (Qwen3, Llama, Gemma, MuseSpark, etc.): call-scoped QKV(/Gate) slot + fused o_proj.
    for idx, proj in enumerate(projs):
        _wrap_slot_consumer(proj, module, idx, exact_fwd=exact_fwd)
    _wrap_dense_lora_linear(module.o_proj, exact_fwd=exact_fwd)

    def packed_attn_forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        if hidden_states.is_cuda and hidden_states.numel() > 0 and not torch.compiler.is_compiling():
            packed = _apply_packed_dense_lora(
                hidden_states, w_cat, splits, projs, exact_fwd=exact_fwd, return_packed=False
            )
            if packed is not None:
                self._halo_packed_qkv_slot = (hidden_states, packed)
                try:
                    return orig_forward(hidden_states, *args, **kwargs)
                finally:
                    self._halo_packed_qkv_slot = None
        return orig_forward(hidden_states, *args, **kwargs)

    module.forward = types.MethodType(packed_attn_forward, module)
    module._halo_sm120_dense_installed = True
    return True, False


def _wrap_mlp_module(module: nn.Module, *, exact_fwd: bool, share_packed_storage: bool) -> bool:
    """Pack ``(gate_proj, up_proj)`` and wrap ``down_proj`` on a canonical SwiGLU/GeGLU MLP."""
    if getattr(module, "_halo_sm120_dense_installed", False) or _has_hooks(module):
        return False
    if hasattr(module, "q_proj") or not all(hasattr(module, a) for a in ("gate_proj", "up_proj", "down_proj", "act_fn")):
        return False
    if any(hasattr(module, a) for a in ("global_scale", "swiglu_limit", "limit")):
        return False

    projs = (module.gate_proj, module.up_proj)
    bases = [_extract_frozen_base_linear(p) for p in projs]
    down_base = _extract_frozen_base_linear(module.down_proj)
    if any(b is None for b in bases) or down_base is None:
        return False
    g_base, u_base = bases[0], bases[1]
    assert g_base is not None and u_base is not None
    if g_base.in_features != u_base.in_features or g_base.out_features != u_base.out_features:
        return False
    if down_base.in_features != g_base.out_features or down_base.out_features != g_base.in_features:
        return False
    if g_base.weight.device != u_base.weight.device or g_base.weight.device != down_base.weight.device:
        return False
    if not any(_has_lora_module(p) for p in (*projs, module.down_proj)):
        return False

    w_cat, splits = _pack_frozen_weights([g_base, u_base], share_storage=share_packed_storage)
    module._halo_packed_mlp_w_cat = w_cat
    _wrap_dense_lora_linear(module.down_proj, exact_fwd=exact_fwd)
    orig_forward = module.forward

    def packed_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.numel() > 0 and not torch.compiler.is_compiling():
            glu_mul = getattr(self, "_halo_glu_mul", None)
            use_packed_glu = glu_mul is not None and hasattr(glu_mul, "packed")
            packed = _apply_packed_dense_lora(
                x, w_cat, splits, projs, exact_fwd=exact_fwd, return_packed=use_packed_glu
            )
            if packed is not None:
                if use_packed_glu:
                    act = glu_mul.packed(packed)
                else:
                    gate_out, up_out = packed
                    act = glu_mul(gate_out, up_out) if glu_mul is not None else (self.act_fn(gate_out) * up_out)
                return self.down_proj(act)
        return orig_forward(x)

    module.forward = types.MethodType(packed_mlp_forward, module)
    module._halo_sm120_dense_installed = True
    module.gate_proj._halo_sm120_dense_installed = True
    module.up_proj._halo_sm120_dense_installed = True
    return True


def install_sm120_dense_lora_adapters(
    model: nn.Module,
    *,
    exact_fwd: bool = True,
    share_packed_storage: bool = True,
    require_sm120: bool = True,
) -> dict[str, int]:
    """Install modular SM120 frozen-base + LoRA acceleration across eligible HF attention and MLP modules.

    Cleanly skips non-SM120 GPUs, unsupported shapes (not divisible by 128), non-LoRA modules,
    DTensor/FSDP-sharded weights, and bespoke ``Inkling2*`` modules without raising.
    """
    counts = {"packed_qkv": 0, "o_proj_sigmoid": 0, "packed_mlp": 0, "dense_lora": 0}
    if require_sm120 and not is_sm120_gpu():
        return counts
    if not env_flag("HALO_FUSED_LORA_ADDMM", True):
        return counts

    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name.startswith("Inkling2"):
            continue
        if hasattr(mod, "q_proj") and hasattr(mod, "k_proj") and hasattr(mod, "v_proj") and hasattr(mod, "o_proj"):
            qkv_ok, sig_ok = _wrap_attention_module(
                mod, exact_fwd=exact_fwd, share_packed_storage=share_packed_storage
            )
            if qkv_ok:
                counts["packed_qkv"] += 1
            if sig_ok:
                counts["o_proj_sigmoid"] += 1
        elif hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj") and hasattr(mod, "act_fn"):
            if _wrap_mlp_module(mod, exact_fwd=exact_fwd, share_packed_storage=share_packed_storage):
                counts["packed_mlp"] += 1

    for mod in model.modules():
        if type(mod).__name__.startswith("Inkling2"):
            continue
        if _has_lora_module(mod) and _wrap_dense_lora_linear(mod, exact_fwd=exact_fwd):
            counts["dense_lora"] += 1

    return counts


__all__ = [
    "install_sm120_dense_lora_adapters",
    "set_aux_stream_provider",
]
