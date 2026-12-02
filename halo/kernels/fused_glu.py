"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU, clamped
SwiGLU, and Inkling-2's softcapped SwiGLU. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place
and returns its gradient as one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family
_SOFTCAPPED_SILU = 3  # Inkling 2 / Inkling-2-Mini: tanh(gate/c_g)*c_g * sigmoid(gate) * tanh(up/c_u)*c_u

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def softcapped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """Inkling 2 and Inkling-2-Mini: sigmoid sees raw ``gate``; softcaps bound the linear gate factor and ``up``."""
    input_dtype = gate.dtype
    g, u = gate.float(), up.float()
    return ((torch.tanh(g / gate_cap) * gate_cap) * torch.sigmoid(g) * (torch.tanh(u / up_cap) * up_cap)).to(
        input_dtype
    )


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4 and Qwen/GLM expert widths."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        elif ACTIVATION == 3:
            g_cap = alpha * tanh(gate * (1.0 / alpha))
            u_cap = limit * tanh(up * (1.0 / limit))
            out = g_cap * tl.sigmoid(gate) * u_cap
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    row_weights_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_ROW_WEIGHT: tl.constexpr = False,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_mask = row < n_rows
        mask = col_mask & row_mask
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if HAS_ROW_WEIGHT:
            dout = dout * tl.load(row_weights_ptr + row, mask=row_mask, other=0.0).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        elif ACTIVATION == 3:
            tg = tanh(gate * (1.0 / alpha))
            tu = tanh(up * (1.0 / limit))
            g_cap = alpha * tg
            u_cap = limit * tu
            s = tl.sigmoid(gate)
            act = g_cap * s
            dact_dg = (1.0 - tg * tg) * s + act * (1.0 - s)
            dgate = dout * u_cap * dact_dg
            dup = dout * act * (1.0 - tu * tu)
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_glu_bwd_fp8_kernel(
    gu_f8_ptr,
    gu_sc_ptr,
    dout_ptr,
    row_weights_ptr,
    dgu_ptr,
    n_rows,
    gate_cap,
    up_cap,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_ROW_WEIGHT: tl.constexpr = False,
):
    """Fused FP8 block-64 unpack + SoftcappedSwiGLU backward (reads half HBM bytes of BF16, zero unpack buffer)."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    rk = tl.program_id(1).to(tl.int64)
    RK: tl.constexpr = K // 64
    TWO_K: tl.constexpr = K * 2
    TWO_RK: tl.constexpr = RK * 2
    cols = rk * 64 + tl.arange(0, 64)
    inv_gate_cap = 1.0 / gate_cap
    inv_up_cap = 1.0 / up_cap

    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = row < n_rows
        row_2k = row * TWO_K
        g_sc = tl.load(gu_sc_ptr + row * TWO_RK + rk, mask=mask, other=0.0).to(tl.float32)
        u_sc = tl.load(gu_sc_ptr + row * TWO_RK + RK + rk, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gu_f8_ptr + row_2k + cols, mask=mask, other=0.0).to(tl.float32) * g_sc
        up = tl.load(gu_f8_ptr + row_2k + K + cols, mask=mask, other=0.0).to(tl.float32) * u_sc
        dout = tl.load(dout_ptr + row * K + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_ROW_WEIGHT:
            dout = dout * tl.load(row_weights_ptr + row, mask=mask, other=0.0).to(tl.float32)

        tg = tanh(gate * inv_gate_cap)
        tu = tanh(up * inv_up_cap)
        g_cap = gate_cap * tg
        u_cap = up_cap * tu
        s = tl.sigmoid(gate)
        act = g_cap * s
        dact_dg = (1.0 - tg * tg) * s + act * (1.0 - s)
        dgate = dout * u_cap * dact_dg
        dup = dout * act * (1.0 - tu * tu)

        tl.store(dgu_ptr + row_2k + cols, dgate, mask=mask)
        tl.store(dgu_ptr + row_2k + K + cols, dup, mask=mask)


def softcapped_glu_bwd_packed(
    gate_up: torch.Tensor,
    grad_out: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed SoftcappedSwiGLU backward from BF16 ``gate_up`` ``[M, 2*K]`` + ``grad_out`` ``[M, K]``."""
    rows2d = _as_rows(gate_up)
    n_rows, two_k = rows2d.shape
    width = two_k // 2
    grad = torch.empty((n_rows, two_k), device=rows2d.device, dtype=rows2d.dtype)
    if n_rows > 0:
        if not rows2d.is_cuda:
            g = rows2d[:, :width].float()
            u = rows2d[:, width:].float()
            dout = grad_out.reshape(n_rows, width).float()
            if row_weights is not None:
                dout = dout * row_weights.reshape(n_rows, 1).float()
            tg = torch.tanh(g / gate_cap)
            tu = torch.tanh(u / up_cap)
            s = torch.sigmoid(g)
            act = (gate_cap * tg) * s
            dact_dg = (1.0 - tg * tg) * s + act * (1.0 - s)
            grad[:, :width] = (dout * (up_cap * tu) * dact_dg).to(rows2d.dtype)
            grad[:, width:] = (dout * act * (1.0 - tu * tu)).to(rows2d.dtype)
            return grad
        combine = GluCombine.softcapped_silu(gate_cap, up_cap)
        _glu_backward(
            rows2d[:, :width],
            rows2d[:, width:],
            grad_out,
            grad[:, :width],
            grad[:, width:],
            combine,
            row_weights=row_weights,
        )
    return grad


def softcapped_glu_bwd_fp8(
    gu_f8: torch.Tensor,
    gu_sc: torch.Tensor,
    grad_out: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused FP8 block-64 unpack + SoftcappedSwiGLU backward from ``(gu_f8, gu_sc)`` + ``grad_out`` ``[M, K]``."""
    n_rows, two_k = gu_f8.shape
    width = two_k // 2
    grad = torch.empty((n_rows, two_k), device=grad_out.device, dtype=grad_out.dtype)
    if n_rows > 0:
        rows_per_cta = 8
        grid = (triton.cdiv(n_rows, rows_per_cta), width // 64)
        has_rw = row_weights is not None
        rw_arg = row_weights.contiguous() if has_rw else grad_out
        _softcapped_glu_bwd_fp8_kernel[grid](
            gu_f8.contiguous(),
            gu_sc.contiguous(),
            grad_out.contiguous(),
            rw_arg,
            grad,
            n_rows,
            float(gate_cap),
            float(up_cap),
            K=width,
            ROWS=rows_per_cta,
            HAS_ROW_WEIGHT=has_rw,
            num_warps=4,
            num_stages=2,
        )
    return grad


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _kernel_args(combine: GluCombine) -> dict:
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
    }


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid, tile = _glu_launch(n_rows, width)
    _glu_fwd_kernel[grid](gate, up, out, n_rows, width, gate.stride(0), up.stride(0), **_kernel_args(combine), **tile)
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
    *,
    row_weights: torch.Tensor | None = None,
) -> None:
    n_rows, width = gate.shape
    grid, tile = _glu_launch(n_rows, width)
    grad_c = grad_out.contiguous().view(n_rows, width)
    has_rw = row_weights is not None
    rw_arg = row_weights.contiguous() if has_rw else grad_c
    _glu_bwd_kernel[grid](
        gate,
        up,
        grad_c,
        rw_arg,
        dgate,
        dup,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        **_kernel_args(combine),
        **tile,
        HAS_ROW_WEIGHT=has_rw,
    )


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @classmethod
    def softcapped_silu(cls, gate_cap: float, up_cap: float) -> GluCombine:
        """Inkling 2 / Inkling-2-Mini softcapped SwiGLU (``alpha=gate_cap``, ``limit=up_cap``)."""
        return cls(_SOFTCAPPED_SILU, alpha=float(gate_cap), limit=float(up_cap))

    @property
    def name(self) -> str:
        if self.activation == _SILU:
            return "silu"
        if self.activation == _GELU_TANH:
            return "gelu_tanh"
        if self.activation == _SOFTCAPPED_SILU:
            return "softcapped_silu"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.activation == _SOFTCAPPED_SILU:
            return softcapped_silu_mul_eager(gate, up, self.alpha, self.limit)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
