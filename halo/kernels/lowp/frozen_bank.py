"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.autograd import Function

from halo.kernels.fused_glu import GluCombine, softcapped_glu_bwd_fp8, softcapped_glu_bwd_packed
from halo.kernels.grouped_mm import grouped_mm_forward, grouped_mm_grads
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, dequantize_bank_triton, supports_fused_dequant
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from halo.kernels.lowp.spec import QuantFormat
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.sm120_ht_vjp_moe import (
    active_ht_recompute_scope,
    ht_vjp_prepack_enabled,
    ht_vjp_select_and_pack,
    is_moe_memory_probe_active,
    notify_ht_vjp_backward_pass,
    resolve_ht_vjp_config,
    resolve_ht_vjp_invocation_seed,
    should_use_moe_expert_replay,
    sm120_ht_vjp_bwd_glu_gate_up,
)
from halo.kernels.sm120_nvfp4_grouped_mm import (
    can_use_sm120_algebraic_dw,
    moe_scatter_epilogue_bwd_enabled,
    moe_scatter_epilogue_fwd_enabled,
    register_frozen_banks_order,
    sm120_frozen_grouped_mm_bwd,
    sm120_frozen_grouped_mm_fwd,
    sm120_sonicmoe_bwd_down_gather,
    sm120_sonicmoe_bwd_down_gather_wabs,
    sm120_sonicmoe_bwd_glu_gate_up,
    sm120_sonicmoe_bwd_glu_gate_up_dw,
    sm120_sonicmoe_bwd_glu_gate_up_dw_scatter,
    sm120_sonicmoe_bwd_glu_gate_up_scatter,
    sm120_sonicmoe_glu_down_fwd,
    sm120_sonicmoe_glu_down_scatter_fwd,
    sm120_weighted_unpermute_dw,
    sonicmoe_fp8_gu_min_m,
    supports_sm120_frozen_grouped_mm,
    supports_sm120_sonicmoe_glu_down_fwd,
)
from halo.log import warn_once

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from halo.models.moe.family_specs import FrozenExpertSlot

# ``dequantize`` holds int64 nibble indices and fp32 elements, ~15x its bf16 output, so it runs a few experts at a time.
_DEQUANT_EXPERT_CHUNK = 4

# (format, K) of the CUDA banks already reported on the eager path.
_eager_cuda_banks_warned: set[tuple[QuantFormat, int]] = set()


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 per-expert scale ``[E]``."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        expected_global = (self.num_experts,) if self.quant_format == "nvfp4" else None
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if tuple(self.scales.shape) != expected_scales or actual_global != expected_global:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global}, got {list(self.scales.shape)} and {actual_global}"
            )

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def out_features(self) -> int:
        return self.data.shape[1]

    @property
    def in_features(self) -> int:
        return self.data.shape[2] * (2 if self.quant_format == "nvfp4" else 1)

    def dequantize_linear(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``."""
        end = self.num_experts if end is None else end
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                return dequantize_bank_triton(
                    self.data[start:end], self.scales[start:end], global_scale, self.quant_format
                )
        if self.data.is_cuda:
            warn_once(
                logger,
                _eager_cuda_banks_warned,
                (self.quant_format, self.in_features),
                "A CUDA %s frozen expert bank of K=%d dequantizes on the eager path: the fused kernel takes K a "
                "multiple of %d.",
                self.quant_format,
                self.in_features,
                FUSED_DEQUANT_BLOCK,
            )
        packed = self.quant_format == "nvfp4"
        out = torch.empty(
            (end - start, self.out_features, self.in_features), dtype=torch.bfloat16, device=self.data.device
        )
        with torch.profiler.record_function(f"frozen_bank.dequantize[{self.quant_format}]"):
            for lo in range(start, end, _DEQUANT_EXPERT_CHUNK):
                hi = min(lo + _DEQUANT_EXPERT_CHUNK, end)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=None if self.global_scale is None else self.global_scale[lo:hi].view(-1, 1, 1),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant on one expert of each format and ``K`` among ``banks``, as a kernel's first launch
    compiles it. A bank on the eager path launches nothing."""
    bank_list = list(banks)
    register_frozen_banks_order(bank_list)
    warmed = set()
    for bank in bank_list:
        variant = (bank.quant_format, bank.in_features)
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)


def build_frozen_banks(
    experts: nn.Module, slots: Sequence[FrozenExpertSlot], start: int, end: int, *, already_sharded: bool
) -> dict[str, FrozenExpertBank]:
    """Experts ``[start, end)`` of the container the load filled per ``slots``, one bank per projection keyed by its
    weight name; ``already_sharded`` when the container holds only this rank's experts."""
    rows = slice(None) if already_sharded else slice(start, end)
    banks = {}
    for slot in slots:
        data, scales = experts._buffers[slot.weight], experts._buffers[slot.scale]
        global_scale = None
        if data.dtype == torch.uint8:
            amax = experts._buffers[slot.amax][rows]
            global_scale = (amax.float() / experts._buffers[slot.denominator].float()).contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> torch.Tensor:
        offs = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.save_for_backward(offs)
        if supports_sm120_frozen_grouped_mm(mat_a, offs, bank.quant_format, bank.out_features, bank.in_features):
            return sm120_frozen_grouped_mm_fwd(
                mat_a, bank.data, bank.scales, bank.global_scale, offs, bank.quant_format, bank=bank
            )
        return grouped_mm_forward(mat_a, bank.dequantize_linear().to(mat_a.dtype).transpose(1, 2), offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (offs,) = ctx.saved_tensors
        bank = ctx.bank
        if supports_sm120_frozen_grouped_mm(grad_output, offs, bank.quant_format, bank.out_features, bank.in_features):
            grad_a = sm120_frozen_grouped_mm_bwd(
                grad_output, bank.data, bank.scales, bank.global_scale, offs, bank.quant_format, bank=bank
            )
            return grad_a, None, None
        weight = bank.dequantize_linear().to(grad_output.dtype).transpose(1, 2)
        grad_a, _ = grouped_mm_grads(None, weight, grad_output, offs, needs_a=True, needs_b=False)
        return grad_a, None, None


class _FrozenBankGatherGroupedMM(Function):
    """Fused token gather (``tokens[a_idx]``) + on-the-fly NVFP4/MXFP8 grouped GEMM without materializing
    ``sorted_tokens`` in HBM; backward runs dgrad on the same packed bank followed by atomic-free ``inv_map`` reduce."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        a_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor | None,
        bank: FrozenExpertBank,
    ) -> torch.Tensor:
        offs = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.save_for_backward(offs, inv_map)
        if supports_sm120_frozen_grouped_mm(tokens, offs, bank.quant_format, bank.out_features, bank.in_features):
            return sm120_frozen_grouped_mm_fwd(
                tokens, bank.data, bank.scales, bank.global_scale, offs, bank.quant_format, a_idx=a_idx, bank=bank
            )
        sorted_tokens = tokens.index_select(0, a_idx)
        return grouped_mm_forward(sorted_tokens, bank.dequantize_linear().to(tokens.dtype).transpose(1, 2), offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        offs, inv_map = ctx.saved_tensors
        bank = ctx.bank
        if supports_sm120_frozen_grouped_mm(grad_output, offs, bank.quant_format, bank.out_features, bank.in_features):
            grad_sorted = sm120_frozen_grouped_mm_bwd(
                grad_output, bank.data, bank.scales, bank.global_scale, offs, bank.quant_format, bank=bank
            )
        else:
            weight = bank.dequantize_linear().to(grad_output.dtype).transpose(1, 2)
            grad_sorted, _ = grouped_mm_grads(None, weight, grad_output, offs, needs_a=True, needs_b=False)
        return gather_reduce_rows(grad_sorted, inv_map), None, None, None, None


class _FrozenBankSoftcappedGluDownMM(Function):
    """SonicMoE fused SoftcappedSwiGLU -> 4/6 NVFP4 ``down_proj`` grouped GEMM (zero ``[M, K]`` BF16 intermediate,
    zero ``absmax`` pass, optional block-64 FP8 ``gate_up`` save for ``M >= HALO_SONICMOE_FP8_GU_MIN_M``)."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        offs: torch.Tensor | None,
        bank: FrozenExpertBank,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        offs_i32 = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        if (
            offs_i32 is not None
            and bank.global_scale is not None
            and supports_sm120_sonicmoe_glu_down_fwd(gate_up, offs_i32, bank.quant_format, bank.data, bank.global_scale)
        ):
            min_m = sonicmoe_fp8_gu_min_m()
            save_fp8 = min_m > 0 and gate_up.shape[0] >= min_m
            res = sm120_sonicmoe_glu_down_fwd(
                gate_up,
                bank.data,
                bank.scales,
                bank.global_scale,
                offs_i32,
                gate_cap,
                up_cap,
                bank=bank,
                save_fp8_gu=save_fp8,
            )
            if res is not None:
                out, gu_f8, gu_sc = res
                if save_fp8 and gu_f8 is not None and gu_sc is not None:
                    ctx.saved_fp8 = True
                    ctx.save_for_backward(gu_f8, gu_sc, offs_i32)
                else:
                    ctx.saved_fp8 = False
                    ctx.save_for_backward(gate_up, offs_i32)
                return out

        # Clean fallback if stream-capturing with cold cache or ineligible shape.
        ctx.saved_fp8 = False
        ctx.save_for_backward(gate_up, offs_i32)
        combine = GluCombine.softcapped_silu(gate_cap, up_cap)
        with torch.no_grad():
            mid = combine.packed(gate_up)
            if supports_sm120_frozen_grouped_mm(mid, offs_i32, bank.quant_format, bank.out_features, bank.in_features):
                return sm120_frozen_grouped_mm_fwd(
                    mid, bank.data, bank.scales, bank.global_scale, offs_i32, bank.quant_format, bank=bank
                )
            return grouped_mm_forward(mid, bank.dequantize_linear().to(mid.dtype).transpose(1, 2), offs=offs_i32)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        bank = ctx.bank
        if ctx.saved_fp8:
            gu_f8, gu_sc, offs = ctx.saved_tensors
        else:
            gate_up, offs = ctx.saved_tensors
        if supports_sm120_frozen_grouped_mm(grad_output, offs, bank.quant_format, bank.out_features, bank.in_features):
            d_mid = sm120_frozen_grouped_mm_bwd(
                grad_output, bank.data, bank.scales, bank.global_scale, offs, bank.quant_format, bank=bank
            )
        else:
            weight = bank.dequantize_linear().to(grad_output.dtype).transpose(1, 2)
            d_mid, _ = grouped_mm_grads(None, weight, grad_output, offs, needs_a=True, needs_b=False)
        if ctx.saved_fp8:
            d_gate_up = softcapped_glu_bwd_fp8(gu_f8, gu_sc, d_mid, ctx.gate_cap, ctx.up_cap)
        else:
            d_gate_up = softcapped_glu_bwd_packed(gate_up, d_mid, ctx.gate_cap, ctx.up_cap)
        return d_gate_up, None, None, None, None


def _view_raw_int(tensor: torch.Tensor) -> torch.Tensor:
    """Zero-copy integer bit-view of a contiguous tensor so COAT preserves exact BF16/FP32 bits for replay."""
    t_c = tensor.contiguous()
    elem = t_c.element_size()
    if elem == 2:
        return t_c.view(torch.int16)
    if elem == 4:
        return t_c.view(torch.int32)
    return t_c


def _run_gate_up_fwd(
    tokens: torch.Tensor,
    a_idx: torch.Tensor,
    offs_i32: torch.Tensor,
    gate_up_bank: FrozenExpertBank,
) -> torch.Tensor:
    """Deterministic frozen ``gate_up_proj`` forward shared by original forward and expert-only backward replay."""
    if supports_sm120_frozen_grouped_mm(
        tokens, offs_i32, gate_up_bank.quant_format, gate_up_bank.out_features, gate_up_bank.in_features
    ):
        return sm120_frozen_grouped_mm_fwd(
            tokens,
            gate_up_bank.data,
            gate_up_bank.scales,
            gate_up_bank.global_scale,
            offs_i32,
            gate_up_bank.quant_format,
            a_idx=a_idx,
            bank=gate_up_bank,
        )
    sorted_tokens = tokens.index_select(0, a_idx)
    return grouped_mm_forward(
        sorted_tokens, gate_up_bank.dequantize_linear().to(tokens.dtype).transpose(1, 2), offs=offs_i32
    )


def _run_glu_down_fwd_fallback(
    gate_up: torch.Tensor,
    offs_i32: torch.Tensor,
    down_bank: FrozenExpertBank,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Deterministic SoftcappedSwiGLU + ``down_proj`` fallback shared by forward and expert-only replay."""
    combine = GluCombine.softcapped_silu(gate_cap, up_cap)
    mid = combine.packed(gate_up)
    if supports_sm120_frozen_grouped_mm(
        mid, offs_i32, down_bank.quant_format, down_bank.out_features, down_bank.in_features
    ):
        return sm120_frozen_grouped_mm_fwd(
            mid,
            down_bank.data,
            down_bank.scales,
            down_bank.global_scale,
            offs_i32,
            down_bank.quant_format,
            bank=down_bank,
        )
    return grouped_mm_forward(mid, down_bank.dequantize_linear().to(mid.dtype).transpose(1, 2), offs=offs_i32)


class _FrozenBankSonicMoEFFN(Function):
    """Fused SonicMoE forward + Reverse SonicMoE backward over ``(gate_up_proj, SoftcappedSwiGLU, down_proj,
    WeightedUnpermute)``: eliminates ``[M, H]`` ``d_expert`` HBM traffic via Serialize-Once ``dY`` + linearity."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        gate_up_bank: FrozenExpertBank,
        down_bank: FrozenExpertBank,
        gate_cap: float,
        up_cap: float,
        grad_enabled: bool = True,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        sorted_token_idx_c = sorted_token_idx.contiguous()
        sorted_weights_c = sorted_weights.contiguous()
        inv_map_c = inv_map.contiguous()

        ctx.gate_up_bank = gate_up_bank
        ctx.down_bank = down_bank
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.weights_dtype = sorted_weights_c.dtype
        ctx.tokens_dtype = tokens.dtype
        need_tokens_grad = bool(grad_enabled) and ctx.needs_input_grad[0]
        need_weights_grad = bool(grad_enabled) and ctx.needs_input_grad[1]
        ctx.weight_grad = need_weights_grad
        ctx.has_tokens_save = need_tokens_grad

        scope = active_ht_recompute_scope()
        discarded_ckpt_pass1 = scope is not None and not scope.is_recompute

        ht_cfg = (
            resolve_ht_vjp_config(inv_map_c.shape[0], inv_map_c.shape[1])
            if sorted_token_idx_c.shape[0] == inv_map_c.shape[0] * inv_map_c.shape[1]
            else None
        )
        ht_seed_counter: torch.Tensor | None = None
        ht_call_salt = 0
        if ht_cfg is not None:
            ht_seed_counter, ht_call_salt = resolve_ht_vjp_invocation_seed(gate_up_bank, inv_map_c.device)

        use_expert_replay = (
            need_tokens_grad
            and should_use_moe_expert_replay(inv_map_c.shape[0])
            and (scope is None or is_moe_memory_probe_active())
        )
        prepack_enabled = ht_cfg is not None and ht_vjp_prepack_enabled() and not use_expert_replay
        preselected = prepack_enabled and need_tokens_grad
        ctx.expert_replay = use_expert_replay
        ctx.ht_cfg = ht_cfg
        ctx.ht_seed_counter = ht_seed_counter
        ctx.ht_call_salt = ht_call_salt

        with torch.no_grad():
            gate_up = _run_gate_up_fwd(tokens, sorted_token_idx_c, offs_i32, gate_up_bank)

            use_sonicmoe_glu_down = (
                down_bank.global_scale is not None
                and supports_sm120_sonicmoe_glu_down_fwd(
                    gate_up, offs_i32, down_bank.quant_format, down_bank.data, down_bank.global_scale
                )
            )
            min_m = sonicmoe_fp8_gu_min_m()
            want_fp8 = (
                not use_expert_replay
                and use_sonicmoe_glu_down
                and need_tokens_grad
                and min_m > 0
                and gate_up.shape[0] >= min_m
            )
            m_bwd = inv_map_c.shape[0] * ht_cfg[0] if ht_cfg is not None else gate_up.shape[0]

            bwd_token_idx: torch.Tensor | None = None
            bwd_offs: torch.Tensor | None = None
            bwd_weights: torch.Tensor | None = None
            bwd_inv_map: torch.Tensor | None = None
            bwd_fwd_row_idx: torch.Tensor | None = None
            fwd_to_bwd_row: torch.Tensor | None = None
            if preselected and not discarded_ckpt_pass1:
                assert ht_cfg is not None
                k_bwd, k_head = ht_cfg
                if want_fp8:
                    (
                        bwd_token_idx,
                        bwd_offs,
                        bwd_weights,
                        bwd_inv_map,
                        bwd_fwd_row_idx,
                        fwd_to_bwd_row,
                    ) = ht_vjp_select_and_pack(
                        inv_map_c,
                        sorted_weights_c,
                        sorted_token_idx_c,
                        offs_i32,
                        k_bwd=k_bwd,
                        k_head=k_head,
                        seed_counter=ht_seed_counter,
                        seed_salt=ht_call_salt,
                        return_fwd_to_bwd=True,
                    )
                else:
                    bwd_token_idx, bwd_offs, bwd_weights, bwd_inv_map, bwd_fwd_row_idx = ht_vjp_select_and_pack(
                        inv_map_c,
                        sorted_weights_c,
                        sorted_token_idx_c,
                        offs_i32,
                        k_bwd=k_bwd,
                        k_head=k_head,
                        seed_counter=ht_seed_counter,
                        seed_salt=ht_call_salt,
                    )

            use_algebraic_dw = (
                need_tokens_grad
                and need_weights_grad
                and ht_cfg is None
                and can_use_sm120_algebraic_dw(tokens, offs_i32, gate_up_bank, down_bank, gate_up.shape[0])
            )
            need_expert_out = need_weights_grad and not use_algebraic_dw and not use_expert_replay

            gu_f8: torch.Tensor | None = None
            gu_sc: torch.Tensor | None = None
            saved_fp8 = False
            gu_prepacked = False
            expert_out: torch.Tensor | None = None
            out: torch.Tensor | None = None
            if use_sonicmoe_glu_down:
                actual_save_fp8 = want_fp8 and not discarded_ckpt_pass1
                if (
                    not need_expert_out
                    and fwd_to_bwd_row is None
                    and tokens.dtype == torch.bfloat16
                    and moe_scatter_epilogue_fwd_enabled(tokens.device, gate_up.shape[0])
                ):
                    res_s = sm120_sonicmoe_glu_down_scatter_fwd(
                        gate_up,
                        down_bank.data,
                        down_bank.scales,
                        down_bank.global_scale,
                        offs_i32,
                        sorted_token_idx_c,
                        sorted_weights_c,
                        tokens.shape[0],
                        gate_cap,
                        up_cap,
                        bank=down_bank,
                        save_fp8_gu=actual_save_fp8,
                    )
                    if res_s is not None:
                        out, gu_f8, gu_sc = res_s
                if out is None:
                    res = sm120_sonicmoe_glu_down_fwd(
                        gate_up,
                        down_bank.data,
                        down_bank.scales,
                        down_bank.global_scale,
                        offs_i32,
                        gate_cap,
                        up_cap,
                        bank=down_bank,
                        save_fp8_gu=actual_save_fp8,
                        fwd_to_bwd_row=fwd_to_bwd_row if actual_save_fp8 else None,
                        m_bwd=m_bwd if (actual_save_fp8 and fwd_to_bwd_row is not None) else None,
                    )
                    if res is not None:
                        expert_out, gu_f8, gu_sc = res
                if out is not None or expert_out is not None:
                    if actual_save_fp8 and gu_f8 is not None and gu_sc is not None:
                        saved_fp8 = True
                        gu_prepacked = fwd_to_bwd_row is not None
                    elif want_fp8 and discarded_ckpt_pass1:
                        # Non-reentrant checkpoint Pass 1: _CheckpointFrame immediately discards saved tensors, so
                        # emit 1-byte expanded stubs matching Pass 2's exact (shape, dtype, device) with zero writes.
                        in_features = down_bank.in_features
                        gu_rows = m_bwd if preselected else gate_up.shape[0]
                        gu_f8 = torch.empty((1,), dtype=torch.float8_e4m3fn, device=gate_up.device).expand(
                            gu_rows, 2 * in_features
                        )
                        gu_sc = torch.empty((1,), dtype=torch.float16, device=gate_up.device).expand(
                            gu_rows, 2 * (in_features // 64)
                        )
                        saved_fp8 = True
                        gu_prepacked = preselected

            if out is None:
                if expert_out is None:
                    expert_out = _run_glu_down_fwd_fallback(gate_up, offs_i32, down_bank, gate_cap, up_cap)
                expert_out_c: torch.Tensor | None = expert_out.to(tokens.dtype).contiguous()
                out = gather_reduce_rows(expert_out_c, inv_map_c, sorted_weights_c)
            else:
                expert_out_c = None

        ctx.saved_fp8 = saved_fp8
        ctx.gu_prepacked = gu_prepacked
        ctx.preselected = preselected
        ctx.algebraic_dw = use_algebraic_dw
        if not (need_tokens_grad or need_weights_grad):
            return out
        saved_expert_out = expert_out_c if (need_weights_grad and not use_algebraic_dw) else None
        if not need_tokens_grad:
            ctx.save_for_backward(sorted_token_idx_c, sorted_weights_c, saved_expert_out)
            return out

        if use_expert_replay:
            # Sub-layer expert-only replay: retain ONLY exact input tokens + routing metadata (zero gate_up / expert_out).
            ctx.save_for_backward(
                _view_raw_int(tokens), offs_i32, sorted_token_idx_c, inv_map_c, sorted_weights_c
            )
            return out

        if preselected:
            if discarded_ckpt_pass1:
                assert ht_cfg is not None
                dev = inv_map_c.device
                bwd_offs = torch.empty((1,), dtype=torch.int32, device=dev).expand(offs_i32.shape[0])
                bwd_token_idx = torch.empty((1,), dtype=torch.long, device=dev).expand(m_bwd)
                bwd_inv_map = torch.empty((1,), dtype=torch.long, device=dev).expand(inv_map_c.shape[0], ht_cfg[0])
                bwd_weights = torch.empty((1,), dtype=torch.float32, device=dev).expand(m_bwd)
                if not gu_prepacked:
                    bwd_fwd_row_idx = torch.empty((1,), dtype=torch.long, device=dev).expand(m_bwd)
            assert (
                bwd_offs is not None
                and bwd_token_idx is not None
                and bwd_inv_map is not None
                and bwd_weights is not None
            )
            if gu_prepacked:
                assert gu_f8 is not None and gu_sc is not None
                ctx.save_for_backward(
                    gu_f8,
                    gu_sc,
                    bwd_offs,
                    bwd_token_idx,
                    bwd_inv_map,
                    bwd_weights,
                    sorted_token_idx_c,
                    saved_expert_out,
                )
            else:
                assert bwd_fwd_row_idx is not None
                ctx.save_for_backward(
                    gate_up,
                    bwd_offs,
                    bwd_token_idx,
                    bwd_inv_map,
                    bwd_weights,
                    bwd_fwd_row_idx,
                    sorted_token_idx_c,
                    saved_expert_out,
                )
        elif saved_fp8:
            assert gu_f8 is not None and gu_sc is not None
            ctx.save_for_backward(
                gu_f8, gu_sc, offs_i32, sorted_token_idx_c, inv_map_c, sorted_weights_c, saved_expert_out
            )
        else:
            ctx.save_for_backward(gate_up, offs_i32, sorted_token_idx_c, inv_map_c, sorted_weights_c, saved_expert_out)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        notify_ht_vjp_backward_pass()
        needs_tokens = ctx.needs_input_grad[0]
        needs_weights = ctx.needs_input_grad[1]
        if not ctx.has_tokens_save:
            sorted_token_idx, _sorted_weights, expert_out = ctx.saved_tensors
            grad_weights = None
            if needs_weights:
                assert expert_out is not None
                grad_weights = sm120_weighted_unpermute_dw(grad_out, expert_out, sorted_token_idx).to(
                    ctx.weights_dtype
                )
            return None, grad_weights, None, None, None, None, None, None, None, None

        down_bank = ctx.down_bank
        gate_up_bank = ctx.gate_up_bank
        grad_weights = None

        if ctx.expert_replay:
            tokens_raw, offs, sorted_token_idx, inv_map, sorted_weights = ctx.saved_tensors
            tokens = tokens_raw.view(ctx.tokens_dtype)
            ht_cfg = ctx.ht_cfg
            if ht_cfg is not None:
                k_bwd, k_head = ht_cfg
                bwd_token_idx, bwd_offs, bwd_weights, bwd_inv_map, bwd_fwd_row_idx = ht_vjp_select_and_pack(
                    inv_map,
                    sorted_weights,
                    sorted_token_idx,
                    offs,
                    k_bwd=k_bwd,
                    k_head=k_head,
                    seed_counter=ctx.ht_seed_counter,
                    seed_salt=ctx.ht_call_salt,
                )
            else:
                bwd_token_idx = sorted_token_idx
                bwd_offs = offs
                bwd_weights = sorted_weights
                bwd_inv_map = inv_map
                bwd_fwd_row_idx = None

            with torch.no_grad():
                if needs_weights and not ctx.algebraic_dw:
                    # Replay exact all-8 forward to preserve exact router d_weights across all 8 routes.
                    gate_up = _run_gate_up_fwd(tokens, sorted_token_idx, offs, gate_up_bank)
                    expert_out_r: torch.Tensor | None = None
                    if down_bank.global_scale is not None and supports_sm120_sonicmoe_glu_down_fwd(
                        gate_up, offs, down_bank.quant_format, down_bank.data, down_bank.global_scale
                    ):
                        res = sm120_sonicmoe_glu_down_fwd(
                            gate_up,
                            down_bank.data,
                            down_bank.scales,
                            down_bank.global_scale,
                            offs,
                            ctx.gate_cap,
                            ctx.up_cap,
                            bank=down_bank,
                            save_fp8_gu=False,
                        )
                        if res is not None:
                            expert_out_r = res[0]
                    if expert_out_r is None:
                        expert_out_r = _run_glu_down_fwd_fallback(gate_up, offs, down_bank, ctx.gate_cap, ctx.up_cap)
                    grad_weights = sm120_weighted_unpermute_dw(
                        grad_out, expert_out_r.to(tokens.dtype).contiguous(), sorted_token_idx
                    ).to(ctx.weights_dtype)
                    del expert_out_r
                else:
                    # Algebraic dw (or no router grad): replay ONLY gate_up (skipping down_proj replay!).
                    gate_up = _run_gate_up_fwd(tokens, bwd_token_idx, bwd_offs, gate_up_bank)
                    bwd_fwd_row_idx = None

            if not needs_tokens and not (needs_weights and ctx.algebraic_dw):
                return None, grad_weights, None, None, None, None, None, None, None, None
            gu_f8 = gu_sc = None
        else:
            if ctx.preselected:
                if ctx.gu_prepacked:
                    (
                        gu_f8,
                        gu_sc,
                        bwd_offs,
                        bwd_token_idx,
                        bwd_inv_map,
                        bwd_weights,
                        sorted_token_idx,
                        expert_out,
                    ) = ctx.saved_tensors
                    gate_up = None
                    bwd_fwd_row_idx = None
                else:
                    (
                        gate_up,
                        bwd_offs,
                        bwd_token_idx,
                        bwd_inv_map,
                        bwd_weights,
                        bwd_fwd_row_idx,
                        sorted_token_idx,
                        expert_out,
                    ) = ctx.saved_tensors
                    gu_f8 = gu_sc = None
                offs = inv_map = sorted_weights = None
            elif ctx.saved_fp8:
                gu_f8, gu_sc, offs, sorted_token_idx, inv_map, sorted_weights, expert_out = ctx.saved_tensors
                gate_up = None
                bwd_offs = bwd_token_idx = bwd_inv_map = bwd_weights = bwd_fwd_row_idx = None
            else:
                gate_up, offs, sorted_token_idx, inv_map, sorted_weights, expert_out = ctx.saved_tensors
                gu_f8 = gu_sc = None
                bwd_offs = bwd_token_idx = bwd_inv_map = bwd_weights = bwd_fwd_row_idx = None

            if needs_weights and not ctx.algebraic_dw:
                assert expert_out is not None
                grad_weights = sm120_weighted_unpermute_dw(grad_out, expert_out, sorted_token_idx).to(
                    ctx.weights_dtype
                )

            if not needs_tokens and not (needs_weights and ctx.algebraic_dw):
                return None, grad_weights, None, None, None, None, None, None, None, None

            if not ctx.preselected:
                assert inv_map is not None and sorted_weights is not None and offs is not None
                ht_cfg = ctx.ht_cfg
                if ht_cfg is not None:
                    k_bwd, k_head = ht_cfg
                    bwd_token_idx, bwd_offs, bwd_weights, bwd_inv_map, bwd_fwd_row_idx = ht_vjp_select_and_pack(
                        inv_map,
                        sorted_weights,
                        sorted_token_idx,
                        offs,
                        k_bwd=k_bwd,
                        k_head=k_head,
                        seed_counter=ctx.ht_seed_counter,
                        seed_salt=ctx.ht_call_salt,
                    )
                else:
                    bwd_token_idx = sorted_token_idx
                    bwd_offs = offs
                    bwd_weights = sorted_weights
                    bwd_inv_map = inv_map
                    bwd_fwd_row_idx = None

        assert bwd_offs is not None and bwd_token_idx is not None and bwd_weights is not None and bwd_inv_map is not None
        amax_dmid_i32: torch.Tensor | None = None
        d_mid_unscaled: torch.Tensor | None = None
        if bwd_fwd_row_idx is None:
            wabs_res = sm120_sonicmoe_bwd_down_gather_wabs(
                grad_out, bwd_weights, down_bank.data, bwd_offs, bwd_token_idx, down_bank.quant_format, bank=down_bank
            )
            if wabs_res is not None:
                d_mid_unscaled, amax_dmid_i32 = wabs_res
        if d_mid_unscaled is None:
            d_mid_unscaled = sm120_sonicmoe_bwd_down_gather(
                grad_out, down_bank.data, bwd_offs, bwd_token_idx, down_bank.quant_format, bank=down_bank
            )
        if d_mid_unscaled is not None:
            d_mid = d_mid_unscaled
            row_weights: torch.Tensor | None = bwd_weights
        else:
            d_expert = grad_out.index_select(0, bwd_token_idx) * bwd_weights.unsqueeze(-1).to(grad_out.dtype)
            if supports_sm120_frozen_grouped_mm(
                d_expert, bwd_offs, down_bank.quant_format, down_bank.out_features, down_bank.in_features
            ):
                d_mid = sm120_frozen_grouped_mm_bwd(
                    d_expert,
                    down_bank.data,
                    down_bank.scales,
                    down_bank.global_scale,
                    bwd_offs,
                    down_bank.quant_format,
                    bank=down_bank,
                )
            else:
                weight = down_bank.dequantize_linear().to(d_expert.dtype).transpose(1, 2)
                d_mid, _ = grouped_mm_grads(None, weight, d_expert, bwd_offs, needs_a=True, needs_b=False)
            row_weights = None

        gu_src = gu_f8 if ctx.saved_fp8 else gate_up
        assert gu_src is not None
        grad_tokens: torch.Tensor | None = None
        d_tokens_sorted: torch.Tensor | None = None
        use_bwd_scatter = (
            bwd_fwd_row_idx is None
            and needs_tokens
            and grad_out.dtype == torch.bfloat16
            and moe_scatter_epilogue_bwd_enabled(grad_out.device, d_mid.shape[0])
        )
        if bwd_fwd_row_idx is not None:
            d_tokens_sorted = sm120_ht_vjp_bwd_glu_gate_up(
                gu_src,
                gu_sc,
                bwd_fwd_row_idx,
                d_mid,
                row_weights,
                gate_up_bank.data,
                bwd_offs,
                ctx.gate_cap,
                ctx.up_cap,
                gate_up_bank.quant_format,
                bank=gate_up_bank,
                saved_fp8_gu=ctx.saved_fp8,
            )
        elif ctx.algebraic_dw and needs_weights and row_weights is not None:
            if use_bwd_scatter:
                dw_sc_res = sm120_sonicmoe_bwd_glu_gate_up_dw_scatter(
                    gu_src,
                    gu_sc,
                    d_mid,
                    row_weights,
                    gate_up_bank.data,
                    bwd_offs,
                    bwd_token_idx,
                    grad_out.shape[0],
                    ctx.gate_cap,
                    ctx.up_cap,
                    gate_up_bank.quant_format,
                    bank=gate_up_bank,
                    saved_fp8_gu=ctx.saved_fp8,
                    amax_dmid_i32=amax_dmid_i32,
                )
                if dw_sc_res is not None:
                    grad_tokens, grad_weights_f32 = dw_sc_res
                    grad_weights = grad_weights_f32.to(ctx.weights_dtype)
            if grad_tokens is None:
                dw_res = sm120_sonicmoe_bwd_glu_gate_up_dw(
                    gu_src,
                    gu_sc,
                    d_mid,
                    row_weights,
                    gate_up_bank.data,
                    bwd_offs,
                    ctx.gate_cap,
                    ctx.up_cap,
                    gate_up_bank.quant_format,
                    bank=gate_up_bank,
                    saved_fp8_gu=ctx.saved_fp8,
                    amax_dmid_i32=amax_dmid_i32,
                )
                if dw_res is not None:
                    d_tokens_sorted, grad_weights_f32 = dw_res
                    grad_weights = grad_weights_f32.to(ctx.weights_dtype)
        else:
            if use_bwd_scatter:
                grad_tokens = sm120_sonicmoe_bwd_glu_gate_up_scatter(
                    gu_src,
                    gu_sc,
                    d_mid,
                    row_weights,
                    gate_up_bank.data,
                    bwd_offs,
                    bwd_token_idx,
                    grad_out.shape[0],
                    ctx.gate_cap,
                    ctx.up_cap,
                    gate_up_bank.quant_format,
                    bank=gate_up_bank,
                    saved_fp8_gu=ctx.saved_fp8,
                    amax_dmid_i32=amax_dmid_i32,
                )
            if grad_tokens is None:
                d_tokens_sorted = sm120_sonicmoe_bwd_glu_gate_up(
                    gu_src,
                    gu_sc,
                    d_mid,
                    row_weights,
                    gate_up_bank.data,
                    bwd_offs,
                    ctx.gate_cap,
                    ctx.up_cap,
                    gate_up_bank.quant_format,
                    bank=gate_up_bank,
                    saved_fp8_gu=ctx.saved_fp8,
                    amax_dmid_i32=amax_dmid_i32,
                )
        if grad_tokens is None and d_tokens_sorted is None:
            if ctx.saved_fp8:
                assert gu_f8 is not None and gu_sc is not None
                gu_f8_bwd = gu_f8.index_select(0, bwd_fwd_row_idx) if bwd_fwd_row_idx is not None else gu_f8
                gu_sc_bwd = gu_sc.index_select(0, bwd_fwd_row_idx) if bwd_fwd_row_idx is not None else gu_sc
                d_gate_up = softcapped_glu_bwd_fp8(
                    gu_f8_bwd, gu_sc_bwd, d_mid, ctx.gate_cap, ctx.up_cap, row_weights=row_weights
                )
            else:
                assert gate_up is not None
                gu_bwd = gate_up.index_select(0, bwd_fwd_row_idx) if bwd_fwd_row_idx is not None else gate_up
                d_gate_up = softcapped_glu_bwd_packed(
                    gu_bwd, d_mid, ctx.gate_cap, ctx.up_cap, row_weights=row_weights
                )

            if ctx.algebraic_dw and needs_weights and grad_weights is None:
                if d_mid_unscaled is None:
                    raise RuntimeError("Algebraic dw fallback reached without unscaled d_mid")
                gu_full = (
                    (gu_f8_bwd.float().view(gu_f8_bwd.shape[0], -1, 64) * gu_sc_bwd.float().unsqueeze(-1)).reshape_as(
                        gu_f8_bwd
                    )
                    if ctx.saved_fp8
                    else gu_bwd.float()
                )
                g_val, u_val = gu_full.chunk(2, dim=-1)
                a_act = (ctx.gate_cap * torch.tanh(g_val / ctx.gate_cap)) * torch.sigmoid(g_val) * (
                    ctx.up_cap * torch.tanh(u_val / ctx.up_cap)
                )
                grad_weights = (d_mid_unscaled.float() * a_act).sum(dim=-1).to(ctx.weights_dtype)

            if needs_tokens:
                if supports_sm120_frozen_grouped_mm(
                    d_gate_up, bwd_offs, gate_up_bank.quant_format, gate_up_bank.out_features, gate_up_bank.in_features
                ):
                    d_tokens_sorted = sm120_frozen_grouped_mm_bwd(
                        d_gate_up,
                        gate_up_bank.data,
                        gate_up_bank.scales,
                        gate_up_bank.global_scale,
                        bwd_offs,
                        gate_up_bank.quant_format,
                        bank=gate_up_bank,
                    )
                else:
                    weight = gate_up_bank.dequantize_linear().to(d_gate_up.dtype).transpose(1, 2)
                    d_tokens_sorted, _ = grouped_mm_grads(
                        None, weight, d_gate_up, bwd_offs, needs_a=True, needs_b=False
                    )

        if grad_tokens is None and needs_tokens:
            assert d_tokens_sorted is not None
            grad_tokens = gather_reduce_rows(d_tokens_sorted, bwd_inv_map)
        return grad_tokens, grad_weights, None, None, None, None, None, None, None, None


def frozen_bank_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank)


def frozen_bank_gather_grouped_mm(
    tokens: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor | None,
    a_idx: torch.Tensor,
    inv_map: torch.Tensor,
) -> torch.Tensor:
    """Unsorted ``[T, K]`` tokens gathered via ``a_idx`` inside the bank's fused grouped GEMM."""
    return _FrozenBankGatherGroupedMM.apply(tokens, a_idx, inv_map, offs, bank)


def frozen_bank_softcapped_glu_down_mm(
    gate_up: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor | None,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """SonicMoE fused SoftcappedSwiGLU -> 4/6 NVFP4 ``down_proj`` grouped GEMM."""
    return _FrozenBankSoftcappedGluDownMM.apply(gate_up, offs, bank, gate_cap, up_cap)


def frozen_bank_sonicmoe_ffn(
    tokens: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    offs: torch.Tensor,
    gate_up_bank: FrozenExpertBank,
    down_bank: FrozenExpertBank,
    *,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Fused SonicMoE forward + Reverse SonicMoE backward over ``gate_up_proj``, SoftcappedSwiGLU, and ``down_proj``."""
    return _FrozenBankSonicMoEFFN.apply(
        tokens,
        sorted_weights,
        sorted_token_idx,
        inv_map,
        offs,
        gate_up_bank,
        down_bank,
        gate_cap,
        up_cap,
        torch.is_grad_enabled(),
    )
