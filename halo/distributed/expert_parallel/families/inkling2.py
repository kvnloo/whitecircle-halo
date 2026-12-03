"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.expert_lora import ExpertLoraTarget
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, build_frozen_banks, frozen_bank_grouped_mm
from halo.kernels.sm120_fused_router import can_use_sm120_fused_router_sort, fused_sm120_router_sort
from halo.kernels.sm120_ht_vjp_moe import resolve_ht_vjp_config
from halo.kernels.sm120_router_linear import can_use_sm120_exact_router_linear, sm120_exact_router_linear
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

# This layer's buffers per frozen projection: packed data, block scales, NVFP4's per-expert global scale.
_FROZEN_PARTS = ("_frozen_data", "_frozen_scales", "_frozen_global")


class EPInkling2MoELayer(EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    SUPPORTS_FROZEN_BANKS = True
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        if not kwargs:
            fused = self._try_fused_sm120_route_and_compute(hidden_states)
            if fused is not None:
                return fused
        return super().forward(hidden_states, **kwargs)

    def _try_fused_sm120_route_and_compute(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Single-rank SM120 fused router+sort -> frozen-bank expert compute fast path."""
        if self.ep_size != 1 or self.expert_tp_size != 1 or not getattr(self.dispatcher, "_noop", False):
            return None
        if not self._use_grouped_mm or getattr(self, self._shared_expert_attr, None) is not None:
            return None
        if self._capture_routing or self._forced_topk_indices is not None:
            return None
        if self.n_group != 1 or not self.norm_topk_prob or self.top_k != 8 or self._TOPK_WEIGHT_NORM_EPS != 1e-20:
            return None
        if self._fp32_router_input:
            return None
        gate = self.gate
        if (
            getattr(gate, "bias", None) is not None
            or hasattr(gate, "lora_A")
            or hasattr(gate, "modules_to_save")
            or not hasattr(gate, "weight")
        ):
            return None
        orig_shape = hidden_states.shape
        flat = hidden_states.view(-1, orig_shape[-1])
        input_dtype = hidden_states.dtype
        if flat.shape[0] <= 0 or not self._can_fuse_frozen_bank_gather(flat, input_dtype):
            return None
        if resolve_ht_vjp_config(flat.shape[0], self.top_k) is not None:
            return None

        native_target = self._native_balancing_target()
        if native_target is None and self._native_balancing_attr and not self._native_slot_absence_is_legal():
            return None
        native_bias = getattr(*native_target) if native_target is not None else None
        trans_bias = self._transient_balancing_bias(flat)
        if native_bias is not None and trans_bias is not None:
            sel_bias = native_bias.float() + trans_bias.float()
        else:
            sel_bias = native_bias if native_bias is not None else trans_bias

        w = gate.weight
        if not can_use_sm120_fused_router_sort(flat, w, sel_bias, top_k=self.top_k):
            return None

        self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], self.top_k)
        sorted_token_idx, sorted_weights, offs, inv_map, top_idx = fused_sm120_router_sort(
            flat,
            w,
            sel_bias,
            self.routed_scaling_factor,
            out_dtype=input_dtype,
        )
        if getattr(self, BALANCING_BIASES_ATTR, None) is not None and self.training:
            self._record_expert_load(top_idx.long())
        with self._perf("ep.expert_compute"):
            output = self._compute_frozen_bank_experts_sorted(
                flat,
                sorted_token_idx,
                sorted_weights,
                offs,
                inv_map,
                input_dtype,
                counts=None,
                top_k=self.top_k,
            )
        return output.view(*orig_shape)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        x = self._router_input(flat)
        w = self.gate.weight
        if can_use_sm120_exact_router_linear(x, w):
            return sm120_exact_router_linear(x, w)
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(x.float(), w.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. Latch the packed Triton softcapped-SwiGLU
        kernel when both softcaps are finite positive numbers, falling back to the eager bound forward otherwise."""
        self.act_fn = experts.act_fn
        gate_cap = getattr(getattr(experts.act_fn, "gate_softcap", None), "softcap", None)
        up_cap = getattr(getattr(experts.act_fn, "up_softcap", None), "softcap", None)
        if (
            isinstance(gate_cap, (int, float))
            and isinstance(up_cap, (int, float))
            and math.isfinite(gate_cap)
            and math.isfinite(up_cap)
            and gate_cap > 0
            and up_cap > 0
        ):
            self._fused_glu_mul = GluCombine.softcapped_silu(float(gate_cap), float(up_cap))
        else:
            self._fused_glu_mul = experts.act_fn.forward

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        slots = self.FAMILY.frozen_expert_slots
        # The frozen loader registers every slot's scales; a bf16 container holds none.
        if slots[0].scale not in experts._buffers:
            super()._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
            return
        banks = build_frozen_banks(
            experts, slots, self.expert_start, self.expert_end, already_sharded=weights_already_sharded
        )
        self._frozen_formats = {name: bank.quant_format for name, bank in banks.items()}
        for name, bank in banks.items():
            # Not persistent: a bank reloads from the release, and no checkpoint of this layer may carry it.
            for part, tensor in zip(_FROZEN_PARTS, (bank.data, bank.scales, bank.global_scale), strict=True):
                if tensor is not None:
                    self.register_buffer(f"{name}{part}", tensor, persistent=False)

    @property
    def has_frozen_banks(self) -> bool:
        return bool(getattr(self, "_frozen_formats", None))

    def build_frozen_bank(self, name: str) -> FrozenExpertBank:
        """The bank over this layer's current buffers, so a device move is seen."""
        data, scales, global_scale = (getattr(self, f"{name}{part}", None) for part in _FROZEN_PARTS)
        return FrozenExpertBank(self._frozen_formats[name], data, scales, global_scale)

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        return tuple(self.build_frozen_bank(name) for name in getattr(self, "_frozen_formats", ()))

    def frozen_bank_weight_count(self) -> int:
        return sum(bank.num_experts * bank.out_features * bank.in_features for bank in self.frozen_expert_banks())

    def start_gather_expert_state_dict(self, **kwargs):
        if self.has_frozen_banks:
            raise ValueError(
                f"{type(self).__name__} holds frozen quantized expert banks, which no gather, merged save or weight "
                f"sync exports. Save the adapters, or train from a bf16 checkpoint without frozen_quantized_experts."
            )
        return super().start_gather_expert_state_dict(**kwargs)

    @property
    def _stores_fused_glu(self) -> bool:
        return self.has_frozen_banks or super()._stores_fused_glu

    def _expert_intermediate_width(self) -> int:
        if not self.has_frozen_banks:
            return super()._expert_intermediate_width()
        return self.build_frozen_bank("down_proj").in_features

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        return frozen_bank_grouped_mm(x.to(out_dtype), self.build_frozen_bank(weight_attr), offs=offs)

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_proj_single(idx, x, weight_attr)
        with torch.no_grad():
            weight = self.build_frozen_bank(weight_attr).dequantize_linear(idx, idx + 1)[0]
        return x @ weight.to(x.dtype).t()

    def _expert_lora_targets(self) -> Iterator[ExpertLoraTarget]:
        """A bank's adapters take its matmul-convention ``[E, K, N]`` shape in bf16, in the family's root order so the
        adapter inits draw the RNG as the bf16 path does."""
        if not self.has_frozen_banks:
            yield from super()._expert_lora_targets()
            return
        for name in (root for root in self.FAMILY.expert_weight_roots if root in self._frozen_formats):
            bank = self.build_frozen_bank(name)
            yield ExpertLoraTarget(
                name, (bank.num_experts, bank.in_features, bank.out_features), torch.bfloat16, bank.data.device
            )


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
