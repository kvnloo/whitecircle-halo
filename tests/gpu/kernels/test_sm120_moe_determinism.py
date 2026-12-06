#!/usr/bin/env python
"""Under the default environment the frozen-bank MoE expert backward replays bit for bit: two forward-and-backward
passes over one routed batch, each from the stochastic-rounding seed a process starts with, return equal
``grad_tokens`` and ``grad_weights``, both produced by the deterministic fused ``gate_up`` backward kernel.

Run: torchrun --nproc_per_node=1 tests/gpu/kernels/test_sm120_moe_determinism.py
"""

import contextlib
from collections.abc import Iterator

import torch

import halo.kernels.lowp.frozen_bank as frozen_bank
import halo.kernels.sm120_nvfp4_grouped_mm as gmm
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check, skip_unless_sm120
from tests.common.inkling2 import NVFP4_OUTER_SCALE_DENOMINATOR
from tests.common.rank_log import log

# Inkling-2-Mini's routed experts: 128 at top-8, hidden and expert width 2304, the gate capped at 4 and the up at 25.
EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 128, 8, 2304, 2304
GATE_CAP, UP_CAP = 4.0, 25.0
# Routed rows at which the fused ``gate_up`` backward with its algebraic routing-weight gradient runs.
ROWS = 16384


def _bank(out_features: int, in_features: int, generator: torch.Generator) -> frozen_bank.FrozenExpertBank:
    """A seeded NVFP4 bank: every expert a ``[out_features, in_features]`` projection, its global scale an amax of 10
    to 30 over the outer-scale denominator."""
    rows = (EXPERTS, out_features)
    data = torch.randint(0, 256, (*rows, in_features // 2), dtype=torch.uint8, device="cuda", generator=generator)
    scales = (torch.rand((*rows, in_features // 16), device="cuda", generator=generator) + 0.25).to(
        torch.float8_e4m3fn
    )
    amax = torch.rand((EXPERTS,), device="cuda", generator=generator) * 20.0 + 10.0
    return frozen_bank.FrozenExpertBank("nvfp4", data, scales, amax / NVFP4_OUTER_SCALE_DENOMINATOR)


def _batch(n_tokens: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """``(tokens, sorted_weights, sorted_token_idx, inv_map, offs, grad_out)``: a seeded top-``TOP_K`` routing of
    ``n_tokens`` BF16 rows over the experts, sorted by expert as the expert compute receives it, and the gradient that
    reaches the combined output."""
    top_scores, experts = torch.topk(
        torch.randn((n_tokens, EXPERTS), device="cuda", generator=generator), TOP_K, dim=-1
    )
    weights = torch.softmax(top_scores, dim=-1)
    sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(experts, weights, EXPERTS, None)
    tokens = (torch.randn((n_tokens, HIDDEN), device="cuda", generator=generator) * 0.5).to(torch.bfloat16)
    grad_out = torch.randn((n_tokens, HIDDEN), device="cuda", generator=generator).to(torch.bfloat16)
    return tokens, sorted_weights.to(torch.bfloat16), sorted_token_idx, inv_map, offs, grad_out


def _grads(
    batch: tuple[torch.Tensor, ...],
    gate_up_bank: frozen_bank.FrozenExpertBank,
    down_bank: frozen_bank.FrozenExpertBank,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(grad_tokens, grad_weights)`` of one forward and backward over ``batch``, each from the stochastic-rounding
    seed a process starts with, as two training runs begin."""
    tokens, sorted_weights, sorted_token_idx, inv_map, offs, grad_out = batch
    gmm._sr_seed_counters.clear()
    tokens = tokens.clone().requires_grad_(True)
    sorted_weights = sorted_weights.clone().requires_grad_(True)
    out = frozen_bank.frozen_bank_sonicmoe_ffn(
        tokens,
        sorted_weights,
        sorted_token_idx,
        inv_map,
        offs,
        gate_up_bank,
        down_bank,
        gate_cap=GATE_CAP,
        up_cap=UP_CAP,
    )
    out.backward(grad_out)
    return tokens.grad, sorted_weights.grad


_FUSED_GATE_UP_BACKWARD = {
    "sm120_sonicmoe_bwd_glu_gate_up_dw": "deterministic",
    "sm120_sonicmoe_bwd_glu_gate_up_dw_scatter": "scatter-add",
}


@contextlib.contextmanager
def _fused_gate_up_backward_variants(ran: list[str]) -> Iterator[None]:
    """Append to ``ran`` the variant of each fused ``gate_up`` backward call that returned gradients; one that
    returns ``None`` leaves its caller on another path."""
    fused = {name: getattr(frozen_bank, name) for name in _FUSED_GATE_UP_BACKWARD}

    def recording(name: str):
        def call(*args, **kwargs):
            result = fused[name](*args, **kwargs)
            if result is not None:
                ran.append(_FUSED_GATE_UP_BACKWARD[name])
            return result

        return call

    for name in fused:
        setattr(frozen_bank, name, recording(name))
    try:
        yield
    finally:
        for name, real in fused.items():
            setattr(frozen_bank, name, real)


def check_default_backward_replays_bitwise() -> None:
    assert gmm.moe_scatter_epilogue_mode() == "auto", "HALO_MOE_SCATTER_EPILOGUE is set: this check runs the default"
    generator = torch.Generator(device="cuda").manual_seed(0)
    gate_up_bank = _bank(2 * INTERMEDIATE, HIDDEN, generator)
    down_bank = _bank(HIDDEN, INTERMEDIATE, generator)
    batch = _batch(ROWS // TOP_K, generator)
    # The first pass compiles the kernels; the two compared below both run the compiled path.
    _grads(batch, gate_up_bank, down_bank)
    ran: list[str] = []
    with _fused_gate_up_backward_variants(ran):
        first = _grads(batch, gate_up_bank, down_bank)
        second = _grads(batch, gate_up_bank, down_bank)
    for name, a, b in zip(("grad_tokens", "grad_weights"), first, second, strict=True):
        assert torch.equal(a, b), f"{name} differs between two passes over one batch"
    assert ran == ["deterministic"] * 2, f"the fused gate_up backward variants that ran: {ran}"
    log(f"  {ROWS} routed rows: grad_tokens and grad_weights bit-identical across two passes")


@gpu_test_main(exact_world_size=1, prefix="sm120_moe_determinism", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "default_backward_replays_bitwise", check_default_backward_replays_bitwise)
    return {"checks": checks}


if __name__ == "__main__":
    skip_unless_sm120("the SM120 MoE expert kernels")
    run()
