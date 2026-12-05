#!/usr/bin/env python
"""The async SM120 fused router forward equals the scalar-load kernel bit for bit at the training token counts, and
runs faster on a cold L2 cache.

Run: torchrun --nproc_per_node=1 tests/gpu/kernels/test_sm120_fused_router_fwd.py
"""

import torch
import triton

from halo.kernels import sm120_fused_router as fr
from tests.common.harness import gpu_test_main, record_check, skip_unless_sm120
from tests.common.rank_log import log

TOKEN_COUNTS = (2048, 4096, 8192, 10240)
# Inkling-2-Mini calls its router 48 times per step, so each per-call time is also logged as 48 calls.
ROUTER_CALLS_PER_STEP = 48
EXPERTS, HIDDEN = 128, 2304
TIMED_CALLS = 30
# Twice an RTX PRO 6000's L2 cache, written before each cold launch.
FLUSH_BYTES = 256 << 20
# Async-kernel tiles timed at every token count, the ones ``_router_fwd_tile`` picks included, so that a faster
# tile shows.
SWEEP = ((16, 8, 3), (32, 4, 3), (32, 4, 4), (32, 8, 3), (64, 8, 3), (64, 8, 4))
OUTPUTS = ("top_idx", "top_w", "s_topk", "denom", "hist")
# About 2 ms of GPU time, longer than the host-side work of one launch.
_SPIN_CYCLES = 5_000_000


def _inputs(n_rows: int, generator, bias: bool, hidden: int = HIDDEN):
    """Seeded BF16 router rows and weights; every 101st row is zero, so it ties on every expert."""
    x = (torch.randn((n_rows, hidden), device="cuda", generator=generator) * 0.5).to(torch.bfloat16)
    w = (torch.randn((EXPERTS, hidden), device="cuda", generator=generator) * 0.05).to(torch.bfloat16)
    x[1::101] = 0
    return x, w, torch.rand(EXPERTS, device="cuda", generator=generator) * 0.1 if bias else None


def _run(kernel, x, w, bias, scale: float, tile: tuple[int, int, int]):
    n_rows = x.shape[0]
    e_pad = max(16, triton.next_power_of_2(EXPERTS))
    outs = (
        torch.empty((n_rows, 8), dtype=torch.int32, device="cuda"),
        torch.empty((n_rows, 8), dtype=torch.float32, device="cuda"),
        torch.empty((n_rows, 8), dtype=torch.float32, device="cuda"),
        torch.empty((n_rows,), dtype=torch.float32, device="cuda"),
        torch.empty((triton.cdiv(n_rows, tile[0]), e_pad), dtype=torch.int32, device="cuda"),
    )
    fr._launch_router_fwd_topk_hist(
        kernel, x, w, bias if bias is not None else x, bias is not None, *outs, scale, False, tile
    )
    return outs


def _same_inputs(n_rows: int, generator, bias: bool, hidden: int = HIDDEN) -> None:
    x, w, b = _inputs(n_rows, generator, bias, hidden)
    # The histogram is per tile, so both kernels run on each one's own launch tile.
    tiles = dict.fromkeys((fr._router_fwd_tile(n_rows, False), fr._router_fwd_tile(n_rows, True)))
    for tile in tiles:
        legacy = _run(fr._fused_router_topk_hist_fwd_kernel, x, w, b, 2.5, tile)
        fast = _run(fr._fused_router_topk_hist_fwd_async_kernel, x, w, b, 2.5, tile)
        for label, a, c in zip(OUTPUTS, legacy, fast, strict=True):
            assert torch.equal(a.view(torch.int32), c.view(torch.int32)), (n_rows, hidden, bias, tile, label)
        if not bias:
            tied = fast[0][x.abs().sum(dim=1) == 0]
            assert (tied == torch.arange(8, device="cuda")).all(), (
                n_rows,
                "a tied row must pick experts 0 to 7 in order",
            )
    log(f"  {n_rows} rows, hidden {hidden}, {'fp32' if bias else 'no'} bias: bit-identical to the scalar-load kernel")


def check_bitwise_parity() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    for n_rows in TOKEN_COUNTS:
        for bias in (False, True):
            _same_inputs(n_rows, generator, bias)
    _same_inputs(2048, generator, True, hidden=2288)


def _microseconds(launch) -> dict[str, float]:
    """Cold-L2 median and minimum and warm median of one launch, in microseconds.

    A spin kernel holds the GPU while Python prepares each launch, so the start event fires just before the router
    kernel and not before the host-side launch work.
    """
    flush = torch.empty(FLUSH_BYTES, dtype=torch.int8, device="cuda")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def timed(cold: bool) -> list[float]:
        samples = []
        for _ in range(TIMED_CALLS):
            if cold:
                flush.fill_(1)
            torch.cuda._sleep(_SPIN_CYCLES)
            start.record()
            launch()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1e3)
        return sorted(samples)

    for _ in range(3):
        launch()
    cold, warm = timed(True), timed(False)
    return {"cold": cold[len(cold) // 2], "cold_min": cold[0], "warm": warm[len(warm) // 2]}


def check_speed(metrics: dict[str, float]) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1)
    for n_rows in TOKEN_COUNTS:
        legacy_tile = fr._router_fwd_tile(n_rows, False)
        async_tile = fr._router_fwd_tile(n_rows, True)
        x, w, bias = _inputs(n_rows, generator, bias=True)
        arms = [("scalar-load", fr._fused_router_topk_hist_fwd_kernel, legacy_tile)]
        arms += [("async", fr._fused_router_topk_hist_fwd_async_kernel, config) for config in SWEEP]
        default: dict[str, float] = {}
        for name, kernel, config in arms:
            times = _microseconds(lambda: _run(kernel, x, w, bias, 2.5, config))
            metrics[f"{n_rows}_rows_{name}_bm{config[0]}_w{config[1]}_s{config[2]}_cold_us"] = times["cold"]
            if config == (async_tile if name == "async" else legacy_tile):
                default[name] = times["cold"]
            log(
                f"  {n_rows} rows {name} tile={config}: cold {times['cold']:.1f} us (min {times['cold_min']:.1f}), "
                f"warm {times['warm']:.1f} us, {times['cold'] * ROUTER_CALLS_PER_STEP / 1e3:.3f} ms per "
                f"{ROUTER_CALLS_PER_STEP} calls"
            )
        assert default["async"] < default["scalar-load"], (n_rows, default)


@gpu_test_main(exact_world_size=1, prefix="sm120_fused_router_fwd", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "bitwise_parity", check_bitwise_parity)
    record_check(checks, "faster_cold", lambda: check_speed(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    skip_unless_sm120("the fused SM120 router forward")
    run()
