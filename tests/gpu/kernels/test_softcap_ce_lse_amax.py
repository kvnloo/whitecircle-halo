#!/usr/bin/env python
"""The Softcap cross-entropy first pass with folded chunk reductions and a prefetched next chunk returns the bits of the
pass without them on SM120, ties and a short last chunk included, and every variant is timed per cold-L2 call at the lm_head
chunk shapes of an 8192-token row."""

import torch

from halo.models.families.inkling2 import _softcap_ce_lse_amax_kernel
from tests.common.harness import gpu_test_main, record_check, skip_unless_sm120
from tests.common.rank_log import log

# Inkling 2's padded lm_head width, its logit softcap, and the rows of one lm_head chunk: four chunks over an
# 8192-token row, three over a batch of eight 1024-token rows.
VOCAB, SOFTCAP = 200064, 30.0
ROWS_PER_CHUNK = (2048, 2731)
BLOCK = 4096
TOKENS = 8192
ARMS = (("unfolded", False, False), ("folded", True, False), ("prefetch", True, True))
WARMUP, TIMED = 3, 15
# Larger than L2, so a zeroed buffer leaves every call reading its logits from HBM.
L2_FLUSH_BYTES = 256 * 1024 * 1024
# One cold-L2 call at 2048 rows took 1,000.5 us before the change on an RTX PRO 6000, at 819 GB/s; 800 us is the bar.
PREFETCH_US_BAR = 800.0
BAR_ROWS = 2048

skip_unless_sm120("the SM120 Softcap cross-entropy first pass")


def _outputs(rows: int) -> tuple:
    """Zeroed first-pass outputs, so an unwritten hit column and a fresh amax compare as zeros."""
    loss = torch.zeros(rows, device="cuda", dtype=torch.float32)
    return (
        loss,
        torch.zeros_like(loss),
        torch.zeros_like(loss),
        torch.zeros((1,), device="cuda", dtype=torch.int32),
        torch.ones((1,), device="cuda", dtype=torch.int32),
    )


def _launch(raw: torch.Tensor, labels: torch.Tensor, outputs: tuple, *, fold: bool, prefetch: bool, hits: bool = True):
    rows = raw.shape[0]
    loss, hit, lse, amax, seed = outputs
    _softcap_ce_lse_amax_kernel[(rows,)](
        raw,
        labels,
        loss,
        hit,
        lse,
        amax,
        seed,
        raw.stride(0),
        rows,
        VOCAB,
        raw.stride(0),
        1.0 / TOKENS,
        SOFTCAP,
        HAS_SOFTCAP=True,
        RETURN_HITS=hits,
        BLOCK_SIZE=BLOCK,
        FOLD_REDUCES=fold,
        PREFETCH_CHUNK=prefetch,
        num_warps=8,
        num_stages=1,
    )


def _logits(rows: int, generator: torch.Generator, *, ties: bool) -> tuple[torch.Tensor, torch.Tensor]:
    raw = (torch.randn(rows, VOCAB, device="cuda", generator=generator) * 6.0).to(torch.bfloat16)
    labels = torch.randint(0, VOCAB, (rows,), device="cuda", generator=generator)
    if ties:
        raw[:4] = 0.0
        raw[:4, 0] = 40.0
        raw[:4, 4099] = 40.0  # the row maximum repeats inside one chunk and across two chunks
        raw[:4, 5000] = 40.0
        labels[:4] = 0  # the first of the tied maxima: hit is 1 only on a first-index tie-break
    return raw, labels


def check_bits() -> None:
    generator = torch.Generator(device="cuda").manual_seed(131)
    for rows in (257, 2048):
        raw, labels = _logits(rows, generator, ties=True)
        reference = _outputs(rows)
        _launch(raw, labels, reference, fold=False, prefetch=False)
        for name, fold, prefetch in ARMS[1:]:
            outputs = _outputs(rows)
            _launch(raw, labels, outputs, fold=fold, prefetch=prefetch)
            for got, want in zip(outputs, reference, strict=True):
                assert torch.equal(got, want), f"rows={rows}: {name} changed a bit"
        # The bits compared are the right ones: the unfolded pass holds a float64 softmax and its tie-break.
        capped = SOFTCAP * torch.tanh(raw[:16].double() / SOFTCAP)
        lse = torch.logsumexp(capped, dim=1)
        assert torch.allclose(reference[2][:16].double(), lse, rtol=1e-5, atol=1e-5), f"rows={rows}: lse"
        assert torch.equal(reference[1][:16], (capped.argmax(dim=1) == labels[:16]).float()), f"rows={rows}: hit"
        assert bool((reference[1][:4] == 1.0).all()), f"rows={rows}: the tie-break did not take the first maximum"
        # Without token accuracy the hit column stays untouched.
        reference = _outputs(rows)
        _launch(raw, labels, reference, fold=False, prefetch=False, hits=False)
        for name, fold, prefetch in ARMS[1:]:
            outputs = _outputs(rows)
            _launch(raw, labels, outputs, fold=fold, prefetch=prefetch, hits=False)
            for got, want in zip(outputs, reference, strict=True):
                assert torch.equal(got, want), f"rows={rows}, no hits: {name} changed a bit"
        del raw
        torch.cuda.empty_cache()


def check_speed(metrics: dict) -> None:
    flush = torch.empty(L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(137)
    for rows in ROWS_PER_CHUNK:
        raw, labels = _logits(rows, generator, ties=False)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = {name: [] for name, _, _ in ARMS}
        # Interleaved, so a clock drift lands on every arm alike.
        for iteration in range(WARMUP + TIMED):
            for name, fold, prefetch in ARMS:
                outputs = _outputs(rows)
                flush.zero_()
                start.record()
                _launch(raw, labels, outputs, fold=fold, prefetch=prefetch)
                end.record()
                end.synchronize()
                if iteration >= WARMUP:
                    samples[name].append(start.elapsed_time(end) * 1e3)
        us = {name: sorted(values)[len(values) // 2] for name, values in samples.items()}
        gigabytes = rows * VOCAB * 2 / 1e9
        for name, _, _ in ARMS:
            metrics[f"{rows}_rows_{name}_us"] = round(us[name], 1)
        log(
            f"  {rows} rows: "
            + ", ".join(f"{name} {us[name]:.1f} us ({gigabytes / us[name] * 1e6:.0f} GB/s)" for name in us)
        )
        bar = PREFETCH_US_BAR * rows / BAR_ROWS
        assert us["prefetch"] <= us["unfolded"], f"{rows} rows: the prefetching pass is slower ({us})"
        assert us["prefetch"] <= bar, f"{rows} rows: {us['prefetch']:.1f} us over the {bar:.0f} us bar ({us})"
        metrics[f"{rows}_rows_prefetch_us_bar"] = round(bar, 1)
        del raw
        torch.cuda.empty_cache()


@gpu_test_main(exact_world_size=1, prefix="softcap_ce_lse_amax", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "bitwise", check_bits)
    record_check(checks, "cold_l2_speed", lambda: check_speed(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
