# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `nemotron-3.5-lightning-tokenization-cpu16`
- Best-use tracks: none
- Team lead: @plotarmordev
- Team member: @revofusion
- Branch of the public fork that holds the final code: `submission/opt-nemotron`

## What changed and why

I built a pure-C11 data engine with AVX2 kernels. A parallel striped table build constructs the vocabulary and merge hash tables, and an exact 2,097,152-slot content-addressed memoization table reuses whole-word token-ID sequences. A zero-copy Parquet reader feeds fused 1000-row tokenization, and best-fit-decreasing packing uses a three-level O(1) bitset index over 16 huge-page slabs. The launch-local two-stage C11 build compiles the native objects in parallel in about 0.21 seconds on the measured host. Generic version-keyed Unicode 15.0/15.1 category and NFC-mutability tables make native initialization fast; they are model- and dataset-agnostic, and the tests compare them byte-for-byte with live Unicode scans across every codepoint. Strict added-token, in-word boundary and parity checks fall back to the tokenizer's own encoding whenever a tokenizer does not fit the fast path, and cgroup memory-budget guards route oversized inputs to the stock streaming path. The Nemotron row uses the tokenizer from the Lightning BF16 repository. Raw input goes directly to that tokenizer. The comparison loads no hybrid model weights. The separate bake measures throughput with packing included.

## Result

3,633,320.7 to 814,551,518.5 text-tokens/s (224.1893×). The official comparison used 16 pinned AMD EPYC 7R13 CPUs, no GPU, three interleaved repeats per side and a discarded warm-up per side. The sample produced 104,641,092 output tokens on each side.

| Point | Stock | Optimized |
|---|---|---|
| Whole text sample | 3,633,320.7 | 814,551,518.5 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

Run on 16 pinned AMD EPYC 7R13 CPUs, no GPU in the Halo 1.3.0 image. The cold single-command runtime is about 0.80 minutes on the measured hardware.

## What it builds on



## Limits

I measured raw text on one 16-CPU host. Conversation templates and GPU training are outside the measurement. The speedup can change with host, tokenizer and text mix; rows with added tokens or unsupported split boundaries use the tokenizer's own encoding. I did not measure peak host memory.

## Acknowledgment

- Rules read and accepted by: @plotarmordev, 2026-12-14
- Rules read and accepted by: @revofusion, 2026-12-14
