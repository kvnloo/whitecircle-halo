# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `gemma4-26b-a4b-tokenization-cpu16`
- Best-use tracks: none
- Team lead: @plotarmordev
- Team member: @revofusion
- Branch of the public fork that holds the final code: `submission/opt-gemma`

## What changed and why

I built a pure-C11 data engine with AVX2 kernels. A parallel striped table build constructs the vocabulary and merge hash tables, and an exact 2,097,152-slot content-addressed memoization table reuses whole-word token-ID sequences. A zero-copy Parquet reader feeds fused 1000-row tokenization, and best-fit-decreasing packing uses a three-level O(1) bitset index over 16 huge-page slabs. The launch-local two-stage C11 build compiles the native objects in parallel in about 0.21 seconds on the measured host. Generic version-keyed Unicode 15.0/15.1 category and NFC-mutability tables make native initialization fast; they are model- and dataset-agnostic, and the tests compare them byte-for-byte with live Unicode scans across every codepoint. Strict added-token, in-word boundary and parity checks fall back to the tokenizer's own encoding whenever a tokenizer does not fit the fast path, and cgroup memory-budget guards route oversized inputs to the stock streaming path. The Gemma row takes the tokenizer from the instruction checkpoint. I fed it raw text: no Gemma chat template, thinking delimiters or media processor. The split path checks space and newline boundaries before reusing pieces, and whole-row encoding handles exceptions.

## Result

3,265,778.9 to 1,117,658,951.3 text-tokens/s (342.2335×). The official comparison used 16 pinned AMD EPYC 7R13 CPUs, no GPU, three interleaved repeats per side and a discarded warm-up per side. The sample produced 103,527,061 output tokens on each side.

| Point | Stock | Optimized |
|---|---|---|
| Whole text sample | 3,265,778.9 | 1,117,658,951.3 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Run on 16 pinned AMD EPYC 7R13 CPUs, no GPU in the Halo 1.3.0 image. The cold single-command runtime is about 0.80 minutes on the measured hardware.

## What it builds on



## Limits

I measured raw text on one 16-CPU host. Conversation templates and GPU training are outside the measurement. The speedup can change with host, tokenizer and text mix; rows with added tokens or unsupported split boundaries use the tokenizer's own encoding. I did not measure peak host memory.

## Acknowledgment

- Rules read and accepted by: @plotarmordev, 2026-12-14
- Rules read and accepted by: @revofusion, 2026-12-14
