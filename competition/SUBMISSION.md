# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: @plotarmordev
- Team member: @revofusion
- Branch of the public fork that holds the final code: `submission/opt-meta`

## What changed and why

I reduced frozen text projection storage with MXFP6 weights and MXFP8 activations in forward, and used stochastic-rounded NVFP4 in backward. I stream frozen backward weights from CPU memory when the memory plan needs the space. The head computes cross-entropy in chunks, and stateless dropout lets the optimizer step replay as a CUDA graph.

## Result

1,360.5 to 4,749.0 tokens/s/GPU (3.4905×). The official comparison used one NVIDIA RTX PRO 6000 Blackwell Server Edition at 600 W, three interleaved repeats per side and a discarded warm-up per side. Each launch used seed 42 and 25 steps.

| Point | Stock | Optimized |
|---|---|---|
| seq 1k, batch 1 | 1,361.9 | 4,487.7 |
| seq 1k, largest batch that fits (8) | 1,364.5 | 4,955.8 |
| seq 2k, batch 1 | 1,492.0 | 4,733.8 |
| seq 2k, largest batch that fits (5) | 1,327.6 | 4,791.3 |
| seq 4k, batch 1 | 1,345.2 | 5,000.0 |
| seq 4k, largest batch that fits (2) | 1,335.2 | 4,713.2 |
| seq 8k, batch 1 | 1,305.3 | 4,582.9 |
| seq 8k, largest batch that fits (1) | 1,305.3 | 4,582.9 |
| seq 16k, batch 1 | Out of memory | Fits |
| seq 16k, largest batch that fits (1) | Out of memory | Fits |
| seq 32k, batch 1 | Out of memory | Fits |
| seq 32k, largest batch that fits (1) | Out of memory | Fits |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Run on one NVIDIA RTX PRO 6000 Blackwell Server Edition at 600 W in the Halo 1.3.0 image. The cold single-command runtime is about 3.05 minutes on the measured hardware.

## What it builds on

- https://github.com/Dao-AILab/quack
- https://github.com/NVIDIA/cutlass
- https://github.com/triton-lang/triton
- https://github.com/Dao-AILab/flash-attention
- https://github.com/linkedin/Liger-Kernel
- https://arxiv.org/abs/2410.19313
- https://arxiv.org/abs/2601.22813
- https://arxiv.org/abs/2512.02010
- https://arxiv.org/abs/2305.14314

## Limits

The same token batches pass the kit's loss checks, but the low-precision matrix multiplies, dropout implementation and activation storage are not bit-identical to stock. The streaming route needs enough host RAM for pinned weights and can leave weights resident on tighter hosts. I did not measure multi-GPU or 64k/128k training for this entry.

## Acknowledgment

- Rules read and accepted by: @plotarmordev, 2026-12-14
- Rules read and accepted by: @revofusion, 2026-12-14
