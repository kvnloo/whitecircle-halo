# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `qwen3-4b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: @plotarmordev
- Team member: @revofusion
- Branch of the public fork that holds the final code: `submission/opt-hf`

## What changed and why

I use block-scaled MXFP8 and NVFP4 matrix multiplies for frozen projections and keep BF16 adapter math. I fuse the LoRA and decoder hot paths and plan which activations to save from measured memory use. Selected checkpointed layers retain their attention output and normalization state, so backward need not recompute the attention forward. Small flattened token counts keep residual-stream projections in exact BF16 forward because low-precision tensor-core tiles give little speed there and add variance. A full-step CUDA graph replays where the checkpointing and dropout schedule allows capture.

## Result

5,658.8 to 11,855.2 tokens/s/GPU (2.0950×). The official comparison used one NVIDIA RTX PRO 6000 Blackwell Server Edition at 600 W, three interleaved repeats per side and a discarded warm-up per side. Each launch used seed 42 and 100 steps. As secondary cross-power validation, I also measured the same code on one RTX PRO 6000 Blackwell Max-Q workstation card at 300 W: 3,859.9 to 8,374.4 tokens/s/GPU (2.1696×), with all 12 points passing.

| Point | Stock | Optimized |
|---|---|---|
| seq 1k, batch 1 | 2,923.8 | 16,397.5 |
| seq 1k, largest batch that fits (32) | 8,110.6 | 16,144.7 |
| seq 2k, batch 1 | 5,583.0 | 18,438.6 |
| seq 2k, largest batch that fits (32) | 7,838.5 | 13,766.8 |
| seq 4k, batch 1 | 7,585.4 | 16,883.8 |
| seq 4k, largest batch that fits (16) | 7,357.2 | 12,877.4 |
| seq 8k, batch 1 | 6,590.1 | 13,886.8 |
| seq 8k, largest batch that fits (8) | 6,548.2 | 11,135.8 |
| seq 16k, batch 1 | 5,363.0 | 9,996.8 |
| seq 16k, largest batch that fits (4) | 5,368.3 | 8,724.9 |
| seq 32k, batch 1 | 3,813.0 | 6,462.0 |
| seq 32k, largest batch that fits (2) | 3,929.9 | 6,052.2 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Run on one NVIDIA RTX PRO 6000 Blackwell Server Edition at 600 W in the Halo 1.3.0 image. The cold single-command runtime is about 2.28 minutes on the measured hardware.

## What it builds on

- https://github.com/Dao-AILab/quack
- https://github.com/NVIDIA/cutlass
- https://github.com/triton-lang/triton
- https://github.com/Dao-AILab/flash-attention
- https://github.com/linkedin/Liger-Kernel
- https://arxiv.org/abs/2510.00206
- https://arxiv.org/abs/2410.19313
- https://arxiv.org/abs/2601.22813
- https://arxiv.org/abs/2512.02010
- https://arxiv.org/abs/2305.14314

## Limits

Low precision changes the training arithmetic versus stock. FlashAttention-2 backward can vary across launches. The kit checks matching token batches and loss within its reported bands; it does not prove weight-bit parity. I did not measure multi-GPU or 64k/128k training for this entry.

## Acknowledgment

- Rules read and accepted by: @plotarmordev, 2026-12-14
- Rules read and accepted by: @revofusion, 2026-12-14
