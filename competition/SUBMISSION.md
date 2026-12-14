# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: @plotarmordev
- Team member: @revofusion
- Branch of the public fork that holds the final code: `submission/opt-inkling`

## What changed and why

I kept frozen experts packed and used native NVFP4 and MXFP8 matrix multiplies. Fused relative-position attention and LoRA kernels reduce intermediate writes. A CUDA graph replays the decoder, and an adaptive memory plan avoids recomputing activations that fit on the card.

## Result

1,424.1 to 14,608.2 tokens/s/GPU (10.2581×). The official comparison used one NVIDIA RTX PRO 6000 Blackwell Server Edition at 600 W, three interleaved repeats per side and a discarded warm-up per side. Each launch used seed 42 and 25 steps.

| Point | Stock | Optimized |
|---|---|---|
| seq 1k, batch 1 | 762.1 | 8,658.8 |
| seq 1k, largest batch that fits (8) | 1,584.2 | 18,204.2 |
| seq 2k, batch 1 | 1,372.5 | 12,723.0 |
| seq 2k, largest batch that fits (5) | 1,598.2 | 17,442.6 |
| seq 4k, batch 1 | 1,628.6 | 15,343.7 |
| seq 4k, largest batch that fits (2) | 1,666.6 | 16,661.9 |
| seq 8k, batch 1 | 1,652.5 | 15,874.2 |
| seq 8k, largest batch that fits (1) | 1,652.5 | 15,874.2 |
| seq 16k, batch 1 | Out of memory | Fits |
| seq 16k, largest batch that fits (1) | Out of memory | Fits |
| seq 32k, batch 1 | Out of memory | Fits |
| seq 32k, largest batch that fits (1) | Out of memory | Fits |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

Run on one NVIDIA RTX PRO 6000 Blackwell Server Edition at 600 W in the Halo 1.3.0 image. The cold single-command runtime is about 2.58 minutes on the measured hardware.

## What it builds on

- https://github.com/Dao-AILab/quack
- https://github.com/NVIDIA/cutlass
- https://github.com/triton-lang/triton
- https://github.com/Dao-AILab/flash-attention
- https://github.com/linkedin/Liger-Kernel
- https://arxiv.org/abs/2512.14080
- https://arxiv.org/abs/2510.00206
- https://arxiv.org/abs/2410.19313
- https://arxiv.org/abs/2601.22813
- https://arxiv.org/abs/2512.02010
- https://arxiv.org/abs/2305.14314

## Limits

Low-precision weights, gradients and saved activations change rounding versus stock. Recorded losses and gradient norms matched across repeats on the same card; that does not establish bit-identical model weights or exact resume. I measured single-GPU workstation and server Blackwell configurations, not multi-GPU or 64k/128k training. Shared Blackwell packed-expert dispatch outside SM120 requires separate verification.

## Acknowledgment

- Rules read and accepted by: @plotarmordev, 2026-12-14
- Rules read and accepted by: @revofusion, 2026-12-14
