"""SM120 8-warp Synchronous Double-Buffered NVFP4 (``mxf4nvf4``) Inkling-2 Factored Attention.

Breaks past both the ~196 TF/s BF16 ceiling and the ~580 TF/s MXFP8 (``mxf8f6f4``) wall on RTX PRO 6000
Blackwell (``sm_120a``) by routing off-diagonal attention GEMMs onto native **1,160 TF/s** block-scaled
``mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3``
Tensor Cores (SageAttention3-style block-16 NVFP4 E2M1 + UE4M3 scaling) while preserving:

  1. Exact ``0.000000`` future-K, future-V, and past-dO causal invariance via exact BF16 Tensor Core
     diagonal tiles (including both ``K_diag`` and ``V_diag`` in ``bwd_dq``), strictly-past Causal-Prefix
     K-Mean & RMS scaling (tokens ``1..63``), and strictly-future last-valid-block suffix RMS scaling for
     ``Q`` and ``dO`` (immune to arbitrary padding masks and ``1e-4`` real-SFT gradient scales).
  2. Exact Zero-Noise-Amplification Centered ``dQ`` Identity:
     ``dQ = dS_off @ (K - mu_K) + dS_diag @ K_diag + (p_sink * Delta - sum_diag(dS_diag)) * mu_K``,
     eliminating 18x DC-channel-outlier amplification in backward ``dQ`` with zero extra HBM traffic.
  3. 100%-deadlock-proof 8-warp (256-thread, ``__launch_bounds__(256, 1)`` -> 255 regs/thread, zero stack
     spills) synchronous double-buffered ``cp.async`` + uniform ``__syncthreads()`` pipeline (zero
     ``mbarrier``, zero ``bar.sync``, zero ``setmaxnreg``, zero ``.cluster``), single-step ``K = 64`` NVFP4
     passes for ``P @ V``, ``dV``, ``dK``, ``dQ``, zero global atomics, and 100% CUDA-Graph-safe execution.

Modes via ``HALO_INKLING_NVFP4_ATTN``:
  - ``pv_bwd`` (opt-in): ``Q@K^T`` / ``K@Q^T`` in FWHT-128 ``mxf8f6f4``; ``P@V``, ``dP``,
    ``dV``, ``dK``, ``dQ`` in FWHT-128 / block-16 ``mxf4nvf4``.
  - ``all``: all 9/9 off-diagonal GEMMs (including ``Q@K^T`` & ``K@Q^T``) in ``mxf4nvf4``.
  - ``off`` (default): disabled; the existing BF16 attention path remains unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import threading
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

from halo.env import (
    data_path,
    inkling_nvfp4_attn_layer_policy,
    inkling_nvfp4_attn_min_seq,
    inkling_nvfp4_attn_mode,
    inkling_nvfp4_attn_p_sr_mode,
    inkling_nvfp4_attn_reuse_max_seq,
)
from halo.hardware import is_sm120_gpu

logger = logging.getLogger(__name__)

_HEAD_DIM = 128
_D_REL = 16
_SUPPORTED_DTYPES = (torch.bfloat16,)
_Nvfp4FwdPrep = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]

_compile_lock = threading.Lock()
_compiled_module: Any = None
_warmed_devices: set[int] = set()


def nvfp4_warpspec_attn_mode() -> str:
    """Return the opt-in NVFP4 mode selected in ``halo.env``."""
    return inkling_nvfp4_attn_mode()


def nvfp4_warpspec_attn_enabled() -> bool:
    """Whether SM120 NVFP4 (``mxf4nvf4``) warp-specialized factored attention is enabled."""
    return nvfp4_warpspec_attn_mode() != "off"


def nvfp4_warpspec_reuse_max_seq() -> int:
    """Return the longest sequence whose forward quantization may stay saved for backward."""
    return inkling_nvfp4_attn_reuse_max_seq()


def nvfp4_warpspec_p_sr_mode() -> str:
    """Return positive-P stochastic-rounding mode (``off`` / ``bwd`` / ``all``)."""
    return inkling_nvfp4_attn_p_sr_mode()


def nvfp4_warpspec_layer_policy() -> str:
    """Return layer-selection policy (``all`` / ``sliding_only`` / ``skip_ends``)."""
    return inkling_nvfp4_attn_layer_policy()


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <tuple>

using Nvfp4FwdPrep = std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>;

void configure_smem();

Nvfp4FwdPrep nvfp4_warpspec_fwd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor R,
    torch::Tensor P_t,
    torch::Tensor Sinks,
    torch::Tensor FirstK,
    c10::optional<torch::Tensor> Valid,
    torch::Tensor Out,
    torch::Tensor LSE,
    double softmax_scale,
    bool window_fits_extent,
    bool nvfp4_qk,
    bool p_stochastic);

std::tuple<
    c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>>
nvfp4_warpspec_bwd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor R,
    torch::Tensor P_t,
    torch::Tensor Sinks,
    torch::Tensor Out,
    torch::Tensor LSE,
    torch::Tensor dO,
    torch::Tensor FirstK,
    torch::Tensor LastQ,
    c10::optional<torch::Tensor> Valid,
    const c10::optional<Nvfp4FwdPrep>& FwdPrep,
    double softmax_scale,
    bool window_fits_extent,
    bool nvfp4_qk,
    bool needs_dq,
    bool needs_dk,
    bool needs_dv,
    bool needs_dr,
    bool needs_dsinks,
    bool p_stochastic);

std::tuple<double, double, double, double, double> nvfp4_warpspec_profile_breakdown(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor R,
    torch::Tensor P_t,
    torch::Tensor Sinks,
    torch::Tensor dO,
    torch::Tensor FirstK,
    torch::Tensor LastQ,
    c10::optional<torch::Tensor> Valid,
    double softmax_scale,
    bool window_fits_extent,
    bool nvfp4_qk,
    int p_sr_mode);
"""

_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

using Nvfp4FwdPrep = std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>;

namespace {

constexpr int kHeadDim = 128;
constexpr int kDRel = 16;
constexpr int kFp4RowBytes = kHeadDim / 2;   // 64 B per 128 FP4 elems
constexpr int kFp4NumSF = kHeadDim / 16;     // 8 UE4M3 scale bytes per 128 elems
constexpr int kFp8NumSF = kHeadDim / 32;     // 4 UE8M0 scale bytes per 128 elems

constexpr int kFwdBlockM = 128;
constexpr int kFwdBlockN = 64;
constexpr int kDkDvBlockM = 64;
constexpr int kDkDvBlockN = 128;
constexpr int kStages = 2;
constexpr int kFwdStages = 3;

constexpr float kInvFp8Max = 1.0f / 448.0f;
constexpr float kInvFp4Max = 1.0f / 6.0f;
constexpr float kPBoost = 2048.0f;
constexpr float kInvPBoost = 1.0f / 2048.0f;
constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kDefaultAlpha = 1.0f / 32.0f;

// ---------------------------------------------------------------------------
// Low-level SM120a PTX Primitives (strictly CTA-local, zero .cluster / mbarrier)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__CUDA_ARCH__)
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(out) : "f"(x));
    return out;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float fast_log2f(float x) {
#if defined(__CUDA_ARCH__)
    float out;
    asm("lg2.approx.ftz.f32 %0, %1;\n" : "=f"(out) : "f"(x));
    return out;
#else
    return log2f(x);
#endif
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    (void)lo; (void)hi; return 0;
#endif
}

__device__ __forceinline__ uint8_t cvt_f32_to_e4m3(float v) {
    return static_cast<uint8_t>(cvt_f32x2_to_e4m3x2(v, 0.0f) & 0xFFu);
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(packed));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
#else
    (void)packed; return make_float2(1.0f, 1.0f);
#endif
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t code) {
    return e4m3x2_to_f32x2(static_cast<uint16_t>(code)).x;
}

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 out_b8;\n"
        "cvt.rn.satfinite.e2m1x2.f32 out_b8, %2, %1;\n"
        "cvt.u32.u8 %0, out_b8;\n"
        "}\n"
        : "=r"(out) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(out);
#else
    (void)lo; (void)hi; return 0;
#endif
}

__device__ __forceinline__ uint32_t hash_u32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    return h ^ (h >> 16);
}

__device__ __forceinline__ uint8_t cvt_f32_to_e2m1_sr(float x, uint32_t random) {
    uint8_t sign = static_cast<uint8_t>((__float_as_uint(x) >> 31) << 3);
    float ax = fabsf(x);
    if (ax >= 6.0f) return static_cast<uint8_t>(sign | 7);
    int code = 0;
    float base = 0.0f;
    float step = 0.5f;
    if (ax >= 4.0f) { code = 6; base = 4.0f; step = 2.0f; }
    else if (ax >= 3.0f) { code = 5; base = 3.0f; step = 1.0f; }
    else if (ax >= 2.0f) { code = 4; base = 2.0f; step = 1.0f; }
    else if (ax >= 1.5f) { code = 3; base = 1.5f; step = 0.5f; }
    else if (ax >= 1.0f) { code = 2; base = 1.0f; step = 0.5f; }
    else if (ax >= 0.5f) { code = 1; base = 0.5f; }
    float frac = (ax - base) / step;
    if ((random >> 8) < static_cast<uint32_t>(frac * 16777215.0f)) ++code;
    return static_cast<uint8_t>(sign | code);
}

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2_sr(float lo, float hi, uint32_t seed) {
    uint32_t h0 = hash_u32(seed);
    uint32_t h1 = hash_u32(seed ^ 0x9e3779b9u);
    return static_cast<uint8_t>(cvt_f32_to_e2m1_sr(lo, h0) | (cvt_f32_to_e2m1_sr(hi, h1) << 4));
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ float2 unpack_bf16x2_u32(uint32_t u) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u);
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_rceil(float amax, float& inv_scale) {
    float ratio = amax * kInvFp8Max;
    uint32_t bits = __float_as_uint(ratio);
    int exp_biased = static_cast<int>((bits >> 23) & 0xFFu);
    int has_frac = ((bits & 0x7FFFFFu) != 0u) ? 1 : 0;
    int code = exp_biased + has_frac;
    if (code < 1) code = 1;
    if (code > 253) code = 253;
    inv_scale = __uint_as_float(static_cast<uint32_t>(254 - code) << 23);
    return static_cast<uint8_t>(code);
}

__device__ __forceinline__ uint8_t amax_to_ue4m3_sf(float amax, float inv_alpha, float& inv_total) {
    float raw_sf = amax * (inv_alpha * kInvFp4Max);
    uint8_t sf = cvt_f32_to_e4m3(raw_sf);
    float sf_f = e4m3_to_f32(sf);
    inv_total = (sf_f > 0.0f) ? (inv_alpha / sf_f) : 0.0f;
    return sf;
}

// Exact orthogonal 128-point Fast Walsh-Hadamard Transform across 1 warp (4 floats per lane).
__device__ __forceinline__ void fwht_128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool hi = (lane & mask) != 0;
        float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

__device__ __forceinline__ void quant_4vals_mxfp8_row(
    float v0, float v1, float v2, float v3,
    uint8_t* q_row, uint8_t* sf_row, int lane) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv_scale = 1.0f;
    uint8_t sf = amax_to_ue8m0_rceil(amax, inv_scale);
    uint32_t packed = static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(v0 * inv_scale, v1 * inv_scale)) |
                      (static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(v2 * inv_scale, v3 * inv_scale)) << 16);
    reinterpret_cast<uint32_t*>(q_row)[lane] = packed;
    if ((lane & 7) == 0) sf_row[lane >> 3] = sf;
}

// Quantize 128 elements (4 per lane across 32 lanes) -> 64 bytes packed E2M1 + 8 UE4M3 block-16 scales
__device__ __forceinline__ void quant_4vals_nvfp4_row(
    float v0, float v1, float v2, float v3, float inv_alpha,
    uint8_t* q_row, uint8_t* sf_row, int lane) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv_tot = 0.0f;
    uint8_t sf = amax_to_ue4m3_sf(amax, inv_alpha, inv_tot);
    uint32_t b01 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(v0 * inv_tot, v1 * inv_tot)) |
                   (static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(v2 * inv_tot, v3 * inv_tot)) << 8);
    uint32_t b23 = __shfl_down_sync(0xffffffffu, b01, 1);
    if ((lane & 1) == 0) {
        reinterpret_cast<uint32_t*>(q_row)[lane >> 1] = b01 | (b23 << 16);
    }
    if ((lane & 3) == 0) {
        sf_row[lane >> 2] = sf;
    }
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Native SM120a 1,160 TF/s NVFP4 block-16 MMA (CUTLASS SM120_16x8x64_TN_VS<e2m1, e2m1, f32, ue4m3, 16>)
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t bidA = 0;
    constexpr uint16_t tidA = 0;
    constexpr uint16_t bidB = 0;
    constexpr uint16_t tidB = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,  %1,  %2,  %3}, "
        "{%4,  %5,  %6,  %7}, "
        "{%8,  %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    asm volatile("trap;");
#endif
}

__device__ __forceinline__ void mma_m16n8k32_mxfp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t bidA = 0;
    constexpr uint16_t tidA = 0;
    constexpr uint16_t bidB = 0;
    constexpr uint16_t tidB = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,  %1,  %2,  %3}, "
        "{%4,  %5,  %6,  %7}, "
        "{%8,  %9}, "
        "{%10, %11, %12, %13}, "
        "%14, {%15, %16}, "
        "%17, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    asm volatile("trap;");
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    asm volatile("trap;");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Bank-conflict-free SMEM XOR swizzles for 32B, 64B, 128B, and 256B row widths
__device__ __forceinline__ int swiz_32_off(int row, int col16) {
    return row * 32 + ((col16 ^ ((row >> 2) & 1)) << 4);
}

__device__ __forceinline__ int swiz_64_off(int row, int col16) {
    return row * 64 + ((col16 ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ int swiz_128_off(int row, int col16) {
    return row * 128 + ((col16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ int swiz_256_off(int row, int col16) {
    return row * 256 + ((col16 ^ (row & 7)) << 4);
}

// 4x4 byte transpose across a 4-lane quad (tid4 = lane & 3)
__device__ __forceinline__ uint32_t transpose_4x4_bytes_quad(uint32_t w, int qbase, int sh) {
    uint32_t v0 = (__shfl_sync(0xffffffffu, w, qbase + 0) >> sh) & 0xFFu;
    uint32_t v1 = (__shfl_sync(0xffffffffu, w, qbase + 1) >> sh) & 0xFFu;
    uint32_t v2 = (__shfl_sync(0xffffffffu, w, qbase + 2) >> sh) & 0xFFu;
    uint32_t v3 = (__shfl_sync(0xffffffffu, w, qbase + 3) >> sh) & 0xFFu;
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

// Pack 8 adjacent 16x8 FP32 MMA accumulator tiles (full 16x64 block!) into SM120 NVFP4 A-regs + 4x UE4M3 SFA.
// `boost` scales input values into UE4M3 normal range (e.g., 2048.0f for P in [0,1], or 1/alpha_dS for dS).
__device__ __forceinline__ void pack_tile16x64_to_nvfp4_a(
    const float s_acc[8][4],
    float boost,
    int lane,
    bool stochastic,
    uint32_t seed,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t& sfa) {
    const float boost_div6 = boost * kInvFp4Max;
    uint32_t w0_lo = 0u, w1_lo = 0u, w0_hi = 0u, w1_hi = 0u;
    uint32_t sf0_pack = 0u, sf1_pack = 0u;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int nt0 = b * 2;
        int nt1 = nt0 + 1;
        float amax0 = fmaxf(
            fmaxf(fabsf(s_acc[nt0][0]), fabsf(s_acc[nt0][1])),
            fmaxf(fabsf(s_acc[nt1][0]), fabsf(s_acc[nt1][1])));
        float amax1 = fmaxf(
            fmaxf(fabsf(s_acc[nt0][2]), fabsf(s_acc[nt0][3])),
            fmaxf(fabsf(s_acc[nt1][2]), fabsf(s_acc[nt1][3])));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

        uint16_t sf01 = cvt_f32x2_to_e4m3x2(amax0 * boost_div6, amax1 * boost_div6);
        float2 sf01_f = e4m3x2_to_f32x2(sf01);
        float inv0 = (sf01_f.x > 0.0f) ? (boost / sf01_f.x) : 0.0f;
        float inv1 = (sf01_f.y > 0.0f) ? (boost / sf01_f.y) : 0.0f;

        sf0_pack |= (static_cast<uint32_t>(sf01 & 0xFFu) << (b * 8));
        sf1_pack |= (static_cast<uint32_t>((sf01 >> 8) & 0xFFu) << (b * 8));

        uint32_t elem_seed = hash_u32(seed + b * 0x85ebca6bu + lane * 0x27d4eb2fu);
        uint32_t b0_0 = stochastic ? cvt_f32x2_to_e2m1x2_sr(s_acc[nt0][0] * inv0, s_acc[nt0][1] * inv0, elem_seed ^ 0x68e31da4u)
                                   : static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(s_acc[nt0][0] * inv0, s_acc[nt0][1] * inv0));
        uint32_t b0_1 = stochastic ? cvt_f32x2_to_e2m1x2_sr(s_acc[nt1][0] * inv0, s_acc[nt1][1] * inv0, elem_seed ^ 0x02e5c97bu)
                                   : static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(s_acc[nt1][0] * inv0, s_acc[nt1][1] * inv0));
        uint32_t b1_0 = stochastic ? cvt_f32x2_to_e2m1x2_sr(s_acc[nt0][2] * inv1, s_acc[nt0][3] * inv1, elem_seed ^ 0x9d4a3c2fu)
                                   : static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(s_acc[nt0][2] * inv1, s_acc[nt0][3] * inv1));
        uint32_t b1_1 = stochastic ? cvt_f32x2_to_e2m1x2_sr(s_acc[nt1][2] * inv1, s_acc[nt1][3] * inv1, elem_seed ^ 0x1b873593u)
                                   : static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(s_acc[nt1][2] * inv1, s_acc[nt1][3] * inv1));

        if (b < 2) {
            int sh = b * 16;
            w0_lo |= (b0_0 | (b0_1 << 8)) << sh;
            w1_lo |= (b1_0 | (b1_1 << 8)) << sh;
        } else {
            int sh = (b - 2) * 16;
            w0_hi |= (b0_0 | (b0_1 << 8)) << sh;
            w1_hi |= (b1_0 | (b1_1 << 8)) << sh;
        }
    }

    sfa = (lane & 1) ? sf1_pack : sf0_pack;
    int qbase = lane & ~3;
    int sh = (lane & 3) * 8;
    a0 = transpose_4x4_bytes_quad(w0_lo, qbase, sh);
    a1 = transpose_4x4_bytes_quad(w1_lo, qbase, sh);
    a2 = transpose_4x4_bytes_quad(w0_hi, qbase, sh);
    a3 = transpose_4x4_bytes_quad(w1_hi, qbase, sh);
}

// ---------------------------------------------------------------------------
// Kernel 0a: Strictly-Past Causal Prefix K-Mean + Parseval RMS Scales for K & V
// Reads tokens 1..63 ONLY -> mathematically proven 0.000000 future-K/V leak!
// Grid: (Hkv, B), Block: (128)
// ---------------------------------------------------------------------------
template <bool kHasValid>
__global__ void kv_prefix_stats_kernel(
    const __nv_bfloat16* __restrict__ K, int64_t k_sb, int64_t k_sh, int64_t k_ss,
    const __nv_bfloat16* __restrict__ V, int64_t v_sb, int64_t v_sh, int64_t v_ss,
    const int8_t* __restrict__ Valid, int64_t m_sb, int64_t m_ss,
    float* __restrict__ mu_K,
    float* __restrict__ alpha_K,
    float* __restrict__ alpha_V,
    int64_t Hkv, int64_t S) {
    int64_t hkv = blockIdx.x;
    int64_t b = blockIdx.y;
    int d = threadIdx.x;
    int64_t idx = b * Hkv + hkv;
    float* mu_out = mu_K + idx * kHeadDim;

    __shared__ float s_sum_k2[4];
    __shared__ float s_sum_v2[4];

    if (S <= 64) {
        mu_out[d] = 0.0f;
        if (d == 0) {
            alpha_K[idx] = kDefaultAlpha;
            alpha_V[idx] = kDefaultAlpha;
        }
        return;
    }

    const __nv_bfloat16* k_base = K + b * k_sb + hkv * k_sh;
    const __nv_bfloat16* v_base = V + b * v_sb + hkv * v_sh;

    float sum_k = 0.0f;
    float sum_k2 = 0.0f;
    float sum_v2 = 0.0f;
    int cnt = 0;
    for (int s = 1; s < 64; ++s) {
        if constexpr (kHasValid) {
            if (Valid[b * m_sb + s * m_ss] <= 0) continue;
        }
        float kv = __bfloat162float(k_base[static_cast<int64_t>(s) * k_ss + d]);
        float vv = __bfloat162float(v_base[static_cast<int64_t>(s) * v_ss + d]);
        sum_k += kv;
        sum_k2 += kv * kv;
        sum_v2 += vv * vv;
        cnt += 1;
    }
    float mu = (cnt > 0) ? (sum_k / static_cast<float>(cnt)) : 0.0f;
    mu_out[d] = mu;

    // Variance along d: sum((k - mu)^2) = sum(k^2) - cnt * mu^2 (clamped >= 0)
    float var_k = fmaxf(sum_k2 - static_cast<float>(cnt) * mu * mu, 0.0f);
    float var_v = sum_v2;

    int warp = d >> 5;
    int lane = d & 31;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        var_k += __shfl_xor_sync(0xffffffffu, var_k, mask);
        var_v += __shfl_xor_sync(0xffffffffu, var_v, mask);
    }
    if (lane == 0) {
        s_sum_k2[warp] = var_k;
        s_sum_v2[warp] = var_v;
    }
    __syncthreads();

    if (d == 0) {
        float tot_k2 = s_sum_k2[0] + s_sum_k2[1] + s_sum_k2[2] + s_sum_k2[3];
        float tot_v2 = s_sum_v2[0] + s_sum_v2[1] + s_sum_v2[2] + s_sum_v2[3];
        float denom = static_cast<float>(cnt * kHeadDim);
        float rms_k = (cnt > 0 && tot_k2 > 0.0f) ? sqrtf(tot_k2 / denom) : 1.0f;
        float rms_v = (cnt > 0 && tot_v2 > 0.0f) ? sqrtf(tot_v2 / denom) : 1.0f;
        alpha_K[idx] = fmaxf(rms_k * (1.0f / 32.0f), 1e-12f);
        alpha_V[idx] = fmaxf(rms_v * (1.0f / 32.0f), 1e-12f);
    }
}

// ---------------------------------------------------------------------------
// Kernel 0b: Strictly-Future Last-Valid-64-Block Group RMS Scales for Q & dO
// Scans ONLY the last valid 64-token block -> 0.000000 past-dO leak even with
// arbitrary padding masks! Shared per KV-head group for GQA accumulation!
// Grid: (Hkv, B), Block: (128)
// ---------------------------------------------------------------------------
template <bool kHasValid, bool kHasDo, bool kHasQ>
__global__ void qdo_suffix_stats_kernel(
    const __nv_bfloat16* __restrict__ Q, int64_t q_sb, int64_t q_sh, int64_t q_ss,
    const __nv_bfloat16* __restrict__ dO, int64_t do_sb, int64_t do_ss, int64_t do_sh,
    const int8_t* __restrict__ Valid, int64_t m_sb, int64_t m_ss,
    const float* __restrict__ alpha_V,
    float* __restrict__ alpha_Q,
    float* __restrict__ alpha_dO,
    float* __restrict__ alpha_dS,
    int64_t Hkv, int64_t gqa_groups, int64_t S) {
    int64_t hkv = blockIdx.x;
    int64_t b = blockIdx.y;
    int d = threadIdx.x;
    int64_t idx = b * Hkv + hkv;

    __shared__ int64_t s_last_valid;
    __shared__ float s_sum_q2[4];
    __shared__ float s_sum_do2[4];

    if (d == 0) {
        int64_t lv = S - 1;
        if constexpr (kHasValid) {
            while (lv >= 0 && Valid[b * m_sb + lv * m_ss] <= 0) {
                --lv;
            }
        }
        s_last_valid = lv;
    }
    __syncthreads();

    int64_t lv = s_last_valid;
    if (lv < 0 || S <= 64) {
        if (d == 0) {
            if constexpr (kHasQ) alpha_Q[idx] = kDefaultAlpha;
            if constexpr (kHasDo) {
                alpha_dO[idx] = kDefaultAlpha;
                alpha_dS[idx] = fmaxf(64.0f * kDefaultAlpha * alpha_V[idx], 1e-24f);
            }
        }
        return;
    }

    int64_t blk_start = (lv / 64) * 64;
    float sum_q2 = 0.0f;
    float sum_do2 = 0.0f;
    int cnt = 0;

    for (int64_t g = 0; g < gqa_groups; ++g) {
        int64_t hq = hkv * gqa_groups + g;
        const __nv_bfloat16* do_head = kHasDo ? (dO + b * do_sb + hq * do_sh) : nullptr;
        const __nv_bfloat16* q_head = kHasQ ? (Q + b * q_sb + hq * q_sh) : nullptr;
        for (int64_t s = blk_start; s <= lv; ++s) {
            if constexpr (kHasValid) {
                if (Valid[b * m_sb + s * m_ss] <= 0) continue;
            }
            if constexpr (kHasQ) {
                float qv = __bfloat162float(q_head[s * q_ss + d]);
                sum_q2 += qv * qv;
            }
            if constexpr (kHasDo) {
                float dv = __bfloat162float(do_head[s * do_ss + d]);
                sum_do2 += dv * dv;
            }
            cnt += 1;
        }
    }

    int warp = d >> 5;
    int lane = d & 31;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        if constexpr (kHasQ) sum_q2 += __shfl_xor_sync(0xffffffffu, sum_q2, mask);
        if constexpr (kHasDo) {
            sum_do2 += __shfl_xor_sync(0xffffffffu, sum_do2, mask);
        }
    }
    if (lane == 0) {
        if constexpr (kHasQ) s_sum_q2[warp] = sum_q2;
        if constexpr (kHasDo) s_sum_do2[warp] = sum_do2;
    }
    __syncthreads();

    if (d == 0) {
        if constexpr (kHasQ) {
            float tot_q2 = s_sum_q2[0] + s_sum_q2[1] + s_sum_q2[2] + s_sum_q2[3];
            float denom = static_cast<float>(cnt * kHeadDim);
            float rms_q = (cnt > 0 && tot_q2 > 0.0f) ? sqrtf(tot_q2 / denom) : 1.0f;
            alpha_Q[idx] = fmaxf(rms_q * (1.0f / 32.0f), 1e-12f);
        }
        if constexpr (kHasDo) {
            float tot_do2 = s_sum_do2[0] + s_sum_do2[1] + s_sum_do2[2] + s_sum_do2[3];
            float denom = static_cast<float>(cnt * kHeadDim);
            float rms_do = (cnt > 0 && tot_do2 > 0.0f) ? sqrtf(tot_do2 / denom) : 1.0f;
            float a_do = fmaxf(rms_do * (1.0f / 32.0f), 1e-12f);
            alpha_dO[idx] = a_do;
            alpha_dS[idx] = fmaxf(64.0f * a_do * alpha_V[idx], 1e-24f);
        }
    }
}

// ---------------------------------------------------------------------------
// Helper: Transpose-quantize [64, 128] BF16 SMEM tile along 64-token dim into
// NVFP4 [128, 32 B] + UE4M3 SF [128, 4 B] (optionally subtracting s_mu[d]).
// ---------------------------------------------------------------------------
template <bool kSubMu>
__device__ __forceinline__ void transpose_quant_64x128_nvfp4(
    const __nv_bfloat16 tile[64][kHeadDim + 4],
    const float* s_mu,
    float inv_alpha,
    uint8_t* q_base,
    uint8_t* sf_base,
    int warp_id, int lane) {
    #pragma unroll
    for (int d = warp_id; d < kHeadDim; d += 8) {
        float mu_d = kSubMu ? s_mu[d] : 0.0f;
        float v0 = __bfloat162float(tile[lane * 2 + 0][d]) - mu_d;
        float v1 = __bfloat162float(tile[lane * 2 + 1][d]) - mu_d;
        // 8 lanes = 16 tokens = 1 NVFP4 block-16 group
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float inv_tot = 0.0f;
        uint8_t sf = amax_to_ue4m3_sf(amax, inv_alpha, inv_tot);

        uint32_t b0 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(v0 * inv_tot, v1 * inv_tot));
        uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
        uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
        uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
        if ((lane & 3) == 0) {
            reinterpret_cast<uint32_t*>(q_base + d * 32)[lane >> 2] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        uint32_t sf0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sf), 0);
        uint32_t sf1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sf), 8);
        uint32_t sf2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sf), 16);
        uint32_t sf3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sf), 24);
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(sf_base + d * 4) =
                sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1a: Fused Forward KV Prep (1 CTA = 64 tokens)
// Emits K_d + SF_Kd (MXFP8 or NVFP4) and V_nt4 + SF_Vnt4 (NVFP4 block-16!)
// Grid: (num_k64, Hkv, B), Block: (256)
// ---------------------------------------------------------------------------
template <bool kNvfp4Qk, bool kHasValid>
__global__ void fused_fwd_prep_kv_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ K, int64_t k_sb, int64_t k_sh, int64_t k_ss,
    const __nv_bfloat16* __restrict__ V, int64_t v_sb, int64_t v_sh, int64_t v_ss,
    const float* __restrict__ mu_K,
    const float* __restrict__ alpha_K,
    const float* __restrict__ alpha_V,
    const int8_t* __restrict__ Valid, int64_t m_sb, int64_t m_ss,
    uint8_t* __restrict__ out_kd, uint8_t* __restrict__ out_sf_kd,
    uint8_t* __restrict__ out_vnt4, uint8_t* __restrict__ out_sf_vnt4,
    int64_t Hkv, int64_t S, int64_t S_pad, int64_t num_k64) {
    int64_t kblk = blockIdx.x;
    int64_t hkv = blockIdx.y;
    int64_t b = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_mu[kHeadDim];
    __shared__ __nv_bfloat16 tile_v[64][kHeadDim + 4];

    int64_t head_idx = b * Hkv + hkv;
    if (tid < kHeadDim) {
        s_mu[tid] = mu_K[head_idx * kHeadDim + tid];
    }
    __syncthreads();

    const float inv_ak = 1.0f / alpha_K[head_idx];
    const float inv_av = 1.0f / alpha_V[head_idx];
    int64_t s_base = kblk * 64;
    int64_t head_spad = head_idx * S_pad;
    const __nv_bfloat16* k_head = K + b * k_sb + hkv * k_sh;
    const __nv_bfloat16* v_head = V + b * v_sb + hkv * v_sh;

    float mu0 = s_mu[lane * 4 + 0];
    float mu1 = s_mu[lane * 4 + 1];
    float mu2 = s_mu[lane * 4 + 2];
    float mu3 = s_mu[lane * 4 + 3];

    constexpr int kRowBytes = kNvfp4Qk ? kFp4RowBytes : kHeadDim;
    constexpr int kSFBytes = kNvfp4Qk ? kFp4NumSF : kFp8NumSF;

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int r = warp_id + iter * 8;
        int64_t s = s_base + r;
        int64_t out_row = head_spad + s;
        uint8_t* kd_row = out_kd + out_row * kRowBytes;
        uint8_t* sfkd_row = out_sf_kd + out_row * kSFBytes;

        if (s < S) {
            bool ok = true;
            if constexpr (kHasValid) {
                if (Valid[b * m_sb + s * m_ss] <= 0) ok = false;
            }
            uint2 raw_k = reinterpret_cast<const uint2*>(k_head + s * k_ss)[lane];
            float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k.x));
            float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k.y));
            float kv0 = k01.x - mu0, kv1 = k01.y - mu1, kv2 = k23.x - mu2, kv3 = k23.y - mu3;
            fwht_128_warp(kv0, kv1, kv2, kv3, lane);
            if constexpr (kNvfp4Qk) {
                quant_4vals_nvfp4_row(kv0, kv1, kv2, kv3, inv_ak, kd_row, sfkd_row, lane);
            } else {
                quant_4vals_mxfp8_row(kv0, kv1, kv2, kv3, kd_row, sfkd_row, lane);
            }

            uint2 raw_v = ok ? reinterpret_cast<const uint2*>(v_head + s * v_ss)[lane] : make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&tile_v[r][0])[lane] = raw_v;
        } else {
            reinterpret_cast<uint2*>(&tile_v[r][0])[lane] = make_uint2(0u, 0u);
            if constexpr (kNvfp4Qk) {
                if (lane < 16) reinterpret_cast<uint32_t*>(kd_row)[lane] = 0u;
                if (lane < 2) reinterpret_cast<uint32_t*>(sfkd_row)[lane] = 0u;
            } else {
                reinterpret_cast<uint32_t*>(kd_row)[lane] = 0u;
                if (lane == 0) *reinterpret_cast<uint32_t*>(sfkd_row) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    int64_t blk_idx = head_idx * num_k64 + kblk;
    transpose_quant_64x128_nvfp4<false>(
        tile_v, nullptr, inv_av,
        out_vnt4 + blk_idx * (kHeadDim * 32),
        out_sf_vnt4 + blk_idx * (kHeadDim * 4),
        warp_id, lane);
}

// ---------------------------------------------------------------------------
// Kernel 1b: Fused Forward Q Prep (1 CTA = 64 tokens)
// Emits Q_d + SF_Qd (MXFP8 or NVFP4) AND C_Q_log2 = (Q . mu_K) * scale_log2
// Grid: (num_k64, Hq, B), Block: (256)
// ---------------------------------------------------------------------------
template <bool kNvfp4Qk>
__global__ void fused_fwd_prep_q_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q, int64_t q_sb, int64_t q_sh, int64_t q_ss,
    const float* __restrict__ mu_K,
    const float* __restrict__ alpha_Q,
    uint8_t* __restrict__ out_qd, uint8_t* __restrict__ out_sf_qd,
    float* __restrict__ out_cq_log2,
    int64_t Hq, int64_t Hkv, int64_t gqa_groups, int64_t S, int64_t S_pad,
    float scale_log2) {
    int64_t kblk = blockIdx.x;
    int64_t hq = blockIdx.y;
    int64_t b = blockIdx.z;
    int64_t hkv = hq / gqa_groups;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_mu[kHeadDim];
    int64_t kv_idx = b * Hkv + hkv;
    if (tid < kHeadDim) {
        s_mu[tid] = mu_K[kv_idx * kHeadDim + tid];
    }
    __syncthreads();

    const float inv_aq = 1.0f / alpha_Q[kv_idx];
    float mu0 = s_mu[lane * 4 + 0];
    float mu1 = s_mu[lane * 4 + 1];
    float mu2 = s_mu[lane * 4 + 2];
    float mu3 = s_mu[lane * 4 + 3];

    int64_t s_base = kblk * 64;
    int64_t head_spad = (b * Hq + hq) * S_pad;
    const __nv_bfloat16* q_head = Q + b * q_sb + hq * q_sh;

    constexpr int kRowBytes = kNvfp4Qk ? kFp4RowBytes : kHeadDim;
    constexpr int kSFBytes = kNvfp4Qk ? kFp4NumSF : kFp8NumSF;

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int64_t s = s_base + warp_id + iter * 8;
        int64_t out_row = head_spad + s;
        uint8_t* q_row = out_qd + out_row * kRowBytes;
        uint8_t* sf_row = out_sf_qd + out_row * kSFBytes;
        if (s < S) {
            uint2 raw = reinterpret_cast<const uint2*>(q_head + s * q_ss)[lane];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float dot = f01.x * mu0 + f01.y * mu1 + f23.x * mu2 + f23.y * mu3;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, mask);
            }
            if (lane == 0) out_cq_log2[out_row] = dot * scale_log2;

            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            fwht_128_warp(v0, v1, v2, v3, lane);
            if constexpr (kNvfp4Qk) {
                quant_4vals_nvfp4_row(v0, v1, v2, v3, inv_aq, q_row, sf_row, lane);
            } else {
                quant_4vals_mxfp8_row(v0, v1, v2, v3, q_row, sf_row, lane);
            }
        } else {
            if constexpr (kNvfp4Qk) {
                if (lane < 16) reinterpret_cast<uint32_t*>(q_row)[lane] = 0u;
                if (lane < 2) reinterpret_cast<uint32_t*>(sf_row)[lane] = 0u;
            } else {
                reinterpret_cast<uint32_t*>(q_row)[lane] = 0u;
                if (lane == 0) *reinterpret_cast<uint32_t*>(sf_row) = 0x7F7F7F7Fu;
            }
            if (lane == 0) out_cq_log2[out_row] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1c: Fused Backward KV Prep (1 CTA = 64 tokens, 1 read of K and V!)
// Emits:
//   K_d + SF_Kd   = FWHT128(K - mu_K) in MXFP8 (pv_bwd) or NVFP4 (all)
//   K_nt4 + SF_Knt4 = transpose-NVFP4(K - mu_K) (ZERO DC bias for centered dQ!)
//   V_d4 + SF_Vd4 = FWHT128(V) in NVFP4!
// Grid: (num_k64, Hkv, B), Block: (256)
// ---------------------------------------------------------------------------
template <bool kNvfp4Qk, bool kHasValid, bool kReuseFwdK>
__global__ void fused_bwd_prep_kv_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ K, int64_t k_sb, int64_t k_sh, int64_t k_ss,
    const __nv_bfloat16* __restrict__ V, int64_t v_sb, int64_t v_sh, int64_t v_ss,
    const float* __restrict__ mu_K,
    const float* __restrict__ alpha_K,
    const float* __restrict__ alpha_V,
    const int8_t* __restrict__ Valid, int64_t m_sb, int64_t m_ss,
    uint8_t* __restrict__ out_kd, uint8_t* __restrict__ out_sf_kd,
    uint8_t* __restrict__ out_knt4, uint8_t* __restrict__ out_sf_knt4,
    uint8_t* __restrict__ out_vd4, uint8_t* __restrict__ out_sf_vd4,
    int64_t Hkv, int64_t S, int64_t S_pad, int64_t num_k64) {
    int64_t kblk = blockIdx.x;
    int64_t hkv = blockIdx.y;
    int64_t b = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_mu[kHeadDim];
    __shared__ __nv_bfloat16 tile_kc[64][kHeadDim + 4];

    int64_t head_idx = b * Hkv + hkv;
    if (tid < kHeadDim) {
        s_mu[tid] = mu_K[head_idx * kHeadDim + tid];
    }
    __syncthreads();

    const float inv_ak = 1.0f / alpha_K[head_idx];
    const float inv_av = 1.0f / alpha_V[head_idx];
    float mu0 = s_mu[lane * 4 + 0];
    float mu1 = s_mu[lane * 4 + 1];
    float mu2 = s_mu[lane * 4 + 2];
    float mu3 = s_mu[lane * 4 + 3];

    int64_t s_base = kblk * 64;
    int64_t head_spad = head_idx * S_pad;
    const __nv_bfloat16* k_head = K + b * k_sb + hkv * k_sh;
    const __nv_bfloat16* v_head = V + b * v_sb + hkv * v_sh;

    constexpr int kRowBytes = kNvfp4Qk ? kFp4RowBytes : kHeadDim;
    constexpr int kSFBytes = kNvfp4Qk ? kFp4NumSF : kFp8NumSF;

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int r = warp_id + iter * 8;
        int64_t s = s_base + r;
        int64_t out_row = head_spad + s;
        uint8_t* kd_row = out_kd + out_row * kRowBytes;
        uint8_t* sfkd_row = out_sf_kd + out_row * kSFBytes;
        uint8_t* vd_row = out_vd4 + out_row * kFp4RowBytes;
        uint8_t* sfvd_row = out_sf_vd4 + out_row * kFp4NumSF;

        if (s < S) {
            bool ok = true;
            if constexpr (kHasValid) {
                if (Valid[b * m_sb + s * m_ss] <= 0) ok = false;
            }
            uint2 raw_k = reinterpret_cast<const uint2*>(k_head + s * k_ss)[lane];
            float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k.x));
            float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k.y));
            float kv0 = k01.x - mu0, kv1 = k01.y - mu1, kv2 = k23.x - mu2, kv3 = k23.y - mu3;
            // Stash centered (K - mu_K) zeroed when invalid for K_nt4!
            uint2 kc_pack = ok ? make_uint2(pack_bf16x2_u32(kv0, kv1), pack_bf16x2_u32(kv2, kv3)) : make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&tile_kc[r][0])[lane] = kc_pack;

            if constexpr (!kReuseFwdK) {
                fwht_128_warp(kv0, kv1, kv2, kv3, lane);
                if constexpr (kNvfp4Qk) {
                    quant_4vals_nvfp4_row(kv0, kv1, kv2, kv3, inv_ak, kd_row, sfkd_row, lane);
                } else {
                    quant_4vals_mxfp8_row(kv0, kv1, kv2, kv3, kd_row, sfkd_row, lane);
                }
            }

            uint2 raw_v = reinterpret_cast<const uint2*>(v_head + s * v_ss)[lane];
            float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_v.x));
            float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_v.y));
            float vv0 = v01.x, vv1 = v01.y, vv2 = v23.x, vv3 = v23.y;
            fwht_128_warp(vv0, vv1, vv2, vv3, lane);
            quant_4vals_nvfp4_row(vv0, vv1, vv2, vv3, inv_av, vd_row, sfvd_row, lane);
        } else {
            reinterpret_cast<uint2*>(&tile_kc[r][0])[lane] = make_uint2(0u, 0u);
            if constexpr (!kReuseFwdK) {
                if constexpr (kNvfp4Qk) {
                    if (lane < 16) reinterpret_cast<uint32_t*>(kd_row)[lane] = 0u;
                    if (lane < 2) reinterpret_cast<uint32_t*>(sfkd_row)[lane] = 0u;
                } else {
                    reinterpret_cast<uint32_t*>(kd_row)[lane] = 0u;
                    if (lane == 0) *reinterpret_cast<uint32_t*>(sfkd_row) = 0x7F7F7F7Fu;
                }
            }
            if (lane < 16) reinterpret_cast<uint32_t*>(vd_row)[lane] = 0u;
            if (lane < 2) reinterpret_cast<uint32_t*>(sfvd_row)[lane] = 0u;
        }
    }
    __syncthreads();

    int64_t blk_idx = head_idx * num_k64 + kblk;
    transpose_quant_64x128_nvfp4<false>(
        tile_kc, nullptr, inv_ak,
        out_knt4 + blk_idx * (kHeadDim * 32),
        out_sf_knt4 + blk_idx * (kHeadDim * 4),
        warp_id, lane);
}

// ---------------------------------------------------------------------------
// Kernel 1d: Fused Backward Q + O + dO + Sinks Prep (1 CTA = 64 tokens)
// Emits Delta, P_sink_Delta (for exact centered dQ!), optional dSinks, C_Q,
// Q_d (MXFP8 or NVFP4), Q_mt4 (NVFP4), dO_d4 (NVFP4), dO_mt4 (NVFP4).
// Grid: (num_k64, Hq, B), Block: (256)
// ---------------------------------------------------------------------------
template <bool kNvfp4Qk, bool kComputeDSinks, bool kReuseFwdQ>
__global__ void fused_bwd_prep_qdo_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q, int64_t q_sb, int64_t q_sh, int64_t q_ss,
    const __nv_bfloat16* __restrict__ O, int64_t o_sb, int64_t o_ss, int64_t o_sh,
    const __nv_bfloat16* __restrict__ dO, int64_t do_sb, int64_t do_ss, int64_t do_sh,
    const __nv_bfloat16* __restrict__ Sinks, int64_t sk_sb, int64_t sk_sh, int64_t sk_ss,
    const float* __restrict__ LSE, int64_t lse_sb, int64_t lse_sh, int64_t lse_ss,
    const float* __restrict__ mu_K,
    const float* __restrict__ alpha_Q,
    const float* __restrict__ alpha_dO,
    float* __restrict__ Delta_pad,
    float* __restrict__ PsinkDelta_pad,
    __nv_bfloat16* __restrict__ dSinks_out,
    float* __restrict__ out_cq_log2,
    uint8_t* __restrict__ out_qd, uint8_t* __restrict__ out_sf_qd,
    uint8_t* __restrict__ out_qmt4, uint8_t* __restrict__ out_sf_qmt4,
    uint8_t* __restrict__ out_dod4, uint8_t* __restrict__ out_sf_dod4,
    uint8_t* __restrict__ out_domt4, uint8_t* __restrict__ out_sf_domt4,
    int64_t Hq, int64_t Hkv, int64_t gqa_groups, int64_t S, int64_t S_pad, int64_t num_k64,
    float scale_log2) {
    int64_t kblk = blockIdx.x;
    int64_t hq = blockIdx.y;
    int64_t b = blockIdx.z;
    int64_t hkv = hq / gqa_groups;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_mu[kHeadDim];
    __shared__ __nv_bfloat16 tile_q[64][kHeadDim + 4];
    __shared__ __nv_bfloat16 tile_do[64][kHeadDim + 4];

    int64_t kv_idx = b * Hkv + hkv;
    if constexpr (!kReuseFwdQ) {
        if (tid < kHeadDim) {
            s_mu[tid] = mu_K[kv_idx * kHeadDim + tid];
        }
        __syncthreads();
    }

    const float inv_aq = 1.0f / alpha_Q[kv_idx];
    const float inv_ado = 1.0f / alpha_dO[kv_idx];
    float mu0 = 0.0f, mu1 = 0.0f, mu2 = 0.0f, mu3 = 0.0f;
    if constexpr (!kReuseFwdQ) {
        mu0 = s_mu[lane * 4 + 0];
        mu1 = s_mu[lane * 4 + 1];
        mu2 = s_mu[lane * 4 + 2];
        mu3 = s_mu[lane * 4 + 3];
    }

    int64_t s_base = kblk * 64;
    int64_t head_spad = (b * Hq + hq) * S_pad;
    const __nv_bfloat16* q_head = Q + b * q_sb + hq * q_sh;
    const __nv_bfloat16* o_head = O + b * o_sb + hq * o_sh;
    const __nv_bfloat16* do_head = dO + b * do_sb + hq * do_sh;

    constexpr int kRowBytes = kNvfp4Qk ? kFp4RowBytes : kHeadDim;
    constexpr int kSFBytes = kNvfp4Qk ? kFp4NumSF : kFp8NumSF;

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int r = warp_id + iter * 8;
        int64_t s = s_base + r;
        int64_t out_row = head_spad + s;
        uint8_t* qd_row = out_qd + out_row * kRowBytes;
        uint8_t* sfqd_row = out_sf_qd + out_row * kSFBytes;
        uint8_t* dod_row = out_dod4 + out_row * kFp4RowBytes;
        uint8_t* sfdod_row = out_sf_dod4 + out_row * kFp4NumSF;

        if (s < S) {
            uint2 raw_q = reinterpret_cast<const uint2*>(q_head + s * q_ss)[lane];
            uint2 raw_o = reinterpret_cast<const uint2*>(o_head + s * o_ss)[lane];
            uint2 raw_do = reinterpret_cast<const uint2*>(do_head + s * do_ss)[lane];
            reinterpret_cast<uint2*>(&tile_q[r][0])[lane] = raw_q;
            reinterpret_cast<uint2*>(&tile_do[r][0])[lane] = raw_do;

            float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_q.x));
            float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_q.y));
            float2 o01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_o.x));
            float2 o23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_o.y));
            float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_do.x));
            float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_do.y));

            float acc_del = o01.x * d01.x + o01.y * d01.y + o23.x * d23.x + o23.y * d23.y;
            float acc_cq = 0.0f;
            if constexpr (!kReuseFwdQ) {
                acc_cq = q01.x * mu0 + q01.y * mu1 + q23.x * mu2 + q23.y * mu3;
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                acc_del += __shfl_xor_sync(0xffffffffu, acc_del, mask);
                if constexpr (!kReuseFwdQ) acc_cq += __shfl_xor_sync(0xffffffffu, acc_cq, mask);
            }
            if (lane == 0) {
                Delta_pad[out_row] = acc_del;
                if constexpr (!kReuseFwdQ) out_cq_log2[out_row] = acc_cq * scale_log2;
                float sink_v = __bfloat162float(Sinks[b * sk_sb + hq * sk_sh + s * sk_ss]);
                float lse2 = LSE[b * lse_sb + hq * lse_sh + s * lse_ss];
                float p_sink = fast_exp2f(sink_v * kLog2E - lse2);
                float ps_del = p_sink * acc_del;
                PsinkDelta_pad[out_row] = ps_del;
                if constexpr (kComputeDSinks) {
                    dSinks_out[(b * Hq + hq) * S + s] = __float2bfloat16_rn(-ps_del);
                }
            }

            if constexpr (!kReuseFwdQ) {
                float qv0 = q01.x, qv1 = q01.y, qv2 = q23.x, qv3 = q23.y;
                fwht_128_warp(qv0, qv1, qv2, qv3, lane);
                if constexpr (kNvfp4Qk) {
                    quant_4vals_nvfp4_row(qv0, qv1, qv2, qv3, inv_aq, qd_row, sfqd_row, lane);
                } else {
                    quant_4vals_mxfp8_row(qv0, qv1, qv2, qv3, qd_row, sfqd_row, lane);
                }
            }

            float dv0 = d01.x, dv1 = d01.y, dv2 = d23.x, dv3 = d23.y;
            fwht_128_warp(dv0, dv1, dv2, dv3, lane);
            quant_4vals_nvfp4_row(dv0, dv1, dv2, dv3, inv_ado, dod_row, sfdod_row, lane);
        } else {
            reinterpret_cast<uint2*>(&tile_q[r][0])[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&tile_do[r][0])[lane] = make_uint2(0u, 0u);
            if constexpr (!kReuseFwdQ) {
                if constexpr (kNvfp4Qk) {
                    if (lane < 16) reinterpret_cast<uint32_t*>(qd_row)[lane] = 0u;
                    if (lane < 2) reinterpret_cast<uint32_t*>(sfqd_row)[lane] = 0u;
                } else {
                    reinterpret_cast<uint32_t*>(qd_row)[lane] = 0u;
                    if (lane == 0) *reinterpret_cast<uint32_t*>(sfqd_row) = 0x7F7F7F7Fu;
                }
            }
            if (lane < 16) reinterpret_cast<uint32_t*>(dod_row)[lane] = 0u;
            if (lane < 2) reinterpret_cast<uint32_t*>(sfdod_row)[lane] = 0u;
            if (lane == 0) {
                Delta_pad[out_row] = 0.0f;
                PsinkDelta_pad[out_row] = 0.0f;
                if constexpr (!kReuseFwdQ) out_cq_log2[out_row] = 0.0f;
            }
        }
    }
    __syncthreads();

    int64_t blk_idx = (b * Hq + hq) * num_k64 + kblk;
    transpose_quant_64x128_nvfp4<false>(
        tile_q, nullptr, inv_aq,
        out_qmt4 + blk_idx * (kHeadDim * 32),
        out_sf_qmt4 + blk_idx * (kHeadDim * 4),
        warp_id, lane);
    transpose_quant_64x128_nvfp4<false>(
        tile_do, nullptr, inv_ado,
        out_domt4 + blk_idx * (kHeadDim * 32),
        out_sf_domt4 + blk_idx * (kHeadDim * 4),
        warp_id, lane);
}

// ---------------------------------------------------------------------------
// Shared MMA Helpers (R@P, Q/dO reg loads, BF16 diag GEMM, NVFP4 GEMM)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void load_r_warp_regs(
    const __nv_bfloat16* R_base, int64_t r_ss, int64_t q_warp_base, int64_t S,
    int gid, int tid4,
    uint32_t& ra0, uint32_t& ra1, uint32_t& ra2, uint32_t& ra3) {
    int64_t r0 = q_warp_base + gid;
    int64_t r1 = r0 + 8;
    if (r0 < S) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(R_base + r0 * r_ss);
        ra0 = p0[tid4];
        ra2 = p0[4 + tid4];
    } else {
        ra0 = 0u; ra2 = 0u;
    }
    if (r1 < S) {
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(R_base + r1 * r_ss);
        ra1 = p1[tid4];
        ra3 = p1[4 + tid4];
    } else {
        ra1 = 0u; ra3 = 0u;
    }
}

__device__ __forceinline__ void compute_rp_bias_16x80(
    uint32_t ra0, uint32_t ra1, uint32_t ra2, uint32_t ra3,
    const __nv_bfloat16* P_t, int64_t E, int64_t d_base_warp,
    __nv_bfloat16* sBias_warp, int gid, int tid4) {
    #pragma unroll
    for (int nt = 0; nt < 10; ++nt) {
        int64_t d_col = d_base_warp + nt * 8 + gid;
        int64_t d_safe = (d_col < 0) ? 0 : ((d_col >= E) ? (E - 1) : d_col);
        const uint32_t* p_row = reinterpret_cast<const uint32_t*>(P_t + d_safe * kDRel);
        uint32_t b0 = p_row[tid4];
        uint32_t b1 = p_row[4 + tid4];
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        mma_m16n8k16_bf16(c0, c1, c2, c3, ra0, ra1, ra2, ra3, b0, b1, c0, c1, c2, c3);
        int col = nt * 8 + 2 * tid4;
        *reinterpret_cast<__nv_bfloat162*>(sBias_warp + gid * 80 + col) = __floats2bfloat162_rn(c0, c1);
        *reinterpret_cast<__nv_bfloat162*>(sBias_warp + (gid + 8) * 80 + col) = __floats2bfloat162_rn(c2, c3);
    }
    __syncwarp();
}

__device__ __forceinline__ void load_16x128_mxfp8_a_regs(
    const uint8_t* src_base, int64_t row_base, int gid, int tid4,
    uint32_t reg[4][4]) {
    const uint8_t* p0 = src_base + (row_base + gid) * kHeadDim;
    const uint8_t* p1 = src_base + (row_base + gid + 8) * kHeadDim;
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        int c0 = kb * 32 + tid4 * 4;
        int c1 = c0 + 16;
        reg[kb][0] = *reinterpret_cast<const uint32_t*>(p0 + c0);
        reg[kb][1] = *reinterpret_cast<const uint32_t*>(p1 + c0);
        reg[kb][2] = *reinterpret_cast<const uint32_t*>(p0 + c1);
        reg[kb][3] = *reinterpret_cast<const uint32_t*>(p1 + c1);
    }
}

__device__ __forceinline__ void load_16x64B_nvfp4_a_regs(
    const uint8_t* src_base, int64_t row_base, int gid, int tid4,
    uint32_t reg[2][4]) {
    const uint8_t* p0 = src_base + (row_base + gid) * kFp4RowBytes;
    const uint8_t* p1 = src_base + (row_base + gid + 8) * kFp4RowBytes;
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        int c0 = kb * 32 + tid4 * 4;
        int c1 = c0 + 16;
        reg[kb][0] = *reinterpret_cast<const uint32_t*>(p0 + c0);
        reg[kb][1] = *reinterpret_cast<const uint32_t*>(p1 + c0);
        reg[kb][2] = *reinterpret_cast<const uint32_t*>(p0 + c1);
        reg[kb][3] = *reinterpret_cast<const uint32_t*>(p1 + c1);
    }
}

// Exact BF16 diagonal [16, 128] @ [64, 128]^T -> s_acc[8][4]
__device__ __forceinline__ void gemm_bf16_diag_16x64(
    const __nv_bfloat16* A_raw_head, int64_t a_ss, int64_t a_warp_base, int64_t S,
    const uint8_t* b_diag_smem,
    int gid, int tid4, int m_id, int lane8,
    float s_acc[8][4]) {
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
    }
    int64_t r0 = a_warp_base + gid;
    int64_t r1 = r0 + 8;
    const __nv_bfloat16* p0 = (r0 < S) ? (A_raw_head + r0 * a_ss) : nullptr;
    const __nv_bfloat16* p1 = (r1 < S) ? (A_raw_head + r1 * a_ss) : nullptr;

    #pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
        int d0 = k16 * 16 + 2 * tid4;
        int d1 = d0 + 8;
        uint32_t a0 = p0 ? *reinterpret_cast<const uint32_t*>(p0 + d0) : 0u;
        uint32_t a1 = p1 ? *reinterpret_cast<const uint32_t*>(p1 + d0) : 0u;
        uint32_t a2 = p0 ? *reinterpret_cast<const uint32_t*>(p0 + d1) : 0u;
        uint32_t a3 = p1 ? *reinterpret_cast<const uint32_t*>(p1 + d1) : 0u;

        int col16 = k16 * 2 + (m_id & 1);
        #pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            int nrow = (nt + (m_id >> 1)) * 8 + lane8;
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, b_diag_smem + swiz_256_off(nrow, col16));
            mma_m16n8k16_bf16(
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                a0, a1, a2, a3, b0_0, b1_0,
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            mma_m16n8k16_bf16(
                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                a0, a1, a2, a3, b0_1, b1_1,
                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3]);
        }
    }
}

// NVFP4 1,160 TF/s [16, 128] (in regs) @ [64, 128]^T (in XOR-64 SMEM) -> s_acc[8][4]
__device__ __forceinline__ void gemm_nvfp4_reg_x_smem_16x64(
    const uint32_t a_reg[2][4], uint2 a_sf_pair,
    const uint8_t* b_smem, const uint8_t* sf_b_smem,
    int gid, int m_id, int lane8,
    float s_acc[8][4]) {
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        uint32_t sfa = (kb == 0) ? a_sf_pair.x : a_sf_pair.y;
        int col16 = kb * 2 + (m_id & 1);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, b_smem + swiz_64_off((m_id >> 1) * 8 + lane8, col16));
        #pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
            uint32_t nb0_0 = 0, nb1_0 = 0, nb0_1 = 0, nb1_1 = 0;
            if (nt + 2 < 8) {
                int nrow = (nt + 2 + (m_id >> 1)) * 8 + lane8;
                ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, b_smem + swiz_64_off(nrow, col16));
            }
            uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(sf_b_smem + (nt * 8 + gid) * kFp4NumSF + kb * 4);
            uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(sf_b_smem + ((nt + 1) * 8 + gid) * kFp4NumSF + kb * 4);
            mma_m16n8k64_nvfp4(
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3],
                b0_0, b1_0,
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                sfa, sfb0);
            mma_m16n8k64_nvfp4(
                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3],
                b0_1, b1_1,
                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                sfa, sfb1);
            b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
        }
    }
}

// Single-step K=64 NVFP4 1,160 TF/s: [16, 64] (in regs pa0..pa3, psfa) @ [128, 64]^T (XOR-32 SMEM) -> acc[16][4]
__device__ __forceinline__ void gemm_nvfp4_16x64_x_128_accum(
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3, uint32_t psfa,
    const uint8_t* b_smem, const uint8_t* sfb_smem,
    int gid, int m_id, int lane8,
    float acc[16][4]) {
    uint32_t b0_0, b1_0, b0_1, b1_1;
    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, b_smem + swiz_32_off((m_id >> 1) * 8 + lane8, m_id & 1));
    #pragma unroll
    for (int dt = 0; dt < 16; dt += 2) {
        uint32_t nb0_0 = 0, nb1_0 = 0, nb0_1 = 0, nb1_1 = 0;
        if (dt + 2 < 16) {
            int nd_row = (dt + 2 + (m_id >> 1)) * 8 + lane8;
            ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, b_smem + swiz_32_off(nd_row, m_id & 1));
        }
        uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(sfb_smem + (dt * 8 + gid) * 4);
        uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(sfb_smem + ((dt + 1) * 8 + gid) * 4);
        mma_m16n8k64_nvfp4(
            acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
            pa0, pa1, pa2, pa3, b0_0, b1_0,
            acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
            psfa, sfb0);
        mma_m16n8k64_nvfp4(
            acc[dt + 1][0], acc[dt + 1][1], acc[dt + 1][2], acc[dt + 1][3],
            pa0, pa1, pa2, pa3, b0_1, b1_1,
            acc[dt + 1][0], acc[dt + 1][1], acc[dt + 1][2], acc[dt + 1][3],
            psfa, sfb1);
        b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
    }
}

// Exact BF16 diagonal [16, 64] (scaled by diag_scale) @ [64, 128] (XOR-256 SMEM) -> acc[16][4]
__device__ __forceinline__ void gemm_bf16_diag_16x64_x_128_accum(
    const float s_acc[8][4], float diag_scale,
    const uint8_t* b_diag_smem,
    int m_id, int lane8,
    float acc[16][4]) {
    #pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
        int nt0 = k16 * 2;
        int nt1 = nt0 + 1;
        uint32_t pa0 = pack_bf16x2_u32(s_acc[nt0][0] * diag_scale, s_acc[nt0][1] * diag_scale);
        uint32_t pa1 = pack_bf16x2_u32(s_acc[nt0][2] * diag_scale, s_acc[nt0][3] * diag_scale);
        uint32_t pa2 = pack_bf16x2_u32(s_acc[nt1][0] * diag_scale, s_acc[nt1][1] * diag_scale);
        uint32_t pa3 = pack_bf16x2_u32(s_acc[nt1][2] * diag_scale, s_acc[nt1][3] * diag_scale);
        int k_row = k16 * 16 + (m_id & 1) * 8 + lane8;
        #pragma unroll
        for (int dt = 0; dt < 16; dt += 2) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, b_diag_smem + swiz_256_off(k_row, dt + (m_id >> 1)));
            mma_m16n8k16_bf16(
                acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                pa0, pa1, pa2, pa3, b0_0, b1_0,
                acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3]);
            mma_m16n8k16_bf16(
                acc[dt + 1][0], acc[dt + 1][1], acc[dt + 1][2], acc[dt + 1][3],
                pa0, pa1, pa2, pa3, b0_1, b1_1,
                acc[dt + 1][0], acc[dt + 1][1], acc[dt + 1][2], acc[dt + 1][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: 8-Warp Synchronous 3-Stage NVFP4 Forward (BM=128, BN=64)
// 256 threads (__launch_bounds__(256, 1) -> 255 regs/thread, zero spills!)
// ZERO mbarrier, ZERO bar.sync, ZERO setmaxnreg, 100% uniform __syncthreads().
// P@V runs single-step K=64 NVFP4 (1,160 TF/s)! Q@K^T runs MXFP8 (pv_bwd) or NVFP4 (all)!
// ---------------------------------------------------------------------------
template <bool kNvfp4Qk>
struct alignas(128) FwdStageNvfp4 {
    uint8_t K_d[kFwdBlockN * (kNvfp4Qk ? kFp4RowBytes : kHeadDim)];   // 4096 B or 8192 B
    uint8_t V_nt4[kHeadDim * 32];                                     // 4096 B (XOR-32)
    uint8_t SF_Kd[kFwdBlockN * (kNvfp4Qk ? kFp4NumSF : kFp8NumSF)];   // 512 B or 256 B
    uint8_t SF_Vnt4[kHeadDim * 4];                                    // 512 B
    int8_t Valid_k[kFwdBlockN];                                       // 64 B
    uint8_t _pad[64];
};

template <bool kNvfp4Qk>
struct alignas(128) FwdSmemNvfp4 {
    FwdStageNvfp4<kNvfp4Qk> stages[kFwdStages]; // 39552 B (false) / 28032 B (true)
    __nv_bfloat16 Bias_scratch[8][16 * 80];      // 20480 B
    uint8_t K_diag[kFwdBlockN * kHeadDim * 2];   // 16384 B (XOR-256)
    uint8_t V_diag[kFwdBlockN * kHeadDim * 2];   // 16384 B (XOR-256)
};  // 92800 B (false) / 81280 B (true) <= 101376 B

static_assert(sizeof(FwdSmemNvfp4<false>) <= 101376, "FwdSmemNvfp4<false> exceeds SM120 99 KB limit");
static_assert(sizeof(FwdSmemNvfp4<true>) <= 101376, "FwdSmemNvfp4<true> exceeds SM120 99 KB limit");

template <bool kNvfp4Qk, bool kWindowFitsExtent, bool kHasValid>
__global__ __launch_bounds__(256, 1) void sm120_nvfp4_warpspec_fwd_kernel(
    const uint8_t* __restrict__ Q_d,
    const uint8_t* __restrict__ SF_Qd,
    const float* __restrict__ C_Q_log2,
    const uint8_t* __restrict__ K_d,
    const uint8_t* __restrict__ SF_Kd,
    const uint8_t* __restrict__ V_nt4,
    const uint8_t* __restrict__ SF_Vnt4,
    const float* __restrict__ alpha_Q,
    const float* __restrict__ alpha_K,
    const float* __restrict__ alpha_V,
    const __nv_bfloat16* __restrict__ Q_raw, int64_t q_sb, int64_t q_sh, int64_t q_ss,
    const __nv_bfloat16* __restrict__ K_raw, int64_t k_sb, int64_t k_sh, int64_t k_ss,
    const __nv_bfloat16* __restrict__ V_raw, int64_t v_sb, int64_t v_sh, int64_t v_ss,
    const __nv_bfloat16* __restrict__ R_raw, int64_t r_sb, int64_t r_ss, int64_t r_sh,
    const __nv_bfloat16* __restrict__ P_t,
    const __nv_bfloat16* __restrict__ Sinks, int64_t sk_sb, int64_t sk_sh, int64_t sk_ss,
    const int32_t* __restrict__ FirstK, int64_t fk_sb, int64_t fk_ss,
    const int8_t* __restrict__ Valid, int64_t m_sb, int64_t m_ss,
    __nv_bfloat16* __restrict__ Out, int64_t o_sb, int64_t o_ss, int64_t o_sh,
    float* __restrict__ LSE, int64_t lse_sb, int64_t lse_sh, int64_t lse_ss,
    int64_t Hq, int64_t Hkv, int64_t gqa_groups, int64_t S, int64_t S_pad, int64_t E,
    int64_t num_m_blocks, float scale_log2, bool p_stochastic) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto* smem = reinterpret_cast<FwdSmemNvfp4<kNvfp4Qk>*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wg_id = warp_id >> 2;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int m_id = lane >> 3;
    const int lane8 = lane & 7;

    const int m_block = static_cast<int>((num_m_blocks - 1) - static_cast<int64_t>(blockIdx.x));
    const int64_t hq = blockIdx.y;
    const int64_t b = blockIdx.z;
    const int64_t hkv = hq / gqa_groups;
    const int S_i = static_cast<int>(S);
    const int E_i = static_cast<int>(E);
    const int q_start = m_block * kFwdBlockM;

    const int32_t lo_k = (q_start < S_i) ? FirstK[b * fk_sb + static_cast<int64_t>(q_start) * fk_ss] : S_i;
    const int n_block_min = static_cast<int>(lo_k) / kFwdBlockN;
    const int k_end = ((q_start + kFwdBlockM) < S_i) ? (q_start + kFwdBlockM) : S_i;
    const int n_block_max = (k_end + kFwdBlockN - 1) / kFwdBlockN;
    const int n_tiles = (n_block_max > n_block_min) ? (n_block_max - n_block_min) : 0;

    const int q_warp_base = q_start + warp_id * 16;
    const int q_sub_blk = 2 * m_block + wg_id;
    const int q_row0 = q_warp_base + gid;
    const int q_row1 = q_row0 + 8;
    const int64_t q_head_off = (b * Hq + hq) * S_pad;
    const int64_t kv_idx = b * Hkv + hkv;
    const int64_t num_k64 = S_pad / 64;
    const int64_t kv_head_rows = kv_idx * S_pad;
    const int64_t kv_head_k64 = kv_idx * num_k64;

    const bool blk0_only_diag = (q_sub_blk == 0);
    const float qk_scale_log2 = kNvfp4Qk ? (scale_log2 * alpha_Q[kv_idx] * alpha_K[kv_idx]) : scale_log2;

    uint32_t q_reg_fp8[kNvfp4Qk ? 1 : 4][4];
    uint32_t q_reg_fp4[kNvfp4Qk ? 2 : 1][4];
    uint32_t q_sf_fp8 = 0u;
    uint2 q_sf_fp4 = make_uint2(0u, 0u);
    if constexpr (kNvfp4Qk) {
        load_16x64B_nvfp4_a_regs(Q_d, q_head_off + q_warp_base, gid, tid4, q_reg_fp4);
        q_sf_fp4 = *reinterpret_cast<const uint2*>(
            SF_Qd + (q_head_off + q_warp_base + gid + 8 * (lane & 1)) * kFp4NumSF);
    } else {
        load_16x128_mxfp8_a_regs(Q_d, q_head_off + q_warp_base, gid, tid4, q_reg_fp8);
        q_sf_fp8 = *reinterpret_cast<const uint32_t*>(
            SF_Qd + (q_head_off + q_warp_base + gid + 8 * (lane & 1)) * kFp8NumSF);
    }
    const float cq0_log2 = C_Q_log2[q_head_off + q_row0];
    const float cq1_log2 = C_Q_log2[q_head_off + q_row1];

    const int32_t fk0 = (q_row0 < S_i) ? FirstK[b * fk_sb + static_cast<int64_t>(q_row0) * fk_ss] : S_i;
    const int32_t fk1 = (q_row1 < S_i) ? FirstK[b * fk_sb + static_cast<int64_t>(q_row1) * fk_ss] : S_i;

    float m0 = (q_row0 < S_i) ? (__bfloat162float(Sinks[b * sk_sb + hq * sk_sh + static_cast<int64_t>(q_row0) * sk_ss]) * kLog2E) : 0.0f;
    float m1 = (q_row1 < S_i) ? (__bfloat162float(Sinks[b * sk_sb + hq * sk_sh + static_cast<int64_t>(q_row1) * sk_ss]) * kLog2E) : 0.0f;
    float l0 = 1.0f;
    float l1 = 1.0f;

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    __nv_bfloat16* sBias_warp = smem->Bias_scratch[warp_id];
    const __nv_bfloat16* k_raw_head = K_raw + b * k_sb + hkv * k_sh;
    const __nv_bfloat16* v_raw_head = V_raw + b * v_sb + hkv * v_sh;

    auto load_stage = [&](int stage_idx, int nb) {
        auto& dst = smem->stages[stage_idx];
        const int64_t kv_row_base = kv_head_rows + static_cast<int64_t>(nb) * kFwdBlockN;
        constexpr int kRowBytes = kNvfp4Qk ? kFp4RowBytes : kHeadDim;
        constexpr int kSFBytes = kNvfp4Qk ? kFp4NumSF : kFp8NumSF;
        const uint8_t* g_k = K_d + kv_row_base * kRowBytes;
        const uint8_t* g_vnt = V_nt4 + (kv_head_k64 + static_cast<int64_t>(nb)) * (kHeadDim * 32);
        const uint8_t* g_sfk = SF_Kd + kv_row_base * kSFBytes;
        const uint8_t* g_sfvnt = SF_Vnt4 + (kv_head_k64 + static_cast<int64_t>(nb)) * (kHeadDim * 4);

        if constexpr (kNvfp4Qk) {
            int row = tid >> 2;
            int col16 = tid & 3;
            cp_async_cg_16(dst.K_d + swiz_64_off(row, col16), g_k + tid * 16);
        } else {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int vec = tid + i * 256;
                int row = vec >> 3;
                int col16 = vec & 7;
                cp_async_cg_16(dst.K_d + swiz_128_off(row, col16), g_k + vec * 16);
            }
        }
        {
            int row = tid >> 1;
            int col16 = tid & 1;
            cp_async_cg_16(dst.V_nt4 + swiz_32_off(row, col16), g_vnt + tid * 16);
        }
        constexpr int kSfKVecs = kNvfp4Qk ? 32 : 16;
        if (tid < kSfKVecs) {
            cp_async_cg_16(dst.SF_Kd + tid * 16, g_sfk + tid * 16);
        } else if (tid >= 32 && tid < 64) {
            int t = tid - 32;
            cp_async_cg_16(dst.SF_Vnt4 + t * 16, g_sfvnt + t * 16);
        }
        if constexpr (kHasValid) {
            if (tid < kFwdBlockN) {
                int64_t gk = static_cast<int64_t>(nb) * kFwdBlockN + tid;
                dst.Valid_k[tid] = (gk < S) ? Valid[b * m_sb + gk * m_ss] : static_cast<int8_t>(0);
            }
        }
    };

    auto load_diag = [&](int nb) {
        const int64_t kv_start_raw = static_cast<int64_t>(nb) * kFwdBlockN;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int vec = tid + i * 256;
            int row = vec >> 4;
            int col16 = vec & 15;
            int64_t g_row = kv_start_raw + row;
            int src_bytes = (g_row < S) ? 16 : 0;
            const __nv_bfloat16* kp = (g_row < S) ? (k_raw_head + g_row * k_ss + col16 * 8) : k_raw_head;
            const __nv_bfloat16* vp = (g_row < S) ? (v_raw_head + g_row * v_ss + col16 * 8) : v_raw_head;
            int sw = swiz_256_off(row, col16);
            cp_async_cg_16_z(smem->K_diag + sw, kp, src_bytes);
            cp_async_cg_16_z(smem->V_diag + sw, vp, src_bytes);
        }
    };

    constexpr int kPipeStages = sizeof(smem->stages) / sizeof(smem->stages[0]);
    int groups = 0;
    int loaded = 0;
    for (int p = 0; (p < kPipeStages - 1) && (p < n_tiles); ++p) {
        load_stage(p, n_block_min + p);
        cp_async_commit_group();
        ++groups;
        ++loaded;
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int nb = n_block_min + it;
        const int kv_start = nb * kFwdBlockN;
        const int cur = it % kPipeStages;
        const int nxt = (it + kPipeStages - 1) % kPipeStages;
        const bool is_cta_diag = (nb == 2 * m_block) || (nb == 2 * m_block + 1);

        if (is_cta_diag) {
            if ((it + 1 < n_tiles) && (it + 1 >= loaded)) {
                load_stage((it + 1) % kPipeStages, nb + 1);
                loaded = it + 2;
                cp_async_commit_group();
                ++groups;
            }
            load_diag(nb);
            cp_async_commit_group();
            cp_async_wait_group<0>();
            groups = 0;
        } else {
            const int next_it = it + kPipeStages - 1;
            if (next_it < n_tiles) {
                load_stage(nxt, n_block_min + next_it);
                loaded = next_it + 1;
                cp_async_commit_group();
                ++groups;
            }
            if (groups >= 3) {
                cp_async_wait_group<2>();
            } else if (groups == 2) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            if (groups > 0) --groups;
        }
        __syncthreads();

        const auto& st = smem->stages[cur];
        const bool is_my_diag = (nb == q_sub_blk);
        const bool warp_active = (nb <= q_sub_blk) && (q_warp_base < S_i);

        if (warp_active) {
            float s_acc[8][4];
            if (!is_my_diag) {
                if constexpr (kNvfp4Qk) {
                    gemm_nvfp4_reg_x_smem_16x64(
                        q_reg_fp4, q_sf_fp4, st.K_d, st.SF_Kd, gid, m_id, lane8, s_acc);
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kb = 0; kb < kFp8NumSF; ++kb) {
                        uint32_t qsf = (q_sf_fp8 >> (kb * 8)) & 0xFFu;
                        int col16 = kb * 2 + (m_id & 1);
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, st.K_d + swiz_128_off((m_id >> 1) * 8 + lane8, col16));
                        #pragma unroll
                        for (int nt = 0; nt < 8; nt += 2) {
                            uint32_t nb0_0 = 0, nb1_0 = 0, nb0_1 = 0, nb1_1 = 0;
                            if (nt + 2 < 8) {
                                int nrow = (nt + 2 + (m_id >> 1)) * 8 + lane8;
                                ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, st.K_d + swiz_128_off(nrow, col16));
                            }
                            uint32_t sfb0 = static_cast<uint32_t>(st.SF_Kd[(nt * 8 + gid) * kFp8NumSF + kb]);
                            uint32_t sfb1 = static_cast<uint32_t>(st.SF_Kd[((nt + 1) * 8 + gid) * kFp8NumSF + kb]);
                            mma_m16n8k32_mxfp8(
                                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                q_reg_fp8[kb][0], q_reg_fp8[kb][1], q_reg_fp8[kb][2], q_reg_fp8[kb][3],
                                b0_0, b1_0,
                                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                qsf, sfb0);
                            mma_m16n8k32_mxfp8(
                                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                                q_reg_fp8[kb][0], q_reg_fp8[kb][1], q_reg_fp8[kb][2], q_reg_fp8[kb][3],
                                b0_1, b1_1,
                                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                                qsf, sfb1);
                            b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                        }
                    }
                }
            } else {
                const __nv_bfloat16* q_raw_head = Q_raw + b * q_sb + hq * q_sh;
                gemm_bf16_diag_16x64(q_raw_head, q_ss, q_warp_base, S, smem->K_diag, gid, tid4, m_id, lane8, s_acc);
            }

            const bool need_bias = kWindowFitsExtent || ((q_warp_base - (kv_start + kFwdBlockN - 1)) < E_i);
            if (need_bias) {
                uint32_t ra0, ra1, ra2, ra3;
                load_r_warp_regs(R_raw + b * r_sb + hq * r_sh, r_ss, q_warp_base, S, gid, tid4, ra0, ra1, ra2, ra3);
                compute_rp_bias_16x80(ra0, ra1, ra2, ra3, P_t, E, q_warp_base - kv_start - 64, sBias_warp, gid, tid4);
            }

            const float s_mult = is_my_diag ? scale_log2 : qk_scale_log2;
            const float add0 = is_my_diag ? 0.0f : cq0_log2;
            const float add1 = is_my_diag ? 0.0f : cq1_log2;
            float row_max0 = m0;
            float row_max1 = m1;
            const bool need_mask = is_my_diag || kHasValid || (kv_start < fk1) || (kv_start + kFwdBlockN > S_i) || (q_warp_base + 16 > S_i);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int kc0_loc = nt * 8 + 2 * tid4;
                int kc1_loc = kc0_loc + 1;
                float s00 = fmaf(s_acc[nt][0], s_mult, add0);
                float s01 = fmaf(s_acc[nt][1], s_mult, add0);
                float s10 = fmaf(s_acc[nt][2], s_mult, add1);
                float s11 = fmaf(s_acc[nt][3], s_mult, add1);

                if (need_bias) {
                    int d00 = gid + 64 - kc0_loc;
                    int d01 = d00 - 1;
                    int d10 = d00 + 8;
                    int d11 = d00 + 7;
                    if constexpr (kWindowFitsExtent) {
                        s00 = fmaf(__bfloat162float(sBias_warp[gid * 80 + d00]), kLog2E, s00);
                        s01 = fmaf(__bfloat162float(sBias_warp[gid * 80 + d01]), kLog2E, s01);
                        s10 = fmaf(__bfloat162float(sBias_warp[(gid + 8) * 80 + d10]), kLog2E, s10);
                        s11 = fmaf(__bfloat162float(sBias_warp[(gid + 8) * 80 + d11]), kLog2E, s11);
                    } else {
                        int kc0 = kv_start + kc0_loc;
                        int kc1 = kc0 + 1;
                        if (q_row0 - kc0 < E_i) s00 = fmaf(__bfloat162float(sBias_warp[gid * 80 + d00]), kLog2E, s00);
                        if (q_row0 - kc1 < E_i) s01 = fmaf(__bfloat162float(sBias_warp[gid * 80 + d01]), kLog2E, s01);
                        if (q_row1 - kc0 < E_i) s10 = fmaf(__bfloat162float(sBias_warp[(gid + 8) * 80 + d10]), kLog2E, s10);
                        if (q_row1 - kc1 < E_i) s11 = fmaf(__bfloat162float(sBias_warp[(gid + 8) * 80 + d11]), kLog2E, s11);
                    }
                }

                if (need_mask) {
                    int kc0 = kv_start + kc0_loc;
                    int kc1 = kc0 + 1;
                    bool v0 = (kc0 < S_i);
                    bool v1 = (kc1 < S_i);
                    if constexpr (kHasValid) {
                        v0 = v0 && (st.Valid_k[kc0_loc] > 0);
                        v1 = v1 && (st.Valid_k[kc1_loc] > 0);
                    }
                    if (!(v0 && (kc0 <= q_row0) && (kc0 >= fk0) && (q_row0 < S_i))) s00 = -INFINITY;
                    if (!(v1 && (kc1 <= q_row0) && (kc1 >= fk0) && (q_row0 < S_i))) s01 = -INFINITY;
                    if (!(v0 && (kc0 <= q_row1) && (kc0 >= fk1) && (q_row1 < S_i))) s10 = -INFINITY;
                    if (!(v1 && (kc1 <= q_row1) && (kc1 >= fk1) && (q_row1 < S_i))) s11 = -INFINITY;
                }

                s_acc[nt][0] = s00; s_acc[nt][1] = s01; s_acc[nt][2] = s10; s_acc[nt][3] = s11;
                row_max0 = fmaxf(row_max0, fmaxf(s00, s01));
                row_max1 = fmaxf(row_max1, fmaxf(s10, s11));
            }

            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

            float alpha0 = fast_exp2f(m0 - row_max0);
            float alpha1 = fast_exp2f(m1 - row_max1);
            if (!__all_sync(0xffffffffu, (row_max0 == m0) && (row_max1 == m1))) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][0] *= alpha0;
                    o_acc[dt][1] *= alpha0;
                    o_acc[dt][2] *= alpha1;
                    o_acc[dt][3] *= alpha1;
                }
            }

            float l0_blk = 0.0f;
            float l1_blk = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = fast_exp2f(s_acc[nt][0] - row_max0);
                s_acc[nt][1] = fast_exp2f(s_acc[nt][1] - row_max0);
                s_acc[nt][2] = fast_exp2f(s_acc[nt][2] - row_max1);
                s_acc[nt][3] = fast_exp2f(s_acc[nt][3] - row_max1);
                l0_blk += s_acc[nt][0] + s_acc[nt][1];
                l1_blk += s_acc[nt][2] + s_acc[nt][3];
            }
            l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
            l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
            l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
            l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);
            l0 = l0 * alpha0 + l0_blk;
            l1 = l1 * alpha1 + l1_blk;
            m0 = row_max0;
            m1 = row_max1;

            // P @ V: single-step K=64 NVFP4 (1,160 TF/s!) off-diag, exact BF16 on diagonal!
            if (!is_my_diag) {
                uint32_t pa0, pa1, pa2, pa3, psfa;
                pack_tile16x64_to_nvfp4_a(
                    s_acc, kPBoost, lane, p_stochastic,
                    static_cast<uint32_t>(b * Hq + hq) ^ static_cast<uint32_t>(m_block * 0x9e3779b9) ^
                        static_cast<uint32_t>(nb * 0x85ebca6b) ^ static_cast<uint32_t>(q_warp_base),
                    pa0, pa1, pa2, pa3, psfa);
                gemm_nvfp4_16x64_x_128_accum(
                    pa0, pa1, pa2, pa3, psfa, st.V_nt4, st.SF_Vnt4, gid, m_id, lane8, o_acc);
            } else {
                const float diag_p_scale = blk0_only_diag ? 1.0f : (kPBoost / alpha_V[kv_idx]);
                gemm_bf16_diag_16x64_x_128_accum(s_acc, diag_p_scale, smem->V_diag, m_id, lane8, o_acc);
            }
        }

        __syncthreads();
    }

    const float epilogue_o_scale = blk0_only_diag ? 1.0f : (alpha_V[kv_idx] * kInvPBoost);
    const float inv_l0 = epilogue_o_scale / l0;
    const float inv_l1 = epilogue_o_scale / l1;
    if (q_row0 < S_i) {
        __nv_bfloat16* o_ptr0 = Out + b * o_sb + static_cast<int64_t>(q_row0) * o_ss + hq * o_sh;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            *reinterpret_cast<__nv_bfloat162*>(o_ptr0 + dt * 8 + 2 * tid4) =
                __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (tid4 == 0) {
            LSE[b * lse_sb + hq * lse_sh + static_cast<int64_t>(q_row0) * lse_ss] = m0 + fast_log2f(l0);
        }
    }
    if (q_row1 < S_i) {
        __nv_bfloat16* o_ptr1 = Out + b * o_sb + static_cast<int64_t>(q_row1) * o_ss + hq * o_sh;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            *reinterpret_cast<__nv_bfloat162*>(o_ptr1 + dt * 8 + 2 * tid4) =
                __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
        if (tid4 == 0) {
            LSE[b * lse_sb + hq * lse_sh + static_cast<int64_t>(q_row1) * lse_ss] = m1 + fast_log2f(l1);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: 8-Warp Synchronous Double-Buffered NVFP4 bwd_dkdv (BN=128, BM=64)
// 256 threads (__launch_bounds__(256, 1) -> 255 regs/thread, ZERO Split-M!)
// Each warp owns 16 K rows (K_d & V_d4 held in registers!) x ALL 64 Q rows:
//   - Single-step K=64 NVFP4 (1,160 TF/s) for dV = P^T @ dO and dK = dS^T @ Q
//   - 2-step K=64 NVFP4 (1,160 TF/s) for dP^T = V @ dO^T
//   - Exact BF16 on diagonal wave (mb == 2*n_block || mb == 2*n_block + 1)
//   - Direct BF16 store at epilogue (zero SMEM reduction, zero global atomics!)
// ---------------------------------------------------------------------------
struct alignas(128) BwdDkDvStageNvfp4 {
    // Off-diag layout inside buf[32768]:
    //   [0 .. 8192):      Q_d (8192B MXFP8 or 4096B NVFP4)
    //   [8192 .. 12288):  dO_d4 (4096B NVFP4, XOR-64)
    //   [12288 .. 16384): Q_mt4 (4096B NVFP4, XOR-32)
    //   [16384 .. 20480): dO_mt4 (4096B NVFP4, XOR-32)
    // Diag wave layout (mb == 2*n_block || mb == 2*n_block + 1) inside buf[32768]:
    //   [0 .. 16384):     Q_raw_bf16 (16384B, XOR-256)
    //   [16384 .. 32768): dO_raw_bf16 (16384B, XOR-256)
    uint8_t buf[32768];
    uint8_t SF_Qd[kDkDvBlockM * kFp4NumSF];       // 512 B (covers both MXFP8 256B and NVFP4 512B)
    uint8_t SF_dOd4[kDkDvBlockM * kFp4NumSF];     // 512 B
    uint8_t SF_Qmt4[kHeadDim * 4];                // 512 B
    uint8_t SF_dOmt4[kHeadDim * 4];               // 512 B
    float LSE[kDkDvBlockM];                       // 256 B
    float Delta[kDkDvBlockM];                     // 256 B
    float C_Q[kDkDvBlockM];                       // 256 B
    int32_t FirstK[kDkDvBlockM];                  // 256 B
    __nv_bfloat16 R[kDkDvBlockM * kDRel];         // 2048 B
};  // 37888 B

struct alignas(128) BwdDkDvSmemNvfp4 {
    __nv_bfloat16 Bias_wg[2][kDkDvBlockM * 80];   // 20480 B (WG0 K[0:64], WG1 K[64:128])
    BwdDkDvStageNvfp4 stages[kStages];            // 75776 B
};  // 96256 B <= 101376 B

static_assert(sizeof(BwdDkDvSmemNvfp4) <= 101376, "BwdDkDvSmemNvfp4 exceeds SM120 99 KB limit");

template <bool kNvfp4Qk, bool kWindowFitsExtent, bool kHasValid>
__global__ __launch_bounds__(256, 1) void sm120_nvfp4_warpspec_bwd_dkdv_kernel(
    const uint8_t* __restrict__ Q_d, const uint8_t* __restrict__ SF_Qd,
    const uint8_t* __restrict__ dO_d4, const uint8_t* __restrict__ SF_dOd4,
    const uint8_t* __restrict__ Q_mt4, const uint8_t* __restrict__ SF_Qmt4,
    const uint8_t* __restrict__ dO_mt4, const uint8_t* __restrict__ SF_dOmt4,
    const uint8_t* __restrict__ K_d, const uint8_t* __restrict__ SF_Kd,
    const uint8_t* __restrict__ V_d4, const uint8_t* __restrict__ SF_Vd4,
    const float* __restrict__ alpha_Q,
    const float* __restrict__ alpha_K,
    const float* __restrict__ alpha_V,
    const float* __restrict__ alpha_dO,
    const float* __restrict__ alpha_dS,
    const __nv_bfloat16* __restrict__ Q_raw, int64_t q_sb, int64_t q_sh, int64_t q_ss,
    const __nv_bfloat16* __restrict__ K_raw, int64_t k_sb, int64_t k_sh, int64_t k_ss,
    const __nv_bfloat16* __restrict__ V_raw, int64_t v_sb, int64_t v_sh, int64_t v_ss,
    const __nv_bfloat16* __restrict__ dO_raw, int64_t do_sb, int64_t do_ss, int64_t do_sh,
    const __nv_bfloat16* __restrict__ R_raw, int64_t r_sb, int64_t r_ss, int64_t r_sh,
    const __nv_bfloat16* __restrict__ P_t,
    const float* __restrict__ LSE, int64_t lse_sb, int64_t lse_sh, int64_t lse_ss,
    const float* __restrict__ Delta_pad,
    const float* __restrict__ C_Q_log2,
    const int32_t* __restrict__ FirstK, int64_t fk_sb, int64_t fk_ss,
    const int32_t* __restrict__ LastQ, int64_t lq_sb, int64_t lq_ss,
    const int8_t* __restrict__ Valid, int64_t m_sb, int64_t m_ss,
    __nv_bfloat16* __restrict__ dK_out, int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
    __nv_bfloat16* __restrict__ dV_out, int64_t dv_sb, int64_t dv_sh, int64_t dv_ss,
    int64_t Hq, int64_t Hkv, int64_t gqa_groups, int64_t S, int64_t S_pad, int64_t E,
    float softmax_scale, bool p_stochastic) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto* smem = reinterpret_cast<BwdDkDvSmemNvfp4*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wg_id = warp_id >> 2;
    const int warp_in_wg = warp_id & 3;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int m_id = lane >> 3;
    const int lane8 = lane & 7;

    const int n_block = static_cast<int>(blockIdx.x);
    const int64_t hkv = blockIdx.y;
    const int64_t b = blockIdx.z;
    const int S_i = static_cast<int>(S);
    const int E_i = static_cast<int>(E);
    const int k_start = n_block * kDkDvBlockN;
    const int64_t num_k64 = S_pad / 64;
    const int64_t kv_idx = b * Hkv + hkv;
    const int64_t kv_head_rows = kv_idx * S_pad;

    const int last_n = ((k_start + kDkDvBlockN - 1) < (S_i - 1)) ? (k_start + kDkDvBlockN - 1) : (S_i - 1);
    const int32_t hi_q = (k_start < S_i) ? LastQ[b * lq_sb + static_cast<int64_t>(last_n) * lq_ss] : -1;
    const int m_block_min = k_start / kDkDvBlockM;
    const int q_end = ((static_cast<int>(hi_q) + 1) < S_i) ? (static_cast<int>(hi_q) + 1) : S_i;
    const int m_block_max = (q_end + kDkDvBlockM - 1) / kDkDvBlockM;
    const int m_tiles = (m_block_max > m_block_min) ? (m_block_max - m_block_min) : 0;
    const int total_steps = static_cast<int>(gqa_groups) * m_tiles;

    const int k_wg_off = wg_id * 64;
    const int k_warp_loc = warp_id * 16;
    const int k_sub_blk = 2 * n_block + wg_id;
    const int k_warp_base = k_start + k_warp_loc;
    const int k_row0 = k_warp_base + gid;
    const int k_row1 = k_row0 + 8;

    const bool k_valid0 = (k_row0 < S_i) && (!kHasValid || (Valid[b * m_sb + static_cast<int64_t>(k_row0) * m_ss] > 0));
    const bool k_valid1 = (k_row1 < S_i) && (!kHasValid || (Valid[b * m_sb + static_cast<int64_t>(k_row1) * m_ss] > 0));

    const bool all_diag_cta = (m_tiles <= 2);
    const float scale_log2 = softmax_scale * kLog2E;
    const float qk_scale_log2 = kNvfp4Qk ? (scale_log2 * alpha_Q[kv_idx] * alpha_K[kv_idx]) : scale_log2;
    const float dp_scale = alpha_dO[kv_idx] * alpha_V[kv_idx];
    const float ds_boost = 1.0f / alpha_dS[kv_idx];

    uint32_t k_reg_fp8[kNvfp4Qk ? 1 : 4][4];
    uint32_t k_reg_fp4[kNvfp4Qk ? 2 : 1][4];
    uint32_t v_reg_fp4[2][4];
    uint32_t k_sf_fp8 = 0u;
    uint2 k_sf_fp4 = make_uint2(0u, 0u);
    const int64_t kv_sf_row = kv_head_rows + k_warp_base + gid + 8 * (lane & 1);
    if constexpr (kNvfp4Qk) {
        load_16x64B_nvfp4_a_regs(K_d, kv_head_rows + k_warp_base, gid, tid4, k_reg_fp4);
        k_sf_fp4 = *reinterpret_cast<const uint2*>(SF_Kd + kv_sf_row * kFp4NumSF);
    } else {
        load_16x128_mxfp8_a_regs(K_d, kv_head_rows + k_warp_base, gid, tid4, k_reg_fp8);
        k_sf_fp8 = *reinterpret_cast<const uint32_t*>(SF_Kd + kv_sf_row * kFp8NumSF);
    }
    load_16x64B_nvfp4_a_regs(V_d4, kv_head_rows + k_warp_base, gid, tid4, v_reg_fp4);
    const uint2 v_sf_fp4 = *reinterpret_cast<const uint2*>(SF_Vd4 + kv_sf_row * kFp4NumSF);

    float dk_acc[16][4];
    float dv_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
    }

    auto load_stage = [&](int stage_idx, int flat_step) {
        const int g = flat_step / m_tiles;
        const int m_it = flat_step - g * m_tiles;
        const int mb = m_block_min + m_it;
        const int q_start = mb * kDkDvBlockM;
        const int64_t hq = hkv * gqa_groups + g;
        BwdDkDvStageNvfp4& dst = smem->stages[stage_idx];
        const int64_t q_head_rows = (b * Hq + hq) * S_pad;
        const int64_t q_row_base = q_head_rows + q_start;
        const bool is_diag_wave = (mb == 2 * n_block) || (mb == 2 * n_block + 1);

        if (!is_diag_wave) {
            const int64_t q_head_k64 = (b * Hq + hq) * num_k64;
            constexpr int kRowBytes = kNvfp4Qk ? kFp4RowBytes : kHeadDim;
            constexpr int kSFBytes = kNvfp4Qk ? kFp4NumSF : kFp8NumSF;
            const uint8_t* g_q = Q_d + q_row_base * kRowBytes;
            const uint8_t* g_do = dO_d4 + q_row_base * kFp4RowBytes;
            const uint8_t* g_qmt = Q_mt4 + (q_head_k64 + static_cast<int64_t>(mb)) * (kHeadDim * 32);
            const uint8_t* g_domt = dO_mt4 + (q_head_k64 + static_cast<int64_t>(mb)) * (kHeadDim * 32);
            const uint8_t* g_sfq = SF_Qd + q_row_base * kSFBytes;
            const uint8_t* g_sfdo = SF_dOd4 + q_row_base * kFp4NumSF;
            const uint8_t* g_sfqmt = SF_Qmt4 + (q_head_k64 + static_cast<int64_t>(mb)) * (kHeadDim * 4);
            const uint8_t* g_sfdomt = SF_dOmt4 + (q_head_k64 + static_cast<int64_t>(mb)) * (kHeadDim * 4);

            if constexpr (kNvfp4Qk) {
                int row = tid >> 2;
                int col16 = tid & 3;
                cp_async_cg_16(dst.buf + swiz_64_off(row, col16), g_q + tid * 16);
            } else {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int vec = tid + i * 256;
                    int row = vec >> 3;
                    int col16 = vec & 7;
                    cp_async_cg_16(dst.buf + swiz_128_off(row, col16), g_q + vec * 16);
                }
            }
            {
                int r64 = tid >> 2;
                int c64 = tid & 3;
                cp_async_cg_16(dst.buf + 8192 + swiz_64_off(r64, c64), g_do + tid * 16);
                int r32 = tid >> 1;
                int c32 = tid & 1;
                int sw32 = swiz_32_off(r32, c32);
                cp_async_cg_16(dst.buf + 12288 + sw32, g_qmt + tid * 16);
                cp_async_cg_16(dst.buf + 16384 + sw32, g_domt + tid * 16);
            }
            constexpr int kSfQVecs = kNvfp4Qk ? 32 : 16;
            if (tid < kSfQVecs) {
                cp_async_cg_16(dst.SF_Qd + tid * 16, g_sfq + tid * 16);
            } else if (tid >= 32 && tid < 64) {
                int t = tid - 32;
                cp_async_cg_16(dst.SF_dOd4 + t * 16, g_sfdo + t * 16);
            } else if (tid >= 64 && tid < 96) {
                int t = tid - 64;
                cp_async_cg_16(dst.SF_Qmt4 + t * 16, g_sfqmt + t * 16);
            } else if (tid >= 96 && tid < 128) {
                int t = tid - 96;
                cp_async_cg_16(dst.SF_dOmt4 + t * 16, g_sfdomt + t * 16);
            }
        } else {
            const __nv_bfloat16* q_raw_h = Q_raw + b * q_sb + hq * q_sh;
            const __nv_bfloat16* do_raw_h = dO_raw + b * do_sb + hq * do_sh;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int vec = tid + i * 256;
                int row = vec >> 4;
                int col16 = vec & 15;
                int64_t g_row = static_cast<int64_t>(q_start) + row;
                int src_bytes = (g_row < S) ? 16 : 0;
                const __nv_bfloat16* qp = (g_row < S) ? (q_raw_h + g_row * q_ss + col16 * 8) : q_raw_h;
                const __nv_bfloat16* dop = (g_row < S) ? (do_raw_h + g_row * do_ss + col16 * 8) : do_raw_h;
                int sw = swiz_256_off(row, col16);
                cp_async_cg_16_z(dst.buf + sw, qp, src_bytes);
                cp_async_cg_16_z(dst.buf + 16384 + sw, dop, src_bytes);
            }
        }

        if (tid < kDkDvBlockM) {
            int64_t gq = static_cast<int64_t>(q_start) + tid;
            dst.LSE[tid] = (gq < S) ? LSE[b * lse_sb + hq * lse_sh + gq * lse_ss] : 0.0f;
            dst.Delta[tid] = Delta_pad[q_row_base + tid];
            dst.C_Q[tid] = C_Q_log2[q_row_base + tid];
            dst.FirstK[tid] = (gq < S) ? FirstK[b * fk_sb + gq * fk_ss] : S_i;
        }
        const bool need_bias = kWindowFitsExtent || ((q_start - (k_start + kDkDvBlockN - 1)) < E_i);
        if (need_bias && tid < 128) {
            const __nv_bfloat16* r_head = R_raw + b * r_sb + hq * r_sh;
            int r_row = tid >> 1;
            int r_half = tid & 1;
            int64_t gq = static_cast<int64_t>(q_start) + r_row;
            int src_bytes = (gq < S) ? 16 : 0;
            const __nv_bfloat16* rp = (gq < S) ? (r_head + gq * r_ss + r_half * 8) : r_head;
            cp_async_cg_16_z(dst.R + r_row * kDRel + r_half * 8, rp, src_bytes);
        }
    };

    if (total_steps > 0) {
        load_stage(0, 0);
        cp_async_commit_group();
    }

    for (int flat = 0; flat < total_steps; ++flat) {
        const int m_it = flat % m_tiles;
        const int mb = m_block_min + m_it;
        const int q_start = mb * kDkDvBlockM;
        const int cur = flat & 1;
        const int nxt = cur ^ 1;
        const bool is_diag_wave = (mb == 2 * n_block) || (mb == 2 * n_block + 1);
        const bool need_bias = kWindowFitsExtent || ((q_start - (k_start + kDkDvBlockN - 1)) < E_i);

        if (flat + 1 < total_steps) {
            load_stage(nxt, flat + 1);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const BwdDkDvStageNvfp4& st = smem->stages[cur];
        __nv_bfloat16* bias_my_wg = smem->Bias_wg[wg_id];

        // Uniform R@P bias computation across all 8 warps before any warp_active gating
        if (need_bias) {
            int q_r_base = warp_in_wg * 16;
            const uint32_t* rp0 = reinterpret_cast<const uint32_t*>(st.R + (q_r_base + gid) * kDRel);
            const uint32_t* rp1 = reinterpret_cast<const uint32_t*>(st.R + (q_r_base + gid + 8) * kDRel);
            uint32_t ra0 = rp0[tid4], ra2 = rp0[4 + tid4];
            uint32_t ra1 = rp1[tid4], ra3 = rp1[4 + tid4];
            int64_t d_base_r = static_cast<int64_t>(q_start + q_r_base - (k_start + k_wg_off) - 64);
            #pragma unroll
            for (int nt = 0; nt < 10; ++nt) {
                int64_t d_col = d_base_r + nt * 8 + gid;
                int64_t d_safe = (d_col < 0) ? 0 : ((d_col >= E) ? (E - 1) : d_col);
                const uint32_t* p_row = reinterpret_cast<const uint32_t*>(P_t + d_safe * kDRel);
                uint32_t b0 = p_row[tid4], b1 = p_row[4 + tid4];
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                mma_m16n8k16_bf16(c0, c1, c2, c3, ra0, ra1, ra2, ra3, b0, b1, c0, c1, c2, c3);
                int col = nt * 8 + 2 * tid4;
                *reinterpret_cast<__nv_bfloat162*>(bias_my_wg + (q_r_base + gid) * 80 + col) =
                    __floats2bfloat162_rn(c0, c1);
                *reinterpret_cast<__nv_bfloat162*>(bias_my_wg + (q_r_base + gid + 8) * 80 + col) =
                    __floats2bfloat162_rn(c2, c3);
            }
            __syncthreads();
        }

        const bool warp_active = (mb >= k_sub_blk) && (k_warp_base < S_i);
        if (warp_active) {
            float s_acc[8][4];
            uint32_t p_bf16[8][2];

            // 1) S^T = K @ Q^T ([16 K, 64 Q])
            if (!is_diag_wave) {
                if constexpr (kNvfp4Qk) {
                    gemm_nvfp4_reg_x_smem_16x64(
                        k_reg_fp4, k_sf_fp4, st.buf, st.SF_Qd, gid, m_id, lane8, s_acc);
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        s_acc[mt][0] = 0.0f; s_acc[mt][1] = 0.0f; s_acc[mt][2] = 0.0f; s_acc[mt][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kb = 0; kb < kFp8NumSF; ++kb) {
                        uint32_t ksf = (k_sf_fp8 >> (kb * 8)) & 0xFFu;
                        int col16 = kb * 2 + (m_id & 1);
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, st.buf + swiz_128_off((m_id >> 1) * 8 + lane8, col16));
                        #pragma unroll
                        for (int mt = 0; mt < 8; mt += 2) {
                            uint32_t nb0_0 = 0, nb1_0 = 0, nb0_1 = 0, nb1_1 = 0;
                            if (mt + 2 < 8) {
                                ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, st.buf + swiz_128_off((mt + 2 + (m_id >> 1)) * 8 + lane8, col16));
                            }
                            uint32_t sfb0 = static_cast<uint32_t>(st.SF_Qd[(mt * 8 + gid) * kFp8NumSF + kb]);
                            uint32_t sfb1 = static_cast<uint32_t>(st.SF_Qd[((mt + 1) * 8 + gid) * kFp8NumSF + kb]);
                            mma_m16n8k32_mxfp8(
                                s_acc[mt][0], s_acc[mt][1], s_acc[mt][2], s_acc[mt][3],
                                k_reg_fp8[kb][0], k_reg_fp8[kb][1], k_reg_fp8[kb][2], k_reg_fp8[kb][3],
                                b0_0, b1_0,
                                s_acc[mt][0], s_acc[mt][1], s_acc[mt][2], s_acc[mt][3],
                                ksf, sfb0);
                            mma_m16n8k32_mxfp8(
                                s_acc[mt + 1][0], s_acc[mt + 1][1], s_acc[mt + 1][2], s_acc[mt + 1][3],
                                k_reg_fp8[kb][0], k_reg_fp8[kb][1], k_reg_fp8[kb][2], k_reg_fp8[kb][3],
                                b0_1, b1_1,
                                s_acc[mt + 1][0], s_acc[mt + 1][1], s_acc[mt + 1][2], s_acc[mt + 1][3],
                                ksf, sfb1);
                            b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                        }
                    }
                }
            } else {
                const __nv_bfloat16* k_raw_head = K_raw + b * k_sb + hkv * k_sh;
                gemm_bf16_diag_16x64(k_raw_head, k_ss, k_warp_base, S, st.buf, gid, tid4, m_id, lane8, s_acc);
            }

            // 2) Apply scale, C_Q, Bias_wg, mask, and exp2 -> P^T
            const float s_mult = is_diag_wave ? scale_log2 : qk_scale_log2;
            const int k_wg_r0 = warp_in_wg * 16 + gid;
            const int k_wg_r1 = k_wg_r0 + 8;
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                int q_loc0 = mt * 8 + 2 * tid4;
                int q_loc1 = q_loc0 + 1;
                int gq0 = q_start + q_loc0;
                int gq1 = q_start + q_loc1;

                float lse0 = st.LSE[q_loc0];
                float lse1 = st.LSE[q_loc1];
                float cq0 = is_diag_wave ? 0.0f : st.C_Q[q_loc0];
                float cq1 = is_diag_wave ? 0.0f : st.C_Q[q_loc1];
                int32_t fk0 = st.FirstK[q_loc0];
                int32_t fk1 = st.FirstK[q_loc1];

                float s00 = fmaf(s_acc[mt][0], s_mult, cq0);
                float s01 = fmaf(s_acc[mt][1], s_mult, cq1);
                float s10 = fmaf(s_acc[mt][2], s_mult, cq0);
                float s11 = fmaf(s_acc[mt][3], s_mult, cq1);

                if (need_bias) {
                    int sub0 = (q_loc0 & 15) + 64;
                    int sub1 = (q_loc1 & 15) + 64;
                    if constexpr (kWindowFitsExtent) {
                        s00 = fmaf(__bfloat162float(bias_my_wg[q_loc0 * 80 + (sub0 - k_wg_r0)]), kLog2E, s00);
                        s01 = fmaf(__bfloat162float(bias_my_wg[q_loc1 * 80 + (sub1 - k_wg_r0)]), kLog2E, s01);
                        s10 = fmaf(__bfloat162float(bias_my_wg[q_loc0 * 80 + (sub0 - k_wg_r1)]), kLog2E, s10);
                        s11 = fmaf(__bfloat162float(bias_my_wg[q_loc1 * 80 + (sub1 - k_wg_r1)]), kLog2E, s11);
                    } else {
                        if (gq0 - k_row0 < E_i) s00 = fmaf(__bfloat162float(bias_my_wg[q_loc0 * 80 + (sub0 - k_wg_r0)]), kLog2E, s00);
                        if (gq1 - k_row0 < E_i) s01 = fmaf(__bfloat162float(bias_my_wg[q_loc1 * 80 + (sub1 - k_wg_r0)]), kLog2E, s01);
                        if (gq0 - k_row1 < E_i) s10 = fmaf(__bfloat162float(bias_my_wg[q_loc0 * 80 + (sub0 - k_wg_r1)]), kLog2E, s10);
                        if (gq1 - k_row1 < E_i) s11 = fmaf(__bfloat162float(bias_my_wg[q_loc1 * 80 + (sub1 - k_wg_r1)]), kLog2E, s11);
                    }
                }

                const bool need_mask = is_diag_wave || kHasValid || (q_start + kDkDvBlockM > S_i) ||
                    (k_warp_base + 16 > S_i) || (k_row0 < fk0) || (k_row0 < fk1) || (k_row1 < fk0) || (k_row1 < fk1);
                float p00, p01, p10, p11;
                if (need_mask) {
                    bool ok00 = k_valid0 && (gq0 < S_i) && (k_row0 <= gq0) && (k_row0 >= fk0);
                    bool ok01 = k_valid0 && (gq1 < S_i) && (k_row0 <= gq1) && (k_row0 >= fk1);
                    bool ok10 = k_valid1 && (gq0 < S_i) && (k_row1 <= gq0) && (k_row1 >= fk0);
                    bool ok11 = k_valid1 && (gq1 < S_i) && (k_row1 <= gq1) && (k_row1 >= fk1);
                    p00 = ok00 ? fast_exp2f(s00 - lse0) : 0.0f;
                    p01 = ok01 ? fast_exp2f(s01 - lse1) : 0.0f;
                    p10 = ok10 ? fast_exp2f(s10 - lse0) : 0.0f;
                    p11 = ok11 ? fast_exp2f(s11 - lse1) : 0.0f;
                } else {
                    p00 = fast_exp2f(s00 - lse0);
                    p01 = fast_exp2f(s01 - lse1);
                    p10 = fast_exp2f(s10 - lse0);
                    p11 = fast_exp2f(s11 - lse1);
                }

                s_acc[mt][0] = p00; s_acc[mt][1] = p01; s_acc[mt][2] = p10; s_acc[mt][3] = p11;
                p_bf16[mt][0] = pack_bf16x2_u32(p00, p01);
                p_bf16[mt][1] = pack_bf16x2_u32(p10, p11);
            }

            // 3) dV += P^T @ dO: single-step K=64 NVFP4 (1,160 TF/s!) off-diag, exact BF16 on diag wave!
            if (!is_diag_wave) {
                uint32_t pa0, pa1, pa2, pa3, psfa;
                pack_tile16x64_to_nvfp4_a(
                    s_acc, kPBoost, lane, p_stochastic,
                    static_cast<uint32_t>(b * Hkv + hkv) ^ static_cast<uint32_t>(n_block * 0x9e3779b9) ^
                        static_cast<uint32_t>(mb * 0x85ebca6b) ^ static_cast<uint32_t>(k_warp_base),
                    pa0, pa1, pa2, pa3, psfa);
                gemm_nvfp4_16x64_x_128_accum(
                    pa0, pa1, pa2, pa3, psfa, st.buf + 16384, st.SF_dOmt4, gid, m_id, lane8, dv_acc);
            } else {
                const float diag_dv_scale = all_diag_cta ? 1.0f : (kPBoost / alpha_dO[kv_idx]);
                gemm_bf16_diag_16x64_x_128_accum(s_acc, diag_dv_scale, st.buf + 16384, m_id, lane8, dv_acc);
            }

            // 4) dP^T = V @ dO^T ([16 K, 64 Q]) in NVFP4 (1,160 TF/s!) off-diag, exact BF16 on diag wave!
            if (!is_diag_wave) {
                gemm_nvfp4_reg_x_smem_16x64(
                    v_reg_fp4, v_sf_fp4, st.buf + 8192, st.SF_dOd4, gid, m_id, lane8, s_acc);
            } else {
                const __nv_bfloat16* v_raw_head = V_raw + b * v_sb + hkv * v_sh;
                gemm_bf16_diag_16x64(v_raw_head, v_ss, k_warp_base, S, st.buf + 16384, gid, tid4, m_id, lane8, s_acc);
            }

            // 5) dS^T = P^T * (dP^T - Delta)
            const float dp_mult = is_diag_wave ? 1.0f : dp_scale;
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                int q_loc0 = mt * 8 + 2 * tid4;
                int q_loc1 = q_loc0 + 1;
                float d0 = st.Delta[q_loc0];
                float d1 = st.Delta[q_loc1];
                float2 p0 = unpack_bf16x2_u32(p_bf16[mt][0]);
                float2 p1 = unpack_bf16x2_u32(p_bf16[mt][1]);
                s_acc[mt][0] = (p0.x != 0.0f) ? (p0.x * fmaf(s_acc[mt][0], dp_mult, -d0)) : 0.0f;
                s_acc[mt][1] = (p0.y != 0.0f) ? (p0.y * fmaf(s_acc[mt][1], dp_mult, -d1)) : 0.0f;
                s_acc[mt][2] = (p1.x != 0.0f) ? (p1.x * fmaf(s_acc[mt][2], dp_mult, -d0)) : 0.0f;
                s_acc[mt][3] = (p1.y != 0.0f) ? (p1.y * fmaf(s_acc[mt][3], dp_mult, -d1)) : 0.0f;
            }

            // 6) dK += dS^T @ Q: single-step K=64 NVFP4 (1,160 TF/s!) off-diag, exact BF16 on diag wave!
            if (!is_diag_wave) {
                uint32_t dsa0, dsa1, dsa2, dsa3, dssfa;
                pack_tile16x64_to_nvfp4_a(s_acc, ds_boost, lane, false, 0u, dsa0, dsa1, dsa2, dsa3, dssfa);
                gemm_nvfp4_16x64_x_128_accum(
                    dsa0, dsa1, dsa2, dsa3, dssfa, st.buf + 12288, st.SF_Qmt4, gid, m_id, lane8, dk_acc);
            } else {
                const float diag_dk_scale = all_diag_cta ? 1.0f : (1.0f / (alpha_dS[kv_idx] * alpha_Q[kv_idx]));
                gemm_bf16_diag_16x64_x_128_accum(s_acc, diag_dk_scale, st.buf, m_id, lane8, dk_acc);
            }
        }

        __syncthreads();
    }

    // Direct epilogue store (zero Split-M SMEM reduction, zero global atomics!)
    const float epilogue_dv_scale = all_diag_cta ? 1.0f : (alpha_dO[kv_idx] * kInvPBoost);
    const float epilogue_dk_scale = all_diag_cta ? softmax_scale : (softmax_scale * alpha_dS[kv_idx] * alpha_Q[kv_idx]);
    if (k_row0 < S_i) {
        __nv_bfloat16* dkp0 = dK_out + b * dk_sb + hkv * dk_sh + static_cast<int64_t>(k_row0) * dk_ss;
        __nv_bfloat16* dvp0 = dV_out + b * dv_sb + hkv * dv_sh + static_cast<int64_t>(k_row0) * dv_ss;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c0 = dt * 8 + 2 * tid4;
            *reinterpret_cast<__nv_bfloat162*>(dkp0 + c0) =
                __floats2bfloat162_rn(dk_acc[dt][0] * epilogue_dk_scale, dk_acc[dt][1] * epilogue_dk_scale);
            *reinterpret_cast<__nv_bfloat162*>(dvp0 + c0) =
                __floats2bfloat162_rn(dv_acc[dt][0] * epilogue_dv_scale, dv_acc[dt][1] * epilogue_dv_scale);
        }
    }
    if (k_row1 < S_i) {
        __nv_bfloat16* dkp1 = dK_out + b * dk_sb + hkv * dk_sh + static_cast<int64_t>(k_row1) * dk_ss;
        __nv_bfloat16* dvp1 = dV_out + b * dv_sb + hkv * dv_sh + static_cast<int64_t>(k_row1) * dv_ss;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c0 = dt * 8 + 2 * tid4;
            *reinterpret_cast<__nv_bfloat162*>(dkp1 + c0) =
                __floats2bfloat162_rn(dk_acc[dt][2] * epilogue_dk_scale, dk_acc[dt][3] * epilogue_dk_scale);
            *reinterpret_cast<__nv_bfloat162*>(dvp1 + c0) =
                __floats2bfloat162_rn(dv_acc[dt][2] * epilogue_dv_scale, dv_acc[dt][3] * epilogue_dv_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: 8-Warp Synchronous 2/3-Stage NVFP4 bwd_dq + dR (BM=128, BN=64)
// 256 threads (__launch_bounds__(256, 1) -> 255 regs/thread, zero spills!)
// Exact BF16 K_diag & V_diag (0.000000 future-K & future-V leak for EVERY cut!),
// Exact Zero-Noise-Amplification Centered dQ Identity, single-step K=64 NVFP4 dQ!
// ---------------------------------------------------------------------------
template <bool kNvfp4Qk>
struct alignas(128) BwdDqStageNvfp4 {
    uint8_t K_d[kFwdBlockN * (kNvfp4Qk ? kFp4RowBytes : kHeadDim)];   // 4096 B or 8192 B
    uint8_t V_d4[kFwdBlockN * kFp4RowBytes];                          // 4096 B (XOR-64)
    uint8_t K_nt4[kHeadDim * 32];                                     // 4096 B (XOR-32)
    uint8_t SF_Kd[kFwdBlockN * (kNvfp4Qk ? kFp4NumSF : kFp8NumSF)];   // 512 B or 256 B
    uint8_t SF_Vd4[kFwdBlockN * kFp4NumSF];                           // 512 B
    uint8_t SF_Knt4[kHeadDim * 4];                                    // 512 B
    int8_t Valid_k[kFwdBlockN];                                       // 64 B
    uint8_t _pad[64];
};

template <bool kNvfp4Qk>
struct alignas(128) BwdDqSmemNvfp4 {
    BwdDqStageNvfp4<kNvfp4Qk> stages[kNvfp4Qk ? 3 : 2];  // 35584 B (false) / 41856 B (true)
    __nv_bfloat16 Bias_scratch[8][16 * 80];      // 20480 B (R@P bias AND dS scatter for dR!)
    uint8_t K_diag[kFwdBlockN * kHeadDim * 2];   // 16384 B (XOR-256)
    uint8_t V_diag[kFwdBlockN * kHeadDim * 2];   // 16384 B (XOR-256)
};  // 88832 B (false) / 95104 B (true) <= 101376 B

static_assert(sizeof(BwdDqSmemNvfp4<false>) <= 101376, "BwdDqSmemNvfp4<false> exceeds SM120 99 KB limit");
static_assert(sizeof(BwdDqSmemNvfp4<true>) <= 101376, "BwdDqSmemNvfp4<true> exceeds SM120 99 KB limit");

template <bool kNvfp4Qk, bool kWindowFitsExtent, bool kHasValid, bool kComputeDq, bool kComputeDr>
__global__ __launch_bounds__(256, 1) void sm120_nvfp4_warpspec_bwd_dq_kernel(
    const uint8_t* __restrict__ Q_d, const uint8_t* __restrict__ SF_Qd,
    const float* __restrict__ C_Q_log2,
    const uint8_t* __restrict__ dO_d4, const uint8_t* __restrict__ SF_dOd4,
    const uint8_t* __restrict__ K_d, const uint8_t* __restrict__ SF_Kd,
    const uint8_t* __restrict__ V_d4, const uint8_t* __restrict__ SF_Vd4,
    const uint8_t* __restrict__ K_nt4, const uint8_t* __restrict__ SF_Knt4,
    const float* __restrict__ mu_K,
    const float* __restrict__ alpha_Q,
    const float* __restrict__ alpha_K,
    const float* __restrict__ alpha_V,
    const float* __restrict__ alpha_dO,
    const float* __restrict__ alpha_dS,
    const __nv_bfloat16* __restrict__ Q_raw, int64_t q_sb, int64_t q_sh, int64_t q_ss,
    const __nv_bfloat16* __restrict__ K_raw, int64_t k_sb, int64_t k_sh, int64_t k_ss,
    const __nv_bfloat16* __restrict__ V_raw, int64_t v_sb, int64_t v_sh, int64_t v_ss,
    const __nv_bfloat16* __restrict__ dO_raw, int64_t do_sb, int64_t do_ss, int64_t do_sh,
    const __nv_bfloat16* __restrict__ R_raw, int64_t r_sb, int64_t r_ss, int64_t r_sh,
    const __nv_bfloat16* __restrict__ P_t,
    const float* __restrict__ LSE, int64_t lse_sb, int64_t lse_sh, int64_t lse_ss,
    const float* __restrict__ Delta_pad,
    const float* __restrict__ PsinkDelta_pad,
    const int32_t* __restrict__ FirstK, int64_t fk_sb, int64_t fk_ss,
    const int8_t* __restrict__ Valid, int64_t m_sb, int64_t m_ss,
    __nv_bfloat16* __restrict__ dQ_out, int64_t dq_sb, int64_t dq_sh, int64_t dq_ss,
    __nv_bfloat16* __restrict__ dR_out, int64_t dr_sb, int64_t dr_ss, int64_t dr_sh,
    int64_t Hq, int64_t Hkv, int64_t gqa_groups, int64_t S, int64_t S_pad, int64_t E,
    int64_t num_m_blocks, float softmax_scale) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto* smem = reinterpret_cast<BwdDqSmemNvfp4<kNvfp4Qk>*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wg_id = warp_id >> 2;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int m_id = lane >> 3;
    const int lane8 = lane & 7;

    const int m_block = static_cast<int>((num_m_blocks - 1) - static_cast<int64_t>(blockIdx.x));
    const int64_t hq = blockIdx.y;
    const int64_t b = blockIdx.z;
    const int64_t hkv = hq / gqa_groups;
    const int S_i = static_cast<int>(S);
    const int E_i = static_cast<int>(E);
    const int q_start = m_block * kFwdBlockM;

    const int32_t lo_k = (q_start < S_i) ? FirstK[b * fk_sb + static_cast<int64_t>(q_start) * fk_ss] : S_i;
    const int n_block_min = static_cast<int>(lo_k) / kFwdBlockN;
    const int k_end = ((q_start + kFwdBlockM) < S_i) ? (q_start + kFwdBlockM) : S_i;
    const int n_block_max = (k_end + kFwdBlockN - 1) / kFwdBlockN;
    const int n_tiles = (n_block_max > n_block_min) ? (n_block_max - n_block_min) : 0;

    const int q_warp_base = q_start + warp_id * 16;
    const int q_sub_blk = 2 * m_block + wg_id;
    const int q_row0 = q_warp_base + gid;
    const int q_row1 = q_row0 + 8;
    const int64_t q_head_off = (b * Hq + hq) * S_pad;
    const int64_t kv_idx = b * Hkv + hkv;
    const int64_t num_k64 = S_pad / 64;
    const int64_t kv_head_rows = kv_idx * S_pad;
    const int64_t kv_head_k64 = kv_idx * num_k64;

    const bool blk0_only_diag = (q_sub_blk == 0);
    const float scale_log2 = softmax_scale * kLog2E;
    const float qk_scale_log2 = kNvfp4Qk ? (scale_log2 * alpha_Q[kv_idx] * alpha_K[kv_idx]) : scale_log2;
    const float dp_scale = alpha_dO[kv_idx] * alpha_V[kv_idx];
    const float ds_boost = 1.0f / alpha_dS[kv_idx];

    uint32_t q_reg_fp8[kNvfp4Qk ? 1 : 4][4];
    uint32_t q_reg_fp4[kNvfp4Qk ? 2 : 1][4];
    uint32_t do_reg_fp4[2][4];
    uint32_t q_sf_fp8 = 0u;
    uint2 q_sf_fp4 = make_uint2(0u, 0u);
    const int64_t sf_q_row = q_head_off + q_warp_base + gid + 8 * (lane & 1);
    if constexpr (kNvfp4Qk) {
        load_16x64B_nvfp4_a_regs(Q_d, q_head_off + q_warp_base, gid, tid4, q_reg_fp4);
        q_sf_fp4 = *reinterpret_cast<const uint2*>(SF_Qd + sf_q_row * kFp4NumSF);
    } else {
        load_16x128_mxfp8_a_regs(Q_d, q_head_off + q_warp_base, gid, tid4, q_reg_fp8);
        q_sf_fp8 = *reinterpret_cast<const uint32_t*>(SF_Qd + sf_q_row * kFp8NumSF);
    }
    load_16x64B_nvfp4_a_regs(dO_d4, q_head_off + q_warp_base, gid, tid4, do_reg_fp4);
    const uint2 do_sf_fp4 = *reinterpret_cast<const uint2*>(SF_dOd4 + sf_q_row * kFp4NumSF);

    const float cq0_log2 = C_Q_log2[q_head_off + q_row0];
    const float cq1_log2 = C_Q_log2[q_head_off + q_row1];
    const float lse0 = (q_row0 < S_i) ? LSE[b * lse_sb + hq * lse_sh + static_cast<int64_t>(q_row0) * lse_ss] : 0.0f;
    const float lse1 = (q_row1 < S_i) ? LSE[b * lse_sb + hq * lse_sh + static_cast<int64_t>(q_row1) * lse_ss] : 0.0f;
    const float delta0 = Delta_pad[q_head_off + q_row0];
    const float delta1 = Delta_pad[q_head_off + q_row1];
    const int32_t fk0 = (q_row0 < S_i) ? FirstK[b * fk_sb + static_cast<int64_t>(q_row0) * fk_ss] : S_i;
    const int32_t fk1 = (q_row1 < S_i) ? FirstK[b * fk_sb + static_cast<int64_t>(q_row1) * fk_ss] : S_i;

    float dq_acc[16][4];
    if constexpr (kComputeDq) {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
        }
    }
    float sum_ds_diag0 = 0.0f;
    float sum_ds_diag1 = 0.0f;
    float dr_acc[2][4];
    if constexpr (kComputeDr) {
        dr_acc[0][0] = 0.0f; dr_acc[0][1] = 0.0f; dr_acc[0][2] = 0.0f; dr_acc[0][3] = 0.0f;
        dr_acc[1][0] = 0.0f; dr_acc[1][1] = 0.0f; dr_acc[1][2] = 0.0f; dr_acc[1][3] = 0.0f;
    }

    __nv_bfloat16* sBias_warp = smem->Bias_scratch[warp_id];
    const __nv_bfloat16* k_raw_head = K_raw + b * k_sb + hkv * k_sh;
    const __nv_bfloat16* v_raw_head = V_raw + b * v_sb + hkv * v_sh;

    auto load_stage = [&](int stage_idx, int nb) {
        auto& dst = smem->stages[stage_idx];
        const int64_t kv_row_base = kv_head_rows + static_cast<int64_t>(nb) * kFwdBlockN;
        constexpr int kRowBytes = kNvfp4Qk ? kFp4RowBytes : kHeadDim;
        constexpr int kSFBytes = kNvfp4Qk ? kFp4NumSF : kFp8NumSF;
        const uint8_t* g_k = K_d + kv_row_base * kRowBytes;
        const uint8_t* g_v = V_d4 + kv_row_base * kFp4RowBytes;
        const uint8_t* g_knt = K_nt4 + (kv_head_k64 + static_cast<int64_t>(nb)) * (kHeadDim * 32);
        const uint8_t* g_sfk = SF_Kd + kv_row_base * kSFBytes;
        const uint8_t* g_sfv = SF_Vd4 + kv_row_base * kFp4NumSF;
        const uint8_t* g_sfknt = SF_Knt4 + (kv_head_k64 + static_cast<int64_t>(nb)) * (kHeadDim * 4);

        if constexpr (kNvfp4Qk) {
            int row = tid >> 2;
            int col16 = tid & 3;
            cp_async_cg_16(dst.K_d + swiz_64_off(row, col16), g_k + tid * 16);
        } else {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int vec = tid + i * 256;
                int row = vec >> 3;
                int col16 = vec & 7;
                cp_async_cg_16(dst.K_d + swiz_128_off(row, col16), g_k + vec * 16);
            }
        }
        {
            int row64 = tid >> 2;
            int col64 = tid & 3;
            cp_async_cg_16(dst.V_d4 + swiz_64_off(row64, col64), g_v + tid * 16);
            if constexpr (kComputeDq) {
                int row32 = tid >> 1;
                int col32 = tid & 1;
                cp_async_cg_16(dst.K_nt4 + swiz_32_off(row32, col32), g_knt + tid * 16);
            }
        }
        constexpr int kSfKVecs = kNvfp4Qk ? 32 : 16;
        if (tid < kSfKVecs) {
            cp_async_cg_16(dst.SF_Kd + tid * 16, g_sfk + tid * 16);
        } else if (tid >= 32 && tid < 64) {
            int t = tid - 32;
            cp_async_cg_16(dst.SF_Vd4 + t * 16, g_sfv + t * 16);
        } else if (tid >= 64 && tid < 96) {
            int t = tid - 64;
            cp_async_cg_16(dst.SF_Knt4 + t * 16, g_sfknt + t * 16);
        }
        if constexpr (kHasValid) {
            if (tid < kFwdBlockN) {
                int64_t gk = static_cast<int64_t>(nb) * kFwdBlockN + tid;
                dst.Valid_k[tid] = (gk < S) ? Valid[b * m_sb + gk * m_ss] : static_cast<int8_t>(0);
            }
        }
    };

    auto load_diag = [&](int nb) {
        const int64_t kv_start_raw = static_cast<int64_t>(nb) * kFwdBlockN;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int vec = tid + i * 256;
            int row = vec >> 4;
            int col16 = vec & 15;
            int64_t g_row = kv_start_raw + row;
            int src_bytes = (g_row < S) ? 16 : 0;
            const __nv_bfloat16* kp = (g_row < S) ? (k_raw_head + g_row * k_ss + col16 * 8) : k_raw_head;
            const __nv_bfloat16* vp = (g_row < S) ? (v_raw_head + g_row * v_ss + col16 * 8) : v_raw_head;
            int sw = swiz_256_off(row, col16);
            cp_async_cg_16_z(smem->K_diag + sw, kp, src_bytes);
            cp_async_cg_16_z(smem->V_diag + sw, vp, src_bytes);
        }
    };

    constexpr int kPipeStages = sizeof(smem->stages) / sizeof(smem->stages[0]);
    int groups = 0;
    int loaded = 0;
    for (int p = 0; (p < kPipeStages - 1) && (p < n_tiles); ++p) {
        load_stage(p, n_block_min + p);
        cp_async_commit_group();
        ++groups;
        ++loaded;
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int nb = n_block_min + it;
        const int kv_start = nb * kFwdBlockN;
        const int cur = it % kPipeStages;
        const int nxt = (it + kPipeStages - 1) % kPipeStages;
        const bool is_cta_diag = (nb == 2 * m_block) || (nb == 2 * m_block + 1);

        if (is_cta_diag) {
            if ((it + 1 < n_tiles) && (it + 1 >= loaded)) {
                load_stage((it + 1) % kPipeStages, nb + 1);
                loaded = it + 2;
                cp_async_commit_group();
                ++groups;
            }
            load_diag(nb);
            cp_async_commit_group();
            cp_async_wait_group<0>();
            groups = 0;
        } else {
            const int next_it = it + kPipeStages - 1;
            if (next_it < n_tiles) {
                load_stage(nxt, n_block_min + next_it);
                loaded = next_it + 1;
                cp_async_commit_group();
                ++groups;
            }
            if (groups >= 3) {
                cp_async_wait_group<2>();
            } else if (groups == 2) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            if (groups > 0) --groups;
        }
        __syncthreads();

        const auto& st = smem->stages[cur];
        const bool is_my_diag = (nb == q_sub_blk);
        const bool warp_active = (nb <= q_sub_blk) && (q_warp_base < S_i);

        if (warp_active) {
            float s_acc[8][4];
            uint32_t p_bf16[8][2];

            if (!is_my_diag) {
                if constexpr (kNvfp4Qk) {
                    gemm_nvfp4_reg_x_smem_16x64(
                        q_reg_fp4, q_sf_fp4, st.K_d, st.SF_Kd, gid, m_id, lane8, s_acc);
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kb = 0; kb < kFp8NumSF; ++kb) {
                        uint32_t qsf = (q_sf_fp8 >> (kb * 8)) & 0xFFu;
                        int col16 = kb * 2 + (m_id & 1);
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, st.K_d + swiz_128_off((m_id >> 1) * 8 + lane8, col16));
                        #pragma unroll
                        for (int nt = 0; nt < 8; nt += 2) {
                            uint32_t nb0_0 = 0, nb1_0 = 0, nb0_1 = 0, nb1_1 = 0;
                            if (nt + 2 < 8) {
                                int nrow = (nt + 2 + (m_id >> 1)) * 8 + lane8;
                                ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, st.K_d + swiz_128_off(nrow, col16));
                            }
                            uint32_t sfb0 = static_cast<uint32_t>(st.SF_Kd[(nt * 8 + gid) * kFp8NumSF + kb]);
                            uint32_t sfb1 = static_cast<uint32_t>(st.SF_Kd[((nt + 1) * 8 + gid) * kFp8NumSF + kb]);
                            mma_m16n8k32_mxfp8(
                                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                q_reg_fp8[kb][0], q_reg_fp8[kb][1], q_reg_fp8[kb][2], q_reg_fp8[kb][3],
                                b0_0, b1_0,
                                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                qsf, sfb0);
                            mma_m16n8k32_mxfp8(
                                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                                q_reg_fp8[kb][0], q_reg_fp8[kb][1], q_reg_fp8[kb][2], q_reg_fp8[kb][3],
                                b0_1, b1_1,
                                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                                qsf, sfb1);
                            b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                        }
                    }
                }
            } else {
                const __nv_bfloat16* q_raw_head = Q_raw + b * q_sb + hq * q_sh;
                gemm_bf16_diag_16x64(q_raw_head, q_ss, q_warp_base, S, smem->K_diag, gid, tid4, m_id, lane8, s_acc);
            }

            const bool need_bias = kWindowFitsExtent || ((q_warp_base - (kv_start + kFwdBlockN - 1)) < E_i);
            if (need_bias) {
                uint32_t ra0, ra1, ra2, ra3;
                load_r_warp_regs(R_raw + b * r_sb + hq * r_sh, r_ss, q_warp_base, S, gid, tid4, ra0, ra1, ra2, ra3);
                compute_rp_bias_16x80(ra0, ra1, ra2, ra3, P_t, E, q_warp_base - kv_start - 64, sBias_warp, gid, tid4);
            }

            const float s_mult = is_my_diag ? scale_log2 : qk_scale_log2;
            const float add0 = is_my_diag ? 0.0f : cq0_log2;
            const float add1 = is_my_diag ? 0.0f : cq1_log2;
            const bool need_mask = is_my_diag || kHasValid || (kv_start < fk0) || (kv_start < fk1) ||
                (kv_start + kFwdBlockN > S_i) || (q_warp_base + 16 > S_i);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int kc0_loc = nt * 8 + 2 * tid4;
                int kc1_loc = kc0_loc + 1;
                int kc0 = kv_start + kc0_loc;
                int kc1 = kc0 + 1;

                float s00 = fmaf(s_acc[nt][0], s_mult, add0);
                float s01 = fmaf(s_acc[nt][1], s_mult, add0);
                float s10 = fmaf(s_acc[nt][2], s_mult, add1);
                float s11 = fmaf(s_acc[nt][3], s_mult, add1);

                if (need_bias) {
                    int d00 = gid + 64 - kc0_loc;
                    int d01 = d00 - 1;
                    int d10 = d00 + 8;
                    int d11 = d00 + 7;
                    if constexpr (kWindowFitsExtent) {
                        s00 = fmaf(__bfloat162float(sBias_warp[gid * 80 + d00]), kLog2E, s00);
                        s01 = fmaf(__bfloat162float(sBias_warp[gid * 80 + d01]), kLog2E, s01);
                        s10 = fmaf(__bfloat162float(sBias_warp[(gid + 8) * 80 + d10]), kLog2E, s10);
                        s11 = fmaf(__bfloat162float(sBias_warp[(gid + 8) * 80 + d11]), kLog2E, s11);
                    } else {
                        if (q_row0 - kc0 < E_i) s00 = fmaf(__bfloat162float(sBias_warp[gid * 80 + d00]), kLog2E, s00);
                        if (q_row0 - kc1 < E_i) s01 = fmaf(__bfloat162float(sBias_warp[gid * 80 + d01]), kLog2E, s01);
                        if (q_row1 - kc0 < E_i) s10 = fmaf(__bfloat162float(sBias_warp[(gid + 8) * 80 + d10]), kLog2E, s10);
                        if (q_row1 - kc1 < E_i) s11 = fmaf(__bfloat162float(sBias_warp[(gid + 8) * 80 + d11]), kLog2E, s11);
                    }
                }

                float p00, p01, p10, p11;
                if (need_mask) {
                    bool v0 = (kc0 < S_i);
                    bool v1 = (kc1 < S_i);
                    if constexpr (kHasValid) {
                        v0 = v0 && (st.Valid_k[kc0_loc] > 0);
                        v1 = v1 && (st.Valid_k[kc1_loc] > 0);
                    }
                    bool ok00 = v0 && (kc0 <= q_row0) && (kc0 >= fk0) && (q_row0 < S_i);
                    bool ok01 = v1 && (kc1 <= q_row0) && (kc1 >= fk0) && (q_row0 < S_i);
                    bool ok10 = v0 && (kc0 <= q_row1) && (kc0 >= fk1) && (q_row1 < S_i);
                    bool ok11 = v1 && (kc1 <= q_row1) && (kc1 >= fk1) && (q_row1 < S_i);
                    p00 = ok00 ? fast_exp2f(s00 - lse0) : 0.0f;
                    p01 = ok01 ? fast_exp2f(s01 - lse0) : 0.0f;
                    p10 = ok10 ? fast_exp2f(s10 - lse1) : 0.0f;
                    p11 = ok11 ? fast_exp2f(s11 - lse1) : 0.0f;
                } else {
                    p00 = fast_exp2f(s00 - lse0);
                    p01 = fast_exp2f(s01 - lse0);
                    p10 = fast_exp2f(s10 - lse1);
                    p11 = fast_exp2f(s11 - lse1);
                }
                p_bf16[nt][0] = pack_bf16x2_u32(p00, p01);
                p_bf16[nt][1] = pack_bf16x2_u32(p10, p11);
            }

            // dP = dO @ V^T: NVFP4 (1,160 TF/s!) off-diag, exact BF16 V_diag on diagonal!
            if (!is_my_diag) {
                gemm_nvfp4_reg_x_smem_16x64(
                    do_reg_fp4, do_sf_fp4, st.V_d4, st.SF_Vd4, gid, m_id, lane8, s_acc);
            } else {
                const __nv_bfloat16* do_raw_head = dO_raw + b * do_sb + hq * do_sh;
                gemm_bf16_diag_16x64(do_raw_head, do_ss, q_warp_base, S, smem->V_diag, gid, tid4, m_id, lane8, s_acc);
            }

            // dS = P * (dP - Delta)
            const float dp_mult = is_my_diag ? 1.0f : dp_scale;
            float loc_ds0 = 0.0f;
            float loc_ds1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 p0 = unpack_bf16x2_u32(p_bf16[nt][0]);
                float2 p1 = unpack_bf16x2_u32(p_bf16[nt][1]);
                float ds00 = (p0.x != 0.0f) ? (p0.x * fmaf(s_acc[nt][0], dp_mult, -delta0)) : 0.0f;
                float ds01 = (p0.y != 0.0f) ? (p0.y * fmaf(s_acc[nt][1], dp_mult, -delta0)) : 0.0f;
                float ds10 = (p1.x != 0.0f) ? (p1.x * fmaf(s_acc[nt][2], dp_mult, -delta1)) : 0.0f;
                float ds11 = (p1.y != 0.0f) ? (p1.y * fmaf(s_acc[nt][3], dp_mult, -delta1)) : 0.0f;
                s_acc[nt][0] = ds00; s_acc[nt][1] = ds01; s_acc[nt][2] = ds10; s_acc[nt][3] = ds11;
                if (is_my_diag) {
                    loc_ds0 += ds00 + ds01;
                    loc_ds1 += ds10 + ds11;
                }
            }
            if (is_my_diag) {
                loc_ds0 += __shfl_xor_sync(0xffffffffu, loc_ds0, 1);
                loc_ds0 += __shfl_xor_sync(0xffffffffu, loc_ds0, 2);
                loc_ds1 += __shfl_xor_sync(0xffffffffu, loc_ds1, 1);
                loc_ds1 += __shfl_xor_sync(0xffffffffu, loc_ds1, 2);
                sum_ds_diag0 = loc_ds0;
                sum_ds_diag1 = loc_ds1;
            }

            if constexpr (kComputeDr) {
                if (need_bias) {
                    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    uint4* b4 = reinterpret_cast<uint4*>(sBias_warp);
                    #pragma unroll
                    for (int i = 0; i < 5; ++i) {
                        b4[lane + i * 32] = z4;
                    }
                    __syncwarp();

                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int kc0_loc = nt * 8 + 2 * tid4;
                        int kc0 = kv_start + kc0_loc;
                        int kc1 = kc0 + 1;
                        int d00 = gid + 64 - kc0_loc;
                        int d01 = d00 - 1;
                        int d10 = d00 + 8;
                        int d11 = d00 + 7;
                        if ((q_row0 >= kc0) && (q_row0 - kc0 < E_i))
                            sBias_warp[gid * 80 + d00] = __float2bfloat16_rn(s_acc[nt][0]);
                        if ((q_row0 >= kc1) && (q_row0 - kc1 < E_i))
                            sBias_warp[gid * 80 + d01] = __float2bfloat16_rn(s_acc[nt][1]);
                        if ((q_row1 >= kc0) && (q_row1 - kc0 < E_i))
                            sBias_warp[(gid + 8) * 80 + d10] = __float2bfloat16_rn(s_acc[nt][2]);
                        if ((q_row1 >= kc1) && (q_row1 - kc1 < E_i))
                            sBias_warp[(gid + 8) * 80 + d11] = __float2bfloat16_rn(s_acc[nt][3]);
                    }
                    __syncwarp();

                    int64_t d_base_warp = static_cast<int64_t>(q_warp_base - kv_start - 64);
                    #pragma unroll
                    for (int k16 = 0; k16 < 5; ++k16) {
                        int col0 = k16 * 16 + 2 * tid4;
                        int col1 = col0 + 8;
                        uint32_t da0 = *reinterpret_cast<const uint32_t*>(sBias_warp + gid * 80 + col0);
                        uint32_t da1 = *reinterpret_cast<const uint32_t*>(sBias_warp + (gid + 8) * 80 + col0);
                        uint32_t da2 = *reinterpret_cast<const uint32_t*>(sBias_warp + gid * 80 + col1);
                        uint32_t da3 = *reinterpret_cast<const uint32_t*>(sBias_warp + (gid + 8) * 80 + col1);

                        int64_t dk0 = d_base_warp + col0;
                        int64_t dk1 = dk0 + 1;
                        int64_t dk2 = d_base_warp + col1;
                        int64_t dk3 = dk2 + 1;
                        int64_t sk0 = (dk0 < 0) ? 0 : ((dk0 >= E) ? (E - 1) : dk0);
                        int64_t sk1 = (dk1 < 0) ? 0 : ((dk1 >= E) ? (E - 1) : dk1);
                        int64_t sk2 = (dk2 < 0) ? 0 : ((dk2 >= E) ? (E - 1) : dk2);
                        int64_t sk3 = (dk3 < 0) ? 0 : ((dk3 >= E) ? (E - 1) : dk3);

                        #pragma unroll
                        for (int rt = 0; rt < 2; ++rt) {
                            int r_col = rt * 8 + gid;
                            __nv_bfloat162 pb0 = __halves2bfloat162(P_t[sk0 * kDRel + r_col], P_t[sk1 * kDRel + r_col]);
                            __nv_bfloat162 pb1 = __halves2bfloat162(P_t[sk2 * kDRel + r_col], P_t[sk3 * kDRel + r_col]);
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&pb0);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&pb1);
                            mma_m16n8k16_bf16(
                                dr_acc[rt][0], dr_acc[rt][1], dr_acc[rt][2], dr_acc[rt][3],
                                da0, da1, da2, da3, b0, b1,
                                dr_acc[rt][0], dr_acc[rt][1], dr_acc[rt][2], dr_acc[rt][3]);
                        }
                    }
                    __syncwarp();
                }
            }

            if constexpr (kComputeDq) {
                if (!is_my_diag) {
                    uint32_t dsa0, dsa1, dsa2, dsa3, dssfa;
                    pack_tile16x64_to_nvfp4_a(s_acc, ds_boost, lane, false, 0u, dsa0, dsa1, dsa2, dsa3, dssfa);
                    gemm_nvfp4_16x64_x_128_accum(
                        dsa0, dsa1, dsa2, dsa3, dssfa, st.K_nt4, st.SF_Knt4, gid, m_id, lane8, dq_acc);
                } else {
                    const float diag_dq_scale = blk0_only_diag ? 1.0f : (1.0f / (alpha_dS[kv_idx] * alpha_K[kv_idx]));
                    gemm_bf16_diag_16x64_x_128_accum(s_acc, diag_dq_scale, smem->K_diag, m_id, lane8, dq_acc);
                }
            }
        }

        __syncthreads();
    }

    // Epilogue: Exact Zero-Noise-Amplification Centered dQ Identity for q >= 64 (q_sub_blk >= 1)
    if constexpr (kComputeDq) {
        if (blk0_only_diag) {
            if (q_row0 < S_i) {
                __nv_bfloat16* p0 = dQ_out + b * dq_sb + hq * dq_sh + static_cast<int64_t>(q_row0) * dq_ss;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int c0 = dt * 8 + 2 * tid4;
                    *reinterpret_cast<__nv_bfloat162*>(p0 + c0) =
                        __floats2bfloat162_rn(dq_acc[dt][0] * softmax_scale, dq_acc[dt][1] * softmax_scale);
                }
            }
            if (q_row1 < S_i) {
                __nv_bfloat16* p1 = dQ_out + b * dq_sb + hq * dq_sh + static_cast<int64_t>(q_row1) * dq_ss;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int c0 = dt * 8 + 2 * tid4;
                    *reinterpret_cast<__nv_bfloat162*>(p1 + c0) =
                        __floats2bfloat162_rn(dq_acc[dt][2] * softmax_scale, dq_acc[dt][3] * softmax_scale);
                }
            }
        } else {
            const float dq_unscale = alpha_dS[kv_idx] * alpha_K[kv_idx];
            const float* mu_head = mu_K + kv_idx * kHeadDim;
            const float mu_coeff0 = PsinkDelta_pad[q_head_off + q_row0] - sum_ds_diag0;
            const float mu_coeff1 = PsinkDelta_pad[q_head_off + q_row1] - sum_ds_diag1;
            if (q_row0 < S_i) {
                __nv_bfloat16* p0 = dQ_out + b * dq_sb + hq * dq_sh + static_cast<int64_t>(q_row0) * dq_ss;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int c0 = dt * 8 + 2 * tid4;
                    float q0 = fmaf(dq_acc[dt][0], dq_unscale, mu_coeff0 * mu_head[c0]) * softmax_scale;
                    float q1 = fmaf(dq_acc[dt][1], dq_unscale, mu_coeff0 * mu_head[c0 + 1]) * softmax_scale;
                    *reinterpret_cast<__nv_bfloat162*>(p0 + c0) = __floats2bfloat162_rn(q0, q1);
                }
            }
            if (q_row1 < S_i) {
                __nv_bfloat16* p1 = dQ_out + b * dq_sb + hq * dq_sh + static_cast<int64_t>(q_row1) * dq_ss;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int c0 = dt * 8 + 2 * tid4;
                    float q0 = fmaf(dq_acc[dt][2], dq_unscale, mu_coeff1 * mu_head[c0]) * softmax_scale;
                    float q1 = fmaf(dq_acc[dt][3], dq_unscale, mu_coeff1 * mu_head[c0 + 1]) * softmax_scale;
                    *reinterpret_cast<__nv_bfloat162*>(p1 + c0) = __floats2bfloat162_rn(q0, q1);
                }
            }
        }
    }
    if constexpr (kComputeDr) {
        if (q_row0 < S_i) {
            __nv_bfloat16* p0 = dR_out + b * dr_sb + static_cast<int64_t>(q_row0) * dr_ss + hq * dr_sh;
            *reinterpret_cast<__nv_bfloat162*>(p0 + 2 * tid4) = __floats2bfloat162_rn(dr_acc[0][0], dr_acc[0][1]);
            *reinterpret_cast<__nv_bfloat162*>(p0 + 8 + 2 * tid4) = __floats2bfloat162_rn(dr_acc[1][0], dr_acc[1][1]);
        }
        if (q_row1 < S_i) {
            __nv_bfloat16* p1 = dR_out + b * dr_sb + static_cast<int64_t>(q_row1) * dr_ss + hq * dr_sh;
            *reinterpret_cast<__nv_bfloat162*>(p1 + 2 * tid4) = __floats2bfloat162_rn(dr_acc[0][2], dr_acc[0][3]);
            *reinterpret_cast<__nv_bfloat162*>(p1 + 8 + 2 * tid4) = __floats2bfloat162_rn(dr_acc[1][2], dr_acc[1][3]);
        }
    }
}

template <typename Fn>
void set_max_smem(Fn fn, size_t bytes) {
    cudaFuncSetAttribute(reinterpret_cast<const void*>(fn), cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    cudaFuncSetAttribute(reinterpret_cast<const void*>(fn), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
}

template <bool kNvfp4Qk, bool kRunMain = true>
Nvfp4FwdPrep launch_fwd_typed(
    const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V,
    const torch::Tensor& R, const torch::Tensor& P_t, const torch::Tensor& Sinks,
    const torch::Tensor& FirstK, const c10::optional<torch::Tensor>& Valid,
    torch::Tensor& Out, torch::Tensor& LSE,
    double softmax_scale, bool window_fits_extent, bool p_stochastic,
    cudaStream_t stream,
    cudaEvent_t ev_prep_end = nullptr) {
    const int64_t B = Q.size(0);
    const int64_t Hq = Q.size(1);
    const int64_t S = Q.size(2);
    const int64_t Hkv = K.size(1);
    const int64_t gqa = Hq / Hkv;
    const int64_t E = P_t.size(0);
    const int64_t S_pad = ((S + 127) / 128) * 128;
    const int64_t num_k64 = S_pad / 64;
    const int64_t num_m_blocks = (S + kFwdBlockM - 1) / kFwdBlockM;
    const bool has_valid = Valid.has_value();

    auto u8_opts = Q.options().dtype(torch::kUInt8);
    auto f32_opts = Q.options().dtype(torch::kFloat32);

    constexpr int kRowBytes = kNvfp4Qk ? kFp4RowBytes : kHeadDim;
    constexpr int kSFBytes = kNvfp4Qk ? kFp4NumSF : kFp8NumSF;

    auto mu_K = torch::empty({B, Hkv, kHeadDim}, f32_opts);
    auto alpha_K = torch::empty({B, Hkv}, f32_opts);
    auto alpha_V = torch::empty({B, Hkv}, f32_opts);
    auto alpha_Q = torch::empty({B, Hkv}, f32_opts);

    auto K_d = torch::empty({B, Hkv, S_pad, kRowBytes}, u8_opts);
    auto SF_Kd = torch::empty({B, Hkv, S_pad, kSFBytes}, u8_opts);
    auto V_nt4 = torch::empty({B, Hkv, num_k64, kHeadDim, 32}, u8_opts);
    auto SF_Vnt4 = torch::empty({B, Hkv, num_k64, kHeadDim, 4}, u8_opts);
    auto Q_d = torch::empty({B, Hq, S_pad, kRowBytes}, u8_opts);
    auto SF_Qd = torch::empty({B, Hq, S_pad, kSFBytes}, u8_opts);
    auto C_Q = torch::empty({B, Hq, S_pad}, f32_opts);

    const int8_t* valid_ptr = has_valid ? Valid->data_ptr<int8_t>() : nullptr;
    const int64_t m_sb = has_valid ? Valid->stride(0) : 0;
    const int64_t m_ss = has_valid ? Valid->stride(1) : 0;
    const float scale_log2 = static_cast<float>(softmax_scale * static_cast<double>(kLog2E));

    if (has_valid) {
        kv_prefix_stats_kernel<true><<<dim3(Hkv, B, 1), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2),
            valid_ptr, m_sb, m_ss, mu_K.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),
            Hkv, S);
        qdo_suffix_stats_kernel<true, false, true><<<dim3(Hkv, B, 1), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2),
            nullptr, 0, 0, 0,
            valid_ptr, m_sb, m_ss, alpha_V.data_ptr<float>(), alpha_Q.data_ptr<float>(), nullptr, nullptr,
            Hkv, gqa, S);
        fused_fwd_prep_kv_nvfp4_kernel<kNvfp4Qk, true><<<dim3(num_k64, Hkv, B), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2),
            mu_K.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),
            valid_ptr, m_sb, m_ss,
            K_d.data_ptr<uint8_t>(), SF_Kd.data_ptr<uint8_t>(),
            V_nt4.data_ptr<uint8_t>(), SF_Vnt4.data_ptr<uint8_t>(),
            Hkv, S, S_pad, num_k64);
    } else {
        kv_prefix_stats_kernel<false><<<dim3(Hkv, B, 1), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2),
            nullptr, 0, 0, mu_K.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),
            Hkv, S);
        qdo_suffix_stats_kernel<false, false, true><<<dim3(Hkv, B, 1), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2),
            nullptr, 0, 0, 0,
            nullptr, 0, 0, alpha_V.data_ptr<float>(), alpha_Q.data_ptr<float>(), nullptr, nullptr,
            Hkv, gqa, S);
        fused_fwd_prep_kv_nvfp4_kernel<kNvfp4Qk, false><<<dim3(num_k64, Hkv, B), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2),
            mu_K.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),
            nullptr, 0, 0,
            K_d.data_ptr<uint8_t>(), SF_Kd.data_ptr<uint8_t>(),
            V_nt4.data_ptr<uint8_t>(), SF_Vnt4.data_ptr<uint8_t>(),
            Hkv, S, S_pad, num_k64);
    }

    fused_fwd_prep_q_nvfp4_kernel<kNvfp4Qk><<<dim3(num_k64, Hq, B), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2),
        mu_K.data_ptr<float>(), alpha_Q.data_ptr<float>(),
        Q_d.data_ptr<uint8_t>(), SF_Qd.data_ptr<uint8_t>(), C_Q.data_ptr<float>(),
        Hq, Hkv, gqa, S, S_pad, scale_log2);

    if (ev_prep_end != nullptr) {
        cudaEventRecord(ev_prep_end, stream);
    }

#define LAUNCH_NVFP4_FWD(KW, KV)                                                                       \
    sm120_nvfp4_warpspec_fwd_kernel<kNvfp4Qk, KW, KV><<<dim3(num_m_blocks, Hq, B), 256, sizeof(FwdSmemNvfp4<kNvfp4Qk>), stream>>>( \
        Q_d.data_ptr<uint8_t>(), SF_Qd.data_ptr<uint8_t>(), C_Q.data_ptr<float>(),                     \
        K_d.data_ptr<uint8_t>(), SF_Kd.data_ptr<uint8_t>(),                                            \
        V_nt4.data_ptr<uint8_t>(), SF_Vnt4.data_ptr<uint8_t>(),                                        \
        alpha_Q.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),               \
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(R.data_ptr<at::BFloat16>()), R.stride(0), R.stride(1), R.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(P_t.data_ptr<at::BFloat16>()),                          \
        reinterpret_cast<const __nv_bfloat16*>(Sinks.data_ptr<at::BFloat16>()), Sinks.stride(0), Sinks.stride(1), Sinks.stride(2), \
        FirstK.data_ptr<int32_t>(), FirstK.stride(0), FirstK.stride(1),                                \
        valid_ptr, m_sb, m_ss,                                                                         \
        reinterpret_cast<__nv_bfloat16*>(Out.data_ptr<at::BFloat16>()), Out.stride(0), Out.stride(1), Out.stride(2), \
        LSE.data_ptr<float>(), LSE.stride(0), LSE.stride(1), LSE.stride(2),                            \
        Hq, Hkv, gqa, S, S_pad, E, num_m_blocks, scale_log2, p_stochastic)

    if constexpr (kRunMain) {
        if (window_fits_extent) {
            if (has_valid) { LAUNCH_NVFP4_FWD(true, true); }
            else { LAUNCH_NVFP4_FWD(true, false); }
        } else {
            if (has_valid) { LAUNCH_NVFP4_FWD(false, true); }
            else { LAUNCH_NVFP4_FWD(false, false); }
        }
    }
#undef LAUNCH_NVFP4_FWD
    return std::make_tuple(mu_K, alpha_K, alpha_V, alpha_Q, K_d, SF_Kd, Q_d, SF_Qd, C_Q);
}

template <bool kNvfp4Qk>
void launch_bwd_typed(
    const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V,
    const torch::Tensor& R, const torch::Tensor& P_t, const torch::Tensor& Sinks,
    const torch::Tensor& Out, const torch::Tensor& LSE, const torch::Tensor& dO,
    const torch::Tensor& FirstK, const torch::Tensor& LastQ,
    const c10::optional<torch::Tensor>& Valid,
    const c10::optional<Nvfp4FwdPrep>& FwdPrep,
    double softmax_scale, bool window_fits_extent, bool p_stochastic,
    bool needs_dq, bool needs_dk, bool needs_dv, bool needs_dr, bool needs_dsinks,
    c10::optional<torch::Tensor>& dQ_opt,
    c10::optional<torch::Tensor>& dK_opt,
    c10::optional<torch::Tensor>& dV_opt,
    c10::optional<torch::Tensor>& dR_opt,
    c10::optional<torch::Tensor>& dSinks_opt,
    cudaStream_t stream,
    cudaEvent_t ev_prep_end = nullptr,
    cudaEvent_t ev_dkdv_end = nullptr) {
    const int64_t B = Q.size(0);
    const int64_t Hq = Q.size(1);
    const int64_t S = Q.size(2);
    const int64_t Hkv = K.size(1);
    const int64_t gqa = Hq / Hkv;
    const int64_t E = P_t.size(0);
    const int64_t S_pad = ((S + 127) / 128) * 128;
    const int64_t num_k64 = S_pad / 64;
    const bool has_valid = Valid.has_value();

    auto u8_opts = Q.options().dtype(torch::kUInt8);
    auto f32_opts = Q.options().dtype(torch::kFloat32);
    auto bf_opts = Q.options().dtype(torch::kBFloat16);

    c10::optional<Nvfp4FwdPrep> recomputed;
    const Nvfp4FwdPrep* prep = FwdPrep.has_value() ? &FwdPrep.value() : nullptr;
    if (prep == nullptr) {
        torch::Tensor out_alias = Out;
        torch::Tensor lse_alias = LSE;
        recomputed = launch_fwd_typed<kNvfp4Qk, false>(
            Q, K, V, R, P_t, Sinks, FirstK, Valid, out_alias, lse_alias,
            softmax_scale, window_fits_extent, false, stream, nullptr);
        prep = &recomputed.value();
    }

    const auto& mu_K = std::get<0>(*prep);
    const auto& alpha_K = std::get<1>(*prep);
    const auto& alpha_V = std::get<2>(*prep);
    const auto& alpha_Q = std::get<3>(*prep);
    auto alpha_dO = torch::empty({B, Hkv}, f32_opts);
    auto alpha_dS = torch::empty({B, Hkv}, f32_opts);

    const auto& K_d = std::get<4>(*prep);
    const auto& SF_Kd = std::get<5>(*prep);
    auto K_nt4 = torch::empty({B, Hkv, num_k64, kHeadDim, 32}, u8_opts);
    auto SF_Knt4 = torch::empty({B, Hkv, num_k64, kHeadDim, 4}, u8_opts);
    auto V_d4 = torch::empty({B, Hkv, S_pad, kFp4RowBytes}, u8_opts);
    auto SF_Vd4 = torch::empty({B, Hkv, S_pad, kFp4NumSF}, u8_opts);

    const auto& Q_d = std::get<6>(*prep);
    const auto& SF_Qd = std::get<7>(*prep);
    auto Q_mt4 = torch::empty({B, Hq, num_k64, kHeadDim, 32}, u8_opts);
    auto SF_Qmt4 = torch::empty({B, Hq, num_k64, kHeadDim, 4}, u8_opts);
    auto dO_d4 = torch::empty({B, Hq, S_pad, kFp4RowBytes}, u8_opts);
    auto SF_dOd4 = torch::empty({B, Hq, S_pad, kFp4NumSF}, u8_opts);
    auto dO_mt4 = torch::empty({B, Hq, num_k64, kHeadDim, 32}, u8_opts);
    auto SF_dOmt4 = torch::empty({B, Hq, num_k64, kHeadDim, 4}, u8_opts);
    auto Delta_pad = torch::empty({B, Hq, S_pad}, f32_opts);
    auto PsinkDelta_pad = torch::empty({B, Hq, S_pad}, f32_opts);
    const auto& C_Q = std::get<8>(*prep);

    __nv_bfloat16* dsinks_ptr = nullptr;
    if (needs_dsinks) {
        auto ds = torch::empty({B, Hq, S}, bf_opts);
        dsinks_ptr = reinterpret_cast<__nv_bfloat16*>(ds.data_ptr<at::BFloat16>());
        dSinks_opt = ds;
    }

    const int8_t* valid_ptr = has_valid ? Valid->data_ptr<int8_t>() : nullptr;
    const int64_t m_sb = has_valid ? Valid->stride(0) : 0;
    const int64_t m_ss = has_valid ? Valid->stride(1) : 0;
    const float scale_f = static_cast<float>(softmax_scale);
    const float scale_log2 = static_cast<float>(softmax_scale * static_cast<double>(kLog2E));

    if (has_valid) {
        qdo_suffix_stats_kernel<true, true, false><<<dim3(Hkv, B, 1), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr<at::BFloat16>()), dO.stride(0), dO.stride(1), dO.stride(2),
            valid_ptr, m_sb, m_ss, alpha_V.data_ptr<float>(),
            alpha_Q.data_ptr<float>(), alpha_dO.data_ptr<float>(), alpha_dS.data_ptr<float>(),
            Hkv, gqa, S);
        fused_bwd_prep_kv_nvfp4_kernel<kNvfp4Qk, true, true><<<dim3(num_k64, Hkv, B), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2),
            mu_K.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),
            valid_ptr, m_sb, m_ss,
            K_d.data_ptr<uint8_t>(), SF_Kd.data_ptr<uint8_t>(),
            K_nt4.data_ptr<uint8_t>(), SF_Knt4.data_ptr<uint8_t>(),
            V_d4.data_ptr<uint8_t>(), SF_Vd4.data_ptr<uint8_t>(),
            Hkv, S, S_pad, num_k64);
    } else {
        qdo_suffix_stats_kernel<false, true, false><<<dim3(Hkv, B, 1), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr<at::BFloat16>()), dO.stride(0), dO.stride(1), dO.stride(2),
            nullptr, 0, 0, alpha_V.data_ptr<float>(),
            alpha_Q.data_ptr<float>(), alpha_dO.data_ptr<float>(), alpha_dS.data_ptr<float>(),
            Hkv, gqa, S);
        fused_bwd_prep_kv_nvfp4_kernel<kNvfp4Qk, false, true><<<dim3(num_k64, Hkv, B), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2),
            mu_K.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),
            nullptr, 0, 0,
            K_d.data_ptr<uint8_t>(), SF_Kd.data_ptr<uint8_t>(),
            K_nt4.data_ptr<uint8_t>(), SF_Knt4.data_ptr<uint8_t>(),
            V_d4.data_ptr<uint8_t>(), SF_Vd4.data_ptr<uint8_t>(),
            Hkv, S, S_pad, num_k64);
    }

    if (needs_dsinks) {
        fused_bwd_prep_qdo_nvfp4_kernel<kNvfp4Qk, true, true><<<dim3(num_k64, Hq, B), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(Out.data_ptr<at::BFloat16>()), Out.stride(0), Out.stride(1), Out.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr<at::BFloat16>()), dO.stride(0), dO.stride(1), dO.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(Sinks.data_ptr<at::BFloat16>()), Sinks.stride(0), Sinks.stride(1), Sinks.stride(2),
            LSE.data_ptr<float>(), LSE.stride(0), LSE.stride(1), LSE.stride(2),
            mu_K.data_ptr<float>(), alpha_Q.data_ptr<float>(), alpha_dO.data_ptr<float>(),
            Delta_pad.data_ptr<float>(), PsinkDelta_pad.data_ptr<float>(), dsinks_ptr, C_Q.data_ptr<float>(),
            Q_d.data_ptr<uint8_t>(), SF_Qd.data_ptr<uint8_t>(),
            Q_mt4.data_ptr<uint8_t>(), SF_Qmt4.data_ptr<uint8_t>(),
            dO_d4.data_ptr<uint8_t>(), SF_dOd4.data_ptr<uint8_t>(),
            dO_mt4.data_ptr<uint8_t>(), SF_dOmt4.data_ptr<uint8_t>(),
            Hq, Hkv, gqa, S, S_pad, num_k64, scale_log2);
    } else {
        fused_bwd_prep_qdo_nvfp4_kernel<kNvfp4Qk, false, true><<<dim3(num_k64, Hq, B), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(Out.data_ptr<at::BFloat16>()), Out.stride(0), Out.stride(1), Out.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr<at::BFloat16>()), dO.stride(0), dO.stride(1), dO.stride(2),
            reinterpret_cast<const __nv_bfloat16*>(Sinks.data_ptr<at::BFloat16>()), Sinks.stride(0), Sinks.stride(1), Sinks.stride(2),
            LSE.data_ptr<float>(), LSE.stride(0), LSE.stride(1), LSE.stride(2),
            mu_K.data_ptr<float>(), alpha_Q.data_ptr<float>(), alpha_dO.data_ptr<float>(),
            Delta_pad.data_ptr<float>(), PsinkDelta_pad.data_ptr<float>(), nullptr, C_Q.data_ptr<float>(),
            Q_d.data_ptr<uint8_t>(), SF_Qd.data_ptr<uint8_t>(),
            Q_mt4.data_ptr<uint8_t>(), SF_Qmt4.data_ptr<uint8_t>(),
            dO_d4.data_ptr<uint8_t>(), SF_dOd4.data_ptr<uint8_t>(),
            dO_mt4.data_ptr<uint8_t>(), SF_dOmt4.data_ptr<uint8_t>(),
            Hq, Hkv, gqa, S, S_pad, num_k64, scale_log2);
    }

    if (ev_prep_end != nullptr) cudaEventRecord(ev_prep_end, stream);

    if (needs_dk || needs_dv) {
        const int64_t num_n_blocks = (S + kDkDvBlockN - 1) / kDkDvBlockN;
        auto dK = torch::empty({B, Hkv, S, kHeadDim}, bf_opts);
        auto dV = torch::empty({B, Hkv, S, kHeadDim}, bf_opts);
#define LAUNCH_NVFP4_DKDV(KW, KV)                                                                          \
    sm120_nvfp4_warpspec_bwd_dkdv_kernel<kNvfp4Qk, KW, KV><<<dim3(num_n_blocks, Hkv, B), 256, sizeof(BwdDkDvSmemNvfp4), stream>>>( \
        Q_d.data_ptr<uint8_t>(), SF_Qd.data_ptr<uint8_t>(),                                                \
        dO_d4.data_ptr<uint8_t>(), SF_dOd4.data_ptr<uint8_t>(),                                            \
        Q_mt4.data_ptr<uint8_t>(), SF_Qmt4.data_ptr<uint8_t>(),                                            \
        dO_mt4.data_ptr<uint8_t>(), SF_dOmt4.data_ptr<uint8_t>(),                                          \
        K_d.data_ptr<uint8_t>(), SF_Kd.data_ptr<uint8_t>(),                                                \
        V_d4.data_ptr<uint8_t>(), SF_Vd4.data_ptr<uint8_t>(),                                              \
        alpha_Q.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),                   \
        alpha_dO.data_ptr<float>(), alpha_dS.data_ptr<float>(),                                            \
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr<at::BFloat16>()), dO.stride(0), dO.stride(1), dO.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(R.data_ptr<at::BFloat16>()), R.stride(0), R.stride(1), R.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(P_t.data_ptr<at::BFloat16>()),                              \
        LSE.data_ptr<float>(), LSE.stride(0), LSE.stride(1), LSE.stride(2),                                \
        Delta_pad.data_ptr<float>(), C_Q.data_ptr<float>(),                                                \
        FirstK.data_ptr<int32_t>(), FirstK.stride(0), FirstK.stride(1),                                    \
        LastQ.data_ptr<int32_t>(), LastQ.stride(0), LastQ.stride(1),                                       \
        valid_ptr, m_sb, m_ss,                                                                             \
        reinterpret_cast<__nv_bfloat16*>(dK.data_ptr<at::BFloat16>()), dK.stride(0), dK.stride(1), dK.stride(2), \
        reinterpret_cast<__nv_bfloat16*>(dV.data_ptr<at::BFloat16>()), dV.stride(0), dV.stride(1), dV.stride(2), \
        Hq, Hkv, gqa, S, S_pad, E, scale_f, p_stochastic)

        if (window_fits_extent) {
            if (has_valid) { LAUNCH_NVFP4_DKDV(true, true); }
            else { LAUNCH_NVFP4_DKDV(true, false); }
        } else {
            if (has_valid) { LAUNCH_NVFP4_DKDV(false, true); }
            else { LAUNCH_NVFP4_DKDV(false, false); }
        }
#undef LAUNCH_NVFP4_DKDV
        if (needs_dk) dK_opt = dK;
        if (needs_dv) dV_opt = dV;
    }

    if (ev_dkdv_end != nullptr) cudaEventRecord(ev_dkdv_end, stream);

    if (needs_dq || needs_dr) {
        const int64_t num_m_blocks = (S + kFwdBlockM - 1) / kFwdBlockM;
        torch::Tensor dQ = needs_dq ? torch::empty({B, Hq, S, kHeadDim}, bf_opts) : torch::empty({0}, bf_opts);
        torch::Tensor dR = needs_dr ? torch::empty({B, S, Hq, kDRel}, bf_opts) : torch::empty({0}, bf_opts);
        __nv_bfloat16* dq_ptr = needs_dq ? reinterpret_cast<__nv_bfloat16*>(dQ.data_ptr<at::BFloat16>()) : nullptr;
        __nv_bfloat16* dr_ptr = needs_dr ? reinterpret_cast<__nv_bfloat16*>(dR.data_ptr<at::BFloat16>()) : nullptr;
        int64_t dq_sb = needs_dq ? dQ.stride(0) : 0, dq_sh = needs_dq ? dQ.stride(1) : 0, dq_ss = needs_dq ? dQ.stride(2) : 0;
        int64_t dr_sb = needs_dr ? dR.stride(0) : 0, dr_ss = needs_dr ? dR.stride(1) : 0, dr_sh = needs_dr ? dR.stride(2) : 0;

#define LAUNCH_NVFP4_DQ(KW, KV, KDQ, KDR)                                                                      \
    sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, KW, KV, KDQ, KDR><<<dim3(num_m_blocks, Hq, B), 256, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>), stream>>>( \
        Q_d.data_ptr<uint8_t>(), SF_Qd.data_ptr<uint8_t>(), C_Q.data_ptr<float>(),                             \
        dO_d4.data_ptr<uint8_t>(), SF_dOd4.data_ptr<uint8_t>(),                                                \
        K_d.data_ptr<uint8_t>(), SF_Kd.data_ptr<uint8_t>(),                                                    \
        V_d4.data_ptr<uint8_t>(), SF_Vd4.data_ptr<uint8_t>(),                                                  \
        K_nt4.data_ptr<uint8_t>(), SF_Knt4.data_ptr<uint8_t>(),                                                \
        mu_K.data_ptr<float>(),                                                                                \
        alpha_Q.data_ptr<float>(), alpha_K.data_ptr<float>(), alpha_V.data_ptr<float>(),                       \
        alpha_dO.data_ptr<float>(), alpha_dS.data_ptr<float>(),                                                \
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), Q.stride(0), Q.stride(1), Q.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()), K.stride(0), K.stride(1), K.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()), V.stride(0), V.stride(1), V.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr<at::BFloat16>()), dO.stride(0), dO.stride(1), dO.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(R.data_ptr<at::BFloat16>()), R.stride(0), R.stride(1), R.stride(2), \
        reinterpret_cast<const __nv_bfloat16*>(P_t.data_ptr<at::BFloat16>()),                                  \
        LSE.data_ptr<float>(), LSE.stride(0), LSE.stride(1), LSE.stride(2),                                    \
        Delta_pad.data_ptr<float>(), PsinkDelta_pad.data_ptr<float>(),                                         \
        FirstK.data_ptr<int32_t>(), FirstK.stride(0), FirstK.stride(1),                                        \
        valid_ptr, m_sb, m_ss,                                                                                 \
        dq_ptr, dq_sb, dq_sh, dq_ss,                                                                           \
        dr_ptr, dr_sb, dr_ss, dr_sh,                                                                           \
        Hq, Hkv, gqa, S, S_pad, E, num_m_blocks, scale_f)

#define DISPATCH_NVFP4_DQ_WV(KW, KV)                        \
    do {                                                    \
        if (needs_dq && needs_dr) { LAUNCH_NVFP4_DQ(KW, KV, true, true); }  \
        else if (needs_dq) { LAUNCH_NVFP4_DQ(KW, KV, true, false); }        \
        else { LAUNCH_NVFP4_DQ(KW, KV, false, true); }                      \
    } while (0)

        if (window_fits_extent) {
            if (has_valid) { DISPATCH_NVFP4_DQ_WV(true, true); }
            else { DISPATCH_NVFP4_DQ_WV(true, false); }
        } else {
            if (has_valid) { DISPATCH_NVFP4_DQ_WV(false, true); }
            else { DISPATCH_NVFP4_DQ_WV(false, false); }
        }
#undef DISPATCH_NVFP4_DQ_WV
#undef LAUNCH_NVFP4_DQ
        if (needs_dq) dQ_opt = dQ;
        if (needs_dr) dR_opt = dR;
    }
}

template <bool kNvfp4Qk>
void configure_smem_typed() {
    set_max_smem(sm120_nvfp4_warpspec_fwd_kernel<kNvfp4Qk, true, false>, sizeof(FwdSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_fwd_kernel<kNvfp4Qk, true, true>, sizeof(FwdSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_fwd_kernel<kNvfp4Qk, false, false>, sizeof(FwdSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_fwd_kernel<kNvfp4Qk, false, true>, sizeof(FwdSmemNvfp4<kNvfp4Qk>));

    set_max_smem(sm120_nvfp4_warpspec_bwd_dkdv_kernel<kNvfp4Qk, true, false>, sizeof(BwdDkDvSmemNvfp4));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dkdv_kernel<kNvfp4Qk, true, true>, sizeof(BwdDkDvSmemNvfp4));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dkdv_kernel<kNvfp4Qk, false, false>, sizeof(BwdDkDvSmemNvfp4));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dkdv_kernel<kNvfp4Qk, false, true>, sizeof(BwdDkDvSmemNvfp4));

    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, true, false, true, true>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, true, false, true, false>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, true, false, false, true>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, true, true, true, true>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, true, true, true, false>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, true, true, false, true>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, false, false, true, true>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, false, false, true, false>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, false, false, false, true>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, false, true, true, true>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, false, true, true, false>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
    set_max_smem(sm120_nvfp4_warpspec_bwd_dq_kernel<kNvfp4Qk, false, true, false, true>, sizeof(BwdDqSmemNvfp4<kNvfp4Qk>));
}

}  // namespace

void configure_smem() {
    configure_smem_typed<false>();
    configure_smem_typed<true>();
}

Nvfp4FwdPrep nvfp4_warpspec_fwd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor R,
    torch::Tensor P_t,
    torch::Tensor Sinks,
    torch::Tensor FirstK,
    c10::optional<torch::Tensor> Valid,
    torch::Tensor Out,
    torch::Tensor LSE,
    double softmax_scale,
    bool window_fits_extent,
    bool nvfp4_qk,
    bool p_stochastic) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (nvfp4_qk) {
        return launch_fwd_typed<true>(Q, K, V, R, P_t, Sinks, FirstK, Valid, Out, LSE, softmax_scale, window_fits_extent, p_stochastic, stream);
    }
    return launch_fwd_typed<false>(Q, K, V, R, P_t, Sinks, FirstK, Valid, Out, LSE, softmax_scale, window_fits_extent, p_stochastic, stream);
}

std::tuple<
    c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>>
nvfp4_warpspec_bwd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor R,
    torch::Tensor P_t,
    torch::Tensor Sinks,
    torch::Tensor Out,
    torch::Tensor LSE,
    torch::Tensor dO,
    torch::Tensor FirstK,
    torch::Tensor LastQ,
    c10::optional<torch::Tensor> Valid,
    const c10::optional<Nvfp4FwdPrep>& FwdPrep,
    double softmax_scale,
    bool window_fits_extent,
    bool nvfp4_qk,
    bool needs_dq,
    bool needs_dk,
    bool needs_dv,
    bool needs_dr,
    bool needs_dsinks,
    bool p_stochastic) {
    c10::optional<torch::Tensor> dQ_opt, dK_opt, dV_opt, dR_opt, dSinks_opt;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (nvfp4_qk) {
        launch_bwd_typed<true>(
            Q, K, V, R, P_t, Sinks, Out, LSE, dO, FirstK, LastQ, Valid, FwdPrep,
            softmax_scale, window_fits_extent, p_stochastic,
            needs_dq, needs_dk, needs_dv, needs_dr, needs_dsinks,
            dQ_opt, dK_opt, dV_opt, dR_opt, dSinks_opt, stream);
    } else {
        launch_bwd_typed<false>(
            Q, K, V, R, P_t, Sinks, Out, LSE, dO, FirstK, LastQ, Valid, FwdPrep,
            softmax_scale, window_fits_extent, p_stochastic,
            needs_dq, needs_dk, needs_dv, needs_dr, needs_dsinks,
            dQ_opt, dK_opt, dV_opt, dR_opt, dSinks_opt, stream);
    }
    return std::make_tuple(dQ_opt, dK_opt, dV_opt, dR_opt, dSinks_opt);
}

std::tuple<double, double, double, double, double> nvfp4_warpspec_profile_breakdown(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor R,
    torch::Tensor P_t,
    torch::Tensor Sinks,
    torch::Tensor dO,
    torch::Tensor FirstK,
    torch::Tensor LastQ,
    c10::optional<torch::Tensor> Valid,
    double softmax_scale,
    bool window_fits_extent,
    bool nvfp4_qk,
    int p_sr_mode) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto Out = torch::empty({Q.size(0), Q.size(2), Q.size(1), kHeadDim}, Q.options().dtype(torch::kBFloat16));
    auto LSE = torch::empty({Q.size(0), Q.size(1), Q.size(2)}, Q.options().dtype(torch::kFloat32));
    c10::optional<torch::Tensor> dQ_opt, dK_opt, dV_opt, dR_opt, dSinks_opt;

    cudaEvent_t e0, e1, e2, e3, e4, e5;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventCreate(&e3); cudaEventCreate(&e4); cudaEventCreate(&e5);

    cudaEventRecord(e0, stream);
    auto FwdPrep = nvfp4_qk
        ? launch_fwd_typed<true>(Q, K, V, R, P_t, Sinks, FirstK, Valid, Out, LSE, softmax_scale, window_fits_extent, p_sr_mode == 2, stream, e1)
        : launch_fwd_typed<false>(Q, K, V, R, P_t, Sinks, FirstK, Valid, Out, LSE, softmax_scale, window_fits_extent, p_sr_mode == 2, stream, e1);
    cudaEventRecord(e2, stream);
    if (nvfp4_qk) {
        launch_bwd_typed<true>(
            Q, K, V, R, P_t, Sinks, Out, LSE, dO, FirstK, LastQ, Valid, FwdPrep,
            softmax_scale, window_fits_extent, p_sr_mode != 0, true, true, true, true, true,
            dQ_opt, dK_opt, dV_opt, dR_opt, dSinks_opt, stream, e3, e4);
    } else {
        launch_bwd_typed<false>(
            Q, K, V, R, P_t, Sinks, Out, LSE, dO, FirstK, LastQ, Valid, FwdPrep,
            softmax_scale, window_fits_extent, p_sr_mode != 0, true, true, true, true, true,
            dQ_opt, dK_opt, dV_opt, dR_opt, dSinks_opt, stream, e3, e4);
    }
    cudaEventRecord(e5, stream);
    cudaEventSynchronize(e5);

    float t_fprep = 0.0f, t_fwd = 0.0f, t_bprep = 0.0f, t_dkdv = 0.0f, t_dq = 0.0f;
    cudaEventElapsedTime(&t_fprep, e0, e1);
    cudaEventElapsedTime(&t_fwd, e1, e2);
    cudaEventElapsedTime(&t_bprep, e2, e3);
    cudaEventElapsedTime(&t_dkdv, e3, e4);
    cudaEventElapsedTime(&t_dq, e4, e5);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaEventDestroy(e3); cudaEventDestroy(e4); cudaEventDestroy(e5);
    return std::make_tuple(
        static_cast<double>(t_fprep),
        static_cast<double>(t_fwd),
        static_cast<double>(t_bprep),
        static_cast<double>(t_dkdv),
        static_cast<double>(t_dq));
}
"""


def _extension_name() -> str:
    digest = hashlib.sha256((_CPP_SOURCE + _CUDA_SOURCE).encode("utf-8")).hexdigest()[:12]
    return f"halo_sm120_nvfp4_warpspec_attn_{digest}"


def _get_or_compile_module() -> Any:
    """Compile and cache the native SM120a NVFP4 (``mxf4nvf4``) warp-specialized attention extension."""
    global _compiled_module
    if _compiled_module is not None:
        return _compiled_module
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "sm120_nvfp4_warpspec_attn native extension is not compiled before CUDA Graph capture; "
            "call warm_sm120_nvfp4_warpspec_attn before capturing."
        )
    with _compile_lock:
        if _compiled_module is not None:
            return _compiled_module
        ext_name = _extension_name()
        build_dir = os.path.join(data_path("sm120_nvfp4_warpspec_attn_cache"), ext_name)
        os.makedirs(build_dir, exist_ok=True)
        module = load_inline(
            name=ext_name,
            cpp_sources=[_CPP_SOURCE],
            cuda_sources=[_CUDA_SOURCE],
            functions=[
                "configure_smem",
                "nvfp4_warpspec_fwd",
                "nvfp4_warpspec_bwd",
                "nvfp4_warpspec_profile_breakdown",
            ],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-lineinfo",
            ],
            build_directory=build_dir,
            verbose=False,
        )
        module.configure_smem()
        _compiled_module = module
        return module


def _ptr_aligned_16(t: torch.Tensor) -> bool:
    return (
        t.stride(-1) == 1
        and (t.data_ptr() & 15) == 0
        and all((t.stride(i) & 7) == 0 for i in range(t.dim() - 1))
    )


def can_use_sm120_nvfp4_warpspec_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks_3d: torch.Tensor,
    first_k: torch.Tensor,
    valid: torch.Tensor | None,
) -> bool:
    """Return True iff the Inkling-2 factored attention call can run on SM120 NVFP4 warp-spec kernels."""
    if not nvfp4_warpspec_attn_enabled():
        return False
    if query.shape[2] < inkling_nvfp4_attn_min_seq():
        return False
    if torch.compiler.is_compiling():
        return False
    if not query.is_cuda or not is_sm120_gpu(query.device):
        return False
    if any(t.device != query.device for t in (key, value, rel_states, proj, sinks_3d, first_k)):
        return False
    if valid is not None and (valid.device != query.device or valid.dtype != torch.int8):
        return False
    if query.dtype not in _SUPPORTED_DTYPES:
        return False
    if (
        key.dtype != query.dtype
        or value.dtype != query.dtype
        or rel_states.dtype != query.dtype
        or proj.dtype != query.dtype
        or sinks_3d.dtype != query.dtype
        or first_k.dtype != torch.int32
    ):
        return False
    B, H, S, D = query.shape
    H_KV = key.shape[1]
    D_REL, E = proj.shape
    if D != _HEAD_DIM or D_REL != _D_REL or B <= 0 or H <= 0 or H_KV <= 0 or S <= 0 or E <= 0:
        return False
    if H % H_KV != 0:
        return False
    if key.shape != (B, H_KV, S, D) or value.shape != (B, H_KV, S, D):
        return False
    if rel_states.shape != (B, S, H, D_REL) or sinks_3d.shape != (B, H, S) or first_k.shape != (B, S):
        return False
    if valid is not None and valid.shape != (B, S):
        return False
    if not (_ptr_aligned_16(query) and _ptr_aligned_16(key) and _ptr_aligned_16(value)):
        return False
    return not (torch.cuda.is_current_stream_capturing() and _compiled_module is None)


def _prepare_proj_t(proj: torch.Tensor) -> torch.Tensor:
    """Transpose rank-16 projection ``[16, E]`` -> contiguous ``[E, 16]`` (32 KB, L1-resident)."""
    return proj.transpose(0, 1).contiguous()


def launch_sm120_nvfp4_warpspec_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks_3d: torch.Tensor,
    first_k: torch.Tensor,
    valid: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    scaling: float,
    *,
    window_fits_extent: bool,
    nvfp4_qk: bool | None = None,
) -> _Nvfp4FwdPrep:
    """Launch SM120 12-warp NVFP4 forward and return the quantized state needed by backward."""
    use_nvfp4_qk = (nvfp4_warpspec_attn_mode() == "all") if nvfp4_qk is None else bool(nvfp4_qk)
    rel_c = rel_states if _ptr_aligned_16(rel_states) else rel_states.contiguous()
    proj_t = _prepare_proj_t(proj)
    mod = _get_or_compile_module()
    return mod.nvfp4_warpspec_fwd(
        query,
        key,
        value,
        rel_c,
        proj_t,
        sinks_3d,
        first_k,
        valid,
        out,
        lse,
        float(scaling),
        bool(window_fits_extent),
        use_nvfp4_qk,
        nvfp4_warpspec_p_sr_mode() == "all",
    )


def launch_sm120_nvfp4_warpspec_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks_3d: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    first_k: torch.Tensor,
    last_q: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    *,
    window_fits_extent: bool,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
    needs_dr: bool,
    needs_dsinks: bool,
    fwd_prep: _Nvfp4FwdPrep | None,
    nvfp4_qk: bool | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Launch SM120 12-warp NVFP4 warp-specialized backward returning ``(dQ, dK, dV, dR, dSinks_3d)``."""
    use_nvfp4_qk = (nvfp4_warpspec_attn_mode() == "all") if nvfp4_qk is None else bool(nvfp4_qk)
    rel_c = rel_states if _ptr_aligned_16(rel_states) else rel_states.contiguous()
    do_c = grad_out if _ptr_aligned_16(grad_out) else grad_out.contiguous()
    out_c = out if _ptr_aligned_16(out) else out.contiguous()
    proj_t = _prepare_proj_t(proj)
    mod = _get_or_compile_module()
    return mod.nvfp4_warpspec_bwd(
        query,
        key,
        value,
        rel_c,
        proj_t,
        sinks_3d,
        out_c,
        lse,
        do_c,
        first_k,
        last_q,
        valid,
        fwd_prep,
        float(scaling),
        bool(window_fits_extent),
        use_nvfp4_qk,
        bool(needs_dq),
        bool(needs_dk),
        bool(needs_dv),
        bool(needs_dr),
        bool(needs_dsinks),
        nvfp4_warpspec_p_sr_mode() in ("bwd", "all"),
    )


def profile_sm120_nvfp4_warpspec_breakdown(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks_3d: torch.Tensor,
    grad_out: torch.Tensor,
    first_k: torch.Tensor,
    last_q: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    *,
    window_fits_extent: bool,
    nvfp4_qk: bool | None = None,
) -> dict[str, float]:
    """Return CUDA-Event per-pass latencies (ms) for fwd_prep, fwd, bwd_prep, bwd_dkdv, bwd_dq, total."""
    use_nvfp4_qk = (nvfp4_warpspec_attn_mode() == "all") if nvfp4_qk is None else bool(nvfp4_qk)
    rel_c = rel_states if _ptr_aligned_16(rel_states) else rel_states.contiguous()
    do_c = grad_out if _ptr_aligned_16(grad_out) else grad_out.contiguous()
    proj_t = _prepare_proj_t(proj)
    mod = _get_or_compile_module()
    fprep, fwd, bprep, dkdv, dq = mod.nvfp4_warpspec_profile_breakdown(
        query,
        key,
        value,
        rel_c,
        proj_t,
        sinks_3d,
        do_c,
        first_k,
        last_q,
        valid,
        float(scaling),
        bool(window_fits_extent),
        use_nvfp4_qk,
        {"off": 0, "bwd": 1, "all": 2}[nvfp4_warpspec_p_sr_mode()],
    )
    return {
        "fwd_prep_ms": float(fprep),
        "fwd_ms": float(fwd),
        "bwd_prep_ms": float(bprep),
        "bwd_dkdv_ms": float(dkdv),
        "bwd_dq_ms": float(dq),
        "total_ms": float(fprep + fwd + bprep + dkdv + dq),
    }


def warm_sm120_nvfp4_warpspec_attn(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    device: torch.device,
) -> bool:
    """Pre-compile and configure SMEM attributes for SM120 NVFP4 warp-specialized attention."""
    if not nvfp4_warpspec_attn_enabled() or dtype not in _SUPPORTED_DTYPES:
        return False
    if head_dim != _HEAD_DIM or d_rel != _D_REL or gqa_groups < 1:
        return False
    if device.type != "cuda" or not is_sm120_gpu(device):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if dev_idx in _warmed_devices:
        return True
    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        _get_or_compile_module()
    _warmed_devices.add(dev_idx)
    return True


def get_compiled_cubin_path() -> str | None:
    """Return the built extension ``.so`` path for offline ``cuobjdump`` SASS/resource audits."""
    mod = _get_or_compile_module()
    return getattr(mod, "__file__", None)


__all__ = [
    "can_use_sm120_nvfp4_warpspec_attn",
    "get_compiled_cubin_path",
    "launch_sm120_nvfp4_warpspec_bwd",
    "launch_sm120_nvfp4_warpspec_fwd",
    "nvfp4_warpspec_attn_enabled",
    "nvfp4_warpspec_attn_mode",
    "profile_sm120_nvfp4_warpspec_breakdown",
    "warm_sm120_nvfp4_warpspec_attn",
]
