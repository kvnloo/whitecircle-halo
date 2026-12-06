"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import array
import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.env import env_flag, inkling_router_lora_opt_enabled
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    _splitmix64,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# Blackwell (B200/B300/RTX PRO 6000 SM120), where the multi-tensor launch is measured. Elsewhere each launch steps
# one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3), (12, 0)})
# Event-guarded reusable pinned staging buffers for _fused_adam_bf16_step (avoids per-step cudaHostAlloc syscalls).
_pinned_staging: dict[tuple[tuple[int, ...], torch.dtype], list[tuple[torch.cuda.Event, Tensor]]] = defaultdict(list)
_MAX_PINNED_STAGING_SLOTS = 4
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
_FUSED_STEP_MAX_CTAS = 188
_FUSED_STEP_MAX_REGISTERS = 64
_MASK64 = (1 << 64) - 1
_SR_SEED_MASK_U64 = tl.constexpr((1 << 30) - 1)
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit
def _splitmix64_u64(x):
    """Bit-exact SplitMix64 matching ``halo.optimizers.stochastic_rounding._splitmix64``."""
    x = x + tl.full((), 0x9E3779B97F4A7C15, dtype=tl.uint64)
    x = (x ^ (x >> 30)) * tl.full((), 0xBF58476D1CE4E5B9, dtype=tl.uint64)
    x = (x ^ (x >> 27)) * tl.full((), 0x94D049BB133111EB, dtype=tl.uint64)
    return x ^ (x >> 31)


@triton.jit
def _program_blocks_for_id(
    prog_id,
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= prog_id, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (prog_id - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(
    do_not_specialize=[
        "num_tensors",
        "step_hash_i64",
        "beta1",
        "beta2",
        "step_size",
        "bc2_sqrt",
        "eps",
        "wd_factor",
        "one_minus_beta1",
        "one_minus_beta2",
    ]
)
def _adam_bf16_sr_nodma_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    param_idx_table,
    num_tensors,
    step_hash_i64,
    beta1,
    beta2,
    step_size,
    bc2_sqrt,
    eps,
    wd_factor,
    one_minus_beta1,
    one_minus_beta2,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Zero-DMA multi-tensor AdamWBF16 kernel (in-kernel SplitMix64 seeds + scalar uniform hparams)."""
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    p_idx_u64 = tl.load(param_idx_table + tensor).to(tl.uint64, bitcast=True)
    step_u64 = tl.full((), step_hash_i64, dtype=tl.int64).to(tl.uint64, bitcast=True)
    seed = (_splitmix64_u64(step_u64 ^ p_idx_u64) & tl.full((), _SR_SEED_MASK_U64, dtype=tl.uint64)).to(tl.int64)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    if HAS_GRAD_SCALE:
        scale = tl.load(grad_scale_ptr).to(grad_base.dtype.element_ty).to(tl.float32)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(
    do_not_specialize=[
        "num_tensors",
        "num_programs",
        "step_hash_i64",
        "max_norm",
        "beta1",
        "beta2",
        "step_size",
        "bc2_sqrt",
        "eps",
        "wd_factor",
        "one_minus_beta1",
        "one_minus_beta2",
    ]
)
def _fused_norm_clip_adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    param_idx_table,
    partial_norm_sq_ptr,
    sync_ptr,
    out_norm_ptr,
    out_scale_ptr,
    out_skip_ptr,
    num_tensors,
    num_programs,
    step_hash_i64,
    max_norm,
    beta1,
    beta2,
    step_size,
    bc2_sqrt,
    eps,
    wd_factor,
    one_minus_beta1,
    one_minus_beta2,
    HAS_CLIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    N_CTAS_PAD: tl.constexpr,
):
    """Single 1-launch persistent SM120 kernel: exact FP64 global L2 grad norm + clip + non-finite guard + AdamWBF16."""
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    pid = tl.program_id(0)
    n_ctas = tl.num_programs(0)

    old_sense = tl.atomic_add(sync_ptr + 1, 0, sem="acquire", scope="gpu")

    # Phase 1: grid-stride exact FP64 sum-of-squares across all grads (populates SM120 L2 for Phase 2!).
    cta_sq = tl.zeros((), dtype=tl.float64)
    lane = tl.arange(0, QUARTER)
    sub = tl.arange(0, 4)
    for prog_id in range(pid, num_programs, n_ctas):
        tensor, n_elements, first_block, end_block = _program_blocks_for_id(
            prog_id, index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
        )
        grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
        if GRAD_ALIGNED:
            grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
        for block in range(first_block, end_block):
            offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + sub[None, :])
            mask = offsets < n_elements
            g = tl.load(grad_base + grad_off + offsets, mask=mask, other=0.0).to(tl.float32)
            cta_sq += tl.sum(g * g).to(tl.float64)

    tl.store(partial_norm_sq_ptr + pid, cta_sq, cache_modifier=".cg")
    tl.debug_barrier()
    arrived = tl.atomic_add(sync_ptr + 0, 1, sem="acq_rel", scope="gpu")
    if arrived == n_ctas - 1:
        c_offs = tl.arange(0, N_CTAS_PAD)
        partials = tl.load(
            partial_norm_sq_ptr + c_offs,
            mask=c_offs < n_ctas,
            other=0.0,
            cache_modifier=".cg",
        )
        total_sq = tl.sum(partials, axis=0)
        norm_f32 = tl.sqrt(total_sq).to(tl.float32)
        is_finite = (norm_f32 == norm_f32) & (norm_f32 < float("inf"))
        skip_u8 = tl.where(is_finite, 0, 1).to(tl.uint8)
        if HAS_CLIP:
            raw_scale = max_norm / (norm_f32 + 1e-6)
            scale_val = tl.where(raw_scale == raw_scale, tl.minimum(raw_scale, 1.0), 1.0)
        else:
            scale_val = 1.0
        tl.store(out_norm_ptr, norm_f32, cache_modifier=".cg")
        tl.store(out_scale_ptr, scale_val, cache_modifier=".cg")
        tl.store(out_skip_ptr, skip_u8, cache_modifier=".cg")
        tl.debug_barrier()
        tl.atomic_xchg(sync_ptr + 0, 0, sem="release", scope="gpu")
        tl.atomic_add(sync_ptr + 1, 1, sem="release", scope="gpu")
    else:
        while tl.atomic_add(sync_ptr + 1, 0, sem="acquire", scope="gpu") == old_sense:
            pass

    # Phase 2: immediately run AdamWBF16 SR update with grads hot in L2 (skipped on NaN/Inf norm).
    skip_val = tl.load(out_skip_ptr, cache_modifier=".cg")
    if skip_val != 0:
        return
    scale = tl.load(out_scale_ptr, cache_modifier=".cg").to(grad_base.dtype.element_ty).to(tl.float32)
    step_u64 = tl.full((), step_hash_i64, dtype=tl.int64).to(tl.uint64, bitcast=True)

    for prog_id in range(pid, num_programs, n_ctas):
        tensor, n_elements, first_block, end_block = _program_blocks_for_id(
            prog_id, index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
        )
        p_idx_u64 = tl.load(param_idx_table + tensor).to(tl.uint64, bitcast=True)
        seed = (_splitmix64_u64(step_u64 ^ p_idx_u64) & tl.full((), _SR_SEED_MASK_U64, dtype=tl.uint64)).to(tl.int64)
        p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
        grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
        ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
        easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
        if P_ALIGNED:
            p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
        if GRAD_ALIGNED:
            grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
        if EA_ALIGNED:
            ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
        if EASQ_ALIGNED:
            easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

        for block in range(first_block, end_block):
            offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + sub[None, :])
            mask = offsets < n_elements

            p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
            grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
            grad = grad_raw.to(tl.float32)
            if HAS_CLIP:
                grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
            ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
            easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

            ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
            easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)
            tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

            r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
            bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
            easq_noise = (bits >> 16).to(tl.int32)
            rand_noise = (bits & 0xFFFF).to(tl.int32)

            tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

            p = p * wd_factor
            denom = tl.math.sqrt(easq) / bc2_sqrt + eps
            p = p - step_size * ea / denom
            tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(p: Tensor, name: str, state: dict, group: dict) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    beta1, beta2 = group["betas"]
    hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _launch_fused_raw(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    index: Tensor,
    hparams: Tensor,
    num_tensors: int,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
    spec_kwargs: dict[str, bool],
) -> None:
    if num_tensors > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {num_tensors} tensors"
        )
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        num_tensors,
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **spec_kwargs,
    )


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _launch_fused_raw(
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        num_programs,
        grad_scale,
        skip,
        table_size,
        _specialization(update.divisible for update in updates),
    )


_DEFAULT_LAUNCH_FUSED = _launch_fused


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if not env_flag("HALO_ADAMW_MULTI_TENSOR", True):
        return 1
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _copy_to_device_pinned(host_tensor: Tensor, device: torch.device) -> Tensor:
    """Copy a small host metadata table to ``device`` asynchronously using an event-guarded reusable pinned buffer."""
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return (
            host_tensor.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else host_tensor.to(device)
        )
    key = (tuple(host_tensor.shape), host_tensor.dtype)
    slots = _pinned_staging[key]
    chosen = None
    for idx, (ev, _buf) in enumerate(slots):
        if ev.query():
            chosen = slots.pop(idx)
            break
    if chosen is None:
        buf = torch.empty_like(host_tensor, pin_memory=True)
        ev = torch.cuda.Event()
    else:
        ev, buf = chosen
    buf.copy_(host_tensor)
    dev = buf.to(device, non_blocking=True)
    ev.record(torch.cuda.current_stream(device))
    if len(slots) < _MAX_PINNED_STAGING_SLOTS:
        slots.append((ev, buf))
    return dev


def _u64_to_i64(x: int) -> int:
    x &= _MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


class _CachedFusedChunk:
    """Reusable metadata and device tables for one multi-tensor fused launch whose tensor addresses stay fixed."""

    __slots__ = (
        "base_tensors",
        "params",
        "param_id_set",
        "state_dicts",
        "fast_refs",
        "param_indices",
        "param_idx_dev",
        "sync_buf",
        "partial_norm_sq",
        "out_norm",
        "out_scale",
        "out_skip",
        "group_slices",
        "expected_meta",
        "index_host",
        "index_dev",
        "hparams_dev",
        "hparams_host",
        "staging",
        "num_programs",
        "table_size",
        "spec_kwargs",
        "device",
    )

    def __init__(
        self,
        updates: Sequence[_FusedUpdate],
        groups: Sequence[dict],
        names: Sequence[str],
        index_host: Tensor,
        index_dev: Tensor | None,
        hparams_dev: Tensor | None,
        num_programs: int,
        table_size: int,
        state_map: dict,
    ) -> None:
        p0, _g0, ea0, easq0 = updates[0].tensors
        self.base_tensors = (p0, ea0, easq0)
        self.params = tuple(u.param for u in updates)
        self.param_id_set = frozenset(id(p) for p in self.params)
        self.state_dicts = tuple(state_map[u.param] for u in updates)
        self.fast_refs = tuple(
            (u.param, u.tensors[1], u.tensors[2], u.tensors[3], state_map[u.param]) for u in updates
        )
        self.param_indices = tuple(sr_param_index(name) for name in names)
        device = updates[0].tensors[0].device
        if device.type == "cuda" and torch.cuda.is_available() and index_dev is not None:
            self.param_idx_dev: Tensor | None = torch.tensor(
                [_u64_to_i64(idx) for idx in self.param_indices], dtype=torch.int64, device=device
            )
            self.sync_buf: Tensor | None = torch.zeros((2,), dtype=torch.int32, device=device)
            self.partial_norm_sq: Tensor | None = torch.empty(
                (_FUSED_STEP_MAX_CTAS,), dtype=torch.float64, device=device
            )
            self.out_norm: Tensor | None = torch.empty((), dtype=torch.float32, device=device)
            self.out_scale: Tensor | None = torch.empty((), dtype=torch.float32, device=device)
            self.out_skip: Tensor | None = torch.empty((), dtype=torch.uint8, device=device)
        else:
            self.param_idx_dev = None
            self.sync_buf = None
            self.partial_norm_sq = None
            self.out_norm = None
            self.out_scale = None
            self.out_skip = None
        slices: list[tuple[dict, int, int]] = []
        start = 0
        for idx in range(1, len(groups)):
            if groups[idx] is not groups[start]:
                slices.append((groups[start], start, idx))
                start = idx
        slices.append((groups[start], start, len(groups)))
        self.group_slices = tuple(slices)
        self.expected_meta = tuple(
            (
                u.tensors[0].data_ptr(),
                u.tensors[1].data_ptr(),
                u.tensors[2].data_ptr(),
                u.tensors[3].data_ptr(),
                u.tensors[0].numel(),
                u.tensors[0].dtype,
                u.tensors[1].dtype,
                u.tensors[2].dtype,
                u.tensors[3].dtype,
            )
            for u in updates
        )
        self.index_host = index_host
        self.index_dev = index_dev
        self.hparams_dev = hparams_dev
        self.hparams_host = torch.empty((8, len(updates)), dtype=torch.float32)
        self.staging: list[tuple[torch.cuda.Event, Tensor, Tensor]] = []
        self.num_programs = num_programs
        self.table_size = table_size
        self.spec_kwargs = _specialization(u.divisible for u in updates)
        self.device = device


class _CachedFusedPlan(NamedTuple):
    group_snapshots: tuple[tuple[dict, tuple[Tensor, ...], tuple[str, ...]], ...]
    none_grad_params: tuple[Tensor, ...]
    zero_numel_params: tuple[Tensor, ...]
    fused_params: list[Tensor]
    chunks: tuple[_CachedFusedChunk, ...]
    table_size_by_device: tuple[tuple[torch.device, int], ...]


def _fill_hparams_table(hparams_buf: Tensor, chunk: _CachedFusedChunk, state_map: dict) -> None:
    params = chunk.params
    for group, start, end in chunk.group_slices:
        first_step = state_map[params[start]]["step"]
        uniform = True
        for i in range(start + 1, end):
            if state_map[params[i]]["step"] != first_step:
                uniform = False
                break
        beta1, beta2 = group["betas"]
        if uniform:
            hp = (*_step_hparams(group, first_step), 1.0 - beta1, 1.0 - beta2)
            for row_idx in range(8):
                hparams_buf[row_idx, start:end] = hp[row_idx]
        else:
            by_step: dict[int, tuple[float, ...]] = {}
            for i in range(start, end):
                st_step = state_map[params[i]]["step"]
                hp = by_step.get(st_step)
                if hp is None:
                    hp = (*_step_hparams(group, st_step), 1.0 - beta1, 1.0 - beta2)
                    by_step[st_step] = hp
                for row_idx in range(8):
                    hparams_buf[row_idx, i] = hp[row_idx]


def _uniform_chunk_step_hparams(
    chunk: _CachedFusedChunk, state_map: dict, *, step_delta: int = 0
) -> tuple[int, float, float, float, float, float, float, float, float] | None:
    """Return ``(step_hash_i64, beta1..one_minus_beta2)`` if every param in ``chunk`` shares 1 group & 1 step."""
    if len(chunk.group_slices) != 1:
        return None
    group, _start, _end = chunk.group_slices[0]
    sts = chunk.state_dicts
    step0 = sts[0]["step"]
    for st in sts[1:]:
        if st["step"] != step0:
            return None
    eff_step = step0 + step_delta
    beta1, beta2 = group["betas"]
    step_hash_i64 = _u64_to_i64(_splitmix64(_SR_KEY ^ eff_step))
    return (step_hash_i64, *_step_hparams(group, eff_step), 1.0 - beta1, 1.0 - beta2)


def _step_cached_chunk(
    chunk: _CachedFusedChunk,
    state_map: dict,
    grad_scale: Tensor | None,
    skip: Tensor | None,
) -> None:
    """Update only the per-step seed row and hparams table for ``chunk``, then launch the fused kernel."""
    p0, ea0, easq0 = chunk.base_tensors
    g0 = to_local(chunk.params[0].grad)
    if (
        inkling_router_lora_opt_enabled()
        and chunk.device.type == "cuda"
        and chunk.index_dev is not None
        and chunk.param_idx_dev is not None
    ):
        uni = _uniform_chunk_step_hparams(chunk, state_map)
        if uni is not None:
            step_hash_i64, beta1, beta2, step_size, bc2_sqrt, eps, wd_factor, omb1, omb2 = uni
            _adam_bf16_sr_nodma_kernel[(chunk.num_programs,)](
                p0,
                g0,
                ea0,
                easq0,
                chunk.index_dev,
                chunk.param_idx_dev,
                len(chunk.params),
                step_hash_i64,
                beta1,
                beta2,
                step_size,
                bc2_sqrt,
                eps,
                wd_factor,
                omb1,
                omb2,
                grad_scale if grad_scale is not None else g0,
                skip if skip is not None else g0,
                HAS_GRAD_SCALE=grad_scale is not None,
                HAS_SKIP=skip is not None,
                TABLE_SIZE=chunk.table_size,
                BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                BLOCK_SIZE=SR_BLOCK_SIZE,
                num_warps=_ADAM_NUM_WARPS,
                maxnreg=_ADAM_MAX_REGISTERS,
                **chunk.spec_kwargs,
            )
            return
    seeds = array.array(
        "q",
        (
            sr_seed_pair(_SR_KEY, state_map[p]["step"], p_idx)[0]
            for p, p_idx in zip(chunk.params, chunk.param_indices, strict=True)
        ),
    )
    seeds_cpu = torch.frombuffer(seeds, dtype=torch.int64)
    if chunk.device.type == "cuda" and torch.cuda.is_available() and chunk.index_dev is not None:
        chosen = None
        for idx, (ev, _sb, _hb) in enumerate(chunk.staging):
            if ev.query():
                chosen = chunk.staging.pop(idx)
                break
        if chosen is None:
            seed_pin = torch.empty((len(chunk.params),), dtype=torch.int64, pin_memory=True)
            hparams_pin = torch.empty((8, len(chunk.params)), dtype=torch.float32, pin_memory=True)
            ev = torch.cuda.Event()
        else:
            ev, seed_pin, hparams_pin = chosen
        seed_pin.copy_(seeds_cpu)
        _fill_hparams_table(hparams_pin, chunk, state_map)
        chunk.index_dev[_ROW_SEED.value].copy_(seed_pin, non_blocking=True)
        chunk.hparams_dev.copy_(hparams_pin, non_blocking=True)
        ev.record(torch.cuda.current_stream(chunk.device))
        if len(chunk.staging) < _MAX_PINNED_STAGING_SLOTS:
            chunk.staging.append((ev, seed_pin, hparams_pin))
        index_arg, hparams_arg = chunk.index_dev, chunk.hparams_dev
    else:
        chunk.index_host[_ROW_SEED.value].copy_(seeds_cpu)
        _fill_hparams_table(chunk.hparams_host, chunk, state_map)
        index_arg, hparams_arg = chunk.index_host, chunk.hparams_host
    _launch_fused_raw(
        p0,
        g0,
        ea0,
        easq0,
        index_arg,
        hparams_arg,
        len(chunk.params),
        chunk.num_programs,
        grad_scale,
        skip,
        chunk.table_size,
        chunk.spec_kwargs,
    )


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, int, int]:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    index_host, hparams_host, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    # A pageable copy would synchronize the stream at the step's head.
    index_dev = _copy_to_device_pinned(index_host, device)
    hparams_dev = _copy_to_device_pinned(hparams_host, device)
    table_size = _tensors_per_launch(device)
    _launch_fused(updates, index_dev, hparams_dev, num_programs, grad_scale, skip, table_size)
    return index_host, index_dev, hparams_dev, num_programs, table_size


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._fused_plan: _CachedFusedPlan | None = None
        self._pending_fused_clip: tuple[float | None, _CachedFusedChunk] | None = None
        self._last_fused_clip_outputs: tuple[Tensor, Tensor] | None = None

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def has_pending_fused_clip(self) -> bool:
        return self._pending_fused_clip is not None

    def take_last_fused_clip_outputs(self) -> tuple[Tensor, Tensor] | None:
        out, self._last_fused_clip_outputs = self._last_fused_clip_outputs, None
        return out

    def try_prepare_fused_clip_step(self, params: Sequence[Tensor], max_norm: float | None) -> Tensor | None:
        """Arm single 1-launch persistent ``GradNorm + Clip + NonFinite + AdamWBF16`` on cached single-chunk CUDA plan."""
        if not inkling_router_lora_opt_enabled():
            return None
        plan = self._fused_plan
        if (
            plan is None
            or len(plan.chunks) != 1
            or plan.none_grad_params
            or plan.zero_numel_params
            or not self._plan_is_valid(plan)
        ):
            return None
        chunk = plan.chunks[0]
        if (
            chunk.param_idx_dev is None
            or chunk.sync_buf is None
            or chunk.partial_norm_sq is None
            or chunk.out_norm is None
            or chunk.out_scale is None
            or chunk.out_skip is None
        ):
            return None
        if len(params) == len(chunk.params) and all(a is b for a, b in zip(params, chunk.params, strict=True)):
            pass
        else:
            clipped = {id(p) for p in params if p.grad is not None}
            if clipped != chunk.param_id_set:
                return None
        uni = _uniform_chunk_step_hparams(chunk, self.state, step_delta=1)
        if uni is None:
            return None
        self._pending_fused_clip = (max_norm, chunk, uni)
        self._grad_scale = None
        return chunk.out_norm

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._pending_fused_clip = None
        self._last_fused_clip_outputs = None
        super().zero_grad(set_to_none=set_to_none)

    def _plan_is_valid(self, plan: _CachedFusedPlan) -> bool:
        if not self._use_triton or _launch_fused is not _DEFAULT_LAUNCH_FUSED:
            return False
        if len(self.param_groups) != len(plan.group_snapshots):
            return False
        for group, (c_group, c_params, c_names) in zip(self.param_groups, plan.group_snapshots, strict=True):
            if group is not c_group:
                return False
            gp = group["params"]
            if len(gp) != len(c_params) or tuple(group["param_names"]) != c_names:
                return False
            if any(a is not b for a, b in zip(gp, c_params, strict=True)):
                return False
        cuda_avail = torch.cuda.is_available()
        for dev, t_size in plan.table_size_by_device:
            if _tensors_per_launch(dev) != t_size:
                return False
            if dev.type == "cuda" and cuda_avail and torch.cuda.is_current_stream_capturing():
                return False
        state_map = self.state
        tensor_cls = torch.Tensor
        param_cls = torch.nn.Parameter
        bf16 = torch.bfloat16
        for p in plan.none_grad_params:
            if p.grad is not None or p not in state_map:
                return False
        for p in plan.zero_numel_params:
            if (
                p.grad is None
                or p not in state_map
                or p.dtype is not bf16
                or not p.is_cuda
                or to_local(p).numel() != 0
            ):
                return False
        for chunk in plan.chunks:
            for (p, g_ref, ea_ref, easq_ref, st_ref), (
                p_ptr,
                g_ptr,
                ea_ptr,
                easq_ptr,
                numel,
                p_dt,
                g_dt,
                ea_dt,
                easq_dt,
            ) in zip(chunk.fast_refs, chunk.expected_meta, strict=True):
                g = p.grad
                if g is None:
                    return False
                if (
                    g is g_ref
                    and (type(p) is param_cls or type(p) is tensor_cls)
                    and type(g) is tensor_cls
                    and st_ref is state_map.get(p)
                    and st_ref.get("exp_avg") is ea_ref
                    and st_ref.get("exp_avg_sq") is easq_ref
                    and p.data_ptr() == p_ptr
                    and g.data_ptr() == g_ptr
                    and ea_ref.data_ptr() == ea_ptr
                    and easq_ref.data_ptr() == easq_ptr
                ):
                    continue
                if p.dtype is not bf16 or not p.is_cuda:
                    return False
                st = state_map.get(p)
                if not st:
                    return False
                lp = p if (type(p) is param_cls or type(p) is tensor_cls) else to_local(p)
                lg = g if type(g) is tensor_cls else to_local(g)
                ea = st["exp_avg"]
                lea = ea if type(ea) is tensor_cls else to_local(ea)
                easq = st["exp_avg_sq"]
                leasq = easq if type(easq) is tensor_cls else to_local(easq)
                if (
                    lp.data_ptr() != p_ptr
                    or lg.data_ptr() != g_ptr
                    or lea.data_ptr() != ea_ptr
                    or leasq.data_ptr() != easq_ptr
                    or lp.numel() != numel
                    or lg.numel() != numel
                    or lea.numel() != numel
                    or leasq.numel() != numel
                    or lp.dtype is not p_dt
                    or lg.dtype is not g_dt
                    or lea.dtype is not ea_dt
                    or leasq.dtype is not easq_dt
                    or not (
                        lp.is_contiguous() and lg.is_contiguous() and lea.is_contiguous() and leasq.is_contiguous()
                    )
                ):
                    return False
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        pending_clip, self._pending_fused_clip = self._pending_fused_clip, None
        self._last_fused_clip_outputs = None
        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)
        plan = self._fused_plan
        if pending_clip is not None and plan is not None and skip is None and grad_scale is None:
            max_norm, chunk, uni = pending_clip
            if (
                chunk.index_dev is not None
                and chunk.param_idx_dev is not None
                and chunk.sync_buf is not None
                and chunk.partial_norm_sq is not None
                and chunk.out_norm is not None
                and chunk.out_scale is not None
                and chunk.out_skip is not None
            ):
                for st in chunk.state_dicts:
                    st["step"] += 1
                step_hash_i64, beta1, beta2, step_size, bc2_sqrt, eps, wd_factor, omb1, omb2 = uni
                p0, ea0, easq0 = chunk.base_tensors
                g0 = to_local(chunk.params[0].grad)
                has_clip = bool(max_norm) and 0 < float(max_norm) < math.inf
                n_ctas = min(chunk.num_programs, _FUSED_STEP_MAX_CTAS)
                n_ctas_pad = max(16, triton.next_power_of_2(n_ctas))
                _fused_norm_clip_adam_bf16_sr_kernel[(n_ctas,)](
                    p0,
                    g0,
                    ea0,
                    easq0,
                    chunk.index_dev,
                    chunk.param_idx_dev,
                    chunk.partial_norm_sq,
                    chunk.sync_buf,
                    chunk.out_norm,
                    chunk.out_scale,
                    chunk.out_skip,
                    len(chunk.params),
                    chunk.num_programs,
                    step_hash_i64,
                    float(max_norm) if has_clip else 1.0,
                    beta1,
                    beta2,
                    step_size,
                    bc2_sqrt,
                    eps,
                    wd_factor,
                    omb1,
                    omb2,
                    HAS_CLIP=has_clip,
                    TABLE_SIZE=chunk.table_size,
                    BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                    BLOCK_SIZE=SR_BLOCK_SIZE,
                    N_CTAS_PAD=n_ctas_pad,
                    num_warps=_ADAM_NUM_WARPS,
                    maxnreg=_FUSED_STEP_MAX_REGISTERS,
                    **chunk.spec_kwargs,
                )
                if plan.fused_params:
                    torch.autograd.graph.increment_version(plan.fused_params)
                self._last_fused_clip_outputs = (chunk.out_norm, chunk.out_skip.view(torch.bool))
                return loss
        if plan is not None and self._plan_is_valid(plan):
            state_map = self.state
            for p in plan.none_grad_params:
                state_map[p]["step"] += 1
            for p in plan.zero_numel_params:
                state_map[p]["step"] += 1
            for chunk in plan.chunks:
                for p in chunk.params:
                    state_map[p]["step"] += 1
                _step_cached_chunk(chunk, state_map, grad_scale, skip)
            if plan.fused_params:
                torch.autograd.graph.increment_version(plan.fused_params)
            return loss
        self._fused_plan = None

        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_groups: dict[tuple, list[dict]] = defaultdict(list)
        pending_names: dict[tuple, list[str]] = defaultdict(list)
        fused_params = []
        none_grad_params = []
        zero_numel_params = []
        cached_chunks: list[_CachedFusedChunk] = []
        table_size_by_device: dict[torch.device, int] = {}
        can_cache = self._use_triton and _launch_fused is _DEFAULT_LAUNCH_FUSED
        cuda_avail = torch.cuda.is_available()

        def _flush_launch(key: tuple) -> None:
            nonlocal can_cache
            launch = pending[key]
            groups_k = pending_groups[key]
            names_k = pending_names[key]
            index_host, index_dev, hparams_dev, num_programs, table_size = _fused_adam_bf16_step(
                launch, grad_scale, skip
            )
            if can_cache:
                dev = launch[0].tensors[0].device
                if dev.type == "cuda" and cuda_avail and torch.cuda.is_current_stream_capturing():
                    can_cache = False
                else:
                    table_size_by_device[dev] = table_size
                    cached_chunks.append(
                        _CachedFusedChunk(
                            launch,
                            groups_k,
                            names_k,
                            index_host,
                            index_dev if dev.type == "cuda" and cuda_avail else None,
                            hparams_dev if dev.type == "cuda" and cuda_avail else None,
                            num_programs,
                            table_size,
                            self.state,
                        )
                    )
            launch.clear()
            groups_k.clear()
            names_k.clear()

        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            beta1, beta2 = group["betas"]
            one_minus_b1, one_minus_b2 = 1.0 - beta1, 1.0 - beta2
            step_hparams_cache: dict[int, tuple[float, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                if p.grad is None:
                    none_grad_params.append(p)
                    continue

                if p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    st_step = state["step"]
                    tensors = (
                        to_local(p),
                        to_local(p.grad),
                        to_local(state["exp_avg"]),
                        to_local(state["exp_avg_sq"]),
                    )
                    if not tensors[0].numel():
                        zero_numel_params.append(p)
                        continue
                    hp = step_hparams_cache.get(st_step)
                    if hp is None:
                        hp = (*_step_hparams(group, st_step), one_minus_b1, one_minus_b2)
                        step_hparams_cache[st_step] = hp
                    seed = sr_seed_pair(_SR_KEY, st_step, sr_param_index(name))[0]
                    update = _FusedUpdate(p, tensors, hp, seed, _divisibility(tensors))
                    key = update.group_key
                    launch = pending[key]
                    launch.append(update)
                    pending_groups[key].append(group)
                    pending_names[key].append(name)
                    if len(launch) == _tensors_per_launch(tensors[0].device):
                        _flush_launch(key)
                    continue
                can_cache = False
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), grad_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for key, launch in pending.items():
            if launch:
                _flush_launch(key)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        if can_cache and cached_chunks:
            self._fused_plan = _CachedFusedPlan(
                group_snapshots=tuple((g, tuple(g["params"]), tuple(g["param_names"])) for g in self.param_groups),
                none_grad_params=tuple(none_grad_params),
                zero_numel_params=tuple(zero_numel_params),
                fused_params=fused_params,
                chunks=tuple(cached_chunks),
                table_size_by_device=tuple(table_size_by_device.items()),
            )
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
