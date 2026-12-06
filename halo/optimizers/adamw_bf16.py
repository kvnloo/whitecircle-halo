"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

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

from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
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
# B200 (sm_100), B300 (sm_103), and Blackwell workstation RTX PRO 6000 (sm_120). The kernel uses no shared memory and
# 32 regs/thread (6 blocks/SM = 100% occupancy on sm_120's 1,536-thread SMs) with no sm_100-only instructions. Elsewhere
# each launch steps one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3), (12, 0)})
_MAX_PINNED_STAGING_SLOTS = 4
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
_SR_SEED_MASK = (1 << 30) - 1
_MASK64 = (1 << 64) - 1
_SM64_C1 = 0x9E3779B97F4A7C15
_SM64_C2 = 0xBF58476D1CE4E5B9
_SM64_C3 = 0x94D049BB133111EB
# Rows of base_hparams_dev ([5, N] float64): step-independent group schedule inputs copied async before replay.
_BASE_ROW_LR = 0
_BASE_ROW_BETA1 = 1
_BASE_ROW_BETA2 = 2
_BASE_ROW_EPS = 3
_BASE_ROW_WD = 4
_BASE_HPARAM_ROWS = 5

# Event-guarded reusable pinned staging buffers for async H2D metadata copies (avoids per-step cudaHostAlloc syscalls).
_pinned_staging: dict[tuple[tuple[int, ...], torch.dtype], list[tuple[torch.cuda.Event, Tensor]]] = defaultdict(list)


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


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _acquire_pinned_slot(shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.cuda.Event, Tensor]:
    slots = _pinned_staging[(shape, dtype)]
    for idx, (ev, _buf) in enumerate(slots):
        if ev.query():
            return slots.pop(idx)
    return torch.cuda.Event(), torch.empty(shape, dtype=dtype, pin_memory=True)


def _release_pinned_slot(shape: tuple[int, ...], dtype: torch.dtype, ev: torch.cuda.Event, buf: Tensor) -> None:
    slots = _pinned_staging[(shape, dtype)]
    if len(slots) < _MAX_PINNED_STAGING_SLOTS:
        slots.append((ev, buf))


def _copy_to_device_pinned(host_tensor: Tensor, device: torch.device) -> Tensor:
    """Copy a small host metadata table to ``device`` asynchronously using an event-guarded reusable pinned buffer."""
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return (
            host_tensor.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else host_tensor.to(device)
        )
    shape = tuple(host_tensor.shape)
    ev, buf = _acquire_pinned_slot(shape, host_tensor.dtype)
    buf.copy_(host_tensor)
    dev = buf.to(device, non_blocking=True)
    ev.record(torch.cuda.current_stream(device))
    _release_pinned_slot(shape, host_tensor.dtype, ev, buf)
    return dev


def _copy_into_device_pinned(host_tensor: Tensor, dst_dev: Tensor) -> None:
    """Copy ``host_tensor`` into an existing static ``dst_dev`` buffer asynchronously via reusable pinned memory."""
    device = dst_dev.device
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        dst_dev.copy_(host_tensor, non_blocking=device.type == "cuda")
        return
    shape = tuple(host_tensor.shape)
    ev, buf = _acquire_pinned_slot(shape, host_tensor.dtype)
    buf.copy_(host_tensor)
    dst_dev.copy_(buf, non_blocking=True)
    ev.record(torch.cuda.current_stream(device))
    _release_pinned_slot(shape, host_tensor.dtype, ev, buf)


def _fused_adam_bf16_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    # A pageable copy would synchronize the stream at the step's head.
    index = _copy_to_device_pinned(index, device)
    hparams = _copy_to_device_pinned(hparams, device)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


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


def _u64_to_i64(value: int) -> int:
    """Reinterpret an unsigned 64-bit integer as signed int64 with identical two's-complement bit pattern."""
    masked = value & _MASK64
    return masked - (1 << 64) if masked >= (1 << 63) else masked


class _FusedGraphLaunch(NamedTuple):
    updates: tuple[_FusedUpdate, ...]
    param_meta: tuple[tuple[dict, Tensor, str], ...]
    index_dev: Tensor
    hparams_dev: Tensor
    base_hparams_dev: Tensor
    param_idx_dev: Tensor
    num_programs: int
    table_size: int


class _FP32GraphParam(NamedTuple):
    group: dict
    param: Tensor
    name: str
    p_data: Tensor
    grad: Tensor
    exp_avg: Tensor
    exp_avg_sq: Tensor
    has_weight_decay: bool


class AdamWBF16GraphPlan:
    """Static-buffer CUDA Graph plan for :class:`AdamWBF16`.

    Holds fixed-address device tables (``index_dev``, ``hparams_dev``, ``base_hparams_dev``) and shares the
    optimizer-owned 0-dim ``opt_step_dev`` counter across all cached shape plans. :meth:`prepare_next_step` copies
    only step-independent schedule hyperparameters (``lr``, ``betas``, ``eps``, ``weight_decay``) asynchronously
    from host, while :meth:`record_step` computes ``eff_step = opt_step_dev + 1``, exact FP64-to-FP32 bias
    corrections, and SplitMix64 SR seeds on-device and increments ``opt_step_dev`` once when ``skip`` is unset.
    """

    def __init__(
        self,
        optimizer: "AdamWBF16",
        fused_launches: tuple[_FusedGraphLaunch, ...],
        fp32_params: tuple[_FP32GraphParam, ...],
        fp32_hparams_dev: Tensor | None,
        fp32_base_hparams_dev: Tensor | None,
        opt_step_dev: Tensor,
        fused_params: tuple[Tensor, ...],
        grad_scale_buf: Tensor | None,
        skip_buf: Tensor | None,
        device: torch.device,
    ) -> None:
        self.optimizer = optimizer
        self.fused_launches = fused_launches
        self.fp32_params = fp32_params
        self.fp32_hparams_dev = fp32_hparams_dev
        self.fp32_base_hparams_dev = fp32_base_hparams_dev
        self.opt_step_dev = opt_step_dev
        self.fused_params = fused_params
        self.grad_scale_buf = grad_scale_buf
        self.skip_buf = skip_buf
        self.device = device
        # Pre-allocated 0-dim device constants (zero host-to-device scalar copies inside graph capture).
        self._one_i64 = torch.ones((), dtype=torch.int64, device=device)
        self._one_f64 = torch.ones((), dtype=torch.float64, device=device)
        self._sm_c1 = torch.tensor(_u64_to_i64(_SM64_C1), dtype=torch.int64, device=device)
        self._sm_c2 = torch.tensor(_u64_to_i64(_SM64_C2), dtype=torch.int64, device=device)
        self._sm_c3 = torch.tensor(_u64_to_i64(_SM64_C3), dtype=torch.int64, device=device)
        self._sm_m30 = torch.tensor((1 << 34) - 1, dtype=torch.int64, device=device)
        self._sm_m27 = torch.tensor((1 << 37) - 1, dtype=torch.int64, device=device)
        self._sm_m31 = torch.tensor((1 << 33) - 1, dtype=torch.int64, device=device)
        self._sm_sr_mask = torch.tensor(_SR_SEED_MASK, dtype=torch.int64, device=device)
        self._sm_key = torch.tensor(_SR_KEY, dtype=torch.int64, device=device)
        self._neg_zero = torch.full((), -0.0, dtype=torch.float32, device=device) if fp32_params else None
        self._one = torch.ones((), dtype=torch.float32, device=device) if fp32_params else None
        self._inf = torch.full((), math.inf, dtype=torch.float32, device=device) if fp32_params else None
        self._last_group_hparams: tuple[tuple[float, float, float, float, float], ...] | None = None
        self._all_params: tuple[Tensor, ...] = tuple(p for group in optimizer.param_groups for p in group["params"])
        self._state_dicts: tuple[dict[str, Any], ...] = tuple(optimizer.state[p] for p in self._all_params)
        self._fused_params_list: list[Tensor] = list(fused_params)

    @property
    def num_active_params(self) -> int:
        return sum(len(launch.updates) for launch in self.fused_launches) + len(self.fp32_params)

    def _splitmix64_device(self, x: Tensor) -> Tensor:
        """Bit-exact unsigned 64-bit SplitMix64 on device using two's-complement int64 + masked logical shifts."""
        x = x + self._sm_c1
        x = (x ^ ((x >> 30) & self._sm_m30)) * self._sm_c2
        x = (x ^ ((x >> 27) & self._sm_m27)) * self._sm_c3
        return x ^ ((x >> 31) & self._sm_m31)

    def _compute_seeds_device(self, eff_step: Tensor, param_idx: Tensor) -> Tensor:
        """Device-side ``sr_seed_pair(_SR_KEY, eff_step, param_idx)[0]`` matching host SplitMix64 bit-for-bit."""
        mixed = self._splitmix64_device(self._splitmix64_device(self._sm_key ^ eff_step) ^ param_idx)
        return mixed & self._sm_sr_mask

    def _compute_hparams_device(self, base_hparams: Tensor, eff_step: Tensor, dst_hparams: Tensor) -> None:
        """Compute FP64 bias-corrected AdamW hyperparameters on device and write FP32 rows into ``dst_hparams``."""
        lr = base_hparams[_BASE_ROW_LR]
        beta1 = base_hparams[_BASE_ROW_BETA1]
        beta2 = base_hparams[_BASE_ROW_BETA2]
        eps = base_hparams[_BASE_ROW_EPS]
        wd = base_hparams[_BASE_ROW_WD]
        step_f64 = eff_step.to(torch.float64)

        step_size = lr / (self._one_f64 - torch.pow(beta1, step_f64))
        bc2_sqrt = torch.sqrt(self._one_f64 - torch.pow(beta2, step_f64))
        wd_factor = self._one_f64 - lr * wd
        one_minus_beta1 = self._one_f64 - beta1
        one_minus_beta2 = self._one_f64 - beta2

        dst_hparams[_ROW_BETA1.value].copy_(beta1.to(torch.float32))
        dst_hparams[_ROW_BETA2.value].copy_(beta2.to(torch.float32))
        dst_hparams[_ROW_STEP_SIZE.value].copy_(step_size.to(torch.float32))
        dst_hparams[_ROW_BC2_SQRT.value].copy_(bc2_sqrt.to(torch.float32))
        dst_hparams[_ROW_EPS.value].copy_(eps.to(torch.float32))
        dst_hparams[_ROW_WD_FACTOR.value].copy_(wd_factor.to(torch.float32))
        dst_hparams[_ROW_ONE_MINUS_BETA1.value].copy_(one_minus_beta1.to(torch.float32))
        dst_hparams[_ROW_ONE_MINUS_BETA2.value].copy_(one_minus_beta2.to(torch.float32))

    def prepare_next_step(self) -> None:
        """Copy live step-independent schedule hyperparameters (lr, betas, eps, wd) into static device buffers async.

        Skips host tensor construction and H2D copies completely when every parameter group's hyperparameters match
        the last copied snapshot (e.g. constant learning-rate schedules).
        """
        snapshot = tuple(
            (
                float(group["lr"]),
                float(group["betas"][0]),
                float(group["betas"][1]),
                float(group["eps"]),
                float(group["weight_decay"]),
            )
            for group in self.optimizer.param_groups
        )
        if snapshot == self._last_group_hparams:
            return
        for launch in self.fused_launches:
            rows = [
                (
                    float(group["lr"]),
                    float(group["betas"][0]),
                    float(group["betas"][1]),
                    float(group["eps"]),
                    float(group["weight_decay"]),
                )
                for group, _, _ in launch.param_meta
            ]
            base_host = torch.tensor(list(zip(*rows, strict=True)), dtype=torch.float64)
            _copy_into_device_pinned(base_host, launch.base_hparams_dev)

        if self.fp32_params and self.fp32_base_hparams_dev is not None:
            fp32_rows = [
                (
                    float(fp.group["lr"]),
                    float(fp.group["betas"][0]),
                    float(fp.group["betas"][1]),
                    float(fp.group["eps"]),
                    float(fp.group["weight_decay"]),
                )
                for fp in self.fp32_params
            ]
            fp32_base_host = torch.tensor(list(zip(*fp32_rows, strict=True)), dtype=torch.float64)
            _copy_into_device_pinned(fp32_base_host, self.fp32_base_hparams_dev)
        self._last_group_hparams = snapshot

    @torch.no_grad()
    def record_step(self, *, skip_override: Tensor | None = None) -> None:
        """Compute step-dependent seeds/bias corrections on device, launch optimizer kernels, and conditionally advance
        the shared ``opt_step_dev`` once only when ``skip`` is False (safe inside CUDA Graph capture).

        Passing ``skip_override=torch.tensor(True, dtype=torch.bool, device=...)`` lets side-stream warmup execute the
        exact same compiled kernels without modifying live parameters, moments, or ``opt_step_dev``.
        """
        skip = skip_override if skip_override is not None else self.skip_buf
        eff_step = self.opt_step_dev + self._one_i64
        for launch in self.fused_launches:
            launch.index_dev[_ROW_SEED.value].copy_(self._compute_seeds_device(eff_step, launch.param_idx_dev))
            self._compute_hparams_device(launch.base_hparams_dev, eff_step, launch.hparams_dev)
            _launch_fused(
                launch.updates,
                launch.index_dev,
                launch.hparams_dev,
                launch.num_programs,
                self.grad_scale_buf,
                skip,
                launch.table_size,
            )

        if self.fp32_params and self.fp32_hparams_dev is not None and self.fp32_base_hparams_dev is not None:
            self._compute_hparams_device(self.fp32_base_hparams_dev, eff_step, self.fp32_hparams_dev)
            for idx, fp in enumerate(self.fp32_params):
                beta1 = self.fp32_hparams_dev[_ROW_BETA1.value, idx]
                beta2 = self.fp32_hparams_dev[_ROW_BETA2.value, idx]
                step_size = self.fp32_hparams_dev[_ROW_STEP_SIZE.value, idx]
                bc2_sqrt = self.fp32_hparams_dev[_ROW_BC2_SQRT.value, idx]
                eps = self.fp32_hparams_dev[_ROW_EPS.value, idx]
                wd_factor = self.fp32_hparams_dev[_ROW_WD_FACTOR.value, idx]
                one_minus_beta1 = self.fp32_hparams_dev[_ROW_ONE_MINUS_BETA1.value, idx]
                one_minus_beta2 = self.fp32_hparams_dev[_ROW_ONE_MINUS_BETA2.value, idx]

                grad_fp32 = _scaled_grad(fp.grad, self.grad_scale_buf).float()
                if skip is not None:
                    grad_fp32 = torch.where(skip, self._neg_zero, grad_fp32)
                    ea_decay = torch.where(skip, self._one, beta1)
                    easq_decay = torch.where(skip, self._one, beta2)
                    p_decay = torch.where(skip, self._one, wd_factor)
                    denom_eps = torch.where(skip, self._inf, eps)
                else:
                    ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps

                fp.exp_avg.mul_(ea_decay).add_(grad_fp32 * one_minus_beta1)
                fp.exp_avg_sq.mul_(easq_decay).add_(grad_fp32 * grad_fp32 * one_minus_beta2)
                if fp.has_weight_decay:
                    fp.p_data.mul_(p_decay)
                denom = (fp.exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                fp.p_data.add_((fp.exp_avg / denom) * (-step_size))

        if skip is not None:
            torch.where(skip, self.opt_step_dev, eff_step, out=self.opt_step_dev)
        else:
            self.opt_step_dev.copy_(eff_step)

    def commit_host_step(self, *, record_skip_rollback: bool = True) -> None:
        """Advance host-side step counters after ``graph.replay()`` with zero per-step dict allocations."""
        opt = self.optimizer
        if self._all_params and opt.state.get(self._all_params[0]) is not self._state_dicts[0]:
            refreshed: list[dict[str, Any]] = []
            for p in self._all_params:
                st = opt.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                refreshed.append(st)
            self._state_dicts = tuple(refreshed)
        if record_skip_rollback and self.skip_buf is not None:
            opt._fast_step_rollback = self._state_dicts
            opt._state_before_step = None
        for st in self._state_dicts:
            st["step"] += 1
        if self._fused_params_list:
            torch.autograd.graph.increment_version(self._fused_params_list)
        opt._opt_called = True


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_100/103/120 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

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
        # Single shared 0-dim int64 device step counter reused by every cached CUDA Graph shape plan.
        self._graph_opt_step_dev: Tensor | None = None

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        if self._graph_opt_step_dev is not None:
            steps = {int(s["step"]) for s in self.state.values() if isinstance(s, dict) and "step" in s}
            if len(steps) == 1:
                self._graph_opt_step_dev.fill_(next(iter(steps)))
            else:
                self._graph_opt_step_dev = None

    def _shared_graph_opt_step_dev(self, device: torch.device, step: int) -> Tensor:
        """Return this optimizer's single fixed-address 0-dim ``opt_step_dev`` tensor on ``device``.

        Reuses an existing tensor on ``device`` untouched so every cached shape plan and eager fallback step shares
        one monotonic on-device counter even if a previous skipped-step verdict has not yet settled on host.
        """
        if self._graph_opt_step_dev is None or self._graph_opt_step_dev.device != device:
            self._graph_opt_step_dev = torch.tensor(step, dtype=torch.int64, device=device)
        return self._graph_opt_step_dev

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def build_cuda_graph_plan(
        self,
        *,
        grad_scale_buf: Tensor | None = None,
        skip_buf: Tensor | None = None,
    ) -> AdamWBF16GraphPlan | None:
        """Build a static-buffer :class:`AdamWBF16GraphPlan` over parameters that currently hold ``p.grad``.

        Returns ``None`` if any active parameter uses an unsupported layout (DTensor, non-contiguous, or non-Triton
        bf16), allowing the caller to fall back cleanly.
        """
        self._grad_scale = None
        pending: dict[tuple, list[tuple[_FusedUpdate, tuple[dict, Tensor, str]]]] = defaultdict(list)
        fused_launches: list[_FusedGraphLaunch] = []
        fused_params: list[Tensor] = []
        fp32_params: list[_FP32GraphParam] = []
        device: torch.device | None = None

        def _flush_group(items: list[tuple[_FusedUpdate, tuple[dict, Tensor, str]]]) -> None:
            updates = tuple(u for u, _ in items)
            meta = tuple(m for _, m in items)
            dev = updates[0].tensors[0].device
            index_host, hparams_host, num_programs = _launch_tables(updates)
            index_dev = index_host.to(dev)
            hparams_dev = hparams_host.to(dev)
            base_hparams_dev = torch.zeros((_BASE_HPARAM_ROWS, len(meta)), dtype=torch.float64, device=dev)
            param_idx_dev = torch.tensor(
                [_u64_to_i64(sr_param_index(name)) for _, _, name in meta], dtype=torch.int64, device=dev
            )
            fused_launches.append(
                _FusedGraphLaunch(
                    updates=updates,
                    param_meta=meta,
                    index_dev=index_dev,
                    hparams_dev=hparams_dev,
                    base_hparams_dev=base_hparams_dev,
                    param_idx_dev=param_idx_dev,
                    num_programs=num_programs,
                    table_size=_tensors_per_launch(dev),
                )
            )

        active_steps: set[int] = set()
        for group in self.param_groups:
            for p, name in zip(group["params"], group["param_names"], strict=True):
                if hasattr(p, "_local_tensor"):
                    return None
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                if p.grad is None:
                    continue
                if hasattr(p.grad, "_local_tensor") or not p.is_contiguous() or not p.grad.is_contiguous():
                    return None
                if device is None:
                    device = p.device
                elif p.device != device:
                    return None
                active_steps.add(int(state["step"]))

                if p.dtype == torch.bfloat16:
                    if not (self._use_triton and p.is_cuda):
                        return None
                    fused_params.append(p)
                    if not p.numel():
                        continue
                    placeholder_state = {**state, "step": state["step"] + 1}
                    update = _fused_update(p, name, placeholder_state, group)
                    bucket = pending[update.group_key]
                    bucket.append((update, (group, p, name)))
                    if len(bucket) == _tensors_per_launch(p.device):
                        _flush_group(bucket)
                        bucket.clear()
                elif p.dtype == torch.float32:
                    fp32_params.append(
                        _FP32GraphParam(
                            group=group,
                            param=p,
                            name=name,
                            p_data=to_local(p).detach(),
                            grad=to_local(p.grad),
                            exp_avg=to_local(state["exp_avg"]),
                            exp_avg_sq=to_local(state["exp_avg_sq"]),
                            has_weight_decay=group["weight_decay"] != 0.0,
                        )
                    )
                else:
                    return None

        for bucket in pending.values():
            if bucket:
                _flush_group(bucket)

        if device is None or (not fused_launches and not fp32_params) or len(active_steps) != 1:
            return None

        opt_step_dev = self._shared_graph_opt_step_dev(device, next(iter(active_steps)))
        fp32_hparams_dev = (
            torch.zeros((8, len(fp32_params)), dtype=torch.float32, device=device) if fp32_params else None
        )
        fp32_base_hparams_dev = (
            torch.zeros((_BASE_HPARAM_ROWS, len(fp32_params)), dtype=torch.float64, device=device)
            if fp32_params
            else None
        )
        plan = AdamWBF16GraphPlan(
            optimizer=self,
            fused_launches=tuple(fused_launches),
            fp32_params=tuple(fp32_params),
            fp32_hparams_dev=fp32_hparams_dev,
            fp32_base_hparams_dev=fp32_base_hparams_dev,
            opt_step_dev=opt_step_dev,
            fused_params=tuple(fused_params),
            grad_scale_buf=grad_scale_buf,
            skip_buf=skip_buf,
            device=device,
        )
        plan.prepare_next_step()
        return plan

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        fused_params = []
        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                if p.grad is None:
                    continue

                if p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    update = _fused_update(p, name, state, group)
                    if not update.tensors[0].numel():
                        continue
                    launch = pending[update.group_key]
                    launch.append(update)
                    if len(launch) == _tensors_per_launch(update.tensors[0].device):
                        _fused_adam_bf16_step(launch, grad_scale, skip)
                        launch.clear()
                    continue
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

        for launch in pending.values():
            if launch:
                _fused_adam_bf16_step(launch, grad_scale, skip)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        if self._graph_opt_step_dev is not None:
            # Keep the shared device counter synchronized when an eager fallback step runs between graph replays.
            eff = self._graph_opt_step_dev + 1
            if skip is not None:
                skip_on_dev = skip.to(device=self._graph_opt_step_dev.device)
                torch.where(skip_on_dev, self._graph_opt_step_dev, eff, out=self._graph_opt_step_dev)
            else:
                self._graph_opt_step_dev.copy_(eff)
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
