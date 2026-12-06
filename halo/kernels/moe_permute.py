"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount

try:
    import cuda.bindings.driver as _cuda_driver
    import cutlass as _cutlass
    import cutlass.cute as _cute
    import cutlass.utils as _cutlass_utils
    from cutlass import BFloat16 as _CuteBF16
    from cutlass import Float32 as _CuteFloat32
    from cutlass import Int64 as _CuteInt64
    from quack.compile_utils import make_fake_stream as _quack_make_fake_stream

    _HAS_CUTE_GATHER_REDUCE = True
except Exception:
    _cuda_driver = None
    _cutlass = None
    _cute = None
    _cutlass_utils = None
    _CuteBF16 = None
    _CuteFloat32 = None
    _CuteInt64 = None
    _quack_make_fake_stream = None
    _HAS_CUTE_GATHER_REDUCE = False

_BLOCK_H = 1024
_VEC_BLOCK_H = 256
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16

_sm120_cap_cache: dict[int, bool] = {}
_gather_reduce_h2304_cache: dict[tuple[int, int, bool], object] = {}


def _is_sm120_device(device_idx: int) -> bool:
    cached = _sm120_cap_cache.get(device_idx)
    if cached is not None:
        return cached
    try:
        ok = torch.cuda.is_available() and torch.cuda.get_device_capability(device_idx) == (12, 0)
    except Exception:
        ok = False
    _sm120_cap_cache[device_idx] = ok
    return ok


if _HAS_CUTE_GATHER_REDUCE:

    class _GatherReduceH2304Sm120:
        """SM120 CuTe-DSL fused gather-reduce for exact ``H=2304`` (288 thr = 9 warps, 1 CTA/row, 8x LDG.E.128)."""

        def __init__(self, top_k: int = 8, has_weight: bool = True):
            self.top_k = top_k
            self.has_weight = has_weight
            self.num_threads = 288

        @_cute.jit
        def __call__(
            self,
            mSrc: _cute.Tensor,
            mW: _cute.Tensor,
            mInv: _cute.Tensor,
            mOut: _cute.Tensor,
            n_src: _CuteInt64,
            stream: _cuda_driver.CUstream = None,
        ):
            n_out = _cute.size(mOut.shape[0])
            tk = self.top_k
            s_idx_t = _cute.struct.MemRange[_CuteInt64, tk]
            s_w_t = _cute.struct.MemRange[_CuteFloat32, tk]

            @_cute.struct
            class Shared:
                s_idx: s_idx_t
                s_w: s_w_t

            self.kernel(mSrc, mW, mInv, mOut, n_src, Shared).launch(
                grid=(n_out, 1, 1), block=(self.num_threads, 1, 1), stream=stream
            )

        @_cute.kernel
        def kernel(
            self,
            mSrc: _cute.Tensor,
            mW: _cute.Tensor,
            mInv: _cute.Tensor,
            mOut: _cute.Tensor,
            n_src: _CuteInt64,
            Shared: _cutlass.Constexpr,
        ):
            row, _, _ = _cute.arch.block_idx()
            tid, _, _ = _cute.arch.thread_idx()
            tk = self.top_k
            smem = _cutlass_utils.SmemAllocator()
            st = smem.allocate(Shared)
            s_idx = st.s_idx.get_tensor(_cute.make_layout((tk,), stride=(1,)))
            s_w = st.s_w.get_tensor(_cute.make_layout((tk,), stride=(1,)))

            if tid < tk:
                idx = mInv[row, tid]
                s_idx[tid] = idx
                if _cutlass.const_expr(self.has_weight):
                    if idx < n_src:
                        s_w[tid] = _CuteFloat32(mW[idx])
                    else:
                        s_w[tid] = _CuteFloat32(0.0)
            _cute.arch.barrier()

            acc = _cute.make_rmem_tensor((8,), _CuteFloat32)
            for i in _cutlass.range_constexpr(8):
                acc[i] = _CuteFloat32(0.0)

            g2r_atom = _cute.make_copy_atom(
                _cute.nvgpu.common.CopyG2ROp(),
                _CuteBF16,
                num_bits_per_copy=128,
                load_cache_mode=_cute.nvgpu.common.LoadCacheMode.STREAMING,
            )
            rBuf = _cute.make_rmem_tensor((8,), _CuteBF16)
            for k in _cutlass.range_constexpr(tk):
                src_row = s_idx[k]
                if src_row < n_src:
                    _cute.copy(g2r_atom, _cute.local_tile(mSrc[src_row, None], (8,), (tid,)), rBuf)
                    rV = rBuf.load().to(_CuteFloat32)
                    if _cutlass.const_expr(self.has_weight):
                        wk = s_w[k]
                        for i in _cutlass.range_constexpr(8):
                            acc[i] = acc[i] + rV[i] * wk
                    else:
                        for i in _cutlass.range_constexpr(8):
                            acc[i] = acc[i] + rV[i]

            rOut = _cute.make_rmem_tensor((8,), _CuteBF16)
            for i in _cutlass.range_constexpr(8):
                rOut[i] = _CuteBF16(acc[i])
            _cute.local_tile(mOut[row, None], (8,), (tid,)).store(rOut.load())


def _get_gather_reduce_h2304_cute(top_k: int, has_weight: bool, device_idx: int):
    key = (device_idx, top_k, has_weight)
    compiled = _gather_reduce_h2304_cache.get(key)
    if compiled is False:
        return None
    if compiled is not None:
        return compiled
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        k_obj = _GatherReduceH2304Sm120(top_k=top_k, has_weight=has_weight)
        sym_nsrc = _cute.sym_int()
        sym_nout = _cute.sym_int()
        f_src = _cute.runtime.make_fake_tensor(_CuteBF16, (sym_nsrc, 2304), stride=(2304, 1), assumed_align=16)
        f_w = _cute.runtime.make_fake_tensor(_CuteBF16, (sym_nsrc,), stride=(1,), assumed_align=16)
        f_inv = _cute.runtime.make_fake_tensor(_CuteInt64, (sym_nout, top_k), stride=(top_k, 1), assumed_align=16)
        f_out = _cute.runtime.make_fake_tensor(_CuteBF16, (sym_nout, 2304), stride=(2304, 1), assumed_align=16)
        compiled = _cute.compile(
            k_obj,
            f_src,
            f_w,
            f_inv,
            f_out,
            _CuteInt64(0),
            _quack_make_fake_stream(),
            options="--enable-tvm-ffi --gpu-arch sm_120a",
        )
    except Exception:
        _gather_reduce_h2304_cache[key] = False
        return None
    _gather_reduce_h2304_cache[key] = compiled
    return compiled


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    col_base = tl.program_id(1) * BLOCK_H
    cols = tl.max_contiguous(tl.multiple_of(col_base + tl.arange(0, BLOCK_H), 16), 16)
    h64 = hidden.to(tl.int64)
    if EVEN_H:
        tl.assume(hidden % 8 == 0)
        h64 = tl.multiple_of(h64, 8)
    col_mask = None if EVEN_H else (cols < hidden)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        src_base = src_ptr + (tl.multiple_of(src_row.to(tl.int64) * h64, 8) if EVEN_H else src_row.to(tl.int64) * h64)
        if EVEN_H:
            vals = tl.load(src_base + cols, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            vals = tl.load(src_base + cols, mask=col_mask & valid, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    out_base = out_ptr + (tl.multiple_of(row * h64, 8) if EVEN_H else row * h64)
    out_vals = acc.to(out_ptr.dtype.element_ty)
    if EVEN_H:
        tl.store(out_base + cols, out_vals)
    else:
        tl.store(out_base + cols, out_vals, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
    ALIGNED_GO: tl.constexpr = False,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    go_stride = tl.multiple_of(grad_out_stride.to(tl.int64), 8) if ALIGNED_GO else grad_out_stride.to(tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * go_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


@triton.jit(do_not_specialize=["n_sorted", "recv_N"])
def _build_inv_map_scatter_kernel(
    sorted_tok_ptr,
    counts_ptr,
    inv_map_ptr,
    n_sorted,
    recv_N,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Atomic per-token slot scatter into ``inv_map[r, slot] = i`` (zero argsort, sync-free)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_sorted
    r = tl.load(sorted_tok_ptr + offs, mask=mask, other=0)
    slot = tl.atomic_add(counts_ptr + r, 1, mask=mask)
    valid = mask & (slot < WIDTH)
    tl.store(inv_map_ptr + r.to(tl.int64) * WIDTH + slot.to(tl.int64), offs.to(tl.int64), mask=valid)


@triton.jit
def _cswap_i64(a, b):
    return tl.minimum(a, b), tl.maximum(a, b)


@triton.jit(do_not_specialize=["recv_N", "n_sorted"])
def _sort_inv_map_w8_kernel(
    inv_map_ptr,
    counts_ptr,
    recv_N,
    n_sorted,
    BLOCK_R: tl.constexpr,
):
    """19-op Batcher odd-even mergesort per 8-wide row with count-masked ``n_sorted`` sentinels (bit-exact)."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    mask = rows < recv_N
    cnt = tl.load(counts_ptr + rows, mask=mask, other=0)
    base = rows.to(tl.int64) * 8
    ns64 = n_sorted.to(tl.int64)
    v0 = tl.load(inv_map_ptr + base + 0, mask=mask & (cnt > 0), other=ns64)
    v1 = tl.load(inv_map_ptr + base + 1, mask=mask & (cnt > 1), other=ns64)
    v2 = tl.load(inv_map_ptr + base + 2, mask=mask & (cnt > 2), other=ns64)
    v3 = tl.load(inv_map_ptr + base + 3, mask=mask & (cnt > 3), other=ns64)
    v4 = tl.load(inv_map_ptr + base + 4, mask=mask & (cnt > 4), other=ns64)
    v5 = tl.load(inv_map_ptr + base + 5, mask=mask & (cnt > 5), other=ns64)
    v6 = tl.load(inv_map_ptr + base + 6, mask=mask & (cnt > 6), other=ns64)
    v7 = tl.load(inv_map_ptr + base + 7, mask=mask & (cnt > 7), other=ns64)
    v0, v1 = _cswap_i64(v0, v1)
    v2, v3 = _cswap_i64(v2, v3)
    v4, v5 = _cswap_i64(v4, v5)
    v6, v7 = _cswap_i64(v6, v7)
    v0, v2 = _cswap_i64(v0, v2)
    v1, v3 = _cswap_i64(v1, v3)
    v4, v6 = _cswap_i64(v4, v6)
    v5, v7 = _cswap_i64(v5, v7)
    v1, v2 = _cswap_i64(v1, v2)
    v5, v6 = _cswap_i64(v5, v6)
    v0, v4 = _cswap_i64(v0, v4)
    v1, v5 = _cswap_i64(v1, v5)
    v2, v6 = _cswap_i64(v2, v6)
    v3, v7 = _cswap_i64(v3, v7)
    v2, v4 = _cswap_i64(v2, v4)
    v3, v5 = _cswap_i64(v3, v5)
    v1, v2 = _cswap_i64(v1, v2)
    v3, v4 = _cswap_i64(v3, v4)
    v5, v6 = _cswap_i64(v5, v6)
    tl.store(inv_map_ptr + base + 0, v0, mask=mask)
    tl.store(inv_map_ptr + base + 1, v1, mask=mask)
    tl.store(inv_map_ptr + base + 2, v2, mask=mask)
    tl.store(inv_map_ptr + base + 3, v3, mask=mask)
    tl.store(inv_map_ptr + base + 4, v4, mask=mask)
    tl.store(inv_map_ptr + base + 5, v5, mask=mask)
    tl.store(inv_map_ptr + base + 6, v6, mask=mask)
    tl.store(inv_map_ptr + base + 7, v7, mask=mask)


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (zero host round-trip, bit-exact ascending slot order)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    if n_sorted == 0 or recv_N == 0:
        return torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if sorted_token_idx.is_cuda and width == 8:
        sorted_c = sorted_token_idx.contiguous()
        inv_map = torch.empty((recv_N, 8), dtype=torch.long, device=device)
        counts = torch.zeros((recv_N,), dtype=torch.int32, device=device)
        _build_inv_map_scatter_kernel[(triton.cdiv(n_sorted, 256),)](
            sorted_c, counts, inv_map, n_sorted, recv_N, WIDTH=8, BLOCK=256, num_warps=4
        )
        _sort_inv_map_w8_kernel[(triton.cdiv(recv_N, 128),)](
            inv_map, counts, recv_N, n_sorted, BLOCK_R=128, num_warps=4
        )
        return inv_map
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    inv_c = inv_map.contiguous()
    w_c = weight.contiguous() if weight is not None else None
    if (
        _HAS_CUTE_GATHER_REDUCE
        and src.is_cuda
        and out.is_cuda
        and inv_c.is_cuda
        and (w_c is None or w_c.is_cuda)
        and os.environ.get("TRITON_INTERPRET", "0") != "1"
        and hidden == 2304
        and top_k == 8
        and src.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and (w_c is None or w_c.dtype == torch.bfloat16)
        and inv_c.dtype == torch.int64
        and src.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
        and inv_c.data_ptr() % 16 == 0
        and (w_c is None or w_c.data_ptr() % 16 == 0)
    ):
        dev_idx = src.device.index if src.device.index is not None else torch.cuda.current_device()
        if _is_sm120_device(dev_idx):
            compiled = _get_gather_reduce_h2304_cute(top_k, w_c is not None, dev_idx)
            if compiled is not None:
                n_src = src.shape[0]
                w_arg = w_c if w_c is not None else src.view(-1)[:n_src]
                compiled(src, w_arg, inv_c, out, n_src)
                return out
    if hidden % _VEC_BLOCK_H == 0 and src.data_ptr() % 16 == 0 and out.data_ptr() % 16 == 0:
        block_h = _VEC_BLOCK_H
        even_h = True
        num_warps = 2
    else:
        block_h = _BLOCK_H
        even_h = hidden % _BLOCK_H == 0 and src.data_ptr() % 16 == 0 and out.data_ptr() % 16 == 0
        num_warps = 4
    grid = (n_out, triton.cdiv(hidden, block_h))
    _gather_reduce_kernel[grid](
        src,
        w_c if w_c is not None else src,
        inv_c,
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=w_c is not None,
        BLOCK_H=block_h,
        EVEN_H=even_h,
        num_warps=num_warps,
        num_stages=3,
    )
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            aligned_go = (grad_out.data_ptr() % 16 == 0) and (grad_out.stride(0) % 8 == 0)
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                BLOCK_H=_BLOCK_H,
                ALIGNED_GO=aligned_go,
            )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
