"""Theorem 1: Exact 2-point simplex collapse and antisymmetric adjoint for Inkling-2-Mini loop messages.

When ``M_msg == 2`` (``block_states.shape[-2] == 1``) with frozen queries and message gates, all 48 message slots
lie on the 1D segment between ``RMSNorm(h_12)`` and ``RMSNorm(h_18)``, collapsing saved memory by ~40-50x exactly."""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import triton
import triton.language as tl

from halo.models.activation_compression import register_static_tensor

try:
    import cuda.bindings.driver as _cuda_driver
    import cutlass as _cutlass
    import cutlass.cute as _cute
    import cutlass.utils as _cutlass_utils
    from cutlass import Float32 as _CuteFloat32
    from cutlass.cute.nvgpu import cpasync as _cpasync
    from cutlass.cute.nvgpu import warp as _warp
    from cutlass.utils import LayoutEnum as _LayoutEnum
    from quack import copy_utils as _quack_copy_utils
    from quack import sm90_utils as _quack_sm90_utils
    from quack.compile_utils import make_fake_stream as _quack_make_fake_stream

    _HAS_CUTE_SIMPLEX_BMM = True
except Exception:
    _HAS_CUTE_SIMPLEX_BMM = False

_simplex_bmm_aliased_cache: dict[tuple[int, int], Any] = {}
_simplex_msg_fwd_cute_cache: dict[tuple, Any] = {}
_simplex_msg_bwd_cute_cache: dict[tuple, Any] = {}
_simplex_bmm_sm120_caps: dict[int, bool] = {}


def _is_sm120_device(device_idx: int) -> bool:
    cached = _simplex_bmm_sm120_caps.get(device_idx)
    if cached is not None:
        return cached
    try:
        major, _ = torch.cuda.get_device_capability(device_idx)
        ok = major == 12
    except Exception:
        ok = False
    _simplex_bmm_sm120_caps[device_idx] = ok
    return ok


if _HAS_CUTE_SIMPLEX_BMM:

    class _SimplexBmmK64AliasedSm120:
        """SM120 CuTe-DSL ``[G, M, 64] @ [G, 64, N] -> [G, M, N]`` BF16 GEMM with sB/sC SMEM aliasing (24 KB, 4 CTAs/SM)."""

        def __init__(self, tile_m: int = 64, tile_n: int = 128, tile_k: int = 64):
            self.dtype = _cutlass.BFloat16
            self.tile_m = tile_m
            self.tile_n = tile_n
            self.tile_k = tile_k
            self.num_warps = 4
            self.num_threads = self.num_warps * 32
            self.buffer_align_bytes = 1024

        def _setup_attributes(self):
            self.sA_layout = _quack_sm90_utils.make_smem_layout(
                self.dtype, _LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_k), stage=None
            )
            self.sB_layout = _quack_sm90_utils.make_smem_layout(
                self.dtype, _LayoutEnum.ROW_MAJOR, (self.tile_k, self.tile_n), stage=None
            )
            self.sC_layout = _quack_sm90_utils.make_smem_layout(
                self.dtype, _LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_n), stage=None
            )

        def _get_tiled_mma(self):
            mma_op = _warp.MmaF16BF16Op(self.dtype, _CuteFloat32, (16, 8, 16))
            return _cute.make_tiled_mma(
                mma_op,
                (self.num_warps, 1, 1),
                permutation_mnk=(self.num_warps * 16, 16, 16),
            )

        @_cute.jit
        def __call__(
            self,
            mA: _cute.Tensor,
            mB: _cute.Tensor,
            mC: _cute.Tensor,
            stream: _cuda_driver.CUstream = None,
        ):
            self._setup_attributes()
            tiled_mma = self._get_tiled_mma()

            mA_t = _cute.make_tensor(mA.iterator, _cute.select(mA.layout, mode=[1, 2, 0]))
            mB_t = _cute.make_tensor(mB.iterator, _cute.select(mB.layout, mode=[1, 2, 0]))
            mC_t = _cute.make_tensor(mC.iterator, _cute.select(mC.layout, mode=[1, 2, 0]))

            tma_op_g2s = _cpasync.CopyBulkTensorTileG2SOp()
            tma_op_s2g = _cpasync.CopyBulkTensorTileS2GOp()

            tma_atom_A, tma_tensor_A = _cpasync.make_tiled_tma_atom(
                tma_op_g2s, mA_t, self.sA_layout, (self.tile_m, self.tile_k), 1
            )
            tma_atom_B, tma_tensor_B = _cpasync.make_tiled_tma_atom(
                tma_op_g2s, mB_t, self.sB_layout, (self.tile_k, self.tile_n), 1
            )
            tma_atom_C, tma_tensor_C = _cpasync.make_tiled_tma_atom(
                tma_op_s2g, mC_t, self.sC_layout, (self.tile_m, self.tile_n), 1
            )

            cosize_BC = max(_cute.cosize(self.sB_layout), _cute.cosize(self.sC_layout))
            sA_struct = _cute.struct.Align[
                _cute.struct.MemRange[self.dtype, _cute.cosize(self.sA_layout)],
                self.buffer_align_bytes,
            ]
            sBC_struct = _cute.struct.Align[
                _cute.struct.MemRange[self.dtype, cosize_BC],
                self.buffer_align_bytes,
            ]
            mbar_struct = _cute.struct.MemRange[_cutlass.Int64, 1]

            @_cute.struct
            class SharedStorage:
                mbar_ptr: mbar_struct
                sA: sA_struct
                sBC: sBC_struct

            self.tma_bytes = _cute.size_in_bytes(self.dtype, self.sA_layout) + _cute.size_in_bytes(
                self.dtype, self.sB_layout
            )

            m_dim = _cute.size(mA_t.shape[0])
            n_dim = _cute.size(mB_t.shape[1])
            g_dim = _cute.size(mA_t.shape[2])
            grid_dim = (_cute.ceil_div(m_dim, self.tile_m), _cute.ceil_div(n_dim, self.tile_n), g_dim)

            self.kernel(
                tma_atom_A,
                tma_tensor_A,
                tma_atom_B,
                tma_tensor_B,
                tma_atom_C,
                tma_tensor_C,
                tiled_mma,
                self.sA_layout,
                self.sB_layout,
                self.sC_layout,
                SharedStorage,
            ).launch(grid=grid_dim, block=[self.num_threads, 1, 1], stream=stream)

        @_cute.kernel
        def kernel(
            self,
            tma_atom_A: _cute.CopyAtom,
            mA: _cute.Tensor,
            tma_atom_B: _cute.CopyAtom,
            mB: _cute.Tensor,
            tma_atom_C: _cute.CopyAtom,
            mC: _cute.Tensor,
            tiled_mma: _cute.TiledMma,
            sA_layout: _cute.ComposedLayout,
            sB_layout: _cute.ComposedLayout,
            sC_layout: _cute.ComposedLayout,
            SharedStorage: _cutlass.Constexpr,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            m_block, n_block, g_idx = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())

            smem = _cutlass_utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)
            mbar_ptr = storage.mbar_ptr.data_ptr()

            if warp_idx == 0:
                with _cute.arch.elect_one():
                    _cute.arch.mbarrier_init(mbar_ptr, 1)
            _cute.arch.mbarrier_init_fence()

            sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
            sB = storage.sBC.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
            sC = storage.sBC.get_tensor(sC_layout.outer, swizzle=sC_layout.inner)

            _cute.arch.barrier()

            if warp_idx == 0:
                with _cute.arch.elect_one():
                    _cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, self.tma_bytes)
                gA = _cute.local_tile(mA[None, None, g_idx], (self.tile_m, self.tile_k), (m_block, 0))
                gB = _cute.local_tile(mB[None, None, g_idx], (self.tile_k, self.tile_n), (0, n_block))
                load_A, _, _ = _quack_copy_utils.tma_get_copy_fn(
                    tma_atom_A, 0, _cute.make_layout(1), gA, sA, single_stage=True
                )
                load_B, _, _ = _quack_copy_utils.tma_get_copy_fn(
                    tma_atom_B, 0, _cute.make_layout(1), gB, sB, single_stage=True
                )
                load_A(tma_bar_ptr=mbar_ptr)
                load_B(tma_bar_ptr=mbar_ptr)

            _cute.arch.mbarrier_wait(mbar_ptr, 0)

            sB_nk = _cute.make_tensor(sB.iterator, _cute.select(sB.layout, mode=[1, 0]))
            thr_mma = tiled_mma.get_slice(tidx)
            tSrA = thr_mma.make_fragment_A(thr_mma.partition_A(sA))
            tSrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB_nk))
            acc_C = _cute.make_rmem_tensor(thr_mma.partition_shape_C((self.tile_m, self.tile_n)), _CuteFloat32)
            acc_C.fill(0.0)

            smem_copy_A = _cute.make_tiled_copy_A(
                _cute.make_copy_atom(_warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype),
                tiled_mma,
            ).get_slice(tidx)
            smem_copy_B = _cute.make_tiled_copy_B(
                _cute.make_copy_atom(_warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype),
                tiled_mma,
            ).get_slice(tidx)

            tSsA = smem_copy_A.partition_S(sA)
            tSrA_view = smem_copy_A.retile(tSrA)
            tSsB = smem_copy_B.partition_S(sB_nk)
            tSrB_view = smem_copy_B.retile(tSrB)

            num_k_blocks = _cute.size(tSrA, mode=[2])
            for k_blk in _cutlass.range_constexpr(num_k_blocks):
                _cute.copy(smem_copy_A, tSsA[None, None, k_blk], tSrA_view[None, None, k_blk])
                _cute.copy(smem_copy_B, tSsB[None, None, k_blk], tSrB_view[None, None, k_blk])
                _cute.gemm(tiled_mma, acc_C, tSrA[None, None, k_blk], tSrB[None, None, k_blk], acc_C)

            _cute.arch.barrier()

            rC = _cute.make_fragment_like(acc_C, self.dtype)
            rC.store(acc_C.load().to(self.dtype))
            smem_store_atom = _cute.make_copy_atom(
                _warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
            )
            smem_copy_C = _cute.make_tiled_copy_C(smem_store_atom, tiled_mma).get_slice(tidx)
            _cute.copy(smem_store_atom, smem_copy_C.retile(rC), smem_copy_C.partition_D(sC))

            _cute.arch.fence_view_async_shared()
            _cute.arch.barrier()
            if warp_idx == 0:
                mC_cur = mC[None, None, g_idx]
                gC = _cute.local_tile(mC_cur, (self.tile_m, self.tile_n), (m_block, n_block))
                store_C, _, _ = _quack_copy_utils.tma_get_copy_fn(
                    tma_atom_C, 0, _cute.make_layout(1), sC, gC, single_stage=True
                )
                store_C()
                _cute.arch.cp_async_bulk_commit_group()
                _cute.arch.cp_async_bulk_wait_group(0, read=True)


def _get_simplex_bmm_aliased_compiled(n_dim: int, device_idx: int):
    if not _HAS_CUTE_SIMPLEX_BMM or not _is_sm120_device(device_idx):
        return None
    key = (n_dim, device_idx)
    cached = _simplex_bmm_aliased_cache.get(key)
    if cached is not None:
        return cached if cached is not False else None
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        g_sym = _cute.sym_int()
        m_sym = _cute.sym_int()
        g_stride_a = _cute.sym_int(divisibility=8)
        g_stride_c = _cute.sym_int(divisibility=8)
        a_t = _cute.runtime.make_fake_tensor(
            _cutlass.BFloat16, (g_sym, m_sym, 64), stride=(g_stride_a, 64, 1), assumed_align=16
        )
        b_t = _cute.runtime.make_fake_tensor(
            _cutlass.BFloat16, (g_sym, 64, n_dim), stride=(64 * n_dim, n_dim, 1), assumed_align=16
        )
        c_t = _cute.runtime.make_fake_tensor(
            _cutlass.BFloat16, (g_sym, m_sym, n_dim), stride=(g_stride_c, n_dim, 1), assumed_align=16
        )
        op = _SimplexBmmK64AliasedSm120()
        compiled = _cute.compile(
            op,
            a_t,
            b_t,
            c_t,
            _quack_make_fake_stream(),
            options="--enable-tvm-ffi --gpu-arch sm_120a",
        )
        _simplex_bmm_aliased_cache[key] = compiled
        return compiled
    except Exception:
        _simplex_bmm_aliased_cache[key] = False
        return None


if _HAS_CUTE_SIMPLEX_BMM:

    class _SimplexMsgGateRmsnormFwdSm120:
        """SM120 CuTe-DSL fused G={1,3} SimplexMessageGate + RMSNorm forward (288 thr = 2304 exact, 2 barriers)."""

        def __init__(self, g_count: int = 3, h_shared: bool = True, rw_shared: bool = False):
            self.g_count = g_count
            self.h_shared = h_shared
            self.rw_shared = rw_shared
            self.num_threads = 288

        @_cute.jit
        def __call__(
            self,
            mFG: _cute.Tensor,
            mH: _cute.Tensor,
            mU0: _cute.Tensor,
            mU1: _cute.Tensor,
            mA: _cute.Tensor,
            mW: _cute.Tensor,
            mY0: _cute.Tensor,
            mY1: _cute.Tensor,
            mY2: _cute.Tensor,
            mIR: _cute.Tensor,
            eps: _CuteFloat32,
            stream: _cuda_driver.CUstream = None,
        ):
            n_tok = _cute.size(mU0.shape[0])
            g_cnt = self.g_count
            s_red_t = _cute.struct.MemRange[_CuteFloat32, g_cnt * 9]
            s_ir_t = _cute.struct.MemRange[_CuteFloat32, g_cnt]

            @_cute.struct
            class Shared:
                s_red: s_red_t
                s_ir: s_ir_t

            self.kernel(mFG, mH, mU0, mU1, mA, mW, mY0, mY1, mY2, mIR, eps, Shared).launch(
                grid=(n_tok, 1, 1), block=(self.num_threads, 1, 1), stream=stream
            )

        @_cute.kernel
        def kernel(
            self,
            mFG: _cute.Tensor,
            mH: _cute.Tensor,
            mU0: _cute.Tensor,
            mU1: _cute.Tensor,
            mA: _cute.Tensor,
            mW: _cute.Tensor,
            mY0: _cute.Tensor,
            mY1: _cute.Tensor,
            mY2: _cute.Tensor,
            mIR: _cute.Tensor,
            eps: _CuteFloat32,
            Shared: _cutlass.Constexpr,
        ):
            n, _, _ = _cute.arch.block_idx()
            tid, _, _ = _cute.arch.thread_idx()
            warp_id = tid >> 5
            lane_id = tid & 31
            g_cnt = self.g_count
            smem = _cutlass_utils.SmemAllocator()
            st = smem.allocate(Shared)
            s_red = st.s_red.get_tensor(_cute.make_layout((g_cnt, 9), stride=(9, 1)))
            s_ir = st.s_ir.get_tensor(_cute.make_layout((g_cnt,), stride=(1,)))

            rU0 = _cute.local_tile(mU0[n, None], (8,), (tid,)).load().to(_CuteFloat32)
            rU1 = _cute.local_tile(mU1[n, None], (8,), (tid,)).load().to(_CuteFloat32)
            if _cutlass.const_expr(self.h_shared):
                rH_shared = _cute.local_tile(mH[0, n, None], (8,), (tid,)).load().to(_CuteFloat32)
            rX = _cute.make_rmem_tensor((g_cnt, 8), _CuteFloat32)
            for g in _cutlass.range_constexpr(g_cnt):
                a = mA[n, g]
                oma = _CuteFloat32(1.0) - a
                if _cutlass.const_expr(self.h_shared):
                    rH_cur = rH_shared
                else:
                    rH_cur = _cute.local_tile(mH[g, n, None], (8,), (tid,)).load().to(_CuteFloat32)
                rFG = _cute.local_tile(mFG[g, n, None], (8,), (tid,)).load().to(_CuteFloat32)
                rMG = _cute.local_tile(mFG[g, n, None], (8,), (tid + 288,)).load().to(_CuteFloat32)
                sq = _CuteFloat32(0.0)
                for i in _cutlass.range_constexpr(8):
                    fg = _CuteFloat32(2.0) / (
                        _CuteFloat32(1.0) + _cute.math.exp(_CuteFloat32(-2.0) * rFG[i])
                    ) - _CuteFloat32(1.0)
                    mg = _CuteFloat32(2.0) / (
                        _CuteFloat32(1.0) + _cute.math.exp(_CuteFloat32(-2.0) * rMG[i])
                    ) - _CuteFloat32(1.0)
                    xv = (_CuteFloat32(1.0) - fg) * rH_cur[i] + mg * (oma * rU0[i] + a * rU1[i])
                    rX[g, i] = xv
                    sq = sq + xv * xv
                sq = _cute.arch.warp_reduction_sum(sq)
                if lane_id == 0:
                    s_red[g, warp_id] = sq
            _cute.arch.barrier()
            if warp_id == 0 and lane_id < g_cnt:
                acc = _CuteFloat32(0.0)
                for w in _cutlass.range_constexpr(9):
                    acc = acc + s_red[lane_id, w]
                ir = _CuteFloat32(1.0) / _cute.math.sqrt(acc / _CuteFloat32(2304.0) + eps)
                s_ir[lane_id] = ir
                mIR[lane_id, n] = ir
            _cute.arch.barrier()
            if _cutlass.const_expr(self.rw_shared):
                rW_shared = _cute.local_tile(mW[0, None], (8,), (tid,)).load().to(_CuteFloat32)
            for g in _cutlass.range_constexpr(g_cnt):
                ir = s_ir[g]
                if _cutlass.const_expr(self.rw_shared):
                    rW_cur = rW_shared
                else:
                    rW_cur = _cute.local_tile(mW[g, None], (8,), (tid,)).load().to(_CuteFloat32)
                rOut = _cute.make_rmem_tensor((8,), _cutlass.BFloat16)
                for i in _cutlass.range_constexpr(8):
                    rOut[i] = _cutlass.BFloat16((rX[g, i] * ir) * rW_cur[i])
                if g == 0:
                    _cute.local_tile(mY0[n, None], (8,), (tid,)).store(rOut.load())
                elif g == 1:
                    _cute.local_tile(mY1[n, None], (8,), (tid,)).store(rOut.load())
                else:
                    _cute.local_tile(mY2[n, None], (8,), (tid,)).store(rOut.load())

    class _SimplexMsgGateRmsnormBwdRoguSm120:
        """SM120 CuTe-DSL fused G={1,3} SimplexMessageGate + RMSNorm backward (288 thr = 2304 exact, REG<=80, STACK=0)."""

        def __init__(
            self,
            g_count: int = 3,
            h_shared: bool = True,
            rw_shared: bool = False,
            has_gu0: bool = False,
            has_gu1: bool = False,
        ):
            self.g_count = g_count
            self.h_shared = h_shared
            self.rw_shared = rw_shared
            self.has_gu0 = has_gu0
            self.has_gu1 = has_gu1
            self.num_threads = 288

        @_cute.jit
        def __call__(
            self,
            mFG: _cute.Tensor,
            mH: _cute.Tensor,
            mU0: _cute.Tensor,
            mU1: _cute.Tensor,
            mA: _cute.Tensor,
            mW: _cute.Tensor,
            mIR: _cute.Tensor,
            mDY0: _cute.Tensor,
            mDY1: _cute.Tensor,
            mDY2: _cute.Tensor,
            mGU0: _cute.Tensor,
            mGU1: _cute.Tensor,
            mDFG: _cute.Tensor,
            mDH: _cute.Tensor,
            mDU0: _cute.Tensor,
            mDU1: _cute.Tensor,
            mGA: _cute.Tensor,
            stream: _cuda_driver.CUstream = None,
        ):
            n_tok = _cute.size(mU0.shape[0])
            g_cnt = self.g_count
            s_red_t = _cute.struct.MemRange[_CuteFloat32, 9]
            s_ga_t = _cute.struct.MemRange[_CuteFloat32, g_cnt * 9]
            s_c_t = _cute.struct.MemRange[_CuteFloat32, 1]
            acc_len = 2304 if g_cnt > 1 else 1
            dh_len = 2304 if (g_cnt > 1 and self.h_shared) else 1
            s_du0_t = _cute.struct.Align[_cute.struct.MemRange[_CuteFloat32, acc_len], 16]
            s_du1_t = _cute.struct.Align[_cute.struct.MemRange[_CuteFloat32, acc_len], 16]
            s_dh_t = _cute.struct.Align[_cute.struct.MemRange[_CuteFloat32, dh_len], 16]

            @_cute.struct
            class Shared:
                s_red: s_red_t
                s_ga: s_ga_t
                s_c: s_c_t
                s_du0: s_du0_t
                s_du1: s_du1_t
                s_dh: s_dh_t

            self.kernel(
                mFG, mH, mU0, mU1, mA, mW, mIR, mDY0, mDY1, mDY2, mGU0, mGU1, mDFG, mDH, mDU0, mDU1, mGA, Shared
            ).launch(grid=(n_tok, 1, 1), block=(self.num_threads, 1, 1), stream=stream)

        @_cute.kernel
        def kernel(
            self,
            mFG: _cute.Tensor,
            mH: _cute.Tensor,
            mU0: _cute.Tensor,
            mU1: _cute.Tensor,
            mA: _cute.Tensor,
            mW: _cute.Tensor,
            mIR: _cute.Tensor,
            mDY0: _cute.Tensor,
            mDY1: _cute.Tensor,
            mDY2: _cute.Tensor,
            mGU0: _cute.Tensor,
            mGU1: _cute.Tensor,
            mDFG: _cute.Tensor,
            mDH: _cute.Tensor,
            mDU0: _cute.Tensor,
            mDU1: _cute.Tensor,
            mGA: _cute.Tensor,
            Shared: _cutlass.Constexpr,
        ):
            n, _, _ = _cute.arch.block_idx()
            tid, _, _ = _cute.arch.thread_idx()
            warp_id = tid >> 5
            lane_id = tid & 31
            g_cnt = self.g_count
            smem = _cutlass_utils.SmemAllocator()
            st = smem.allocate(Shared)
            s_red = st.s_red.get_tensor(_cute.make_layout((9,), stride=(1,)))
            s_ga = st.s_ga.get_tensor(_cute.make_layout((g_cnt, 9), stride=(9, 1)))
            s_c = st.s_c.get_tensor(_cute.make_layout((1,), stride=(1,)))
            if _cutlass.const_expr(g_cnt > 1):
                s_du0 = st.s_du0.get_tensor(_cute.make_layout((2304,), stride=(1,)))
                s_du1 = st.s_du1.get_tensor(_cute.make_layout((2304,), stride=(1,)))
                if _cutlass.const_expr(self.h_shared):
                    s_dh = st.s_dh.get_tensor(_cute.make_layout((2304,), stride=(1,)))
                rZero = _cute.make_rmem_tensor((8,), _CuteFloat32)
                rZero.fill(0.0)
                _cute.local_tile(s_du0, (8,), (tid,)).store(rZero.load())
                _cute.local_tile(s_du1, (8,), (tid,)).store(rZero.load())
                if _cutlass.const_expr(self.h_shared):
                    _cute.local_tile(s_dh, (8,), (tid,)).store(rZero.load())

            rU0_raw = _cute.local_tile(mU0[n, None], (8,), (tid,)).load()
            rU1_raw = _cute.local_tile(mU1[n, None], (8,), (tid,)).load()
            if _cutlass.const_expr(self.h_shared):
                rH_raw_s = _cute.local_tile(mH[0, n, None], (8,), (tid,)).load()

            for g in _cutlass.range_constexpr(g_cnt):
                a = mA[n, g]
                oma = _CuteFloat32(1.0) - a
                ir = mIR[g, n]
                rU0 = rU0_raw.to(_CuteFloat32)
                rU1 = rU1_raw.to(_CuteFloat32)
                if _cutlass.const_expr(self.h_shared):
                    rH = rH_raw_s.to(_CuteFloat32)
                else:
                    rH = _cute.local_tile(mH[g, n, None], (8,), (tid,)).load().to(_CuteFloat32)
                rFG_in = _cute.local_tile(mFG[g, n, None], (8,), (tid,)).load().to(_CuteFloat32)
                rMG_in = _cute.local_tile(mFG[g, n, None], (8,), (tid + 288,)).load().to(_CuteFloat32)
                if _cutlass.const_expr(g == 0):
                    rDY = _cute.local_tile(mDY0[n, None], (8,), (tid,)).load().to(_CuteFloat32)
                elif _cutlass.const_expr(g == 1):
                    rDY = _cute.local_tile(mDY1[n, None], (8,), (tid,)).load().to(_CuteFloat32)
                else:
                    rDY = _cute.local_tile(mDY2[n, None], (8,), (tid,)).load().to(_CuteFloat32)
                w_idx = 0 if self.rw_shared else g
                rW = _cute.local_tile(mW[w_idx, None], (8,), (tid,)).load().to(_CuteFloat32)

                rFG = _cute.make_rmem_tensor((8,), _CuteFloat32)
                rMG = _cute.make_rmem_tensor((8,), _CuteFloat32)
                rX = _cute.make_rmem_tensor((8,), _CuteFloat32)
                rDYW = _cute.make_rmem_tensor((8,), _CuteFloat32)
                dot = _CuteFloat32(0.0)
                for i in _cutlass.range_constexpr(8):
                    fg = _CuteFloat32(2.0) / (
                        _CuteFloat32(1.0) + _cute.math.exp(_CuteFloat32(-2.0) * rFG_in[i])
                    ) - _CuteFloat32(1.0)
                    mg = _CuteFloat32(2.0) / (
                        _CuteFloat32(1.0) + _cute.math.exp(_CuteFloat32(-2.0) * rMG_in[i])
                    ) - _CuteFloat32(1.0)
                    mv = oma * rU0[i] + a * rU1[i]
                    xv = (_CuteFloat32(1.0) - fg) * rH[i] + mg * mv
                    dw = rDY[i] * rW[i]
                    rFG[i] = fg
                    rMG[i] = mg
                    rX[i] = xv
                    rDYW[i] = dw
                    dot = dot + dw * xv
                dot = _cute.arch.warp_reduction_sum(dot)
                if lane_id == 0:
                    s_red[warp_id] = dot
                _cute.arch.barrier()
                if warp_id == 0 and lane_id == 0:
                    acc = _CuteFloat32(0.0)
                    for w in _cutlass.range_constexpr(9):
                        acc = acc + s_red[w]
                    s_c[0] = ir * ir * (acc / _CuteFloat32(2304.0))
                _cute.arch.barrier()

                c = s_c[0]
                rDFG = _cute.make_rmem_tensor((8,), _cutlass.BFloat16)
                rDMG = _cute.make_rmem_tensor((8,), _cutlass.BFloat16)
                rDU0_new = _cute.make_rmem_tensor((8,), _CuteFloat32)
                rDU1_new = _cute.make_rmem_tensor((8,), _CuteFloat32)
                rDH_new = _cute.make_rmem_tensor((8,), _CuteFloat32)
                if _cutlass.const_expr(g_cnt > 1):
                    rDU0_acc = _cute.local_tile(s_du0, (8,), (tid,)).load()
                    rDU1_acc = _cute.local_tile(s_du1, (8,), (tid,)).load()
                    if _cutlass.const_expr(self.h_shared):
                        rDH_prev = _cute.local_tile(s_dh, (8,), (tid,)).load()
                else:
                    if _cutlass.const_expr(self.has_gu0):
                        rGU0_1 = _cute.local_tile(mGU0[n, None], (8,), (tid,)).load().to(_CuteFloat32)
                    if _cutlass.const_expr(self.has_gu1):
                        rGU1_1 = _cute.local_tile(mGU1[n, None], (8,), (tid,)).load().to(_CuteFloat32)
                ga_part = _CuteFloat32(0.0)
                for i in _cutlass.range_constexpr(8):
                    mv = oma * rU0[i] + a * rU1[i]
                    dx = ir * (rDYW[i] - c * rX[i])
                    fg = rFG[i]
                    mg = rMG[i]
                    rDFG[i] = _cutlass.BFloat16((-dx * rH[i]) * (_CuteFloat32(1.0) - fg * fg))
                    rDMG[i] = _cutlass.BFloat16((dx * mv) * (_CuteFloat32(1.0) - mg * mg))
                    dh_v = dx * (_CuteFloat32(1.0) - fg)
                    gm = dx * mg
                    if _cutlass.const_expr(g_cnt > 1):
                        if _cutlass.const_expr(self.h_shared):
                            rDH_new[i] = rDH_prev[i] + dh_v
                        else:
                            rDH_new[i] = dh_v
                        rDU0_new[i] = rDU0_acc[i] + oma * gm
                        rDU1_new[i] = rDU1_acc[i] + a * gm
                    else:
                        rDH_new[i] = dh_v
                        rDU0_new[i] = (rGU0_1[i] + oma * gm) if _cutlass.const_expr(self.has_gu0) else (oma * gm)
                        rDU1_new[i] = (rGU1_1[i] + a * gm) if _cutlass.const_expr(self.has_gu1) else (a * gm)
                    ga_part = ga_part + gm * (rU1[i] - rU0[i])
                _cute.local_tile(mDFG[g, n, None], (8,), (tid,)).store(rDFG.load())
                _cute.local_tile(mDFG[g, n, None], (8,), (tid + 288,)).store(rDMG.load())
                if _cutlass.const_expr(g_cnt > 1):
                    _cute.local_tile(s_du0, (8,), (tid,)).store(rDU0_new.load())
                    _cute.local_tile(s_du1, (8,), (tid,)).store(rDU1_new.load())
                    if _cutlass.const_expr(self.h_shared):
                        _cute.local_tile(s_dh, (8,), (tid,)).store(rDH_new.load())
                    else:
                        _cute.local_tile(mDH[g, n, None], (8,), (tid,)).store(rDH_new.load())
                else:
                    _cute.local_tile(mDH[0, n, None], (8,), (tid,)).store(rDH_new.load())
                    _cute.local_tile(mDU0[n, None], (8,), (tid,)).store(rDU0_new.load())
                    _cute.local_tile(mDU1[n, None], (8,), (tid,)).store(rDU1_new.load())
                ga_w = _cute.arch.warp_reduction_sum(ga_part)
                if lane_id == 0:
                    s_ga[g, warp_id] = ga_w

            _cute.arch.barrier()
            if warp_id == 0 and lane_id < g_cnt:
                acc = _CuteFloat32(0.0)
                for w in _cutlass.range_constexpr(9):
                    acc = acc + s_ga[lane_id, w]
                mGA[n, lane_id] = acc

            if _cutlass.const_expr(g_cnt > 1):
                if _cutlass.const_expr(self.h_shared):
                    _cute.local_tile(mDH[0, n, None], (8,), (tid,)).store(_cute.local_tile(s_dh, (8,), (tid,)).load())

                rDU0_f = _cute.local_tile(s_du0, (8,), (tid,)).load()
                rDU1_f = _cute.local_tile(s_du1, (8,), (tid,)).load()
                if _cutlass.const_expr(self.has_gu0):
                    rGU0 = _cute.local_tile(mGU0[n, None], (8,), (tid,)).load().to(_CuteFloat32)
                    rOut0 = _cute.make_rmem_tensor((8,), _CuteFloat32)
                    for i in _cutlass.range_constexpr(8):
                        rOut0[i] = rDU0_f[i] + rGU0[i]
                    _cute.local_tile(mDU0[n, None], (8,), (tid,)).store(rOut0.load())
                else:
                    _cute.local_tile(mDU0[n, None], (8,), (tid,)).store(rDU0_f)
                if _cutlass.const_expr(self.has_gu1):
                    rGU1 = _cute.local_tile(mGU1[n, None], (8,), (tid,)).load().to(_CuteFloat32)
                    rOut1 = _cute.make_rmem_tensor((8,), _CuteFloat32)
                    for i in _cutlass.range_constexpr(8):
                        rOut1[i] = rDU1_f[i] + rGU1[i]
                    _cute.local_tile(mDU1[n, None], (8,), (tid,)).store(rOut1.load())
                else:
                    _cute.local_tile(mDU1[n, None], (8,), (tid,)).store(rDU1_f)


def _get_simplex_msg_fwd_cute(
    g_count: int, h_shared: bool, rw_shared: bool, h_is_fp32: bool, u_is_fp32: bool, device_idx: int
):
    if not _HAS_CUTE_SIMPLEX_BMM or not _is_sm120_device(device_idx):
        return None
    key = (g_count, h_shared, rw_shared, h_is_fp32, u_is_fp32, device_idx)
    cached = _simplex_msg_fwd_cute_cache.get(key)
    if cached is not None:
        return cached if cached is not False else None
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        n_sym = _cute.sym_int()
        h_dt = _CuteFloat32 if h_is_fp32 else _cutlass.BFloat16
        u_dt = _CuteFloat32 if u_is_fp32 else _cutlass.BFloat16
        u_al = 16
        gh = 1 if h_shared else g_count
        gw = 1 if rw_shared else g_count
        fg_t = _cute.runtime.make_fake_tensor(
            _cutlass.BFloat16,
            (g_count, n_sym, 4608),
            stride=(_cute.sym_int(divisibility=8), 4608, 1),
            assumed_align=16,
        )
        h_t = _cute.runtime.make_fake_tensor(
            h_dt, (gh, n_sym, 2304), stride=(_cute.sym_int(divisibility=8), 2304, 1), assumed_align=16
        )
        u0_t = _cute.runtime.make_fake_tensor(u_dt, (n_sym, 2304), stride=(2304, 1), assumed_align=u_al)
        u1_t = _cute.runtime.make_fake_tensor(u_dt, (n_sym, 2304), stride=(2304, 1), assumed_align=u_al)
        a_t = _cute.runtime.make_fake_tensor(
            _CuteFloat32, (n_sym, g_count), stride=(_cute.sym_int(), _cute.sym_int()), assumed_align=4
        )
        w_t = _cute.runtime.make_fake_tensor(_cutlass.BFloat16, (gw, 2304), stride=(2304, 1), assumed_align=16)

        def _make_y_t():
            return _cute.runtime.make_fake_tensor(_cutlass.BFloat16, (n_sym, 2304), stride=(2304, 1), assumed_align=16)

        ir_t = _cute.runtime.make_fake_tensor(
            _CuteFloat32, (g_count, n_sym), stride=(_cute.sym_int(), 1), assumed_align=4
        )
        op = _SimplexMsgGateRmsnormFwdSm120(g_count=g_count, h_shared=h_shared, rw_shared=rw_shared)
        compiled = _cute.compile(
            op,
            fg_t,
            h_t,
            u0_t,
            u1_t,
            a_t,
            w_t,
            _make_y_t(),
            _make_y_t(),
            _make_y_t(),
            ir_t,
            _CuteFloat32(1e-6),
            _quack_make_fake_stream(),
            options="--enable-tvm-ffi --gpu-arch sm_120a",
        )
        _simplex_msg_fwd_cute_cache[key] = compiled
        return compiled
    except Exception:
        _simplex_msg_fwd_cute_cache[key] = False
        return None


def _get_simplex_msg_bwd_cute(
    g_count: int,
    h_shared: bool,
    rw_shared: bool,
    h_is_fp32: bool,
    u_is_fp32: bool,
    gu_is_fp32: bool,
    has_gu0: bool,
    has_gu1: bool,
    device_idx: int,
):
    if not _HAS_CUTE_SIMPLEX_BMM or not _is_sm120_device(device_idx):
        return None
    key = (g_count, h_shared, rw_shared, h_is_fp32, u_is_fp32, gu_is_fp32, has_gu0, has_gu1, device_idx)
    cached = _simplex_msg_bwd_cute_cache.get(key)
    if cached is not None:
        return cached if cached is not False else None
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        n_sym = _cute.sym_int()
        h_dt = _CuteFloat32 if h_is_fp32 else _cutlass.BFloat16
        u_dt = _CuteFloat32 if u_is_fp32 else _cutlass.BFloat16
        gu_dt = _CuteFloat32 if gu_is_fp32 else _cutlass.BFloat16
        gh = 1 if h_shared else g_count
        gw = 1 if rw_shared else g_count
        fg_t = _cute.runtime.make_fake_tensor(
            _cutlass.BFloat16,
            (g_count, n_sym, 4608),
            stride=(_cute.sym_int(divisibility=8), 4608, 1),
            assumed_align=16,
        )
        h_t = _cute.runtime.make_fake_tensor(
            h_dt, (gh, n_sym, 2304), stride=(_cute.sym_int(divisibility=8), 2304, 1), assumed_align=16
        )
        u0_t = _cute.runtime.make_fake_tensor(u_dt, (n_sym, 2304), stride=(2304, 1), assumed_align=16)
        u1_t = _cute.runtime.make_fake_tensor(u_dt, (n_sym, 2304), stride=(2304, 1), assumed_align=16)
        a_t = _cute.runtime.make_fake_tensor(
            _CuteFloat32, (n_sym, g_count), stride=(_cute.sym_int(), _cute.sym_int()), assumed_align=4
        )
        w_t = _cute.runtime.make_fake_tensor(_cutlass.BFloat16, (gw, 2304), stride=(2304, 1), assumed_align=16)
        ir_t = _cute.runtime.make_fake_tensor(
            _CuteFloat32, (g_count, n_sym), stride=(_cute.sym_int(), 1), assumed_align=4
        )

        def _make_dy_t():
            return _cute.runtime.make_fake_tensor(_cutlass.BFloat16, (n_sym, 2304), stride=(2304, 1), assumed_align=16)

        gu0_t = _cute.runtime.make_fake_tensor(
            gu_dt, (n_sym, 2304), stride=(_cute.sym_int(divisibility=8), 1), assumed_align=16
        )
        gu1_t = _cute.runtime.make_fake_tensor(
            gu_dt, (n_sym, 2304), stride=(_cute.sym_int(divisibility=8), 1), assumed_align=16
        )
        dfg_t = _cute.runtime.make_fake_tensor(
            _cutlass.BFloat16,
            (g_count, n_sym, 4608),
            stride=(_cute.sym_int(divisibility=8), 4608, 1),
            assumed_align=16,
        )
        dh_t = _cute.runtime.make_fake_tensor(
            _CuteFloat32, (gh, n_sym, 2304), stride=(_cute.sym_int(divisibility=8), 2304, 1), assumed_align=16
        )

        def _make_du_t():
            return _cute.runtime.make_fake_tensor(_CuteFloat32, (n_sym, 2304), stride=(2304, 1), assumed_align=16)

        ga_t = _cute.runtime.make_fake_tensor(_CuteFloat32, (n_sym, g_count), stride=(g_count, 1), assumed_align=4)
        op = _SimplexMsgGateRmsnormBwdRoguSm120(
            g_count=g_count, h_shared=h_shared, rw_shared=rw_shared, has_gu0=has_gu0, has_gu1=has_gu1
        )
        compiled = _cute.compile(
            op,
            fg_t,
            h_t,
            u0_t,
            u1_t,
            a_t,
            w_t,
            ir_t,
            _make_dy_t(),
            _make_dy_t(),
            _make_dy_t(),
            gu0_t,
            gu1_t,
            dfg_t,
            dh_t,
            _make_du_t(),
            _make_du_t(),
            ga_t,
            _quack_make_fake_stream(),
            options="--enable-tvm-ffi --gpu-arch sm_120a",
        )
        _simplex_msg_bwd_cute_cache[key] = compiled
        return compiled
    except Exception:
        _simplex_msg_bwd_cute_cache[key] = False
        return None


def _try_launch_simplex_msg_fwd_cute(
    fg_cur: torch.Tensor,
    h_in: torch.Tensor,
    u0_in: torch.Tensor,
    u1_in: torch.Tensor,
    a_in: torch.Tensor,
    rms_w_in: torch.Tensor,
    y0_out: torch.Tensor,
    y1_out: torch.Tensor,
    y2_out: torch.Tensor,
    inv_r_out: torch.Tensor,
    *,
    rms_eps: float,
    h_dim: int,
    g_count: int,
    h_shared: bool,
    rw_shared: bool,
    acc_fp64: bool,
) -> bool:
    if (
        not _HAS_CUTE_SIMPLEX_BMM
        or acc_fp64
        or h_dim != 2304
        or g_count != 3
        or not fg_cur.is_cuda
        or os.environ.get("TRITON_INTERPRET", "0") == "1"
        or fg_cur.dtype != torch.bfloat16
        or h_in.dtype != torch.bfloat16
        or rms_w_in.dtype != torch.bfloat16
        or y0_out.dtype != torch.bfloat16
        or (g_count == 3 and (y1_out.dtype != torch.bfloat16 or y2_out.dtype != torch.bfloat16))
        or a_in.dtype != torch.float32
        or inv_r_out.dtype != torch.float32
        or u0_in.dtype != u1_in.dtype
        or u0_in.dtype not in (torch.float32, torch.bfloat16)
        or fg_cur.stride(-1) != 1
        or fg_cur.stride(1) != 4608
        or fg_cur.stride(0) % 8 != 0
        or not u0_in.is_contiguous()
        or not u1_in.is_contiguous()
        or not y0_out.is_contiguous()
        or (g_count == 3 and (not y1_out.is_contiguous() or not y2_out.is_contiguous()))
        or not rms_w_in.is_contiguous()
        or inv_r_out.stride(-1) != 1
    ):
        return False
    h_3d = h_in.unsqueeze(0) if h_shared else h_in
    if h_3d.stride(-1) != 1 or h_3d.stride(1) != 2304 or (h_3d.stride(0) % 8 != 0):
        return False
    w_2d = rms_w_in.unsqueeze(0) if rw_shared else rms_w_in
    a_2d = a_in.unsqueeze(-1) if a_in.dim() == 1 else a_in
    y1_use = y1_out if g_count == 3 else y0_out
    y2_use = y2_out if g_count == 3 else y0_out
    dev_idx = fg_cur.device.index if fg_cur.device.index is not None else torch.cuda.current_device()
    compiled = _get_simplex_msg_fwd_cute(
        g_count, h_shared, rw_shared, h_in.dtype == torch.float32, u0_in.dtype == torch.float32, dev_idx
    )
    if compiled is None:
        return False
    compiled(fg_cur, h_3d, u0_in, u1_in, a_2d, w_2d, y0_out, y1_use, y2_use, inv_r_out, float(rms_eps))
    return True


def _try_launch_simplex_msg_bwd_cute(
    fg_cur: torch.Tensor,
    h_in: torch.Tensor,
    u0_in: torch.Tensor,
    u1_in: torch.Tensor,
    a_in: torch.Tensor,
    rms_w_in: torch.Tensor,
    inv_r_in: torch.Tensor,
    dy0_in: torch.Tensor,
    dy1_in: torch.Tensor,
    dy2_in: torch.Tensor,
    gu0_in: torch.Tensor,
    gu1_in: torch.Tensor,
    dfg_out: torch.Tensor,
    dh_out: torch.Tensor,
    du0_out: torch.Tensor,
    du1_out: torch.Tensor,
    ga_out: torch.Tensor,
    *,
    h_dim: int,
    g_count: int,
    h_shared: bool,
    rw_shared: bool,
    has_dy0: bool,
    has_dy1: bool,
    has_dy2: bool,
    has_gu0: bool,
    has_gu1: bool,
    acc_fp64: bool,
) -> bool:
    if (
        not _HAS_CUTE_SIMPLEX_BMM
        or acc_fp64
        or h_dim != 2304
        or g_count not in (1, 3)
        or (g_count == 1 and u0_in.shape[0] > 1024)
        or not has_dy0
        or (g_count == 3 and (not has_dy1 or not has_dy2))
        or not fg_cur.is_cuda
        or os.environ.get("TRITON_INTERPRET", "0") == "1"
        or fg_cur.dtype != torch.bfloat16
        or h_in.dtype not in (torch.float32, torch.bfloat16)
        or rms_w_in.dtype != torch.bfloat16
        or dy0_in.dtype != torch.bfloat16
        or (g_count == 3 and (dy1_in.dtype != torch.bfloat16 or dy2_in.dtype != torch.bfloat16))
        or dfg_out.dtype != torch.bfloat16
        or dh_out.dtype != torch.float32
        or du0_out.dtype != torch.float32
        or du1_out.dtype != torch.float32
        or ga_out.dtype != torch.float32
        or a_in.dtype != torch.float32
        or inv_r_in.dtype != torch.float32
        or u0_in.dtype != u1_in.dtype
        or u0_in.dtype not in (torch.float32, torch.bfloat16)
        or gu0_in.dtype != gu1_in.dtype
        or gu0_in.dtype not in (torch.float32, torch.bfloat16)
        or fg_cur.stride(-1) != 1
        or fg_cur.stride(1) != 4608
        or fg_cur.stride(0) % 8 != 0
        or dfg_out.stride(-1) != 1
        or dfg_out.stride(1) != 4608
        or dfg_out.stride(0) % 8 != 0
        or not u0_in.is_contiguous()
        or not u1_in.is_contiguous()
        or not dy0_in.is_contiguous()
        or (g_count == 3 and (not dy1_in.is_contiguous() or not dy2_in.is_contiguous()))
        or not du0_out.is_contiguous()
        or not du1_out.is_contiguous()
        or not ga_out.is_contiguous()
        or not rms_w_in.is_contiguous()
        or inv_r_in.stride(-1) != 1
        or gu0_in.stride(-1) != 1
        or gu0_in.stride(0) % 8 != 0
        or gu1_in.stride(-1) != 1
        or gu1_in.stride(0) % 8 != 0
    ):
        return False
    h_3d = h_in.unsqueeze(0) if h_shared else h_in
    dh_3d = dh_out.unsqueeze(0) if h_shared else dh_out
    if (
        h_3d.stride(-1) != 1
        or h_3d.stride(1) != 2304
        or h_3d.stride(0) % 8 != 0
        or dh_3d.stride(-1) != 1
        or dh_3d.stride(1) != 2304
        or dh_3d.stride(0) % 8 != 0
    ):
        return False
    w_2d = rms_w_in.unsqueeze(0) if rw_shared else rms_w_in
    a_2d = a_in.unsqueeze(-1) if a_in.dim() == 1 else a_in
    ga_2d = ga_out.unsqueeze(-1) if ga_out.dim() == 1 else ga_out
    dy1_use = dy1_in if g_count == 3 else dy0_in
    dy2_use = dy2_in if g_count == 3 else dy0_in
    dev_idx = fg_cur.device.index if fg_cur.device.index is not None else torch.cuda.current_device()
    compiled = _get_simplex_msg_bwd_cute(
        g_count,
        h_shared,
        rw_shared,
        h_in.dtype == torch.float32,
        u0_in.dtype == torch.float32,
        gu0_in.dtype == torch.float32,
        has_gu0,
        has_gu1,
        dev_idx,
    )
    if compiled is None:
        return False
    compiled(
        fg_cur,
        h_3d,
        u0_in,
        u1_in,
        a_2d,
        w_2d,
        inv_r_in,
        dy0_in,
        dy1_use,
        dy2_use,
        gu0_in,
        gu1_in,
        dfg_out,
        dh_3d,
        du0_out,
        du1_out,
        ga_2d,
    )
    return True


@dataclass(frozen=True)
class SimplexLayerGateWeights:
    """Cached frozen gate weights (and optional frozen layernorms) for one looped decoder layer."""

    w_down_h_qkv: torch.Tensor  # [3, H, R] in down_dtype
    w_down_h_qkv_flat: torch.Tensor  # [H, 3*R] in down_dtype (1-GEMM shared-h fast path)
    w_fg_qkv: torch.Tensor  # [3, R, 2H] in fg_dtype
    w_down_h_mlp: torch.Tensor  # [H, R] in down_dtype
    w_fg_mlp: torch.Tensor  # [R, 2H] in fg_dtype
    w_rms_qkv: torch.Tensor | None = None  # [H] (sliding) or [3, H] (full) when frozen
    rms_eps_qkv: float = 0.0
    w_rms_mlp: torch.Tensor | None = None  # [H] when post_attention_layernorm is frozen
    rms_eps_mlp: float = 0.0
    w_down_h_qkv_flat_t: torch.Tensor | None = None  # [3*R, H] in down_dtype
    w_down_h_mlp_t: torch.Tensor | None = None  # [R, H] in down_dtype


@dataclass(frozen=True)
class SimplexPassWeights:
    """Pass-level cached frozen weights across all ``L`` looped layers (``4*L`` message slots)."""

    q_msg: torch.Tensor  # [4*L, H] FP32 (or FP64 in FP64 tests)
    w_dm_flat: torch.Tensor  # [H, 4*L*R] in down_dtype
    layers: tuple[SimplexLayerGateWeights, ...]
    msg_eps: float
    gate_eps: float
    num_loop_layers: int
    rank: int
    hidden_size: int


_simplex_weights_cache: dict[int, tuple[tuple, SimplexPassWeights]] = {}


def _is_plain_frozen_linear(module: nn.Module) -> bool:
    if type(module) is not nn.Linear or module.bias is not None:
        return False
    w = module.weight
    return not w.requires_grad and not hasattr(w, "_local_tensor")


def _extract_frozen_rms_weight(
    norm_mod: nn.Module | None,
    hidden_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, float] | None:
    """Return ``(weight, eps)`` for a plain frozen RMSNorm (stock or Liger subclass), else ``None``."""
    if (
        norm_mod is None
        or hasattr(norm_mod, "_hf_hook")
        or not getattr(norm_mod, "with_scale", True)
        or float(getattr(norm_mod, "offset", 0.0)) != 0.0
        or getattr(norm_mod, "_forward_hooks", None)
        or getattr(norm_mod, "_forward_pre_hooks", None)
        or getattr(norm_mod, "_backward_hooks", None)
        or getattr(norm_mod, "_backward_pre_hooks", None)
    ):
        return None
    w = getattr(norm_mod, "weight", None)
    eps = getattr(norm_mod, "variance_epsilon", None)
    if (
        not isinstance(w, torch.Tensor)
        or eps is None
        or w.requires_grad
        or hasattr(w, "_local_tensor")
        or w.device != device
        or w.shape != (hidden_size,)
    ):
        return None
    return w, float(eps)


def get_simplex_pass_weights(
    msg_res: nn.Module,
    loop_layers: tuple[nn.Module, ...] | list[nn.Module],
) -> SimplexPassWeights | None:
    """Build and cache frozen Theorem 1 weights for ``(msg_res, loop_layers)``, or return ``None`` if ineligible."""
    query = getattr(msg_res, "query", None)
    if not isinstance(query, torch.Tensor) or query.requires_grad or hasattr(query, "_local_tensor"):
        return None
    if query.ndim != 3 or query.shape[1] != 4:
        return None
    num_loop_layers = int(query.shape[0])
    hidden_size = int(query.shape[2])
    if len(loop_layers) != num_loop_layers or num_loop_layers < 1:
        return None

    gate_list = []
    for layer in loop_layers:
        for attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            g = getattr(layer, attr, None)
            if g is None:
                return None
            if not (
                _is_plain_frozen_linear(g.down_proj)
                and _is_plain_frozen_linear(g.forget_gate_proj)
                and _is_plain_frozen_linear(g.message_gate_proj)
            ):
                return None
            gate_list.append(g)

    down_ws = tuple(g.down_proj.weight for g in gate_list)
    fg_ws = tuple(g.forget_gate_proj.weight for g in gate_list)
    mg_ws = tuple(g.message_gate_proj.weight for g in gate_list)
    down_dtype, down_dev = down_ws[0].dtype, down_ws[0].device
    fg_dtype, fg_dev = fg_ws[0].dtype, fg_ws[0].device
    rank = int(down_ws[0].shape[0])
    gate_eps = float(gate_list[0].norm.eps)

    if query.device != down_dev or fg_dev != down_dev:
        return None
    if any(w.dtype != down_dtype or w.device != down_dev or w.shape != (rank, 2 * hidden_size) for w in down_ws):
        return None
    if any(w.dtype != fg_dtype or w.device != fg_dev or w.shape != (hidden_size, rank) for w in (*fg_ws, *mg_ws)):
        return None
    if any(float(g.norm.eps) != gate_eps for g in gate_list):
        return None

    # Optional frozen layernorm weights per layer for fused MessageGate + RMSNorm.
    layer_rms_specs: list[tuple[tuple[torch.Tensor, ...] | None, float, torch.Tensor | None, float]] = []
    rms_key_parts: list[tuple] = []
    for layer in loop_layers:
        qkv_rms_ws: tuple[torch.Tensor, ...] | None = None
        qkv_rms_eps = 0.0
        in_norm = _extract_frozen_rms_weight(getattr(layer, "input_layernorm", None), hidden_size, down_dev)
        if in_norm is not None:
            qkv_rms_ws = (in_norm[0],)
            qkv_rms_eps = in_norm[1]
        else:
            qn = _extract_frozen_rms_weight(getattr(layer, "q_input_layernorm", None), hidden_size, down_dev)
            kn = _extract_frozen_rms_weight(getattr(layer, "k_input_layernorm", None), hidden_size, down_dev)
            vn = _extract_frozen_rms_weight(getattr(layer, "v_input_layernorm", None), hidden_size, down_dev)
            if (
                qn is not None
                and kn is not None
                and vn is not None
                and qn[1] == kn[1] == vn[1]
                and qn[0].dtype == kn[0].dtype == vn[0].dtype
            ):
                qkv_rms_ws = (qn[0], kn[0], vn[0])
                qkv_rms_eps = qn[1]
        mlp_norm = _extract_frozen_rms_weight(getattr(layer, "post_attention_layernorm", None), hidden_size, down_dev)
        mlp_rms_w = mlp_norm[0] if mlp_norm is not None else None
        mlp_rms_eps = mlp_norm[1] if mlp_norm is not None else 0.0
        layer_rms_specs.append((qkv_rms_ws, qkv_rms_eps, mlp_rms_w, mlp_rms_eps))
        rms_key_parts.append(
            (
                tuple((w.data_ptr(), w._version, w.dtype) for w in qkv_rms_ws) if qkv_rms_ws is not None else None,
                qkv_rms_eps,
                (mlp_rms_w.data_ptr(), mlp_rms_w._version, mlp_rms_w.dtype) if mlp_rms_w is not None else None,
                mlp_rms_eps,
            )
        )

    tid = id(msg_res)
    cached = _simplex_weights_cache.get(tid)
    if torch.compiler.is_compiling():
        return None if cached is None else cached[1]
    key = (
        query.data_ptr(),
        query._version,
        query.dtype,
        query.device,
        down_dtype,
        fg_dtype,
        tuple((w.data_ptr(), w._version) for w in (*down_ws, *fg_ws, *mg_ws)),
        tuple(rms_key_parts),
    )
    if cached is not None and cached[0] == key:
        return cached[1]

    acc_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    q_msg = query.detach().to(acc_dtype).reshape(num_loop_layers * 4, hidden_size).contiguous()
    register_static_tensor(q_msg)

    # Split each down_proj.weight [R, 2H] -> h-half [H, R] and m-half [H, R].
    w_dm_list = [w.detach()[:, hidden_size:].t() for w in down_ws]
    w_dm_flat = torch.cat(w_dm_list, dim=1).contiguous()  # [H, 4*L*R]
    register_static_tensor(w_dm_flat)

    layer_weights: list[SimplexLayerGateWeights] = []
    for li in range(num_loop_layers):
        base = 4 * li
        qkv_dh = [down_ws[base + k].detach()[:, :hidden_size].t() for k in range(3)]
        w_down_h_qkv = torch.stack(qkv_dh, dim=0).contiguous()  # [3, H, R]
        w_down_h_qkv_flat = torch.cat(qkv_dh, dim=1).contiguous()  # [H, 3*R]
        w_fg_qkv = torch.stack(
            [torch.cat([fg_ws[base + k].detach().t(), mg_ws[base + k].detach().t()], dim=-1) for k in range(3)],
            dim=0,
        ).contiguous()  # [3, R, 2H]
        w_down_h_mlp = down_ws[base + 3].detach()[:, :hidden_size].t().contiguous()  # [H, R]
        w_fg_mlp = torch.cat([fg_ws[base + 3].detach().t(), mg_ws[base + 3].detach().t()], dim=-1).contiguous()
        w_down_h_qkv_flat_t = w_down_h_qkv_flat.t().contiguous()
        w_down_h_mlp_t = w_down_h_mlp.t().contiguous()
        for t in (
            w_down_h_qkv,
            w_down_h_qkv_flat,
            w_fg_qkv,
            w_down_h_mlp,
            w_fg_mlp,
            w_down_h_qkv_flat_t,
            w_down_h_mlp_t,
        ):
            register_static_tensor(t)

        qkv_rms_ws, qkv_rms_eps, mlp_rms_w, mlp_rms_eps = layer_rms_specs[li]
        w_rms_qkv: torch.Tensor | None = None
        if qkv_rms_ws is not None:
            w_rms_qkv = (
                qkv_rms_ws[0].detach().contiguous()
                if len(qkv_rms_ws) == 1
                else torch.stack([w.detach() for w in qkv_rms_ws], dim=0).contiguous()
            )
            register_static_tensor(w_rms_qkv)
        w_rms_mlp: torch.Tensor | None = None
        if mlp_rms_w is not None:
            w_rms_mlp = mlp_rms_w.detach().contiguous()
            register_static_tensor(w_rms_mlp)

        layer_weights.append(
            SimplexLayerGateWeights(
                w_down_h_qkv=w_down_h_qkv,
                w_down_h_qkv_flat=w_down_h_qkv_flat,
                w_fg_qkv=w_fg_qkv,
                w_down_h_mlp=w_down_h_mlp,
                w_fg_mlp=w_fg_mlp,
                w_rms_qkv=w_rms_qkv,
                rms_eps_qkv=qkv_rms_eps,
                w_rms_mlp=w_rms_mlp,
                rms_eps_mlp=mlp_rms_eps,
                w_down_h_qkv_flat_t=w_down_h_qkv_flat_t,
                w_down_h_mlp_t=w_down_h_mlp_t,
            )
        )

    pack = SimplexPassWeights(
        q_msg=q_msg,
        w_dm_flat=w_dm_flat,
        layers=tuple(layer_weights),
        msg_eps=float(msg_res.norm.eps),
        gate_eps=gate_eps,
        num_loop_layers=num_loop_layers,
        rank=rank,
        hidden_size=hidden_size,
    )
    _simplex_weights_cache[tid] = (key, pack)
    weakref.finalize(msg_res, _simplex_weights_cache.pop, tid, None)
    return pack


# ---------------------------------------------------------------------------
# Triton Kernels for Theorem 1 (all STACK:0 LOCAL:0 on sm_120)
# ---------------------------------------------------------------------------


@triton.jit
def _pure_tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit(do_not_specialize=["N", "stride_h0_n", "stride_h1_n"])
def _simplex_prep_norm_kernel(
    h0_ptr,
    h1_ptr,
    u0_ptr,
    u1_ptr,
    u01_ptr,
    du_ptr,
    inv_r0_ptr,
    inv_r1_ptr,
    r0_ptr,
    r1_ptr,
    c_ptr,
    N,
    stride_h0_n,
    stride_h1_n,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ACC_FP64: tl.constexpr,
    WRITE_U01: tl.constexpr = False,
    ALIGNED_H8: tl.constexpr = False,
):
    """Fused RMSNorm(h0), RMSNorm(h1), du = u1 - u0, Gram scalars (r0, r1, c), and optional direct u01 [2N, H] cast."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    n64 = N.to(tl.int64)
    sh0 = tl.multiple_of(stride_h0_n.to(tl.int64), 8) if ALIGNED_H8 else stride_h0_n.to(tl.int64)
    sh1 = tl.multiple_of(stride_h1_n.to(tl.int64), 8) if ALIGNED_H8 else stride_h1_n.to(tl.int64)
    h0_row = h0_ptr + row * sh0
    h1_row = h1_ptr + row * sh1

    ss0 = tl.zeros((), dtype=acc_ty)
    ss1 = tl.zeros((), dtype=acc_ty)
    for h_off in range(0, H, BLOCK_H):
        offs = h_off + tl.arange(0, BLOCK_H)
        mask = offs < H
        x0 = tl.load(h0_row + offs, mask=mask, other=0.0).to(acc_ty)
        x1 = tl.load(h1_row + offs, mask=mask, other=0.0).to(acc_ty)
        ss0 += tl.sum(x0 * x0, axis=0)
        ss1 += tl.sum(x1 * x1, axis=0)

    if ACC_FP64:
        inv_r0 = 1.0 / tl.sqrt(ss0 / H + eps)
        inv_r1 = 1.0 / tl.sqrt(ss1 / H + eps)
    else:
        inv_r0 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(ss0, float(H)) + eps))
        inv_r1 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(ss1, float(H)) + eps))
    tl.store(inv_r0_ptr + row, inv_r0)
    tl.store(inv_r1_ptr + row, inv_r1)

    u0_row = u0_ptr + row * H
    u1_row = u1_ptr + row * H
    du_row = du_ptr + row * H
    rr0 = tl.zeros((), dtype=acc_ty)
    rr1 = tl.zeros((), dtype=acc_ty)
    cc = tl.zeros((), dtype=acc_ty)
    for h_off in range(0, H, BLOCK_H):
        offs = h_off + tl.arange(0, BLOCK_H)
        mask = offs < H
        x0 = tl.load(h0_row + offs, mask=mask, other=0.0).to(acc_ty)
        x1 = tl.load(h1_row + offs, mask=mask, other=0.0).to(acc_ty)
        u0 = x0 * inv_r0
        u1 = x1 * inv_r1
        tl.store(u0_row + offs, u0, mask=mask)
        tl.store(u1_row + offs, u1, mask=mask)
        if WRITE_U01:
            tl.store(u01_ptr + row * H + offs, u0.to(u01_ptr.dtype.element_ty), mask=mask)
            tl.store(u01_ptr + (n64 + row) * H + offs, u1.to(u01_ptr.dtype.element_ty), mask=mask)
        tl.store(du_row + offs, u1 - u0, mask=mask)
        rr0 += tl.sum(u0 * u0, axis=0)
        rr1 += tl.sum(u1 * u1, axis=0)
        cc += tl.sum(u0 * u1, axis=0)

    if ACC_FP64:
        tl.store(r0_ptr + row, rr0 / H)
        tl.store(r1_ptr + row, rr1 / H)
        tl.store(c_ptr + row, cc / H)
    else:
        tl.store(r0_ptr + row, tl.div_rn(rr0, float(H)))
        tl.store(r1_ptr + row, tl.div_rn(rr1, float(H)))
        tl.store(c_ptr + row, tl.div_rn(cc, float(H)))


@triton.jit(do_not_specialize=["N"])
def _simplex_prep_epilogue_fwd_kernel(
    logits_ptr,
    r0_ptr,
    r1_ptr,
    c_ptr,
    z01_ptr,
    alpha_layers_ptr,
    rho_ptr,
    ghm_layers_ptr,
    N,
    gate_eps,
    inv_sqrt_h,
    L: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fuses sigmoid(logits*inv_sqrt_h), exact IEEE rho, z0/z1 mix, cast, and layer-major [L, N, 4, R] store."""
    n = tl.program_id(0).to(tl.int64)
    l_idx = tl.program_id(1).to(tl.int64)
    n64 = N.to(tl.int64)

    r0 = tl.load(r0_ptr + n).to(tl.float32)
    r1 = tl.load(r1_ptr + n).to(tl.float32)
    c = tl.load(c_ptr + n).to(tl.float32)

    s_offs = l_idx * 4 + tl.arange(0, 4)
    logit = tl.load(logits_ptr + n * (L * 4) + s_offs).to(tl.float32) * inv_sqrt_h
    alpha = tl.sigmoid(logit)
    oma = 1.0 - alpha
    msq = oma * oma * r0 + (2.0 * oma * alpha) * c + alpha * alpha * r1 + gate_eps
    rho = tl.div_rn(1.0, tl.sqrt_rn(msq))

    tl.store(alpha_layers_ptr + (l_idx * n64 + n) * 4 + tl.arange(0, 4), alpha)
    tl.store(rho_ptr + n * (L * 4) + s_offs, rho)

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    sr_base = (l_idx * 4 + tl.arange(0, 4)[:, None]) * R + r_offs[None, :]
    sr_mask = r_mask[None, :]
    z0 = tl.load(z01_ptr + n * (L * 4 * R) + sr_base, mask=sr_mask, other=0.0).to(tl.float32)
    z1 = tl.load(z01_ptr + (n64 + n) * (L * 4 * R) + sr_base, mask=sr_mask, other=0.0).to(tl.float32)
    ghm = rho[:, None] * (oma[:, None] * z0 + alpha[:, None] * z1)
    tl.store(
        ghm_layers_ptr + ((l_idx * n64 + n) * 4 + tl.arange(0, 4)[:, None]) * R + r_offs[None, :],
        ghm.to(ghm_layers_ptr.dtype.element_ty),
        mask=sr_mask,
    )


@triton.jit(do_not_specialize=["N", "ga_mask", "gg_mask"])
def _simplex_prep_bwd_stage1_kernel(
    ga0,
    ga1,
    ga2,
    ga3,
    ga4,
    ga5,
    ga6,
    ga7,
    ga8,
    ga9,
    ga10,
    ga11,
    gg0,
    gg1,
    gg2,
    gg3,
    gg4,
    gg5,
    gg6,
    gg7,
    gg8,
    gg9,
    gg10,
    gg11,
    z01_ptr,
    alpha_layers_ptr,
    rho_ptr,
    r0_ptr,
    r1_ptr,
    c_ptr,
    dz01_ptr,
    gr0_part_ptr,
    gr1_part_ptr,
    gc_part_ptr,
    da_tilde_ptr,
    N,
    ga_mask,
    gg_mask,
    inv_sqrt_h,
    L: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_DIRECT_PTRS: tl.constexpr,
):
    """Fuses per-layer grad_alpha/grad_ghm read (zero torch.stack, CUDA-Graph safe!) + adjoints + dz01 store."""
    n = tl.program_id(0).to(tl.int64)
    l_idx = tl.program_id(1).to(tl.int64)
    l_i32 = tl.program_id(1)
    n64 = N.to(tl.int64)

    r0 = tl.load(r0_ptr + n).to(tl.float32)
    r1 = tl.load(r1_ptr + n).to(tl.float32)
    c = tl.load(c_ptr + n).to(tl.float32)

    s_offs = l_idx * 4 + tl.arange(0, 4)
    alpha = tl.load(alpha_layers_ptr + (l_idx * n64 + n) * 4 + tl.arange(0, 4)).to(tl.float32)
    rho = tl.load(rho_ptr + n * (L * 4) + s_offs).to(tl.float32)
    oma = 1.0 - alpha

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    sr_mask = r_mask[None, :]
    row_g_offs = (n * 4 + tl.arange(0, 4)[:, None]) * R + r_offs[None, :]
    a_offs = n * 4 + tl.arange(0, 4)

    if USE_DIRECT_PTRS:
        has_ga = (ga_mask & (1 << l_i32)) != 0
        has_gg = (gg_mask & (1 << l_i32)) != 0
        ga_ptr = ga0
        if l_i32 == 1 and L > 1:
            ga_ptr = ga1
        if l_i32 == 2 and L > 2:
            ga_ptr = ga2
        if l_i32 == 3 and L > 3:
            ga_ptr = ga3
        if l_i32 == 4 and L > 4:
            ga_ptr = ga4
        if l_i32 == 5 and L > 5:
            ga_ptr = ga5
        if l_i32 == 6 and L > 6:
            ga_ptr = ga6
        if l_i32 == 7 and L > 7:
            ga_ptr = ga7
        if l_i32 == 8 and L > 8:
            ga_ptr = ga8
        if l_i32 == 9 and L > 9:
            ga_ptr = ga9
        if l_i32 == 10 and L > 10:
            ga_ptr = ga10
        if l_i32 == 11 and L > 11:
            ga_ptr = ga11
        grad_alpha = tl.load(ga_ptr + a_offs, mask=has_ga, other=0.0).to(tl.float32)

        gg_ptr = gg0
        if l_i32 == 1 and L > 1:
            gg_ptr = gg1
        if l_i32 == 2 and L > 2:
            gg_ptr = gg2
        if l_i32 == 3 and L > 3:
            gg_ptr = gg3
        if l_i32 == 4 and L > 4:
            gg_ptr = gg4
        if l_i32 == 5 and L > 5:
            gg_ptr = gg5
        if l_i32 == 6 and L > 6:
            gg_ptr = gg6
        if l_i32 == 7 and L > 7:
            gg_ptr = gg7
        if l_i32 == 8 and L > 8:
            gg_ptr = gg8
        if l_i32 == 9 and L > 9:
            gg_ptr = gg9
        if l_i32 == 10 and L > 10:
            gg_ptr = gg10
        if l_i32 == 11 and L > 11:
            gg_ptr = gg11
        dgh = tl.load(gg_ptr + row_g_offs, mask=sr_mask & has_gg, other=0.0).to(tl.float32)
    else:
        grad_alpha = tl.load(ga0 + (l_idx * n64 + n) * 4 + tl.arange(0, 4)).to(tl.float32)
        dgh = tl.load(
            gg0 + ((l_idx * n64 + n) * 4 + tl.arange(0, 4)[:, None]) * R + r_offs[None, :],
            mask=sr_mask,
            other=0.0,
        ).to(tl.float32)

    sr_base = (l_idx * 4 + tl.arange(0, 4)[:, None]) * R + r_offs[None, :]
    z0 = tl.load(z01_ptr + n * (L * 4 * R) + sr_base, mask=sr_mask, other=0.0).to(tl.float32)
    z1 = tl.load(z01_ptr + (n64 + n) * (L * 4 * R) + sr_base, mask=sr_mask, other=0.0).to(tl.float32)

    dz0 = (rho * oma)[:, None] * dgh
    dz1 = (rho * alpha)[:, None] * dgh
    tl.store(dz01_ptr + n * (L * 4 * R) + sr_base, dz0.to(dz01_ptr.dtype.element_ty), mask=sr_mask)
    tl.store(dz01_ptr + (n64 + n) * (L * 4 * R) + sr_base, dz1.to(dz01_ptr.dtype.element_ty), mask=sr_mask)

    z_mix = oma[:, None] * z0 + alpha[:, None] * z1
    g_rho = tl.sum(tl.where(sr_mask, dgh * z_mix, 0.0), axis=1)
    g_msq = -0.5 * (rho * rho * rho) * g_rho
    g_alpha_z = rho * tl.sum(tl.where(sr_mask, dgh * (z1 - z0), 0.0), axis=1)
    g_alpha_msq = g_msq * (2.0 * (alpha * r1 - oma * r0 + (1.0 - 2.0 * alpha) * c))
    g_alpha = grad_alpha + g_alpha_z + g_alpha_msq

    da_tilde = g_alpha * alpha * oma * inv_sqrt_h
    tl.store(da_tilde_ptr + n * (L * 4) + s_offs, da_tilde.to(da_tilde_ptr.dtype.element_ty))
    tl.store(gr0_part_ptr + n * L + l_idx, tl.sum(g_msq * (oma * oma), axis=0))
    tl.store(gr1_part_ptr + n * L + l_idx, tl.sum(g_msq * (alpha * alpha), axis=0))
    tl.store(gc_part_ptr + n * L + l_idx, tl.sum(g_msq * (2.0 * oma * alpha), axis=0))


@triton.jit(do_not_specialize=["N"])
def _simplex_prep_bwd_stage2_kernel(
    gu0_ptr,
    gu1_ptr,
    dz01_dx_ptr,
    du_attn_ptr,
    u0_ptr,
    u1_ptr,
    inv_r0_ptr,
    inv_r1_ptr,
    gr0_part_ptr,
    gr1_part_ptr,
    gc_part_ptr,
    dh12_ptr,
    dh18_ptr,
    N,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_GU0: tl.constexpr = True,
    HAS_GU1: tl.constexpr = True,
    COMPUTE_DH0: tl.constexpr = True,
    COMPUTE_DH1: tl.constexpr = True,
):
    """Reduces L-slot scalars and fuses gu0/gu1 + RMSNorm(h12/h18) backward directly into dh12/dh18."""
    n = tl.program_id(0).to(tl.int64)
    n64 = N.to(tl.int64)
    inv_h = 1.0 / float(H)
    l_offs = tl.arange(0, L_PAD)
    l_mask = l_offs < L
    g_r0 = tl.sum(tl.load(gr0_part_ptr + n * L + l_offs, mask=l_mask, other=0.0).to(tl.float32), axis=0)
    g_r1 = tl.sum(tl.load(gr1_part_ptr + n * L + l_offs, mask=l_mask, other=0.0).to(tl.float32), axis=0)
    g_c = tl.sum(tl.load(gc_part_ptr + n * L + l_offs, mask=l_mask, other=0.0).to(tl.float32), axis=0)

    ir0 = tl.load(inv_r0_ptr + n).to(tl.float32)
    ir1 = tl.load(inv_r1_ptr + n).to(tl.float32)

    dot0 = 0.0
    dot1 = 0.0
    for h_start in range(0, H, BLOCK_H):
        offs = h_start + tl.arange(0, BLOCK_H)
        mask = offs < H
        u0_v = tl.load(u0_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
        u1_v = tl.load(u1_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
        du_a = tl.load(du_attn_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DH0:
            gu0_v = (
                tl.load(dz01_dx_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
                + (2.0 * inv_h * g_r0) * u0_v
                + (inv_h * g_c) * u1_v
                - du_a
            )
            if HAS_GU0:
                gu0_v = gu0_v + tl.load(gu0_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
            dot0 += tl.sum(gu0_v * u0_v, axis=0)
        if COMPUTE_DH1:
            gu1_v = (
                tl.load(dz01_dx_ptr + (n64 + n) * H + offs, mask=mask, other=0.0).to(tl.float32)
                + (2.0 * inv_h * g_r1) * u1_v
                + (inv_h * g_c) * u0_v
                + du_a
            )
            if HAS_GU1:
                gu1_v = gu1_v + tl.load(gu1_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
            dot1 += tl.sum(gu1_v * u1_v, axis=0)

    mean0 = dot0 * inv_h
    mean1 = dot1 * inv_h
    for h_start in range(0, H, BLOCK_H):
        offs = h_start + tl.arange(0, BLOCK_H)
        mask = offs < H
        u0_v = tl.load(u0_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
        u1_v = tl.load(u1_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
        du_a = tl.load(du_attn_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DH0:
            gu0_v = (
                tl.load(dz01_dx_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
                + (2.0 * inv_h * g_r0) * u0_v
                + (inv_h * g_c) * u1_v
                - du_a
            )
            if HAS_GU0:
                gu0_v = gu0_v + tl.load(gu0_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
            dh0 = ir0 * (gu0_v - mean0 * u0_v)
            tl.store(dh12_ptr + n * H + offs, dh0.to(dh12_ptr.dtype.element_ty), mask=mask)
        if COMPUTE_DH1:
            gu1_v = (
                tl.load(dz01_dx_ptr + (n64 + n) * H + offs, mask=mask, other=0.0).to(tl.float32)
                + (2.0 * inv_h * g_r1) * u1_v
                + (inv_h * g_c) * u0_v
                + du_a
            )
            if HAS_GU1:
                gu1_v = gu1_v + tl.load(gu1_ptr + n * H + offs, mask=mask, other=0.0).to(tl.float32)
            dh1 = ir1 * (gu1_v - mean1 * u1_v)
            tl.store(dh18_ptr + n * H + offs, dh1.to(dh18_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=["N", "stride_fg_g", "stride_fg_n", "stride_h_g", "stride_h_n", "stride_a_n", "stride_a_g"]
)
def _simplex_msg_gate_fwd_kernel(
    fg_mg_ptr,
    h_ptr,
    u0_ptr,
    u1_ptr,
    alpha_ptr,
    out_ptr,
    N,
    stride_fg_g,
    stride_fg_n,
    stride_h_g,
    stride_h_n,
    stride_a_n,
    stride_a_g,
    stride_out_g,
    stride_out_n,
    H: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """Fused simplex gate epilogue: reconstructs ``m = (1-a)*u0 + a*u1`` in registers with ZERO HBM ``m``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    n = tl.program_id(0).to(tl.int64)
    h_tile = tl.program_id(1).to(tl.int64)
    offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H

    u0 = tl.load(u0_ptr + n * H + offs, mask=mask, other=0.0).to(acc_ty)
    u1 = tl.load(u1_ptr + n * H + offs, mask=mask, other=0.0).to(acc_ty)
    if H_SHARED:
        h_val = tl.load(h_ptr + n * stride_h_n + offs, mask=mask, other=0.0).to(acc_ty)

    for g in tl.static_range(G):
        a = tl.load(alpha_ptr + n * stride_a_n + g * stride_a_g).to(acc_ty)
        m_val = (1.0 - a) * u0 + a * u1
        fg_base = fg_mg_ptr + g * stride_fg_g + n * stride_fg_n
        fg_raw = tl.load(fg_base + offs, mask=mask, other=0.0).to(acc_ty)
        mg_raw = tl.load(fg_base + H + offs, mask=mask, other=0.0).to(acc_ty)
        fg = _pure_tanh(fg_raw)
        mg = _pure_tanh(mg_raw)
        if not H_SHARED:
            h_val = tl.load(h_ptr + g * stride_h_g + n * stride_h_n + offs, mask=mask, other=0.0).to(acc_ty)
        out_val = (1.0 - fg) * h_val + mg * m_val
        tl.store(out_ptr + g * stride_out_g + n * stride_out_n + offs, out_val, mask=mask)


@triton.jit(
    do_not_specialize=[
        "N",
        "stride_fg_g",
        "stride_fg_n",
        "stride_h_g",
        "stride_h_n",
        "stride_a_n",
        "stride_a_g",
        "stride_do_g",
        "stride_do_n",
        "stride_dfg_g",
        "stride_dfg_n",
        "stride_dh_g",
        "stride_dh_n",
    ]
)
def _simplex_msg_gate_bwd_kernel(
    fg_mg_ptr,
    h_ptr,
    u0_ptr,
    u1_ptr,
    alpha_ptr,
    dout_ptr,
    dfg_mg_ptr,
    dh_epi_ptr,
    du0_ptr,
    du1_ptr,
    g_alpha_ptr,
    N,
    stride_fg_g,
    stride_fg_n,
    stride_h_g,
    stride_h_n,
    stride_a_n,
    stride_a_g,
    stride_do_g,
    stride_do_n,
    stride_dfg_g,
    stride_dfg_n,
    stride_dh_g,
    stride_dh_n,
    H: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ACC_FP64: tl.constexpr,
    ACCUM_DU: tl.constexpr = False,
):
    """Single-CTA-per-row simplex gate backward: zero atomics, zero ``dm``, exact ``du0/du1/g_alpha`` in registers."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    n = tl.program_id(0).to(tl.int64)

    a0 = tl.load(alpha_ptr + n * stride_a_n + 0 * stride_a_g).to(acc_ty)
    ga0 = tl.zeros((), dtype=acc_ty)
    if G == 3:
        a1 = tl.load(alpha_ptr + n * stride_a_n + 1 * stride_a_g).to(acc_ty)
        a2 = tl.load(alpha_ptr + n * stride_a_n + 2 * stride_a_g).to(acc_ty)
        ga1 = tl.zeros((), dtype=acc_ty)
        ga2 = tl.zeros((), dtype=acc_ty)

    u0_row = u0_ptr + n * H
    u1_row = u1_ptr + n * H
    du0_row = du0_ptr + n * H
    du1_row = du1_ptr + n * H

    for h_off in range(0, H, BLOCK_H):
        offs = h_off + tl.arange(0, BLOCK_H)
        mask = offs < H
        u0 = tl.load(u0_row + offs, mask=mask, other=0.0).to(acc_ty)
        u1 = tl.load(u1_row + offs, mask=mask, other=0.0).to(acc_ty)
        du = u1 - u0
        du0_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        du1_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        if H_SHARED:
            h_val = tl.load(h_ptr + n * stride_h_n + offs, mask=mask, other=0.0).to(acc_ty)
            dh_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)

        # Gate 0
        m0 = (1.0 - a0) * u0 + a0 * u1
        fg_base = fg_mg_ptr + n * stride_fg_n
        fg0 = _pure_tanh(tl.load(fg_base + offs, mask=mask, other=0.0).to(acc_ty))
        mg0 = _pure_tanh(tl.load(fg_base + H + offs, mask=mask, other=0.0).to(acc_ty))
        if not H_SHARED:
            h_val = tl.load(h_ptr + n * stride_h_n + offs, mask=mask, other=0.0).to(acc_ty)
        do0 = tl.load(dout_ptr + n * stride_do_n + offs, mask=mask, other=0.0).to(acc_ty)
        dfg_base = dfg_mg_ptr + n * stride_dfg_n
        tl.store(dfg_base + offs, ((-do0 * h_val) * (1.0 - fg0 * fg0)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
        tl.store(dfg_base + H + offs, ((do0 * m0) * (1.0 - mg0 * mg0)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
        dh0 = do0 * (1.0 - fg0)
        if H_SHARED:
            dh_acc += dh0
        else:
            tl.store(dh_epi_ptr + n * stride_dh_n + offs, dh0, mask=mask)
        gm0 = do0 * mg0
        du0_acc += (1.0 - a0) * gm0
        du1_acc += a0 * gm0
        ga0 += tl.sum(gm0 * du, axis=0)

        if G == 3:
            # Gate 1
            m1 = (1.0 - a1) * u0 + a1 * u1
            fg_base1 = fg_mg_ptr + stride_fg_g + n * stride_fg_n
            fg1 = _pure_tanh(tl.load(fg_base1 + offs, mask=mask, other=0.0).to(acc_ty))
            mg1 = _pure_tanh(tl.load(fg_base1 + H + offs, mask=mask, other=0.0).to(acc_ty))
            if not H_SHARED:
                h_val = tl.load(h_ptr + stride_h_g + n * stride_h_n + offs, mask=mask, other=0.0).to(acc_ty)
            do1 = tl.load(dout_ptr + stride_do_g + n * stride_do_n + offs, mask=mask, other=0.0).to(acc_ty)
            dfg_base1 = dfg_mg_ptr + stride_dfg_g + n * stride_dfg_n
            tl.store(dfg_base1 + offs, ((-do1 * h_val) * (1.0 - fg1 * fg1)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
            tl.store(dfg_base1 + H + offs, ((do1 * m1) * (1.0 - mg1 * mg1)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
            dh1 = do1 * (1.0 - fg1)
            if H_SHARED:
                dh_acc += dh1
            else:
                tl.store(dh_epi_ptr + stride_dh_g + n * stride_dh_n + offs, dh1, mask=mask)
            gm1 = do1 * mg1
            du0_acc += (1.0 - a1) * gm1
            du1_acc += a1 * gm1
            ga1 += tl.sum(gm1 * du, axis=0)

            # Gate 2
            m2 = (1.0 - a2) * u0 + a2 * u1
            fg_base2 = fg_mg_ptr + 2 * stride_fg_g + n * stride_fg_n
            fg2 = _pure_tanh(tl.load(fg_base2 + offs, mask=mask, other=0.0).to(acc_ty))
            mg2 = _pure_tanh(tl.load(fg_base2 + H + offs, mask=mask, other=0.0).to(acc_ty))
            if not H_SHARED:
                h_val = tl.load(h_ptr + 2 * stride_h_g + n * stride_h_n + offs, mask=mask, other=0.0).to(acc_ty)
            do2 = tl.load(dout_ptr + 2 * stride_do_g + n * stride_do_n + offs, mask=mask, other=0.0).to(acc_ty)
            dfg_base2 = dfg_mg_ptr + 2 * stride_dfg_g + n * stride_dfg_n
            tl.store(dfg_base2 + offs, ((-do2 * h_val) * (1.0 - fg2 * fg2)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
            tl.store(dfg_base2 + H + offs, ((do2 * m2) * (1.0 - mg2 * mg2)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
            dh2 = do2 * (1.0 - fg2)
            if H_SHARED:
                dh_acc += dh2
            else:
                tl.store(dh_epi_ptr + 2 * stride_dh_g + n * stride_dh_n + offs, dh2, mask=mask)
            gm2 = do2 * mg2
            du0_acc += (1.0 - a2) * gm2
            du1_acc += a2 * gm2
            ga2 += tl.sum(gm2 * du, axis=0)

        if H_SHARED:
            tl.store(dh_epi_ptr + n * stride_dh_n + offs, dh_acc, mask=mask)
        if ACCUM_DU:
            du0_acc = du0_acc + tl.load(du0_row + offs, mask=mask, other=0.0).to(acc_ty)
        tl.store(du0_row + offs, du0_acc, mask=mask)
        if ACCUM_DU:
            du1_acc = du1_acc + tl.load(du1_row + offs, mask=mask, other=0.0).to(acc_ty)
        tl.store(du1_row + offs, du1_acc, mask=mask)

    tl.store(g_alpha_ptr + n * G + 0, ga0)
    if G == 3:
        tl.store(g_alpha_ptr + n * G + 1, ga1)
        tl.store(g_alpha_ptr + n * G + 2, ga2)


@triton.jit(
    do_not_specialize=[
        "N",
        "stride_fg_g",
        "stride_fg_n",
        "stride_h_g",
        "stride_h_n",
        "stride_a_n",
        "stride_a_g",
        "stride_do_g",
        "stride_do_n",
        "stride_dfg_g",
        "stride_dfg_n",
        "stride_dh_g",
        "stride_dh_n",
        "stride_gu0_n",
        "stride_gu1_n",
    ]
)
def _simplex_msg_gate_bwd_split1p_kernel(
    fg_mg_ptr,
    h_ptr,
    u0_ptr,
    u1_ptr,
    alpha_ptr,
    dout_ptr,
    gu0_ptr,
    gu1_ptr,
    dfg_mg_ptr,
    dh_epi_ptr,
    du0_ptr,
    du1_ptr,
    g_alpha_ptr,
    N,
    stride_fg_g,
    stride_fg_n,
    stride_h_g,
    stride_h_n,
    stride_a_n,
    stride_a_g,
    stride_do_g,
    stride_do_n,
    stride_dfg_g,
    stride_dfg_n,
    stride_dh_g,
    stride_dh_n,
    stride_gu0_n,
    stride_gu1_n,
    H: tl.constexpr,
    H_LO: tl.constexpr,
    H_HI: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    ACC_FP64: tl.constexpr,
    ALIGNED_H8: tl.constexpr = True,
    ACCUM_DU: tl.constexpr = False,
    HAS_GU0: tl.constexpr = False,
    HAS_GU1: tl.constexpr = False,
):
    """Single-pass zero-dead-lane ``H_LO + H_HI`` simplex gate backward (``LDG/STG.E.U16=0``, read-only ``gu0/gu1``)."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    n = tl.program_id(0).to(tl.int64)
    sfgg = tl.multiple_of(stride_fg_g.to(tl.int64), 8) if ALIGNED_H8 else stride_fg_g.to(tl.int64)
    sfgn = tl.multiple_of(stride_fg_n.to(tl.int64), 8) if ALIGNED_H8 else stride_fg_n.to(tl.int64)
    shg = tl.multiple_of(stride_h_g.to(tl.int64), 8) if ALIGNED_H8 else stride_h_g.to(tl.int64)
    shn = tl.multiple_of(stride_h_n.to(tl.int64), 8) if ALIGNED_H8 else stride_h_n.to(tl.int64)
    sdog = tl.multiple_of(stride_do_g.to(tl.int64), 8) if ALIGNED_H8 else stride_do_g.to(tl.int64)
    sdon = tl.multiple_of(stride_do_n.to(tl.int64), 8) if ALIGNED_H8 else stride_do_n.to(tl.int64)
    sdfgg = tl.multiple_of(stride_dfg_g.to(tl.int64), 8) if ALIGNED_H8 else stride_dfg_g.to(tl.int64)
    sdfgn = tl.multiple_of(stride_dfg_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dfg_n.to(tl.int64)
    sdhg = tl.multiple_of(stride_dh_g.to(tl.int64), 8) if ALIGNED_H8 else stride_dh_g.to(tl.int64)
    sdhn = tl.multiple_of(stride_dh_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dh_n.to(tl.int64)
    sgu0 = tl.multiple_of(stride_gu0_n.to(tl.int64), 8) if ALIGNED_H8 else stride_gu0_n.to(tl.int64)
    sgu1 = tl.multiple_of(stride_gu1_n.to(tl.int64), 8) if ALIGNED_H8 else stride_gu1_n.to(tl.int64)

    o_lo = tl.max_contiguous(tl.multiple_of(tl.arange(0, H_LO), 16), 16)
    o_hi = H_LO + tl.max_contiguous(tl.multiple_of(tl.arange(0, H_HI), 16), 16)

    u0_lo = tl.load(u0_ptr + n * H + o_lo).to(acc_ty)
    u0_hi = tl.load(u0_ptr + n * H + o_hi).to(acc_ty)
    u1_lo = tl.load(u1_ptr + n * H + o_lo).to(acc_ty)
    u1_hi = tl.load(u1_ptr + n * H + o_hi).to(acc_ty)
    du_lo = u1_lo - u0_lo
    du_hi = u1_hi - u0_hi
    du0_lo = tl.zeros((H_LO,), dtype=acc_ty)
    du0_hi = tl.zeros((H_HI,), dtype=acc_ty)
    du1_lo = tl.zeros((H_LO,), dtype=acc_ty)
    du1_hi = tl.zeros((H_HI,), dtype=acc_ty)
    if H_SHARED:
        h_lo = tl.load(h_ptr + n * shn + o_lo).to(acc_ty)
        h_hi = tl.load(h_ptr + n * shn + o_hi).to(acc_ty)
        dh_lo = tl.zeros((H_LO,), dtype=acc_ty)
        dh_hi = tl.zeros((H_HI,), dtype=acc_ty)

    for g in tl.static_range(G):
        a = tl.load(alpha_ptr + n * stride_a_n + g * stride_a_g).to(acc_ty)
        m_lo = (1.0 - a) * u0_lo + a * u1_lo
        m_hi = (1.0 - a) * u0_hi + a * u1_hi
        fg_base = fg_mg_ptr + g * sfgg + n * sfgn
        fg_lo = _pure_tanh(tl.load(fg_base + o_lo).to(acc_ty))
        fg_hi = _pure_tanh(tl.load(fg_base + o_hi).to(acc_ty))
        mg_lo = _pure_tanh(tl.load(fg_base + H + o_lo).to(acc_ty))
        mg_hi = _pure_tanh(tl.load(fg_base + H + o_hi).to(acc_ty))
        if not H_SHARED:
            h_lo = tl.load(h_ptr + g * shg + n * shn + o_lo).to(acc_ty)
            h_hi = tl.load(h_ptr + g * shg + n * shn + o_hi).to(acc_ty)
        do_base = dout_ptr + g * sdog + n * sdon
        do_lo = tl.load(do_base + o_lo).to(acc_ty)
        do_hi = tl.load(do_base + o_hi).to(acc_ty)
        dfg_base = dfg_mg_ptr + g * sdfgg + n * sdfgn
        tl.store(dfg_base + o_lo, ((-do_lo * h_lo) * (1.0 - fg_lo * fg_lo)).to(dfg_mg_ptr.dtype.element_ty))
        tl.store(dfg_base + o_hi, ((-do_hi * h_hi) * (1.0 - fg_hi * fg_hi)).to(dfg_mg_ptr.dtype.element_ty))
        tl.store(dfg_base + H + o_lo, ((do_lo * m_lo) * (1.0 - mg_lo * mg_lo)).to(dfg_mg_ptr.dtype.element_ty))
        tl.store(dfg_base + H + o_hi, ((do_hi * m_hi) * (1.0 - mg_hi * mg_hi)).to(dfg_mg_ptr.dtype.element_ty))
        dhg_lo = do_lo * (1.0 - fg_lo)
        dhg_hi = do_hi * (1.0 - fg_hi)
        if H_SHARED:
            dh_lo += dhg_lo
            dh_hi += dhg_hi
        else:
            tl.store(dh_epi_ptr + g * sdhg + n * sdhn + o_lo, dhg_lo)
            tl.store(dh_epi_ptr + g * sdhg + n * sdhn + o_hi, dhg_hi)
        dm_lo = do_lo * mg_lo
        dm_hi = do_hi * mg_hi
        du0_lo += dm_lo * (1.0 - a)
        du0_hi += dm_hi * (1.0 - a)
        du1_lo += dm_lo * a
        du1_hi += dm_hi * a
        ga = tl.sum(dm_lo * du_lo, axis=0) + tl.sum(dm_hi * du_hi, axis=0)
        tl.store(g_alpha_ptr + n * G + g, ga)

    if H_SHARED:
        tl.store(dh_epi_ptr + n * sdhn + o_lo, dh_lo)
        tl.store(dh_epi_ptr + n * sdhn + o_hi, dh_hi)
    if HAS_GU0:
        du0_lo = du0_lo + tl.load(gu0_ptr + n * sgu0 + o_lo, eviction_policy="evict_first").to(acc_ty)
        du0_hi = du0_hi + tl.load(gu0_ptr + n * sgu0 + o_hi, eviction_policy="evict_first").to(acc_ty)
    elif ACCUM_DU:
        du0_lo = du0_lo + tl.load(du0_ptr + n * H + o_lo).to(acc_ty)
        du0_hi = du0_hi + tl.load(du0_ptr + n * H + o_hi).to(acc_ty)
    tl.store(du0_ptr + n * H + o_lo, du0_lo)
    tl.store(du0_ptr + n * H + o_hi, du0_hi)
    if HAS_GU1:
        du1_lo = du1_lo + tl.load(gu1_ptr + n * sgu1 + o_lo, eviction_policy="evict_first").to(acc_ty)
        du1_hi = du1_hi + tl.load(gu1_ptr + n * sgu1 + o_hi, eviction_policy="evict_first").to(acc_ty)
    elif ACCUM_DU:
        du1_lo = du1_lo + tl.load(du1_ptr + n * H + o_lo).to(acc_ty)
        du1_hi = du1_hi + tl.load(du1_ptr + n * H + o_hi).to(acc_ty)
    tl.store(du1_ptr + n * H + o_lo, du1_lo)
    tl.store(du1_ptr + n * H + o_hi, du1_hi)


@triton.jit(do_not_specialize=["M_ROWS", "stride_h_m", "stride_dn_m", "stride_de_m"])
def _add_rms_norm_bwd_kernel(
    h_ptr,
    dh_norm_ptr,
    dh_epi_ptr,
    inv_r_ptr,
    dh_out_ptr,
    M_ROWS,
    stride_h_m,
    stride_dn_m,
    stride_de_m,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """Fused ``dh_out = dh_epi + inv_r * dh_norm - inv_r^3 * mean(dh_norm * h) * h``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    h_row = h_ptr + row * stride_h_m
    dn_row = dh_norm_ptr + row * stride_dn_m
    de_row = dh_epi_ptr + row * stride_de_m
    out_row = dh_out_ptr + row * H
    inv_r = tl.load(inv_r_ptr + row).to(acc_ty)

    dot = tl.zeros((), dtype=acc_ty)
    for h_off in range(0, H, BLOCK_H):
        offs = h_off + tl.arange(0, BLOCK_H)
        mask = offs < H
        h_v = tl.load(h_row + offs, mask=mask, other=0.0).to(acc_ty)
        dn_v = tl.load(dn_row + offs, mask=mask, other=0.0).to(acc_ty)
        dot += tl.sum(dn_v * h_v, axis=0)
    coeff = (inv_r * inv_r * inv_r) * (dot / H)

    for h_off in range(0, H, BLOCK_H):
        offs = h_off + tl.arange(0, BLOCK_H)
        mask = offs < H
        h_v = tl.load(h_row + offs, mask=mask, other=0.0).to(acc_ty)
        dn_v = tl.load(dn_row + offs, mask=mask, other=0.0).to(acc_ty)
        de_v = tl.load(de_row + offs, mask=mask, other=0.0).to(acc_ty)
        val = de_v + inv_r * dn_v - coeff * h_v
        tl.store(out_row + offs, val.to(dh_out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M_ROWS", "stride_h_m", "stride_dn_m", "stride_de_m"])
def _add_rms_norm_bwd_split1p_kernel(
    h_ptr,
    dh_norm_ptr,
    dh_epi_ptr,
    inv_r_ptr,
    dh_out_ptr,
    M_ROWS,
    stride_h_m,
    stride_dn_m,
    stride_de_m,
    H: tl.constexpr,
    H_LO: tl.constexpr,
    H_HI: tl.constexpr,
    ACC_FP64: tl.constexpr,
    ALIGNED_H8: tl.constexpr = True,
):
    """Single-pass zero-dead-lane ``2048+256`` ``dh_out = dh_epi + inv_r*dh_norm - inv_r^3*mean(dh_norm*h)*h``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    sh = tl.multiple_of(stride_h_m.to(tl.int64), 8) if ALIGNED_H8 else stride_h_m.to(tl.int64)
    sdn = tl.multiple_of(stride_dn_m.to(tl.int64), 8) if ALIGNED_H8 else stride_dn_m.to(tl.int64)
    sde = tl.multiple_of(stride_de_m.to(tl.int64), 8) if ALIGNED_H8 else stride_de_m.to(tl.int64)

    h_row = h_ptr + row * sh
    dn_row = dh_norm_ptr + row * sdn
    de_row = dh_epi_ptr + row * sde
    out_row = dh_out_ptr + row * H
    inv_r = tl.load(inv_r_ptr + row).to(acc_ty)

    o_lo = tl.max_contiguous(tl.multiple_of(tl.arange(0, H_LO), 16), 16)
    o_hi = H_LO + tl.max_contiguous(tl.multiple_of(tl.arange(0, H_HI), 16), 16)

    h_lo = tl.load(h_row + o_lo).to(acc_ty)
    h_hi = tl.load(h_row + o_hi).to(acc_ty)
    dn_lo = tl.load(dn_row + o_lo).to(acc_ty)
    dn_hi = tl.load(dn_row + o_hi).to(acc_ty)

    dot = tl.sum(dn_lo * h_lo, axis=0) + tl.sum(dn_hi * h_hi, axis=0)
    mean_dot = dot / H if ACC_FP64 else tl.div_rn(dot, float(H))
    coeff = (inv_r * inv_r * inv_r) * mean_dot

    de_lo = tl.load(de_row + o_lo).to(acc_ty)
    tl.store(out_row + o_lo, (de_lo + inv_r * dn_lo - coeff * h_lo).to(dh_out_ptr.dtype.element_ty))

    de_hi = tl.load(de_row + o_hi).to(acc_ty)
    tl.store(out_row + o_hi, (de_hi + inv_r * dn_hi - coeff * h_hi).to(dh_out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["M_ROWS", "N_CUR"])
def _unweighted_rms_norm_cast_kernel(
    h_ptr,
    out_ptr,
    inv_r_ptr,
    M_ROWS,
    N_CUR,
    stride_h_g,
    stride_ir_g,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    ACC_FP64: tl.constexpr,
    STRIDED_G: tl.constexpr = False,
):
    """Exact-IEEE ``h_norm = (h * inv_r).to(out_dtype)`` and ``inv_r`` in one 128-bit vectorized pass."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    if STRIDED_G:
        n_cur64 = N_CUR.to(tl.int64)
        g_idx = row // n_cur64
        n_idx = row - g_idx * n_cur64
        shg = tl.multiple_of(stride_h_g.to(tl.int64), 8) if (H % 8 == 0) else stride_h_g.to(tl.int64)
        h_row = h_ptr + g_idx * shg + n_idx * H
        ir_dst = inv_r_ptr + g_idx * stride_ir_g.to(tl.int64) + n_idx
    else:
        h_row = h_ptr + row * H
        ir_dst = inv_r_ptr + row
    out_row = out_ptr + row * H
    if SINGLE_TILE:
        offs = (
            tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), 16), 16) if (H % 8 == 0) else tl.arange(0, BLOCK_H)
        )
        mask = offs < H
        x = tl.load(h_row + offs, mask=mask, other=0.0).to(acc_ty)
        sum_sq = tl.sum(x * x, axis=0)
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / H + eps)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(H)) + eps))
        tl.store(ir_dst, inv_r)
        tl.store(out_row + offs, (x * inv_r).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        sum_sq = tl.zeros((), dtype=acc_ty)
        for h_off in range(0, H, BLOCK_H):
            offs = h_off + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(h_row + offs, mask=mask, other=0.0).to(acc_ty)
            sum_sq += tl.sum(x * x, axis=0)
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / H + eps)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(H)) + eps))
        tl.store(ir_dst, inv_r)
        for h_off in range(0, H, BLOCK_H):
            offs = h_off + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(h_row + offs, mask=mask, other=0.0).to(acc_ty)
            tl.store(out_row + offs, (x * inv_r).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M", "N_A", "N_C"])
def _simplex_bmm_k64_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N_A,
    N_C,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """SM120-friendly 128-bit vectorized batched GEMM ``[G, M, K] @ [G, K, N] -> [G, M, N]`` for small ``K <= 64``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_g = tl.program_id(2).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    offs_k = tl.arange(0, BK).to(tl.int64)
    m_mask = offs_m < M
    n_mask = offs_n < N
    k_mask = offs_k < K
    a = tl.load(
        a_ptr + (pid_g * N_A.to(tl.int64) + offs_m[:, None]) * K + offs_k[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    b = tl.load(
        b_ptr + (pid_g * K + offs_k[:, None]) * N + offs_n[None, :],
        mask=k_mask[:, None] & n_mask[None, :],
        other=0.0,
    )
    acc = tl.dot(a, b, out_dtype=tl.float32)
    tl.store(
        c_ptr + (pid_g * N_C.to(tl.int64) + offs_m[:, None]) * N + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def _bmm_fg_into(gate_slice: torch.Tensor, w_fg: torch.Tensor, out: torch.Tensor) -> None:
    """Compute ``gate_slice @ w_fg -> out`` using SM120 CuTe-DSL aliased GEMM / Triton for ``K <= 64``, else ``torch.bmm``."""
    g_cnt, m_tok, k_dim = gate_slice.shape
    n_dim = w_fg.shape[-1]
    if (
        gate_slice.is_cuda
        and gate_slice.dtype == torch.bfloat16
        and w_fg.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and k_dim == 64
        and m_tok > 0
        and m_tok % 64 == 0
        and n_dim >= 128
        and n_dim % 128 == 0
        and gate_slice.stride(-1) == 1
        and gate_slice.stride(1) == 64
        and gate_slice.stride(0) % 8 == 0
        and w_fg.is_contiguous()
        and out.stride(-1) == 1
        and out.stride(1) == n_dim
        and out.stride(0) % 8 == 0
        and os.environ.get("TRITON_INTERPRET", "0") != "1"
    ):
        dev_idx = gate_slice.device.index if gate_slice.device.index is not None else torch.cuda.current_device()
        compiled = _get_simplex_bmm_aliased_compiled(n_dim, dev_idx)
        if compiled is not None:
            compiled(gate_slice, w_fg, out)
            return
    if (
        gate_slice.is_cuda
        and gate_slice.dtype != torch.float64
        and k_dim <= 64
        and gate_slice.stride(-1) == 1
        and gate_slice.stride(1) == k_dim
        and gate_slice.stride(0) % k_dim == 0
        and w_fg.is_contiguous()
        and out.is_contiguous()
        and os.environ.get("TRITON_INTERPRET", "0") != "1"
    ):
        bk = max(16, triton.next_power_of_2(k_dim))
        bm, bn = 64, 128
        _simplex_bmm_k64_kernel[(triton.cdiv(m_tok, bm), triton.cdiv(n_dim, bn), g_cnt)](
            gate_slice,
            w_fg,
            out,
            m_tok,
            gate_slice.stride(0) // k_dim,
            m_tok,
            N=n_dim,
            K=k_dim,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=4,
            num_stages=2,
        )
    else:
        torch.bmm(gate_slice, w_fg, out=out)


@triton.jit(do_not_specialize=["N", "stride_h_g", "stride_a_n", "stride_a_g", "stride_ir_g"])
def _simplex_msg_gate_rmsnorm_fwd_kernel(
    fg_mg_ptr,
    h_ptr,
    u0_ptr,
    u1_ptr,
    alpha_ptr,
    rms_w_ptr,
    y0_ptr,
    y1_ptr,
    y2_ptr,
    inv_r_ptr,
    N,
    stride_h_g,
    stride_a_n,
    stride_a_g,
    stride_ir_g,
    rms_eps,
    H: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    RW_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """Fused exact-IEEE ``SimplexMessageGate + RMSNorm -> (y0[, y1, y2])`` (zero FP32 ``out`` / zero ``.unbind(0)``)."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    pid = tl.program_id(0).to(tl.int64)
    g = pid % G
    n = pid // G
    n64 = N.to(tl.int64)
    nh = n * H
    shg = stride_h_g.to(tl.int64)
    sirg = stride_ir_g.to(tl.int64)
    a = tl.load(alpha_ptr + n * stride_a_n + g * stride_a_g).to(acc_ty)
    h_base = nh if H_SHARED else (g * shg + nh)
    fg_base = (g * n64 + n) * (2 * H)
    rw_base = 0 if RW_SHARED else g * H

    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        u0 = tl.load(u0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        u1 = tl.load(u1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        h_val = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(acc_ty)
        fg = _pure_tanh(tl.load(fg_mg_ptr + fg_base + offs, mask=mask, other=0.0).to(acc_ty))
        mg = _pure_tanh(tl.load(fg_mg_ptr + fg_base + H + offs, mask=mask, other=0.0).to(acc_ty))
        x = (1.0 - fg) * h_val + mg * ((1.0 - a) * u0 + a * u1)
        sum_sq = tl.sum(x * x, axis=0)
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / H + rms_eps)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(H)) + rms_eps))
        tl.store(inv_r_ptr + g * sirg + n, inv_r, eviction_policy="evict_first")
        rw = tl.load(rms_w_ptr + rw_base + offs, mask=mask, other=0.0).to(acc_ty)
        y_val = ((x * inv_r) * rw).to(y0_ptr.dtype.element_ty)
        if G == 1:
            tl.store(y0_ptr + nh + offs, y_val, mask=mask)
        else:
            if g == 0:
                tl.store(y0_ptr + nh + offs, y_val, mask=mask)
            elif g == 1:
                tl.store(y1_ptr + nh + offs, y_val, mask=mask)
            else:
                tl.store(y2_ptr + nh + offs, y_val, mask=mask)
    else:
        sum_sq = tl.zeros((), dtype=acc_ty)
        for h_off in range(0, H, BLOCK_H):
            offs = h_off + tl.arange(0, BLOCK_H)
            mask = offs < H
            u0 = tl.load(u0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
            u1 = tl.load(u1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
            h_val = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(acc_ty)
            fg = _pure_tanh(tl.load(fg_mg_ptr + fg_base + offs, mask=mask, other=0.0).to(acc_ty))
            mg = _pure_tanh(tl.load(fg_mg_ptr + fg_base + H + offs, mask=mask, other=0.0).to(acc_ty))
            x = (1.0 - fg) * h_val + mg * ((1.0 - a) * u0 + a * u1)
            sum_sq += tl.sum(x * x, axis=0)
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / H + rms_eps)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(H)) + rms_eps))
        tl.store(inv_r_ptr + g * sirg + n, inv_r, eviction_policy="evict_first")
        for h_off in range(0, H, BLOCK_H):
            offs = h_off + tl.arange(0, BLOCK_H)
            mask = offs < H
            u0 = tl.load(u0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
            u1 = tl.load(u1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
            h_val = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(acc_ty)
            fg = _pure_tanh(tl.load(fg_mg_ptr + fg_base + offs, mask=mask, other=0.0).to(acc_ty))
            mg = _pure_tanh(tl.load(fg_mg_ptr + fg_base + H + offs, mask=mask, other=0.0).to(acc_ty))
            x = (1.0 - fg) * h_val + mg * ((1.0 - a) * u0 + a * u1)
            rw = tl.load(rms_w_ptr + rw_base + offs, mask=mask, other=0.0).to(acc_ty)
            y_val = ((x * inv_r) * rw).to(y0_ptr.dtype.element_ty)
            if G == 1:
                tl.store(y0_ptr + nh + offs, y_val, mask=mask)
            else:
                if g == 0:
                    tl.store(y0_ptr + nh + offs, y_val, mask=mask)
                elif g == 1:
                    tl.store(y1_ptr + nh + offs, y_val, mask=mask)
                else:
                    tl.store(y2_ptr + nh + offs, y_val, mask=mask)


def _simplex_split1p_h_dims(h: int) -> tuple[int, int] | None:
    """Return exact zero-pad ``(H_LO, H_HI)`` split when ``H = pow2_lo + pow2_hi`` (e.g. ``2304 = 2048 + 256``)."""
    if h <= 256 or (h & (h - 1)) == 0:
        return None
    h_lo = 1 << (h.bit_length() - 1)
    h_hi = h - h_lo
    if h_hi >= 256 and (h_hi & (h_hi - 1)) == 0:
        return h_lo, h_hi
    return None


@triton.jit(do_not_specialize=["N", "stride_a_n", "stride_a_g"])
def _simplex_msg_gate_rmsnorm_bwd_kernel(
    fg_mg_ptr,
    h_ptr,
    u0_ptr,
    u1_ptr,
    alpha_ptr,
    rms_w_ptr,
    inv_r_ptr,
    dy0_ptr,
    dy1_ptr,
    dy2_ptr,
    dfg_mg_ptr,
    dh_epi_ptr,
    du0_ptr,
    du1_ptr,
    g_alpha_ptr,
    N,
    stride_a_n,
    stride_a_g,
    H: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    RW_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_DY0: tl.constexpr,
    HAS_DY1: tl.constexpr,
    HAS_DY2: tl.constexpr,
    ACC_FP64: tl.constexpr,
    ACCUM_DU: tl.constexpr = False,
):
    """Single-pass 128-bit vectorized fused ``RMSNorm_bwd + SimplexMessageGate_bwd`` with direct ``(dy0, dy1, dy2)``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    n = tl.program_id(0).to(tl.int64)
    n64 = N.to(tl.int64)
    nh = n * H
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    u0 = tl.load(u0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
    u1 = tl.load(u1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
    if H_SHARED:
        h_val = tl.load(h_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
    if RW_SHARED:
        rw = tl.load(rms_w_ptr + offs, mask=mask, other=0.0).to(acc_ty)

    if G == 1:
        dfg_b = dfg_mg_ptr + n * (2 * H)
        if HAS_DY0:
            a = tl.load(alpha_ptr + n * stride_a_n).to(acc_ty)
            ir = tl.load(inv_r_ptr + n).to(acc_ty)
            m_val = (1.0 - a) * u0 + a * u1
            fg_b = fg_mg_ptr + n * (2 * H)
            fg = _pure_tanh(tl.load(fg_b + offs, mask=mask, other=0.0).to(acc_ty))
            mg = _pure_tanh(tl.load(fg_b + H + offs, mask=mask, other=0.0).to(acc_ty))
            x = (1.0 - fg) * h_val + mg * m_val
            dy = tl.load(dy0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
            dy_w = dy * rw
            dot = tl.sum(dy_w * x, axis=0)
            c = ir * ir * (dot / H if ACC_FP64 else tl.div_rn(dot, float(H)))
            dx = ir * (dy_w - c * x)
            tl.store(dfg_b + offs, ((-dx * h_val) * (1.0 - fg * fg)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
            tl.store(dfg_b + H + offs, ((dx * m_val) * (1.0 - mg * mg)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
            tl.store(dh_epi_ptr + nh + offs, dx * (1.0 - fg), mask=mask)
            gm = dx * mg
            tl.store(g_alpha_ptr + n, tl.sum(gm * (u1 - u0), axis=0))
            du0_val = (1.0 - a) * gm
            du1_val = a * gm
            if ACCUM_DU:
                du0_val = du0_val + tl.load(du0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
            tl.store(du0_ptr + nh + offs, du0_val, mask=mask)
            if ACCUM_DU:
                du1_val = du1_val + tl.load(du1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
            tl.store(du1_ptr + nh + offs, du1_val, mask=mask)
        else:
            z_fg = tl.zeros((BLOCK_H,), dtype=dfg_mg_ptr.dtype.element_ty)
            z_f = tl.zeros((BLOCK_H,), dtype=acc_ty)
            tl.store(dfg_b + offs, z_fg, mask=mask)
            tl.store(dfg_b + H + offs, z_fg, mask=mask)
            tl.store(dh_epi_ptr + nh + offs, z_f, mask=mask)
            if not ACCUM_DU:
                tl.store(du0_ptr + nh + offs, z_f, mask=mask)
                tl.store(du1_ptr + nh + offs, z_f, mask=mask)
            tl.store(g_alpha_ptr + n, tl.zeros((), dtype=acc_ty))
    else:
        du0_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        du1_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        if H_SHARED:
            dh_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        for g in tl.static_range(G):
            has_dy = HAS_DY0 if g == 0 else (HAS_DY1 if g == 1 else HAS_DY2)
            dfg_b = dfg_mg_ptr + (g * n64 + n) * (2 * H)
            if has_dy:
                a = tl.load(alpha_ptr + n * stride_a_n + g * stride_a_g).to(acc_ty)
                ir = tl.load(inv_r_ptr + g * n64 + n).to(acc_ty)
                m_val = (1.0 - a) * u0 + a * u1
                if not H_SHARED:
                    h_val = tl.load(h_ptr + (g * n64 + n) * H + offs, mask=mask, other=0.0).to(acc_ty)
                if not RW_SHARED:
                    rw = tl.load(rms_w_ptr + g * H + offs, mask=mask, other=0.0).to(acc_ty)
                fg_b = fg_mg_ptr + (g * n64 + n) * (2 * H)
                fg = _pure_tanh(tl.load(fg_b + offs, mask=mask, other=0.0).to(acc_ty))
                mg = _pure_tanh(tl.load(fg_b + H + offs, mask=mask, other=0.0).to(acc_ty))
                x = (1.0 - fg) * h_val + mg * m_val
                dy_ptr = dy0_ptr if g == 0 else (dy1_ptr if g == 1 else dy2_ptr)
                dy = tl.load(dy_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
                dy_w = dy * rw
                dot = tl.sum(dy_w * x, axis=0)
                c = ir * ir * (dot / H if ACC_FP64 else tl.div_rn(dot, float(H)))
                dx = ir * (dy_w - c * x)
                tl.store(dfg_b + offs, ((-dx * h_val) * (1.0 - fg * fg)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
                tl.store(dfg_b + H + offs, ((dx * m_val) * (1.0 - mg * mg)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
                dh_g = dx * (1.0 - fg)
                if H_SHARED:
                    dh_acc += dh_g
                else:
                    tl.store(dh_epi_ptr + (g * n64 + n) * H + offs, dh_g, mask=mask)
                gm = dx * mg
                du0_acc += (1.0 - a) * gm
                du1_acc += a * gm
                tl.store(g_alpha_ptr + n * G + g, tl.sum(gm * (u1 - u0), axis=0))
            else:
                z_fg = tl.zeros((BLOCK_H,), dtype=dfg_mg_ptr.dtype.element_ty)
                tl.store(dfg_b + offs, z_fg, mask=mask)
                tl.store(dfg_b + H + offs, z_fg, mask=mask)
                if not H_SHARED:
                    tl.store(dh_epi_ptr + (g * n64 + n) * H + offs, tl.zeros((BLOCK_H,), dtype=acc_ty), mask=mask)
                tl.store(g_alpha_ptr + n * G + g, tl.zeros((), dtype=acc_ty))
        if H_SHARED:
            tl.store(dh_epi_ptr + nh + offs, dh_acc, mask=mask)
        if ACCUM_DU:
            du0_acc = du0_acc + tl.load(du0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        tl.store(du0_ptr + nh + offs, du0_acc, mask=mask)
        if ACCUM_DU:
            du1_acc = du1_acc + tl.load(du1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        tl.store(du1_ptr + nh + offs, du1_acc, mask=mask)


@triton.jit(do_not_specialize=["N", "stride_a_n", "stride_a_g"])
def _simplex_msg_gate_rmsnorm_bwd_2pass_kernel(
    fg_mg_ptr,
    h_ptr,
    u0_ptr,
    u1_ptr,
    alpha_ptr,
    rms_w_ptr,
    inv_r_ptr,
    dy0_ptr,
    dy1_ptr,
    dy2_ptr,
    dfg_mg_ptr,
    dh_epi_ptr,
    du0_ptr,
    du1_ptr,
    g_alpha_ptr,
    N,
    stride_a_n,
    stride_a_g,
    H: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    RW_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_DY0: tl.constexpr,
    HAS_DY1: tl.constexpr,
    HAS_DY2: tl.constexpr,
    ACC_FP64: tl.constexpr,
    ACCUM_DU: tl.constexpr = False,
):
    """Low-register 2-pass fused ``RMSNorm_bwd + SimplexMessageGate_bwd`` (arbitrary ``H``, L1-resident tiles)."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    n = tl.program_id(0).to(tl.int64)
    n64 = N.to(tl.int64)
    nh = n * H
    a0 = tl.load(alpha_ptr + n * stride_a_n).to(acc_ty)
    ir0 = tl.load(inv_r_ptr + n).to(acc_ty)
    dot0 = tl.zeros((), dtype=acc_ty)
    if G == 3:
        a1 = tl.load(alpha_ptr + n * stride_a_n + stride_a_g).to(acc_ty)
        a2 = tl.load(alpha_ptr + n * stride_a_n + 2 * stride_a_g).to(acc_ty)
        ir1 = tl.load(inv_r_ptr + n64 + n).to(acc_ty)
        ir2 = tl.load(inv_r_ptr + 2 * n64 + n).to(acc_ty)
        dot1 = tl.zeros((), dtype=acc_ty)
        dot2 = tl.zeros((), dtype=acc_ty)

    for h_off in range(0, H, BLOCK_H):
        offs = h_off + tl.arange(0, BLOCK_H)
        mask = offs < H
        u0 = tl.load(u0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        u1 = tl.load(u1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        if H_SHARED:
            h_val = tl.load(h_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        if RW_SHARED:
            rw = tl.load(rms_w_ptr + offs, mask=mask, other=0.0).to(acc_ty)
        for g in tl.static_range(G):
            has_dy = HAS_DY0 if g == 0 else (HAS_DY1 if g == 1 else HAS_DY2)
            if has_dy:
                a_g = a0 if g == 0 else (a1 if g == 1 else a2)
                m_g = (1.0 - a_g) * u0 + a_g * u1
                if not H_SHARED:
                    h_val = tl.load(h_ptr + (g * n64 + n) * H + offs, mask=mask, other=0.0).to(acc_ty)
                if not RW_SHARED:
                    rw = tl.load(rms_w_ptr + g * H + offs, mask=mask, other=0.0).to(acc_ty)
                fg_b = fg_mg_ptr + (g * n64 + n) * (2 * H)
                fg = _pure_tanh(tl.load(fg_b + offs, mask=mask, other=0.0).to(acc_ty))
                mg = _pure_tanh(tl.load(fg_b + H + offs, mask=mask, other=0.0).to(acc_ty))
                x_g = (1.0 - fg) * h_val + mg * m_g
                dy_ptr = dy0_ptr if g == 0 else (dy1_ptr if g == 1 else dy2_ptr)
                dy = tl.load(dy_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
                d_part = tl.sum((dy * rw) * x_g, axis=0)
                if g == 0:
                    dot0 += d_part
                elif g == 1:
                    dot1 += d_part
                else:
                    dot2 += d_part

    c0 = ir0 * ir0 * (dot0 / H if ACC_FP64 else tl.div_rn(dot0, float(H)))
    ga0 = tl.zeros((), dtype=acc_ty)
    if G == 3:
        c1 = ir1 * ir1 * (dot1 / H if ACC_FP64 else tl.div_rn(dot1, float(H)))
        c2 = ir2 * ir2 * (dot2 / H if ACC_FP64 else tl.div_rn(dot2, float(H)))
        ga1 = tl.zeros((), dtype=acc_ty)
        ga2 = tl.zeros((), dtype=acc_ty)

    for h_off in range(0, H, BLOCK_H):
        offs = h_off + tl.arange(0, BLOCK_H)
        mask = offs < H
        u0 = tl.load(u0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        u1 = tl.load(u1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        du = u1 - u0
        du0_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        du1_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        if H_SHARED:
            h_val = tl.load(h_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
            dh_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        if RW_SHARED:
            rw = tl.load(rms_w_ptr + offs, mask=mask, other=0.0).to(acc_ty)
        for g in tl.static_range(G):
            has_dy = HAS_DY0 if g == 0 else (HAS_DY1 if g == 1 else HAS_DY2)
            dfg_b = dfg_mg_ptr + (g * n64 + n) * (2 * H)
            if has_dy:
                a_g = a0 if g == 0 else (a1 if g == 1 else a2)
                ir_g = ir0 if g == 0 else (ir1 if g == 1 else ir2)
                c_g = c0 if g == 0 else (c1 if g == 1 else c2)
                m_g = (1.0 - a_g) * u0 + a_g * u1
                if not H_SHARED:
                    h_val = tl.load(h_ptr + (g * n64 + n) * H + offs, mask=mask, other=0.0).to(acc_ty)
                if not RW_SHARED:
                    rw = tl.load(rms_w_ptr + g * H + offs, mask=mask, other=0.0).to(acc_ty)
                fg_b = fg_mg_ptr + (g * n64 + n) * (2 * H)
                fg = _pure_tanh(tl.load(fg_b + offs, mask=mask, other=0.0).to(acc_ty))
                mg = _pure_tanh(tl.load(fg_b + H + offs, mask=mask, other=0.0).to(acc_ty))
                x_g = (1.0 - fg) * h_val + mg * m_g
                dy_ptr = dy0_ptr if g == 0 else (dy1_ptr if g == 1 else dy2_ptr)
                dy = tl.load(dy_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
                dx = ir_g * (dy * rw - c_g * x_g)
                tl.store(dfg_b + offs, ((-dx * h_val) * (1.0 - fg * fg)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
                tl.store(dfg_b + H + offs, ((dx * m_g) * (1.0 - mg * mg)).to(dfg_mg_ptr.dtype.element_ty), mask=mask)
                dh_g = dx * (1.0 - fg)
                if H_SHARED:
                    dh_acc += dh_g
                else:
                    tl.store(dh_epi_ptr + (g * n64 + n) * H + offs, dh_g, mask=mask)
                gm = dx * mg
                du0_acc += (1.0 - a_g) * gm
                du1_acc += a_g * gm
                ga_d = tl.sum(gm * du, axis=0)
                if g == 0:
                    ga0 += ga_d
                elif g == 1:
                    ga1 += ga_d
                else:
                    ga2 += ga_d
            else:
                z_fg = tl.zeros((BLOCK_H,), dtype=dfg_mg_ptr.dtype.element_ty)
                tl.store(dfg_b + offs, z_fg, mask=mask)
                tl.store(dfg_b + H + offs, z_fg, mask=mask)
                if not H_SHARED:
                    tl.store(dh_epi_ptr + (g * n64 + n) * H + offs, tl.zeros((BLOCK_H,), dtype=acc_ty), mask=mask)
        if H_SHARED:
            tl.store(dh_epi_ptr + nh + offs, dh_acc, mask=mask)
        if ACCUM_DU:
            du0_acc = du0_acc + tl.load(du0_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        tl.store(du0_ptr + nh + offs, du0_acc, mask=mask)
        if ACCUM_DU:
            du1_acc = du1_acc + tl.load(du1_ptr + nh + offs, mask=mask, other=0.0).to(acc_ty)
        tl.store(du1_ptr + nh + offs, du1_acc, mask=mask)
    tl.store(g_alpha_ptr + n * G + 0, ga0)
    if G == 3:
        tl.store(g_alpha_ptr + n * G + 1, ga1)
        tl.store(g_alpha_ptr + n * G + 2, ga2)


@triton.jit(
    do_not_specialize=[
        "N",
        "stride_h_g",
        "stride_a_n",
        "stride_a_g",
        "stride_ir_g",
        "stride_gu0_n",
        "stride_gu1_n",
        "stride_dh_g",
    ]
)
def _simplex_msg_gate_rmsnorm_bwd_rogu_kernel(
    fg_mg_ptr,
    h_ptr,
    u0_ptr,
    u1_ptr,
    alpha_ptr,
    rms_w_ptr,
    inv_r_ptr,
    dy0_ptr,
    dy1_ptr,
    dy2_ptr,
    gu0_ptr,
    gu1_ptr,
    dfg_mg_ptr,
    dh_epi_ptr,
    du0_ptr,
    du1_ptr,
    g_alpha_ptr,
    N,
    stride_h_g,
    stride_a_n,
    stride_a_g,
    stride_ir_g,
    stride_gu0_n,
    stride_gu1_n,
    stride_dh_g,
    H: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    RW_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_DY0: tl.constexpr,
    HAS_DY1: tl.constexpr,
    HAS_DY2: tl.constexpr,
    ACC_FP64: tl.constexpr,
    ACCUM_DU: tl.constexpr = False,
    HAS_GU0: tl.constexpr = False,
    HAS_GU1: tl.constexpr = False,
):
    """Single-pass 128-bit ``BLOCK_H`` fused ``RMSNorm_bwd + SimplexMessageGate_bwd`` with read-only ``gu0/gu1`` & L2 hints."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    n = tl.program_id(0).to(tl.int64)
    n64 = N.to(tl.int64)
    nh = n * H
    shg = stride_h_g.to(tl.int64)
    sirg = stride_ir_g.to(tl.int64)
    sdhg = stride_dh_g.to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    u0 = tl.load(u0_ptr + nh + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(acc_ty)
    u1 = tl.load(u1_ptr + nh + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(acc_ty)
    if H_SHARED:
        h_val = tl.load(h_ptr + nh + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(acc_ty)
    if RW_SHARED:
        rw = tl.load(rms_w_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(acc_ty)

    if G == 1:
        dfg_b = dfg_mg_ptr + n * (2 * H)
        if HAS_DY0:
            a = tl.load(alpha_ptr + n * stride_a_n).to(acc_ty)
            ir = tl.load(inv_r_ptr + n).to(acc_ty)
            m_val = (1.0 - a) * u0 + a * u1
            fg_b = fg_mg_ptr + n * (2 * H)
            fg = _pure_tanh(tl.load(fg_b + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(acc_ty))
            mg = _pure_tanh(tl.load(fg_b + H + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(acc_ty))
            x = (1.0 - fg) * h_val + mg * m_val
            dy = tl.load(dy0_ptr + nh + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(acc_ty)
            dy_w = dy * rw
            dot = tl.sum(dy_w * x, axis=0)
            c = ir * ir * (dot / H if ACC_FP64 else tl.div_rn(dot, float(H)))
            dx = ir * (dy_w - c * x)
            tl.store(
                dfg_b + offs,
                ((-dx * h_val) * (1.0 - fg * fg)).to(dfg_mg_ptr.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
            )
            tl.store(
                dfg_b + H + offs,
                ((dx * m_val) * (1.0 - mg * mg)).to(dfg_mg_ptr.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
            )
            tl.store(dh_epi_ptr + nh + offs, dx * (1.0 - fg), mask=mask, eviction_policy="evict_first")
            gm = dx * mg
            tl.store(g_alpha_ptr + n, tl.sum(gm * (u1 - u0), axis=0))
            du0_val = (1.0 - a) * gm
            du1_val = a * gm
        else:
            z_fg = tl.zeros((BLOCK_H,), dtype=dfg_mg_ptr.dtype.element_ty)
            z_f = tl.zeros((BLOCK_H,), dtype=acc_ty)
            tl.store(dfg_b + offs, z_fg, mask=mask, eviction_policy="evict_first")
            tl.store(dfg_b + H + offs, z_fg, mask=mask, eviction_policy="evict_first")
            tl.store(dh_epi_ptr + nh + offs, z_f, mask=mask, eviction_policy="evict_first")
            tl.store(g_alpha_ptr + n, tl.zeros((), dtype=acc_ty))
            du0_val = z_f
            du1_val = z_f
        if ACCUM_DU and HAS_GU0:
            du0_val = du0_val + tl.load(
                gu0_ptr + n * stride_gu0_n.to(tl.int64) + offs, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(acc_ty)
        tl.store(du0_ptr + nh + offs, du0_val, mask=mask, eviction_policy="evict_first")
        if ACCUM_DU and HAS_GU1:
            du1_val = du1_val + tl.load(
                gu1_ptr + n * stride_gu1_n.to(tl.int64) + offs, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(acc_ty)
        tl.store(du1_ptr + nh + offs, du1_val, mask=mask, eviction_policy="evict_first")
    else:
        du0_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        du1_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        if H_SHARED:
            dh_acc = tl.zeros((BLOCK_H,), dtype=acc_ty)
        du_vec = u1 - u0
        for g in tl.static_range(G):
            has_dy = HAS_DY0 if g == 0 else (HAS_DY1 if g == 1 else HAS_DY2)
            dfg_b = dfg_mg_ptr + (g * n64 + n) * (2 * H)
            if has_dy:
                a = tl.load(alpha_ptr + n * stride_a_n + g * stride_a_g).to(acc_ty)
                ir = tl.load(inv_r_ptr + g * sirg + n).to(acc_ty)
                m_val = (1.0 - a) * u0 + a * u1
                if not H_SHARED:
                    h_val = tl.load(
                        h_ptr + g * shg + nh + offs, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(acc_ty)
                if not RW_SHARED:
                    rw = tl.load(rms_w_ptr + g * H + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(
                        acc_ty
                    )
                fg_b = fg_mg_ptr + (g * n64 + n) * (2 * H)
                fg = _pure_tanh(tl.load(fg_b + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(acc_ty))
                mg = _pure_tanh(
                    tl.load(fg_b + H + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(acc_ty)
                )
                x = (1.0 - fg) * h_val + mg * m_val
                dy_ptr = dy0_ptr if g == 0 else (dy1_ptr if g == 1 else dy2_ptr)
                dy = tl.load(dy_ptr + nh + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(acc_ty)
                dy_w = dy * rw
                dot = tl.sum(dy_w * x, axis=0)
                c = ir * ir * (dot / H if ACC_FP64 else tl.div_rn(dot, float(H)))
                dx = ir * (dy_w - c * x)
                tl.store(
                    dfg_b + offs,
                    ((-dx * h_val) * (1.0 - fg * fg)).to(dfg_mg_ptr.dtype.element_ty),
                    mask=mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dfg_b + H + offs,
                    ((dx * m_val) * (1.0 - mg * mg)).to(dfg_mg_ptr.dtype.element_ty),
                    mask=mask,
                    eviction_policy="evict_first",
                )
                dh_g = dx * (1.0 - fg)
                if H_SHARED:
                    dh_acc += dh_g
                else:
                    tl.store(dh_epi_ptr + g * sdhg + nh + offs, dh_g, mask=mask, eviction_policy="evict_first")
                gm = dx * mg
                du0_acc += (1.0 - a) * gm
                du1_acc += a * gm
                tl.store(g_alpha_ptr + n * G + g, tl.sum(gm * du_vec, axis=0))
            else:
                z_fg = tl.zeros((BLOCK_H,), dtype=dfg_mg_ptr.dtype.element_ty)
                tl.store(dfg_b + offs, z_fg, mask=mask, eviction_policy="evict_first")
                tl.store(dfg_b + H + offs, z_fg, mask=mask, eviction_policy="evict_first")
                if not H_SHARED:
                    tl.store(
                        dh_epi_ptr + g * sdhg + nh + offs,
                        tl.zeros((BLOCK_H,), dtype=acc_ty),
                        mask=mask,
                        eviction_policy="evict_first",
                    )
                tl.store(g_alpha_ptr + n * G + g, tl.zeros((), dtype=acc_ty))
        if H_SHARED:
            tl.store(dh_epi_ptr + nh + offs, dh_acc, mask=mask, eviction_policy="evict_first")
        if ACCUM_DU and HAS_GU0:
            du0_acc = du0_acc + tl.load(
                gu0_ptr + n * stride_gu0_n.to(tl.int64) + offs, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(acc_ty)
        tl.store(du0_ptr + nh + offs, du0_acc, mask=mask, eviction_policy="evict_first")
        if ACCUM_DU and HAS_GU1:
            du1_acc = du1_acc + tl.load(
                gu1_ptr + n * stride_gu1_n.to(tl.int64) + offs, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(acc_ty)
        tl.store(du1_ptr + nh + offs, du1_acc, mask=mask, eviction_policy="evict_first")


# ---------------------------------------------------------------------------
# Pass-Level Simplex Prepare & Antisymmetric Backward Autograd Function
# ---------------------------------------------------------------------------


class _SimplexMessagePrepFn(torch.autograd.Function):
    """Hoists ``RMSNorm(h12/h18)``, exact 2-point sigmoid ``alpha``, closed-form ``rho``, and 1-GEMM ``[2N, H] @ [H, 4*L*R]``."""

    @staticmethod
    def forward(
        ctx,
        h12: torch.Tensor,
        h18: torch.Tensor,
        q_msg: torch.Tensor,
        w_dm_flat: torch.Tensor,
        msg_eps: float,
        gate_eps: float,
        num_loop_layers: int,
    ):
        orig_lead = h18.shape[:-1]
        h_dim = h18.shape[-1]
        h0_2d = h12.reshape(-1, h_dim)
        if h0_2d.stride(-1) != 1:
            h0_2d = h0_2d.contiguous()
        h1_2d = h18.reshape(-1, h_dim)
        if h1_2d.stride(-1) != 1:
            h1_2d = h1_2d.contiguous()
        n_tok = h0_2d.shape[0]
        s_slots = num_loop_layers * 4
        rank = w_dm_flat.shape[1] // s_slots

        acc_fp64 = q_msg.dtype == torch.float64
        acc_dt = torch.float64 if acc_fp64 else torch.float32
        use_fused_zero_copy = (not acc_fp64) and (n_tok > 0) and (rank <= 128)

        u0 = torch.empty((n_tok, h_dim), device=h0_2d.device, dtype=acc_dt)
        u1 = torch.empty((n_tok, h_dim), device=h0_2d.device, dtype=acc_dt)
        u01_d = (
            torch.empty((2 * n_tok, h_dim), device=h0_2d.device, dtype=w_dm_flat.dtype) if use_fused_zero_copy else u0
        )
        du = torch.empty((n_tok, h_dim), device=h0_2d.device, dtype=acc_dt)
        inv_r0 = torch.empty((n_tok,), device=h0_2d.device, dtype=acc_dt)
        inv_r1 = torch.empty((n_tok,), device=h0_2d.device, dtype=acc_dt)
        r0 = torch.empty((n_tok,), device=h0_2d.device, dtype=acc_dt)
        r1 = torch.empty((n_tok,), device=h0_2d.device, dtype=acc_dt)
        c = torch.empty((n_tok,), device=h0_2d.device, dtype=acc_dt)

        block_h = 512 if h_dim >= 512 else max(64, triton.next_power_of_2(h_dim))
        norm_warps = 2 if (block_h >= 512 and not acc_fp64) else 4
        aligned_h8 = (
            (h0_2d.data_ptr() % 16 == 0)
            and (h1_2d.data_ptr() % 16 == 0)
            and (h0_2d.stride(0) % 8 == 0)
            and (h1_2d.stride(0) % 8 == 0)
        )
        if n_tok > 0:
            _simplex_prep_norm_kernel[(n_tok,)](
                h0_2d,
                h1_2d,
                u0,
                u1,
                u01_d,
                du,
                inv_r0,
                inv_r1,
                r0,
                r1,
                c,
                n_tok,
                h0_2d.stride(0),
                h1_2d.stride(0),
                float(msg_eps),
                H=h_dim,
                BLOCK_H=block_h,
                ACC_FP64=acc_fp64,
                WRITE_U01=use_fused_zero_copy,
                ALIGNED_H8=aligned_h8,
                num_warps=norm_warps,
            )

        if use_fused_zero_copy:
            logits_q = torch.mm(du, q_msg.t())
            z01 = torch.mm(u01_d, w_dm_flat)
            alpha_layers_t = torch.empty((num_loop_layers, n_tok, 4), device=h0_2d.device, dtype=torch.float32)
            rho = torch.empty((n_tok, s_slots), device=h0_2d.device, dtype=torch.float32)
            ghm_layers_t = torch.empty((num_loop_layers, n_tok, 4, rank), device=h0_2d.device, dtype=w_dm_flat.dtype)
            block_r = max(16, triton.next_power_of_2(rank))
            epi_warps = 1 if block_r <= 64 else 2
            _simplex_prep_epilogue_fwd_kernel[(n_tok, num_loop_layers)](
                logits_q,
                r0,
                r1,
                c,
                z01,
                alpha_layers_t,
                rho,
                ghm_layers_t,
                n_tok,
                float(gate_eps),
                float(h_dim**-0.5),
                L=num_loop_layers,
                R=rank,
                BLOCK_R=block_r,
                num_warps=epi_warps,
            )
            alpha_layers = alpha_layers_t.unbind(0)
            ghm_layers = ghm_layers_t.unbind(0)
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(u0, u1, inv_r0, inv_r1, r0, r1, c, alpha_layers_t, rho, z01, q_msg, w_dm_flat)
            ctx.meta = (orig_lead, h_dim, num_loop_layers, s_slots, rank, h12.dtype, h18.dtype, acc_dt, True)
            return (u0, u1, *alpha_layers, *ghm_layers)

        # Exact 2-point softmax = sigmoid((u1 - u0) @ Q_msg^T / sqrt(H)) -> 2x fewer FLOPs!
        alpha = torch.sigmoid(torch.mm(du, q_msg.t()) * (h_dim**-0.5))  # [N, S_slots]
        oma = 1.0 - alpha
        r0_col = r0.unsqueeze(-1)
        r1_col = r1.unsqueeze(-1)
        c_col = c.unsqueeze(-1)
        msq = oma.square() * r0_col + (2.0 * oma * alpha) * c_col + alpha.square() * r1_col + float(gate_eps)
        rho = torch.rsqrt(msq)  # [N, S_slots]

        # ONE fat GEMM [2N, H] @ [H, 4*L*R] across all 48 message slots!
        u01_cat = torch.cat([u0, u1], dim=0).to(w_dm_flat.dtype)
        z01 = torch.mm(u01_cat, w_dm_flat)
        z0 = z01[:n_tok].view(n_tok, s_slots, rank)
        z1 = z01[n_tok:].view(n_tok, s_slots, rank)

        gate_h_m = (rho.unsqueeze(-1) * (oma.unsqueeze(-1) * z0.to(acc_dt) + alpha.unsqueeze(-1) * z1.to(acc_dt))).to(
            w_dm_flat.dtype
        )

        # Split per layer [L, N, 4] and [L, N, 4, R] so each layer gets contiguous views with zero SliceBackward allocs.
        alpha_layers = alpha.view(n_tok, num_loop_layers, 4).permute(1, 0, 2).contiguous().unbind(0)
        ghm_layers = gate_h_m.view(n_tok, num_loop_layers, 4, rank).permute(1, 0, 2, 3).contiguous().unbind(0)

        # Save ONLY compact pass tensors (NO h12/h18, NO all_messages, NO du!).
        ctx.save_for_backward(u0, u1, inv_r0, inv_r1, r0_col, r1_col, c_col, alpha, rho, z0, z1, q_msg, w_dm_flat)
        ctx.meta = (orig_lead, h_dim, num_loop_layers, s_slots, rank, h12.dtype, h18.dtype, acc_dt, False)
        return (u0, u1, *alpha_layers, *ghm_layers)

    @staticmethod
    def backward(ctx, grad_u0: torch.Tensor | None, grad_u1: torch.Tensor | None, *grad_rest: torch.Tensor | None):
        orig_lead, h_dim, num_loop_layers, s_slots, rank, h12_dtype, h18_dtype, acc_dt, used_fused = ctx.meta
        need_h12 = ctx.needs_input_grad[0]
        need_h18 = ctx.needs_input_grad[1]
        if not (need_h12 or need_h18):
            return None, None, None, None, None, None, None

        if used_fused:
            u0, u1, inv_r0, inv_r1, r0, r1, c, alpha_layers_t, rho, z01, q_msg, w_dm_flat = ctx.saved_tensors
            n_tok = u0.shape[0]
            block_r = max(16, triton.next_power_of_2(rank))
            ga_raw = grad_rest[:num_loop_layers]
            gg_raw = grad_rest[num_loop_layers:]

            dz01 = torch.empty((2 * n_tok, s_slots * rank), device=u0.device, dtype=w_dm_flat.dtype)
            gr0_p = torch.empty((n_tok, num_loop_layers), device=u0.device, dtype=torch.float32)
            gr1_p = torch.empty((n_tok, num_loop_layers), device=u0.device, dtype=torch.float32)
            gc_p = torch.empty((n_tok, num_loop_layers), device=u0.device, dtype=torch.float32)
            da_tilde = torch.empty((n_tok, s_slots), device=u0.device, dtype=q_msg.dtype)

            use_direct_ptrs = num_loop_layers <= 12
            if use_direct_ptrs:
                ga_mask = 0
                gg_mask = 0
                ga_args: list[torch.Tensor] = [alpha_layers_t] * 12
                gg_args: list[torch.Tensor] = [z01] * 12
                for idx in range(num_loop_layers):
                    g_a = ga_raw[idx]
                    if g_a is not None:
                        ga_mask |= 1 << idx
                        if g_a.dtype != torch.float32:
                            g_a = g_a.to(torch.float32)
                        ga_args[idx] = g_a if g_a.is_contiguous() else g_a.contiguous()
                    g_g = gg_raw[idx]
                    if g_g is not None:
                        gg_mask |= 1 << idx
                        if g_g.dtype != w_dm_flat.dtype:
                            g_g = g_g.to(w_dm_flat.dtype)
                        gg_args[idx] = g_g if g_g.is_contiguous() else g_g.contiguous()
            else:
                ga_mask = 0
                gg_mask = 0
                ga_stack = torch.stack(
                    [
                        g.to(torch.float32)
                        if g is not None
                        else torch.zeros((n_tok, 4), device=u0.device, dtype=torch.float32)
                        for g in ga_raw
                    ],
                    dim=0,
                ).contiguous()
                gg_stack = torch.stack(
                    [
                        g.to(w_dm_flat.dtype)
                        if g is not None
                        else torch.zeros((n_tok, 4, rank), device=u0.device, dtype=w_dm_flat.dtype)
                        for g in gg_raw
                    ],
                    dim=0,
                ).contiguous()
                ga_args = [ga_stack] * 12
                gg_args = [gg_stack] * 12

            s1_warps = 1 if block_r <= 64 else 2
            _simplex_prep_bwd_stage1_kernel[(n_tok, num_loop_layers)](
                *ga_args,
                *gg_args,
                z01,
                alpha_layers_t,
                rho,
                r0,
                r1,
                c,
                dz01,
                gr0_p,
                gr1_p,
                gc_p,
                da_tilde,
                n_tok,
                ga_mask,
                gg_mask,
                float(h_dim**-0.5),
                L=num_loop_layers,
                R=rank,
                BLOCK_R=block_r,
                USE_DIRECT_PTRS=use_direct_ptrs,
                num_warps=s1_warps,
            )

            dz01_dx = torch.mm(dz01, w_dm_flat.t())
            du_attn = torch.mm(da_tilde, q_msg)

            has_gu0 = grad_u0 is not None
            has_gu1 = grad_u1 is not None
            gu0_c = (grad_u0 if grad_u0.is_contiguous() else grad_u0.contiguous()) if has_gu0 else u0
            gu1_c = (grad_u1 if grad_u1.is_contiguous() else grad_u1.contiguous()) if has_gu1 else u1
            dh12_2d = torch.empty((n_tok, h_dim), device=u0.device, dtype=h12_dtype) if need_h12 else u0
            dh18_2d = torch.empty((n_tok, h_dim), device=u0.device, dtype=h18_dtype) if need_h18 else u1

            l_pad = max(4, triton.next_power_of_2(num_loop_layers))
            block_h = 1024 if h_dim >= 1024 else (512 if h_dim >= 512 else max(64, triton.next_power_of_2(h_dim)))
            _simplex_prep_bwd_stage2_kernel[(n_tok,)](
                gu0_c,
                gu1_c,
                dz01_dx,
                du_attn,
                u0,
                u1,
                inv_r0,
                inv_r1,
                gr0_p,
                gr1_p,
                gc_p,
                dh12_2d,
                dh18_2d,
                n_tok,
                L=num_loop_layers,
                L_PAD=l_pad,
                H=h_dim,
                BLOCK_H=block_h,
                HAS_GU0=has_gu0,
                HAS_GU1=has_gu1,
                COMPUTE_DH0=need_h12,
                COMPUTE_DH1=need_h18,
                num_warps=4,
            )
            dh12 = dh12_2d.view(*orig_lead, h_dim) if need_h12 else None
            dh18 = dh18_2d.view(*orig_lead, h_dim) if need_h18 else None
            return dh12, dh18, None, None, None, None, None

        u0, u1, inv_r0, inv_r1, r0_col, r1_col, c_col, alpha, rho, z0, z1, q_msg, w_dm_flat = ctx.saved_tensors
        n_tok = u0.shape[0]

        grad_alpha_list = [
            g if g is not None else torch.zeros((n_tok, 4), device=u0.device, dtype=acc_dt)
            for g in grad_rest[:num_loop_layers]
        ]
        grad_ghm_list = [
            g if g is not None else torch.zeros((n_tok, 4, rank), device=u0.device, dtype=w_dm_flat.dtype)
            for g in grad_rest[num_loop_layers:]
        ]
        grad_alpha = torch.stack(grad_alpha_list, dim=1).reshape(n_tok, s_slots).to(acc_dt)
        dgh = torch.stack(grad_ghm_list, dim=1).reshape(n_tok, s_slots, rank).to(acc_dt)

        gu0 = grad_u0.to(acc_dt) if grad_u0 is not None else torch.zeros_like(u0)
        gu1 = grad_u1.to(acc_dt) if grad_u1 is not None else torch.zeros_like(u1)

        oma = 1.0 - alpha
        dz0 = ((rho * oma).unsqueeze(-1) * dgh).to(w_dm_flat.dtype)
        dz1 = ((rho * alpha).unsqueeze(-1) * dgh).to(w_dm_flat.dtype)

        # ONE fat GEMM [2N, 4*L*R] @ [4*L*R, H] back to u0, u1!
        dz01 = torch.mm(
            torch.cat([dz0.reshape(n_tok, s_slots * rank), dz1.reshape(n_tok, s_slots * rank)], dim=0), w_dm_flat.t()
        )
        gu0 = gu0 + dz01[:n_tok].to(acc_dt)
        gu1 = gu1 + dz01[n_tok:].to(acc_dt)

        # Exact closed-form derivatives w.r.t. rho, alpha, and (r0, r1, c) purely in R=64 space!
        z0_f = z0.to(acc_dt)
        z1_f = z1.to(acc_dt)
        z_mix = oma.unsqueeze(-1) * z0_f + alpha.unsqueeze(-1) * z1_f
        g_rho = (dgh * z_mix).sum(dim=-1)
        g_msq = -0.5 * (rho * rho * rho) * g_rho
        g_alpha_z = rho * (dgh * (z1_f - z0_f)).sum(dim=-1)
        g_alpha_msq = g_msq * (2.0 * (alpha * r1_col - oma * r0_col + (1.0 - 2.0 * alpha) * c_col))
        g_alpha = grad_alpha + g_alpha_z + g_alpha_msq

        g_r0 = (g_msq * oma.square()).sum(dim=-1, keepdim=True)
        g_r1 = (g_msq * alpha.square()).sum(dim=-1, keepdim=True)
        g_c = (g_msq * (2.0 * oma * alpha)).sum(dim=-1, keepdim=True)
        inv_h = 1.0 / float(h_dim)
        gu0 = gu0 + (2.0 * inv_h) * g_r0 * u0 + inv_h * g_c * u1
        gu1 = gu1 + (2.0 * inv_h) * g_r1 * u1 + inv_h * g_c * u0

        # Exact antisymmetric attention-weight adjoint in ONE tiny [N, 48] @ [48, H] GEMM!
        da_tilde = g_alpha * alpha * oma * (h_dim**-0.5)
        du_attn = torch.mm(da_tilde, q_msg)
        gu1 = gu1 + du_attn
        gu0 = gu0 - du_attn

        # ONLY TWO output-reused UnweightedRMSNorm backwards (for h12 and h18) instead of 98!
        dh12 = None
        if need_h12:
            ir0 = inv_r0.unsqueeze(-1)
            dh12 = (ir0 * (gu0 - (gu0 * u0).mean(dim=-1, keepdim=True) * u0)).to(h12_dtype).view(*orig_lead, h_dim)
        dh18 = None
        if need_h18:
            ir1 = inv_r1.unsqueeze(-1)
            dh18 = (ir1 * (gu1 - (gu1 * u1).mean(dim=-1, keepdim=True) * u1)).to(h18_dtype).view(*orig_lead, h_dim)

        return dh12, dh18, None, None, None, None, None


# ---------------------------------------------------------------------------
# Reentrant-Checkpoint Single-Tensor Pack/Unpack (used ONLY when use_reentrant=True!)
# ---------------------------------------------------------------------------


class _SimplexReentrantPackFn(torch.autograd.Function):
    """Packs ``(u0, u1, alpha_l, ghm_l)`` into 1 zero-copy contiguous 2D tensor when ``use_reentrant=True``."""

    @staticmethod
    def forward(ctx, u0: torch.Tensor, u1: torch.Tensor, alpha_l: torch.Tensor, ghm_l: torch.Tensor) -> torch.Tensor:
        n_tok, h_dim = u0.shape
        rank = ghm_l.shape[-1]
        total_w = 2 * h_dim + 4 + 4 * rank
        packed = u0.new_empty((1, n_tok * total_w))
        if n_tok > 0:
            flat = packed[0]
            nh = n_tok * h_dim
            na = n_tok * 4
            flat[:nh].copy_(u0.reshape(-1))
            flat[nh : 2 * nh].copy_(u1.reshape(-1))
            flat[2 * nh : 2 * nh + na].copy_(alpha_l.reshape(-1))
            flat[2 * nh + na :].copy_(ghm_l.reshape(-1))
        ctx.meta = (n_tok, h_dim, rank, ghm_l.dtype)
        return packed

    @staticmethod
    def backward(ctx, grad_packed: torch.Tensor):
        n_tok, h_dim, rank, ghm_dtype = ctx.meta
        flat = grad_packed.reshape(-1)
        nh = n_tok * h_dim
        na = n_tok * 4
        gu0 = flat[:nh].view(n_tok, h_dim)
        gu1 = flat[nh : 2 * nh].view(n_tok, h_dim)
        ga = flat[2 * nh : 2 * nh + na].view(n_tok, 4)
        gghm = flat[2 * nh + na :].view(n_tok, 4, rank).to(ghm_dtype)
        return gu0, gu1, ga, gghm


class _SimplexReentrantUnpackFn(torch.autograd.Function):
    """Unpacks a single reentrant-checkpointed simplex tensor back into zero-copy ``(u0, u1, alpha_l, ghm_l)``."""

    @staticmethod
    def forward(ctx, packed: torch.Tensor, h_dim: int, rank: int, ghm_dtype: torch.dtype):
        total_w = 2 * h_dim + 4 + 4 * rank
        n_tok = packed.numel() // total_w
        flat = packed.reshape(-1)
        nh = n_tok * h_dim
        na = n_tok * 4
        u0 = flat[:nh].view(n_tok, h_dim)
        u1 = flat[nh : 2 * nh].view(n_tok, h_dim)
        alpha_l = flat[2 * nh : 2 * nh + na].view(n_tok, 4)
        ghm_l = flat[2 * nh + na :].view(n_tok, 4, rank).to(ghm_dtype)
        ctx.meta = (n_tok, h_dim, rank, packed.dtype, packed.device)
        return u0, u1, alpha_l, ghm_l

    @staticmethod
    def backward(
        ctx, gu0: torch.Tensor | None, gu1: torch.Tensor | None, ga: torch.Tensor | None, gghm: torch.Tensor | None
    ):
        n_tok, h_dim, rank, p_dtype, device = ctx.meta
        total_w = 2 * h_dim + 4 + 4 * rank
        g_packed = torch.empty((1, n_tok * total_w), device=device, dtype=p_dtype)
        if n_tok > 0:
            g_flat = g_packed[0]
            nh = n_tok * h_dim
            na = n_tok * 4
            if gu0 is not None:
                g_flat[:nh].copy_(gu0.reshape(-1))
            else:
                g_flat[:nh].zero_()
            if gu1 is not None:
                g_flat[nh : 2 * nh].copy_(gu1.reshape(-1))
            else:
                g_flat[nh : 2 * nh].zero_()
            if ga is not None:
                g_flat[2 * nh : 2 * nh + na].copy_(ga.reshape(-1))
            else:
                g_flat[2 * nh : 2 * nh + na].zero_()
            if gghm is not None:
                g_flat[2 * nh + na :].copy_(gghm.reshape(-1))
            else:
                g_flat[2 * nh + na :].zero_()
        return g_packed, None, None, None


# ---------------------------------------------------------------------------
# Per-Layer Rank-64 Simplex MessageGate Autograd Function (G=3 QKV and G=1 MLP)
# ---------------------------------------------------------------------------


def _has_storage_overlap(tensor: torch.Tensor, others: tuple[torch.Tensor, ...]) -> bool:
    """True if a tensor shares non-empty storage with an input that backward still reads."""
    ptr = tensor.untyped_storage().data_ptr()
    if ptr == 0:
        return False
    return any(other.untyped_storage().data_ptr() == ptr for other in others)


def _prepare_accum_du_buffers(
    grad_u0_next: torch.Tensor | None,
    grad_u1_next: torch.Tensor | None,
    n_tok: int,
    h_dim: int,
    device: torch.device,
    acc_dt: torch.dtype,
    read_tensors: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Prepare ``(du0, du1, accum_du)`` reusing unaliased contiguous upstream chain buffers in-place."""
    if grad_u0_next is not None and grad_u1_next is not None:
        p0 = grad_u0_next.untyped_storage().data_ptr()
        p1 = grad_u1_next.untyped_storage().data_ptr()
        grads_alias = p0 != 0 and p0 == p1
        if (
            not grads_alias
            and grad_u0_next.is_contiguous()
            and grad_u0_next.dtype == acc_dt
            and grad_u0_next.shape == (n_tok, h_dim)
            and grad_u0_next._base is None
            and not _has_storage_overlap(grad_u0_next, read_tensors)
        ):
            du0 = grad_u0_next
        else:
            du0 = grad_u0_next.to(dtype=acc_dt).contiguous().clone()
        if (
            not grads_alias
            and grad_u1_next.is_contiguous()
            and grad_u1_next.dtype == acc_dt
            and grad_u1_next.shape == (n_tok, h_dim)
            and grad_u1_next._base is None
            and not _has_storage_overlap(grad_u1_next, read_tensors)
        ):
            du1 = grad_u1_next
        else:
            du1 = grad_u1_next.to(dtype=acc_dt).contiguous().clone()
        return du0, du1, True
    du0 = torch.empty((n_tok, h_dim), device=device, dtype=acc_dt)
    du1 = torch.empty((n_tok, h_dim), device=device, dtype=acc_dt)
    return du0, du1, False


class _SimplexMessageGateGroupFn(torch.autograd.Function):
    """Exact rank-64 factorized ``MessageGate`` saving ONLY ``gate_h [G, N, R]`` (ZERO ``gate_in``, ``fg_mg``, ``m``)."""

    @staticmethod
    def forward(
        ctx,
        h_cur: torch.Tensor,
        u0: torch.Tensor,
        u1: torch.Tensor,
        alpha_g: torch.Tensor,
        ghm_g: torch.Tensor,
        w_down_h: torch.Tensor,
        w_down_h_flat: torch.Tensor,
        w_fg: torch.Tensor,
        gate_eps: float,
        g_count: int,
        h_shared: bool,
        chain_u: bool = False,
        w_down_h_flat_t: torch.Tensor | None = None,
    ):
        h_dim = u0.shape[-1]
        n_tok = u0.shape[0]
        rank = ghm_g.shape[-1]
        acc_fp64 = u0.dtype == torch.float64
        acc_dt = torch.float64 if acc_fp64 else torch.float32
        ret_chain_u = bool(chain_u)

        if h_shared:
            h_c = h_cur.reshape(n_tok, h_dim)
            if h_c.stride(-1) != 1:
                h_c = h_c.contiguous()
            h_f = h_c.to(acc_dt)
            h_inv_r = torch.rsqrt(h_f.square().mean(dim=-1, keepdim=True) + float(gate_eps))  # [N, 1]
            h_norm = (h_f * h_inv_r).to(w_down_h.dtype)
            if g_count == 1:
                gate_h_h = torch.mm(h_norm, w_down_h).unsqueeze(0)  # [1, N, R]
            else:
                gate_h_h = torch.mm(h_norm, w_down_h_flat).view(n_tok, g_count, rank).transpose(0, 1)  # [3, N, R]
        else:
            h_c = h_cur.reshape(g_count, n_tok, h_dim)
            if h_c.stride(-1) != 1:
                h_c = h_c.contiguous()
            h_f = h_c.to(acc_dt)
            h_inv_r = torch.rsqrt(h_f.square().mean(dim=-1, keepdim=True) + float(gate_eps))  # [3, N, 1]
            h_norm = (h_f * h_inv_r).to(w_down_h.dtype)
            gate_h_h = torch.bmm(h_norm, w_down_h)  # [3, N, R]

        gate_h = (gate_h_h + ghm_g.transpose(0, 1).to(gate_h_h.dtype)).to(w_fg.dtype).contiguous()  # [G, N, R]
        if g_count == 1:
            fg_mg = torch.mm(gate_h[0], w_fg).unsqueeze(0)  # [1, N, 2H]
        else:
            fg_mg = torch.empty((g_count, n_tok, 2 * h_dim), device=u0.device, dtype=w_fg.dtype)
            _bmm_fg_into(gate_h, w_fg, fg_mg)

        out = torch.empty((g_count, n_tok, h_dim), device=u0.device, dtype=acc_dt)
        block_h = 512 if h_dim >= 512 else max(64, triton.next_power_of_2(h_dim))
        a_c = alpha_g if alpha_g.stride(-1) == 1 else alpha_g.contiguous()

        _simplex_msg_gate_fwd_kernel[(n_tok, triton.cdiv(h_dim, block_h))](
            fg_mg,
            h_c,
            u0,
            u1,
            a_c,
            out,
            n_tok,
            fg_mg.stride(0),
            fg_mg.stride(1),
            0 if h_shared else h_c.stride(0),
            h_c.stride(0) if h_shared else h_c.stride(1),
            a_c.stride(0),
            a_c.stride(1),
            out.stride(0),
            out.stride(1),
            H=h_dim,
            G=g_count,
            H_SHARED=h_shared,
            BLOCK_H=block_h,
            ACC_FP64=acc_fp64,
            num_warps=4,
        )

        # Save ONLY tiny rank-64 gate_h + shared u0/u1/alpha_g + h_cur/h_inv_r (fg_mg freed immediately!).
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(gate_h, h_c, h_inv_r, u0, u1, a_c, w_down_h, w_down_h_flat, w_fg)
        ctx.w_down_h_flat_t = w_down_h_flat_t
        ctx.meta = (g_count, h_shared, h_dim, rank, block_h, acc_fp64, acc_dt, ghm_g.dtype, h_cur.shape, ret_chain_u)
        if not ret_chain_u:
            return out
        u0_ret = u0.view_as(u0)
        u1_ret = u1.view_as(u1)
        if not u0.requires_grad:
            ctx.mark_non_differentiable(u0_ret)
        if not u1.requires_grad:
            ctx.mark_non_differentiable(u1_ret)
        return out, u0_ret, u1_ret

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        gate_h, h_c, h_inv_r, u0, u1, a_c, w_down_h, w_down_h_flat, w_fg = ctx.saved_tensors
        g_count, h_shared, h_dim, rank, block_h, acc_fp64, acc_dt, ghm_dtype, h_orig_shape, ret_chain_u = ctx.meta
        n_tok = u0.shape[0]
        grad_out = grad_outs[0]
        grad_u0_next = grad_outs[1] if ret_chain_u else None
        grad_u1_next = grad_outs[2] if ret_chain_u else None
        if grad_out is None:
            return (
                None,
                grad_u0_next if ctx.needs_input_grad[1] else None,
                grad_u1_next if ctx.needs_input_grad[2] else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        dout = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()

        # Recompute temporary fg_mg from tiny saved rank-64 gate_h [G, N, R].
        if g_count == 1:
            fg_mg = torch.mm(gate_h[0], w_fg).unsqueeze(0)
        else:
            fg_mg = torch.empty((g_count, n_tok, 2 * h_dim), device=u0.device, dtype=w_fg.dtype)
            _bmm_fg_into(gate_h, w_fg, fg_mg)

        dfg_mg = torch.empty_like(fg_mg)
        dh_epi = torch.empty((n_tok, h_dim) if h_shared else (g_count, n_tok, h_dim), device=u0.device, dtype=acc_dt)
        g_alpha = torch.empty((n_tok, g_count), device=u0.device, dtype=acc_dt)

        split_dims = None if acc_fp64 else _simplex_split1p_h_dims(h_dim)
        if split_dims is not None:
            du0 = torch.empty((n_tok, h_dim), device=u0.device, dtype=acc_dt)
            du1 = torch.empty((n_tok, h_dim), device=u0.device, dtype=acc_dt)
            has_gu0 = grad_u0_next is not None
            has_gu1 = grad_u1_next is not None
            if has_gu0:
                assert grad_u0_next is not None
                gu0 = grad_u0_next.reshape(n_tok, h_dim)
                if gu0.stride(-1) != 1:
                    gu0 = gu0.contiguous()
            else:
                gu0 = u0
            if has_gu1:
                assert grad_u1_next is not None
                gu1 = grad_u1_next.reshape(n_tok, h_dim)
                if gu1.stride(-1) != 1:
                    gu1 = gu1.contiguous()
            else:
                gu1 = u1
            accum_du = True
            if n_tok > 0:
                h_stride_g = 0 if h_shared else h_c.stride(0)
                h_stride_n = h_c.stride(0) if h_shared else h_c.stride(1)
                dh_stride_g = 0 if h_shared else dh_epi.stride(0)
                dh_stride_n = dh_epi.stride(0) if h_shared else dh_epi.stride(1)
                h_lo, h_hi = split_dims
                aligned_h8 = (
                    (fg_mg.data_ptr() % 16 == 0)
                    and (h_c.data_ptr() % 16 == 0)
                    and (dout.data_ptr() % 16 == 0)
                    and (dfg_mg.data_ptr() % 16 == 0)
                    and (dh_epi.data_ptr() % 16 == 0)
                    and (fg_mg.stride(0) % 8 == 0)
                    and (fg_mg.stride(1) % 8 == 0)
                    and (h_stride_g % 8 == 0)
                    and (h_stride_n % 8 == 0)
                    and (dout.stride(0) % 8 == 0)
                    and (dout.stride(1) % 8 == 0)
                    and (dfg_mg.stride(0) % 8 == 0)
                    and (dfg_mg.stride(1) % 8 == 0)
                    and (dh_stride_g % 8 == 0)
                    and (dh_stride_n % 8 == 0)
                    and (not has_gu0 or (gu0.data_ptr() % 16 == 0 and gu0.stride(0) % 8 == 0))
                    and (not has_gu1 or (gu1.data_ptr() % 16 == 0 and gu1.stride(0) % 8 == 0))
                )
                _simplex_msg_gate_bwd_split1p_kernel[(n_tok,)](
                    fg_mg,
                    h_c,
                    u0,
                    u1,
                    a_c,
                    dout,
                    gu0,
                    gu1,
                    dfg_mg,
                    dh_epi,
                    du0,
                    du1,
                    g_alpha,
                    n_tok,
                    fg_mg.stride(0),
                    fg_mg.stride(1),
                    h_stride_g,
                    h_stride_n,
                    a_c.stride(0),
                    a_c.stride(1),
                    dout.stride(0),
                    dout.stride(1),
                    dfg_mg.stride(0),
                    dfg_mg.stride(1),
                    dh_stride_g,
                    dh_stride_n,
                    gu0.stride(0) if has_gu0 else 0,
                    gu1.stride(0) if has_gu1 else 0,
                    H=h_dim,
                    H_LO=h_lo,
                    H_HI=h_hi,
                    G=g_count,
                    H_SHARED=h_shared,
                    ACC_FP64=False,
                    ALIGNED_H8=aligned_h8,
                    ACCUM_DU=False,
                    HAS_GU0=has_gu0,
                    HAS_GU1=has_gu1,
                    num_warps=4,
                    num_stages=1,
                )
        else:
            du0, du1, accum_du = _prepare_accum_du_buffers(
                grad_u0_next,
                grad_u1_next,
                n_tok,
                h_dim,
                u0.device,
                acc_dt,
                read_tensors=(gate_h, h_c, h_inv_r, u0, u1, a_c, w_down_h, w_down_h_flat, w_fg, dout),
            )
            if n_tok > 0:
                h_stride_g = 0 if h_shared else h_c.stride(0)
                h_stride_n = h_c.stride(0) if h_shared else h_c.stride(1)
                dh_stride_g = 0 if h_shared else dh_epi.stride(0)
                dh_stride_n = dh_epi.stride(0) if h_shared else dh_epi.stride(1)
                _simplex_msg_gate_bwd_kernel[(n_tok,)](
                    fg_mg,
                    h_c,
                    u0,
                    u1,
                    a_c,
                    dout,
                    dfg_mg,
                    dh_epi,
                    du0,
                    du1,
                    g_alpha,
                    n_tok,
                    fg_mg.stride(0),
                    fg_mg.stride(1),
                    h_stride_g,
                    h_stride_n,
                    a_c.stride(0),
                    a_c.stride(1),
                    dout.stride(0),
                    dout.stride(1),
                    dfg_mg.stride(0),
                    dfg_mg.stride(1),
                    dh_stride_g,
                    dh_stride_n,
                    H=h_dim,
                    G=g_count,
                    H_SHARED=h_shared,
                    BLOCK_H=block_h,
                    ACC_FP64=acc_fp64,
                    ACCUM_DU=accum_du,
                    num_warps=4,
                )
        if not accum_du:
            if grad_u0_next is not None:
                du0 = du0 + grad_u0_next.to(acc_dt)
            if grad_u1_next is not None:
                du1 = du1 + grad_u1_next.to(acc_dt)

        # Backprop through rank-64 bottleneck -> d_gate_h [G, N, R].
        if g_count == 1:
            d_gate_h = torch.mm(dfg_mg[0], w_fg.t()).unsqueeze(0)
        else:
            d_gate_h = torch.bmm(dfg_mg, w_fg.transpose(1, 2))

        dh_out = None
        if ctx.needs_input_grad[0]:
            dh_out = _finish_dh_out(
                d_gate_h,
                h_c,
                dh_epi,
                h_inv_r,
                w_down_h,
                w_down_h_flat,
                g_count,
                h_shared,
                n_tok,
                h_dim,
                rank,
                block_h,
                acc_fp64,
                h_orig_shape,
                w_down_h_flat_t=ctx.w_down_h_flat_t,
            )

        d_ghm = d_gate_h.transpose(0, 1).to(ghm_dtype).contiguous()  # [N, G, R]
        return (
            dh_out,
            du0 if ctx.needs_input_grad[1] else None,
            du1 if ctx.needs_input_grad[2] else None,
            g_alpha if ctx.needs_input_grad[3] else None,
            d_ghm if ctx.needs_input_grad[4] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _launch_add_rms_norm_bwd(
    h_flat: torch.Tensor,
    dh_norm: torch.Tensor,
    de_flat: torch.Tensor,
    ir_flat: torch.Tensor,
    m_rows: int,
    h_dim: int,
    block_h: int,
    acc_fp64: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch single-pass ``split1p`` (``U16=0``) when eligible, else multi-tile ``_add_rms_norm_bwd_kernel``."""
    dh_flat = out if out is not None else torch.empty((m_rows, h_dim), device=h_flat.device, dtype=h_flat.dtype)
    if m_rows <= 0:
        return dh_flat
    split_dims = None if acc_fp64 else _simplex_split1p_h_dims(h_dim)
    if split_dims is not None:
        h_lo, h_hi = split_dims
        aligned_h8 = (
            (h_flat.data_ptr() % 16 == 0)
            and (dh_norm.data_ptr() % 16 == 0)
            and (de_flat.data_ptr() % 16 == 0)
            and (dh_flat.data_ptr() % 16 == 0)
            and (h_flat.stride(0) % 8 == 0)
            and (dh_norm.stride(0) % 8 == 0)
            and (de_flat.stride(0) % 8 == 0)
        )
        _add_rms_norm_bwd_split1p_kernel[(m_rows,)](
            h_flat,
            dh_norm,
            de_flat,
            ir_flat,
            dh_flat,
            m_rows,
            h_flat.stride(0),
            dh_norm.stride(0),
            de_flat.stride(0),
            H=h_dim,
            H_LO=h_lo,
            H_HI=h_hi,
            ACC_FP64=False,
            ALIGNED_H8=aligned_h8,
            num_warps=4,
        )
    else:
        _add_rms_norm_bwd_kernel[(m_rows,)](
            h_flat,
            dh_norm,
            de_flat,
            ir_flat,
            dh_flat,
            m_rows,
            h_flat.stride(0),
            dh_norm.stride(0),
            de_flat.stride(0),
            H=h_dim,
            BLOCK_H=block_h,
            ACC_FP64=acc_fp64,
            num_warps=4,
        )
    return dh_flat


def _compute_gate_h(
    h_cur: torch.Tensor,
    ghm_g: torch.Tensor,
    w_down_h: torch.Tensor,
    w_down_h_flat: torch.Tensor,
    fg_dtype: torch.dtype,
    gate_eps: float,
    g_count: int,
    h_shared: bool,
    n_tok: int,
    h_dim: int,
    rank: int,
    acc_fp64: bool,
    acc_dt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute rank-64 ``gate_h [G, N, R]``, contiguous ``h_c``, and ``h_inv_r`` via fused exact-IEEE RMSNorm."""
    h_c = h_cur.reshape(n_tok, h_dim).contiguous() if h_shared else h_cur.reshape(g_count, n_tok, h_dim).contiguous()
    m_rows = n_tok if h_shared else g_count * n_tok
    h_flat = h_c.reshape(m_rows, h_dim)
    h_norm_flat = torch.empty((m_rows, h_dim), device=h_c.device, dtype=w_down_h.dtype)
    h_inv_r_flat = torch.empty((m_rows,), device=h_c.device, dtype=acc_dt)
    if m_rows > 0:
        single_tile = h_dim <= 4096
        bh_norm = max(16, triton.next_power_of_2(h_dim)) if single_tile else 1024
        nw_norm = 8 if bh_norm >= 2048 else 4
        _unweighted_rms_norm_cast_kernel[(m_rows,)](
            h_flat,
            h_norm_flat,
            h_inv_r_flat,
            m_rows,
            1,
            0,
            0,
            float(gate_eps),
            H=h_dim,
            BLOCK_H=bh_norm,
            SINGLE_TILE=single_tile,
            ACC_FP64=acc_fp64,
            STRIDED_G=False,
            num_warps=nw_norm,
        )
    if h_shared:
        h_inv_r = h_inv_r_flat.view(n_tok, 1)
        if g_count == 1:
            gate_h_h = torch.mm(h_norm_flat, w_down_h).unsqueeze(0)
        else:
            gate_h_h = torch.mm(h_norm_flat, w_down_h_flat).view(n_tok, g_count, rank).transpose(0, 1)
    else:
        h_inv_r = h_inv_r_flat.view(g_count, n_tok, 1)
        gate_h_h = torch.bmm(h_norm_flat.view(g_count, n_tok, h_dim), w_down_h)
    gate_h = (gate_h_h + ghm_g.transpose(0, 1).to(gate_h_h.dtype)).to(fg_dtype).contiguous()
    return gate_h, h_c, h_inv_r


def _finish_dh_out(
    d_gate_h: torch.Tensor,
    h_c: torch.Tensor,
    dh_epi: torch.Tensor,
    h_inv_r: torch.Tensor,
    w_down_h: torch.Tensor,
    w_down_h_flat: torch.Tensor,
    g_count: int,
    h_shared: bool,
    n_tok: int,
    h_dim: int,
    rank: int,
    block_h: int,
    acc_fp64: bool,
    h_orig_shape: torch.Size,
    w_down_h_flat_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Propagate ``d_gate_h`` through ``w_down_h`` and combine with ``dh_epi`` via fused unweighted RMSNorm backward."""
    dgh_down = d_gate_h.to(w_down_h.dtype)
    if g_count == 1:
        w_rhs = w_down_h_flat_t if w_down_h_flat_t is not None else w_down_h.t()
        dh_norm = torch.mm(dgh_down[0], w_rhs)
        m_rows = n_tok
    elif h_shared:
        w_rhs = w_down_h_flat_t if w_down_h_flat_t is not None else w_down_h_flat.t()
        dh_norm = torch.mm(dgh_down.transpose(0, 1).reshape(n_tok, g_count * rank), w_rhs)
        m_rows = n_tok
    else:
        dh_norm = torch.bmm(dgh_down, w_down_h.transpose(1, 2)).reshape(g_count * n_tok, h_dim)
        m_rows = g_count * n_tok

    h_flat = h_c.reshape(m_rows, h_dim)
    de_flat = dh_epi.reshape(m_rows, h_dim)
    ir_flat = h_inv_r.reshape(m_rows)
    dh_flat = _launch_add_rms_norm_bwd(h_flat, dh_norm, de_flat, ir_flat, m_rows, h_dim, block_h, acc_fp64)
    return dh_flat.view(h_orig_shape)


def simplex_msg_gate_rmsnorm_bwd_raw(
    saved: tuple[torch.Tensor, ...],
    meta: tuple,
    w_down_h_flat_t: torch.Tensor | None,
    grad_ys: tuple[torch.Tensor | None, ...],
    needs_input_grad: tuple[bool, ...],
):
    """Execute exact ``SimplexMessageGate + RMSNorm`` backward without autograd ctx dependency."""
    gate_h, h_c, h_inv_r, inv_r, u0_c, u1_c, a_c, w_down_h, w_down_h_flat, w_fg, rms_w_c = saved
    (
        g_count,
        h_shared,
        rw_shared,
        h_dim,
        rank,
        acc_fp64,
        acc_dt,
        ghm_dtype,
        h_orig_shape,
        bwd_block_h,
        ret_chain_u,
    ) = meta
    n_tok = u0_c.shape[0]
    grad_u0_next = grad_ys[g_count] if ret_chain_u else None
    grad_u1_next = grad_ys[g_count + 1] if ret_chain_u else None

    has_dy0 = grad_ys[0] is not None
    has_dy1 = g_count == 3 and grad_ys[1] is not None
    has_dy2 = g_count == 3 and grad_ys[2] is not None
    if not (has_dy0 or has_dy1 or has_dy2):
        return (
            None,
            grad_u0_next if needs_input_grad[1] else None,
            grad_u1_next if needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    dy_valid: torch.Tensor | None = None
    dy_list: list[torch.Tensor | None] = [None, None, None]
    for idx, has_flag in ((0, has_dy0), (1, has_dy1), (2, has_dy2)):
        if has_flag:
            g_t = grad_ys[idx]
            assert g_t is not None
            dy_c = g_t.reshape(n_tok, h_dim).contiguous()
            dy_list[idx] = dy_c
            if dy_valid is None:
                dy_valid = dy_c
    assert dy_valid is not None
    dy0 = dy_list[0] if has_dy0 else dy_valid
    dy1 = dy_list[1] if has_dy1 else dy_valid
    dy2 = dy_list[2] if has_dy2 else dy_valid

    use_2pass = (bwd_block_h is not None) or (h_dim > 4096)
    g_alpha = torch.empty((n_tok, g_count), device=u0_c.device, dtype=acc_dt)
    dh_out_ready = False
    dh_out: torch.Tensor | None = None
    d_ghm_ready = False
    d_ghm: torch.Tensor | None = None

    if not use_2pass:
        bh_bwd = max(16, triton.next_power_of_2(h_dim))
        nw_bwd = 8 if bh_bwd >= 2048 else 4
        du0 = torch.empty((n_tok, h_dim), device=u0_c.device, dtype=acc_dt)
        du1 = torch.empty((n_tok, h_dim), device=u0_c.device, dtype=acc_dt)
        has_gu0 = grad_u0_next is not None
        has_gu1 = grad_u1_next is not None
        if has_gu0:
            assert grad_u0_next is not None
            gu0 = grad_u0_next.reshape(n_tok, h_dim)
            if gu0.stride(-1) != 1:
                gu0 = gu0.contiguous()
        else:
            gu0 = u0_c
        if has_gu1:
            assert grad_u1_next is not None
            gu1 = grad_u1_next.reshape(n_tok, h_dim)
            if gu1.stride(-1) != 1:
                gu1 = gu1.contiguous()
        else:
            gu1 = u1_c
        accum_du = has_gu0 or has_gu1

        # L2-resident chunking when G in (1, 3) & N>=2048: keeps fg_buf, dfg_buf, dh_epi_buf, dh_norm_buf in L2!
        chunk_n = (
            1024
            if (g_count in (1, 3) and n_tok >= 2048 and not acc_fp64 and u0_c.is_cuda and h_dim <= 4096)
            else n_tok
        )
        if chunk_n < n_tok:
            fg_buf = torch.empty((g_count, chunk_n, 2 * h_dim), device=u0_c.device, dtype=w_fg.dtype)
            dfg_buf = torch.empty_like(fg_buf)
            dgh_buf = torch.empty((g_count, chunk_n, rank), device=u0_c.device, dtype=w_fg.dtype)
            dh_epi_buf = torch.empty(
                (chunk_n, h_dim) if h_shared else (g_count, chunk_n, h_dim), device=u0_c.device, dtype=acc_dt
            )
            need_dh = bool(needs_input_grad[0])
            need_dghm = bool(needs_input_grad[4])
            if need_dh:
                dh_out_buf = torch.empty(
                    (n_tok, h_dim) if h_shared else (g_count, n_tok, h_dim), device=u0_c.device, dtype=h_c.dtype
                )
                dh_norm_buf = torch.empty(
                    (chunk_n, h_dim) if h_shared else (g_count, chunk_n, h_dim),
                    device=u0_c.device,
                    dtype=w_down_h.dtype,
                )
                block_h_add = 512 if h_dim >= 512 else max(64, triton.next_power_of_2(h_dim))
                if g_count == 1:
                    w_rhs = w_down_h_flat_t if w_down_h_flat_t is not None else w_down_h.t()
                elif h_shared:
                    w_rhs = w_down_h_flat_t if w_down_h_flat_t is not None else w_down_h_flat.t()
                else:
                    w_rhs = w_down_h.transpose(1, 2)
            if need_dghm:
                d_ghm = torch.empty((n_tok, g_count, rank), device=u0_c.device, dtype=ghm_dtype)
            w_fg_3d = w_fg.unsqueeze(0) if g_count == 1 else w_fg
            w_fg_t = w_fg_3d.transpose(1, 2)
            for off in range(0, n_tok, chunk_n):
                cur = min(chunk_n, n_tok - off)
                fg_cur = fg_buf[:, :cur] if cur == chunk_n else fg_buf[:, :cur].contiguous()
                dfg_cur = dfg_buf[:, :cur] if cur == chunk_n else dfg_buf[:, :cur].contiguous()
                dgh_cur = dgh_buf[:, :cur] if cur == chunk_n else dgh_buf[:, :cur].contiguous()
                dh_epi_cur = (
                    dh_epi_buf[:cur]
                    if h_shared
                    else (dh_epi_buf[:, :cur] if cur == chunk_n else dh_epi_buf[:, :cur].contiguous())
                )
                _bmm_fg_into(gate_h[:, off : off + cur], w_fg_3d, fg_cur)
                if not _try_launch_simplex_msg_bwd_cute(
                    fg_cur,
                    h_c[off : off + cur] if h_shared else h_c[:, off : off + cur],
                    u0_c[off : off + cur],
                    u1_c[off : off + cur],
                    a_c[off : off + cur],
                    rms_w_c,
                    inv_r[:, off : off + cur],
                    dy0[off : off + cur],
                    dy1[off : off + cur],
                    dy2[off : off + cur],
                    gu0[off : off + cur] if has_gu0 else gu0[:cur],
                    gu1[off : off + cur] if has_gu1 else gu1[:cur],
                    dfg_cur,
                    dh_epi_cur,
                    du0[off : off + cur],
                    du1[off : off + cur],
                    g_alpha[off : off + cur],
                    h_dim=h_dim,
                    g_count=g_count,
                    h_shared=h_shared,
                    rw_shared=rw_shared,
                    has_dy0=has_dy0,
                    has_dy1=has_dy1,
                    has_dy2=has_dy2,
                    has_gu0=has_gu0,
                    has_gu1=has_gu1,
                    acc_fp64=acc_fp64,
                ):
                    _simplex_msg_gate_rmsnorm_bwd_rogu_kernel[(cur,)](
                        fg_cur,
                        h_c[off : off + cur] if h_shared else h_c[:, off : off + cur],
                        u0_c[off : off + cur],
                        u1_c[off : off + cur],
                        a_c[off : off + cur],
                        rms_w_c,
                        inv_r[:, off : off + cur],
                        dy0[off : off + cur],
                        dy1[off : off + cur],
                        dy2[off : off + cur],
                        gu0[off : off + cur] if has_gu0 else gu0,
                        gu1[off : off + cur] if has_gu1 else gu1,
                        dfg_cur,
                        dh_epi_cur,
                        du0[off : off + cur],
                        du1[off : off + cur],
                        g_alpha[off : off + cur],
                        cur,
                        0 if h_shared else h_c.stride(0),
                        a_c.stride(0),
                        a_c.stride(1),
                        inv_r.stride(0),
                        gu0.stride(0) if has_gu0 else 0,
                        gu1.stride(0) if has_gu1 else 0,
                        0 if h_shared else dh_epi_cur.stride(0),
                        H=h_dim,
                        G=g_count,
                        H_SHARED=h_shared,
                        RW_SHARED=rw_shared,
                        BLOCK_H=bh_bwd,
                        HAS_DY0=has_dy0,
                        HAS_DY1=has_dy1,
                        HAS_DY2=has_dy2,
                        ACC_FP64=acc_fp64,
                        ACCUM_DU=accum_du,
                        HAS_GU0=has_gu0,
                        HAS_GU1=has_gu1,
                        num_warps=nw_bwd,
                    )
                torch.bmm(dfg_cur, w_fg_t, out=dgh_cur)
                if need_dghm:
                    assert d_ghm is not None
                    d_ghm[off : off + cur].copy_(dgh_cur.transpose(0, 1))
                if need_dh:
                    dgh_down_cur = dgh_cur if dgh_cur.dtype == w_down_h.dtype else dgh_cur.to(w_down_h.dtype)
                    if g_count == 1:
                        dh_norm_cur = dh_norm_buf[:cur]
                        torch.mm(dgh_down_cur[0], w_rhs, out=dh_norm_cur)
                        _launch_add_rms_norm_bwd(
                            h_c[off : off + cur],
                            dh_norm_cur,
                            dh_epi_cur,
                            h_inv_r[off : off + cur, 0],
                            cur,
                            h_dim,
                            block_h_add,
                            acc_fp64,
                            out=dh_out_buf[off : off + cur],
                        )
                    elif h_shared:
                        dh_norm_cur = dh_norm_buf[:cur]
                        if need_dghm and ghm_dtype == w_down_h.dtype:
                            assert d_ghm is not None
                            dgh_lhs = d_ghm[off : off + cur].view(cur, g_count * rank)
                        else:
                            dgh_lhs = dgh_down_cur.transpose(0, 1).reshape(cur, g_count * rank)
                        torch.mm(dgh_lhs, w_rhs, out=dh_norm_cur)
                        _launch_add_rms_norm_bwd(
                            h_c[off : off + cur],
                            dh_norm_cur,
                            dh_epi_cur,
                            h_inv_r[off : off + cur, 0],
                            cur,
                            h_dim,
                            block_h_add,
                            acc_fp64,
                            out=dh_out_buf[off : off + cur],
                        )
                    else:
                        dh_norm_3d = dh_norm_buf[:, :cur] if cur == chunk_n else dh_norm_buf[:, :cur].contiguous()
                        torch.bmm(dgh_down_cur, w_rhs, out=dh_norm_3d)
                        for gi in range(g_count):
                            _launch_add_rms_norm_bwd(
                                h_c[gi, off : off + cur],
                                dh_norm_3d[gi],
                                dh_epi_cur[gi],
                                h_inv_r[gi, off : off + cur, 0],
                                cur,
                                h_dim,
                                block_h_add,
                                acc_fp64,
                                out=dh_out_buf[gi, off : off + cur],
                            )
            if need_dh:
                dh_out = dh_out_buf.view(h_orig_shape)
                dh_out_ready = True
            d_ghm_ready = True
            d_gate_h_ready = True
        else:
            dh_epi = torch.empty(
                (n_tok, h_dim) if h_shared else (g_count, n_tok, h_dim), device=u0_c.device, dtype=acc_dt
            )
            fg_mg = torch.empty((g_count, n_tok, 2 * h_dim), device=u0_c.device, dtype=w_fg.dtype)
            if g_count == 1:
                _bmm_fg_into(gate_h, w_fg.unsqueeze(0), fg_mg)
            else:
                _bmm_fg_into(gate_h, w_fg, fg_mg)
            if not fg_mg.is_contiguous():
                fg_mg = fg_mg.contiguous()
            dfg_mg = torch.empty_like(fg_mg)
            if not _try_launch_simplex_msg_bwd_cute(
                fg_mg,
                h_c,
                u0_c,
                u1_c,
                a_c,
                rms_w_c,
                inv_r,
                dy0,
                dy1,
                dy2,
                gu0,
                gu1,
                dfg_mg,
                dh_epi,
                du0,
                du1,
                g_alpha,
                h_dim=h_dim,
                g_count=g_count,
                h_shared=h_shared,
                rw_shared=rw_shared,
                has_dy0=has_dy0,
                has_dy1=has_dy1,
                has_dy2=has_dy2,
                has_gu0=has_gu0,
                has_gu1=has_gu1,
                acc_fp64=acc_fp64,
            ):
                _simplex_msg_gate_rmsnorm_bwd_rogu_kernel[(n_tok,)](
                    fg_mg,
                    h_c,
                    u0_c,
                    u1_c,
                    a_c,
                    rms_w_c,
                    inv_r,
                    dy0,
                    dy1,
                    dy2,
                    gu0,
                    gu1,
                    dfg_mg,
                    dh_epi,
                    du0,
                    du1,
                    g_alpha,
                    n_tok,
                    0 if h_shared else h_c.stride(0),
                    a_c.stride(0),
                    a_c.stride(1),
                    inv_r.stride(0),
                    gu0.stride(0) if has_gu0 else 0,
                    gu1.stride(0) if has_gu1 else 0,
                    0 if h_shared else dh_epi.stride(0),
                    H=h_dim,
                    G=g_count,
                    H_SHARED=h_shared,
                    RW_SHARED=rw_shared,
                    BLOCK_H=bh_bwd,
                    HAS_DY0=has_dy0,
                    HAS_DY1=has_dy1,
                    HAS_DY2=has_dy2,
                    ACC_FP64=acc_fp64,
                    ACCUM_DU=accum_du,
                    HAS_GU0=has_gu0,
                    HAS_GU1=has_gu1,
                    num_warps=nw_bwd,
                )
            d_gate_h_ready = False
        accum_du = True
    else:
        dh_epi = torch.empty((n_tok, h_dim) if h_shared else (g_count, n_tok, h_dim), device=u0_c.device, dtype=acc_dt)
        fg_mg = torch.mm(gate_h[0], w_fg).unsqueeze(0) if g_count == 1 else torch.bmm(gate_h, w_fg)
        if not fg_mg.is_contiguous():
            fg_mg = fg_mg.contiguous()
        dfg_mg = torch.empty_like(fg_mg)
        du0, du1, accum_du = _prepare_accum_du_buffers(
            grad_u0_next,
            grad_u1_next,
            n_tok,
            h_dim,
            u0_c.device,
            acc_dt,
            read_tensors=(
                gate_h,
                h_c,
                h_inv_r,
                inv_r,
                u0_c,
                u1_c,
                a_c,
                w_down_h,
                w_down_h_flat,
                w_fg,
                rms_w_c,
                dy0,
                dy1,
                dy2,
            ),
        )
        bh_bwd = int(bwd_block_h) if bwd_block_h is not None else 1024
        _simplex_msg_gate_rmsnorm_bwd_2pass_kernel[(n_tok,)](
            fg_mg,
            h_c,
            u0_c,
            u1_c,
            a_c,
            rms_w_c,
            inv_r,
            dy0,
            dy1,
            dy2,
            dfg_mg,
            dh_epi,
            du0,
            du1,
            g_alpha,
            n_tok,
            a_c.stride(0),
            a_c.stride(1),
            H=h_dim,
            G=g_count,
            H_SHARED=h_shared,
            RW_SHARED=rw_shared,
            BLOCK_H=bh_bwd,
            HAS_DY0=has_dy0,
            HAS_DY1=has_dy1,
            HAS_DY2=has_dy2,
            ACC_FP64=acc_fp64,
            ACCUM_DU=accum_du,
            num_warps=4,
        )
        d_gate_h_ready = False
    if not accum_du:
        if grad_u0_next is not None:
            du0 = du0 + grad_u0_next.to(acc_dt)
        if grad_u1_next is not None:
            du1 = du1 + grad_u1_next.to(acc_dt)

    if not d_gate_h_ready:
        if g_count == 1:
            d_gate_h = torch.mm(dfg_mg[0], w_fg.t()).unsqueeze(0)
        else:
            d_gate_h = torch.bmm(dfg_mg, w_fg.transpose(1, 2))

    if needs_input_grad[0] and not dh_out_ready:
        block_h = 512 if h_dim >= 512 else max(64, triton.next_power_of_2(h_dim))
        dh_out = _finish_dh_out(
            d_gate_h,
            h_c,
            dh_epi,
            h_inv_r,
            w_down_h,
            w_down_h_flat,
            g_count,
            h_shared,
            n_tok,
            h_dim,
            rank,
            block_h,
            acc_fp64,
            h_orig_shape,
            w_down_h_flat_t=w_down_h_flat_t,
        )

    if not d_ghm_ready:
        d_ghm = d_gate_h.transpose(0, 1).to(ghm_dtype).contiguous() if needs_input_grad[4] else None
    return (
        dh_out,
        du0 if needs_input_grad[1] else None,
        du1 if needs_input_grad[2] else None,
        g_alpha if needs_input_grad[3] else None,
        d_ghm,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


class _SimplexMessageGateRMSNormFn(torch.autograd.Function):
    """Exact fused ``SimplexMessageGate + frozen RMSNorm -> (y0[, y1, y2])`` eliminating FP32 ``out``/``dout`` & COAT pack."""

    @staticmethod
    def forward(
        ctx,
        h_cur: torch.Tensor,
        u0: torch.Tensor,
        u1: torch.Tensor,
        alpha_g: torch.Tensor,
        ghm_g: torch.Tensor,
        w_down_h: torch.Tensor,
        w_down_h_flat: torch.Tensor,
        w_fg: torch.Tensor,
        rms_w: torch.Tensor,
        gate_eps: float,
        rms_eps: float,
        out_dtype: torch.dtype,
        g_count: int,
        h_shared: bool,
        bwd_block_h: int | None = None,
        chain_u: bool = False,
        w_down_h_flat_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if rms_w.requires_grad:
            raise ValueError("_SimplexMessageGateRMSNormFn requires frozen rms_w (requires_grad=False)")
        h_dim = u0.shape[-1]
        n_tok = u0.shape[0]
        rank = ghm_g.shape[-1]
        lead = h_cur.shape[:-1] if h_shared else h_cur.shape[1:-1]
        acc_fp64 = u0.dtype == torch.float64
        acc_dt = torch.float64 if acc_fp64 else torch.float32
        ret_chain_u = bool(chain_u)

        u0_c = u0.contiguous()
        u1_c = u1.contiguous()
        a_c = alpha_g if alpha_g.stride(-1) == 1 else alpha_g.contiguous()
        rms_w_c = rms_w.contiguous()
        rw_shared = rms_w_c.ndim == 1

        gate_h, h_c, h_inv_r = _compute_gate_h(
            h_cur,
            ghm_g,
            w_down_h,
            w_down_h_flat,
            w_fg.dtype,
            gate_eps,
            g_count,
            h_shared,
            n_tok,
            h_dim,
            rank,
            acc_fp64,
            acc_dt,
        )
        y0 = torch.empty((n_tok, h_dim), device=u0.device, dtype=out_dtype)
        if g_count == 3:
            y1 = torch.empty((n_tok, h_dim), device=u0.device, dtype=out_dtype)
            y2 = torch.empty((n_tok, h_dim), device=u0.device, dtype=out_dtype)
        else:
            y1 = y0
            y2 = y0
        inv_r = torch.empty((g_count, n_tok), device=u0.device, dtype=acc_dt)

        single_tile = h_dim <= 4096
        bh_fwd = max(16, triton.next_power_of_2(h_dim)) if single_tile else 1024
        nw_fwd = 8 if bh_fwd >= 2048 else 4
        chunk_n = (
            1024
            if (g_count == 3 and n_tok >= 4096 and single_tile and not acc_fp64 and u0_c.is_cuda)
            else (
                2048 if (g_count == 1 and n_tok >= 4096 and single_tile and not acc_fp64 and u0_c.is_cuda) else n_tok
            )
        )
        if chunk_n < n_tok:
            fg_buf = torch.empty((g_count, chunk_n, 2 * h_dim), device=u0_c.device, dtype=w_fg.dtype)
            w_fg_3d = w_fg.unsqueeze(0) if g_count == 1 else w_fg
            for off in range(0, n_tok, chunk_n):
                cur = min(chunk_n, n_tok - off)
                fg_cur = fg_buf[:, :cur] if cur == chunk_n else fg_buf[:, :cur].contiguous()
                _bmm_fg_into(gate_h[:, off : off + cur], w_fg_3d, fg_cur)
                if not _try_launch_simplex_msg_fwd_cute(
                    fg_cur,
                    h_c[off : off + cur] if h_shared else h_c[:, off : off + cur],
                    u0_c[off : off + cur],
                    u1_c[off : off + cur],
                    a_c[off : off + cur],
                    rms_w_c,
                    y0[off : off + cur],
                    y1[off : off + cur],
                    y2[off : off + cur],
                    inv_r[:, off : off + cur],
                    rms_eps=float(rms_eps),
                    h_dim=h_dim,
                    g_count=g_count,
                    h_shared=h_shared,
                    rw_shared=rw_shared,
                    acc_fp64=acc_fp64,
                ):
                    _simplex_msg_gate_rmsnorm_fwd_kernel[(cur * g_count,)](
                        fg_cur,
                        h_c[off : off + cur] if h_shared else h_c[:, off : off + cur],
                        u0_c[off : off + cur],
                        u1_c[off : off + cur],
                        a_c[off : off + cur],
                        rms_w_c,
                        y0[off : off + cur],
                        y1[off : off + cur],
                        y2[off : off + cur],
                        inv_r[:, off : off + cur],
                        cur,
                        0 if h_shared else h_c.stride(0),
                        a_c.stride(0),
                        a_c.stride(1),
                        inv_r.stride(0),
                        float(rms_eps),
                        H=h_dim,
                        G=g_count,
                        H_SHARED=h_shared,
                        RW_SHARED=rw_shared,
                        BLOCK_H=bh_fwd,
                        SINGLE_TILE=True,
                        ACC_FP64=acc_fp64,
                        num_warps=nw_fwd,
                    )
        else:
            fg_mg = torch.empty((g_count, n_tok, 2 * h_dim), device=u0_c.device, dtype=w_fg.dtype)
            if g_count == 1:
                _bmm_fg_into(gate_h, w_fg.unsqueeze(0), fg_mg)
            else:
                _bmm_fg_into(gate_h, w_fg, fg_mg)
            if not _try_launch_simplex_msg_fwd_cute(
                fg_mg,
                h_c,
                u0_c,
                u1_c,
                a_c,
                rms_w_c,
                y0,
                y1,
                y2,
                inv_r,
                rms_eps=float(rms_eps),
                h_dim=h_dim,
                g_count=g_count,
                h_shared=h_shared,
                rw_shared=rw_shared,
                acc_fp64=acc_fp64,
            ):
                _simplex_msg_gate_rmsnorm_fwd_kernel[(n_tok * g_count,)](
                    fg_mg,
                    h_c,
                    u0_c,
                    u1_c,
                    a_c,
                    rms_w_c,
                    y0,
                    y1,
                    y2,
                    inv_r,
                    n_tok,
                    0 if h_shared else h_c.stride(0),
                    a_c.stride(0),
                    a_c.stride(1),
                    inv_r.stride(0),
                    float(rms_eps),
                    H=h_dim,
                    G=g_count,
                    H_SHARED=h_shared,
                    RW_SHARED=rw_shared,
                    BLOCK_H=bh_fwd,
                    SINGLE_TILE=single_tile,
                    ACC_FP64=acc_fp64,
                    num_warps=nw_fwd,
                )

        # Save ONLY tiny gate_h + inv_r + inputs (ZERO fg_mg, ZERO FP32 out!).
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(gate_h, h_c, h_inv_r, inv_r, u0_c, u1_c, a_c, w_down_h, w_down_h_flat, w_fg, rms_w_c)
        ctx.w_down_h_flat_t = w_down_h_flat_t
        ctx.meta = (
            g_count,
            h_shared,
            rw_shared,
            h_dim,
            rank,
            acc_fp64,
            acc_dt,
            ghm_g.dtype,
            h_cur.shape,
            bwd_block_h,
            ret_chain_u,
        )
        base_out = (
            (y0.view(*lead, h_dim),)
            if g_count == 1
            else (y0.view(*lead, h_dim), y1.view(*lead, h_dim), y2.view(*lead, h_dim))
        )
        if not ret_chain_u:
            return base_out
        u0_ret = u0.view_as(u0)
        u1_ret = u1.view_as(u1)
        if not u0.requires_grad:
            ctx.mark_non_differentiable(u0_ret)
        if not u1.requires_grad:
            ctx.mark_non_differentiable(u1_ret)
        return (*base_out, u0_ret, u1_ret)

    @staticmethod
    def backward(ctx, *grad_ys: torch.Tensor | None):
        return simplex_msg_gate_rmsnorm_bwd_raw(
            ctx.saved_tensors,
            ctx.meta,
            ctx.w_down_h_flat_t,
            grad_ys,
            ctx.needs_input_grad,
        )


def prepare_simplex_messages_all(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    pack: SimplexPassWeights,
    *,
    reentrant_ckpt: bool | tuple[bool, ...] = False,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor]:
    """Run pass-level Theorem 1 prepare once at ``loop_layer_idx == 0`` for ``M_msg == 2``."""
    h12 = block_states[..., 0, :]
    h18 = partial_block_states
    res = _SimplexMessagePrepFn.apply(
        h12,
        h18,
        pack.q_msg,
        pack.w_dm_flat,
        pack.msg_eps,
        pack.gate_eps,
        pack.num_loop_layers,
    )
    u0, u1 = res[0], res[1]
    l_cnt = pack.num_loop_layers
    alpha_layers = res[2 : 2 + l_cnt]
    ghm_layers = res[2 + l_cnt : 2 + 2 * l_cnt]
    if isinstance(reentrant_ckpt, tuple):
        return [
            (
                _SimplexReentrantPackFn.apply(u0, u1, alpha_layers[i], ghm_layers[i])
                if reentrant_ckpt[i]
                else (u0, u1, alpha_layers[i], ghm_layers[i])
            )
            for i in range(l_cnt)
        ]
    if reentrant_ckpt:
        return [_SimplexReentrantPackFn.apply(u0, u1, alpha_layers[i], ghm_layers[i]) for i in range(l_cnt)]
    return [(u0, u1, alpha_layers[i], ghm_layers[i]) for i in range(l_cnt)]


def unpack_simplex_layer_messages(
    messages: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor,
    pack: SimplexPassWeights,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract ``(u0, u1, alpha_l, ghm_l)`` from either fast 4-tuple or reentrant-checkpointed 2D packed tensor."""
    if isinstance(messages, tuple):
        return messages
    return _SimplexReentrantUnpackFn.apply(messages, pack.hidden_size, pack.rank, pack.w_dm_flat.dtype)


def apply_simplex_qkv_gates(
    hidden_states: torch.Tensor,
    u0: torch.Tensor,
    u1: torch.Tensor,
    alpha_l: torch.Tensor,
    ghm_l: torch.Tensor,
    layer_w: SimplexLayerGateWeights,
    gate_eps: float,
    *,
    h_shared: bool,
    chain_u: bool = False,
):
    """Apply exact Theorem 1 Q/K/V message gates; returns ``[3, B, S, H]`` (or ``(out, u0_next, u1_next)``)."""
    lead = hidden_states.shape[:-1] if h_shared else hidden_states.shape[1:-1]
    h_dim = hidden_states.shape[-1]
    res = _SimplexMessageGateGroupFn.apply(
        hidden_states,
        u0,
        u1,
        alpha_l[:, :3],
        ghm_l[:, :3, :],
        layer_w.w_down_h_qkv,
        layer_w.w_down_h_qkv_flat,
        layer_w.w_fg_qkv,
        gate_eps,
        3,
        h_shared,
        chain_u,
        layer_w.w_down_h_qkv_flat_t,
    )
    if chain_u:
        out, u0_next, u1_next = res
        return out.view(3, *lead, h_dim), u0_next, u1_next
    return res.view(3, *lead, h_dim)


def apply_simplex_mlp_gate(
    hidden_states: torch.Tensor,
    u0: torch.Tensor,
    u1: torch.Tensor,
    alpha_l: torch.Tensor,
    ghm_l: torch.Tensor,
    layer_w: SimplexLayerGateWeights,
    gate_eps: float,
    *,
    chain_u: bool = False,
):
    """Apply exact Theorem 1 MLP message gate; returns ``[B, S, H]`` (or ``(out, u0_next, u1_next)``)."""
    lead = hidden_states.shape[:-1]
    h_dim = hidden_states.shape[-1]
    res = _SimplexMessageGateGroupFn.apply(
        hidden_states,
        u0,
        u1,
        alpha_l[:, 3:4],
        ghm_l[:, 3:4, :],
        layer_w.w_down_h_mlp,
        layer_w.w_down_h_mlp,
        layer_w.w_fg_mlp,
        gate_eps,
        1,
        True,
        chain_u,
        layer_w.w_down_h_mlp_t,
    )
    if chain_u:
        out, u0_next, u1_next = res
        return out.view(*lead, h_dim), u0_next, u1_next
    return res.view(*lead, h_dim)


def apply_simplex_qkv_gates_rmsnorm(
    hidden_states: torch.Tensor,
    u0: torch.Tensor,
    u1: torch.Tensor,
    alpha_l: torch.Tensor,
    ghm_l: torch.Tensor,
    layer_w: SimplexLayerGateWeights,
    gate_eps: float,
    rms_w: torch.Tensor,
    rms_eps: float,
    *,
    out_dtype: torch.dtype,
    h_shared: bool,
    bwd_block_h: int | None = None,
    chain_u: bool = False,
):
    """Fused exact Theorem 1 Q/K/V message gates + frozen RMSNorm -> ``(q, k, v[, u0_next, u1_next])``."""
    return _SimplexMessageGateRMSNormFn.apply(
        hidden_states,
        u0,
        u1,
        alpha_l[:, :3],
        ghm_l[:, :3, :],
        layer_w.w_down_h_qkv,
        layer_w.w_down_h_qkv_flat,
        layer_w.w_fg_qkv,
        rms_w,
        gate_eps,
        rms_eps,
        out_dtype,
        3,
        h_shared,
        bwd_block_h,
        chain_u,
        layer_w.w_down_h_qkv_flat_t,
    )


def apply_simplex_mlp_gate_rmsnorm(
    hidden_states: torch.Tensor,
    u0: torch.Tensor,
    u1: torch.Tensor,
    alpha_l: torch.Tensor,
    ghm_l: torch.Tensor,
    layer_w: SimplexLayerGateWeights,
    gate_eps: float,
    rms_w: torch.Tensor,
    rms_eps: float,
    *,
    out_dtype: torch.dtype,
    bwd_block_h: int | None = None,
    chain_u: bool = False,
):
    """Fused exact Theorem 1 MLP message gate + frozen RMSNorm -> ``out`` (or ``(out, u0_next, u1_next)``)."""
    res = _SimplexMessageGateRMSNormFn.apply(
        hidden_states,
        u0,
        u1,
        alpha_l[:, 3:4],
        ghm_l[:, 3:4, :],
        layer_w.w_down_h_mlp,
        layer_w.w_down_h_mlp,
        layer_w.w_fg_mlp,
        rms_w,
        gate_eps,
        rms_eps,
        out_dtype,
        1,
        True,
        bwd_block_h,
        chain_u,
        layer_w.w_down_h_mlp_t,
    )
    if chain_u:
        return res
    return res[0]
