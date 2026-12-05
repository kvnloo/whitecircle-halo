"""SM120 CuTe-DSL fused ring ``bwd_dq_from_ds + dR`` contraction kernel (32x32, 1-stage, 4 warps).

Computes ``dQ = scale * dS @ K`` and ``dR = dS_shifted @ P^T`` in one pass (`REG:128 STACK:0 LDG.E.U16:0`)
with symbolic shapes, dynamic strides, and TVM-FFI CUDA Graph compatibility.
"""

import contextlib
import logging
import os
from typing import Any

import torch

from halo.env import (
    INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ,
    env_str,
    inkling_attn_dq_interior_fast_enabled,
)
from halo.hardware import is_sm120_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env, load_or_compile_cute_dsl

logger = logging.getLogger(__name__)

CUTE_DQ_DR_BM = 32
CUTE_DQ_DR_BN = 32
CUTE_DQ_DR_NUM_STAGES = 2
_WS_DQ_DR_TILE_M = 128
_WS_DQ_DR_TILE_N = 64
_WS_DQ_DR_AUTO_MIN_TOKENS = 2048
_CUTE_DQ_DR_AUTO_MIN_TOKENS = 1024
_WARPSPEC_DQDR_TILE_M = 64
_WARPSPEC_DQDR_TILE_N = 64
WARPSPEC_DQDR_AUTO_MIN_SEQ = 8192
_SUPPORTED_HEAD_DIMS = (128,)
_SUPPORTED_D_RELS = (16,)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

_CUTE_DEPS_AVAILABLE: bool | None = None
_WARPSPEC_DQDR_DEPS_AVAILABLE: bool | None = None
_KERNEL_CLASS: type | None = None
_WS_DQ_DR_KERNEL_CLASS: type | None = None
_WARPSPEC_DQDR_KERNEL_CLASS: type | None = None
_dq_dr_compile_cache: dict[tuple[torch.dtype, int, int, int, int], Any] = {}
_ws_dq_dr_compile_cache: dict[tuple[torch.dtype, int, int, int], Any] = {}
_warpspec_dqdr_compile_cache: dict[tuple[torch.dtype, int, int, int, bool, bool, bool], Any] = {}


def cute_dq_dr_mode() -> str:
    """Return normalized mode for ``HALO_INKLING2_CUTE_DQ_DR`` (``auto``/``on``/``off``)."""
    raw = (env_str("HALO_INKLING2_CUTE_DQ_DR", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("1", "true", "on", "yes"):
        return "on"
    return "auto"


def _check_cute_deps() -> bool:
    global _CUTE_DEPS_AVAILABLE
    if _CUTE_DEPS_AVAILABLE is not None:
        return _CUTE_DEPS_AVAILABLE
    try:
        if not torch.cuda.is_available():
            os.environ.setdefault("CUTE_DSL_ARCH", "sm_120")
        ensure_fa4_kernel_cache_env()
        import cuda.bindings.driver  # noqa: F401, PLC0415
        import cutlass  # noqa: F401, PLC0415
        import cutlass.cute  # noqa: F401, PLC0415
        import cutlass.cute.nvgpu.cpasync  # noqa: F401, PLC0415
        import cutlass.cute.nvgpu.warp  # noqa: F401, PLC0415

        _CUTE_DEPS_AVAILABLE = True
    except Exception:
        _CUTE_DEPS_AVAILABLE = False
    return _CUTE_DEPS_AVAILABLE


def _get_kernel_class() -> type:
    """Lazily define `Sm120CuteBwdDqFromDsDr` so CPU-only environments without CuTe-DSL import cleanly."""
    global _KERNEL_CLASS
    if _KERNEL_CLASS is not None:
        return _KERNEL_CLASS

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120")
    ensure_fa4_kernel_cache_env()
    import cuda.bindings.driver as cuda  # noqa: PLC0415
    import cutlass  # noqa: PLC0415
    import cutlass.cute as cute  # noqa: PLC0415
    import cutlass.cute.nvgpu.cpasync as cpasync  # noqa: PLC0415
    import cutlass.cute.nvgpu.warp as warp  # noqa: PLC0415
    from cutlass.utils import SmemAllocator  # noqa: PLC0415

    class Sm120CuteBwdDqFromDsDr:
        """Fused ring ``dQ = SM_SCALE * dS @ K`` + ``dR = dS_shifted @ P^T`` on SM120 (32x32, 1-stage, 4 warps)."""

        def __init__(
            self,
            *,
            dtype: type[cutlass.Numeric] = cutlass.BFloat16,
            num_heads: int = 24,
            gqa_groups: int = 3,
            head_dim: int = 128,
            d_rel: int = 16,
            bm: int = CUTE_DQ_DR_BM,
            bn: int = CUTE_DQ_DR_BN,
            num_stages: int = CUTE_DQ_DR_NUM_STAGES,
        ) -> None:
            self.dtype = dtype
            self.num_heads = num_heads
            self.gqa_groups = gqa_groups
            self.head_dim = head_dim
            self.d_rel = d_rel
            self.bm = bm
            self.bn = bn
            self.slice_k = 128 if (bm + bn) > 64 else 64
            self.num_stages = num_stages
            self.num_warps = 4
            self.num_threads = self.num_warps * 32

        @cute.jit
        def __call__(
            self,
            mDS: cute.Tensor,  # (B, H, S, EXTENT)
            mK: cute.Tensor,  # (B, H_KV, S, D)
            mP: cute.Tensor,  # (D_REL, EXTENT)
            mDQ: cute.Tensor,  # (B, H, S, D)
            mDR: cute.Tensor,  # (B, S, H, D_REL)
            mFirstK: cute.Tensor,  # (B, S) Int32
            S: cutlass.Int32,
            EXTENT: cutlass.Int32,
            SM_SCALE: cutlass.Float32,
            grid_x: cutlass.Int32,
            grid_bh: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            mma_op = warp.MmaF16BF16Op(self.dtype, cutlass.Float32, (16, 8, 16))
            tiled_mma_dq = cute.make_tiled_mma(
                mma_op,
                atom_layout_mnk=(2, 2, 1),
                permutation_mnk=(32, 32, 16),
            )
            tiled_mma_dr = cute.make_tiled_mma(
                mma_op,
                atom_layout_mnk=(2, 2, 1),
                permutation_mnk=(32, 16, 16),
            )

            swz_d128 = cute.make_swizzle(3, 3, 3)
            sK_atom = cute.make_layout((8, 64), stride=(64, 1))
            sK_layout = cute.tile_to_shape(
                cute.make_composed_layout(swz_d128, 0, sK_atom),
                (self.bn, self.head_dim, self.num_stages),
                order=(0, 1, 2),
            )

            swz_bn = cute.make_swizzle(3, 3, 3) if self.bn >= 64 else cute.make_swizzle(2, 3, 2)
            sDS_atom = cute.make_layout((8, self.bn), stride=(self.bn, 1))
            sDS_layout = cute.tile_to_shape(
                cute.make_composed_layout(swz_bn, 0, sDS_atom),
                (self.bm, self.bn, self.num_stages),
                order=(0, 1, 2),
            )

            shift_stride = self.slice_k + 8
            sShift_layout = cute.make_layout((self.bm, self.slice_k), stride=(shift_stride, 1))
            sP_layout = cute.make_layout(
                (self.d_rel, self.slice_k, self.num_stages),
                stride=(shift_stride, 1, self.d_rel * shift_stride),
            )
            sFK_layout = cute.make_layout((self.bm,), stride=(1,))

            copy_atom_g2s = cute.make_copy_atom(
                cpasync.CopyG2SOp(cpasync.LoadCacheMode.GLOBAL),
                self.dtype,
                num_bits_per_copy=128,
            )
            tcopy_K = cute.make_tiled_copy_tv(
                copy_atom_g2s,
                cute.make_layout((8, 16), stride=(16, 1)),
                cute.make_layout((1, 8)),
            )
            thr_n_ds = self.bn // 8
            thr_m_ds = self.num_threads // thr_n_ds
            tcopy_dS = cute.make_tiled_copy_tv(
                copy_atom_g2s,
                cute.make_layout((thr_m_ds, thr_n_ds), stride=(thr_n_ds, 1)),
                cute.make_layout((1, 8)),
            )
            tcopy_P = cute.make_tiled_copy_tv(
                copy_atom_g2s,
                cute.make_layout((16, 8), stride=(8, 1)),
                cute.make_layout((1, 8)),
            )

            self.kernel(
                mDS,
                mK,
                mP,
                mDQ,
                mDR,
                mFirstK,
                S,
                EXTENT,
                SM_SCALE,
                grid_x,
                tiled_mma_dq,
                tiled_mma_dr,
                sK_layout,
                sDS_layout,
                sShift_layout,
                sP_layout,
                sFK_layout,
                tcopy_K,
                tcopy_dS,
                tcopy_P,
            ).launch(
                grid=[grid_x, grid_bh, 1],
                block=[self.num_threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mDS: cute.Tensor,
            mK: cute.Tensor,
            mP: cute.Tensor,
            mDQ: cute.Tensor,
            mDR: cute.Tensor,
            mFirstK: cute.Tensor,
            S: cutlass.Int32,
            EXTENT: cutlass.Int32,
            SM_SCALE: cutlass.Float32,
            grid_x: cutlass.Int32,
            tiled_mma_dq: cute.TiledMma,
            tiled_mma_dr: cute.TiledMma,
            sK_layout: cute.ComposedLayout,
            sDS_layout: cute.ComposedLayout,
            sShift_layout: cute.Layout,
            sP_layout: cute.Layout,
            sFK_layout: cute.Layout,
            tcopy_K: cute.TiledCopy,
            tcopy_dS: cute.TiledCopy,
            tcopy_P: cute.TiledCopy,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, bidy, _ = cute.arch.block_idx()

            pid_m = (grid_x - 1) - bidx
            b = bidy // self.num_heads
            h = bidy % self.num_heads
            h_kv = h // self.gqa_groups
            q_start = pid_m * self.bm

            smem = SmemAllocator()
            sK = smem.allocate_tensor(self.dtype, sK_layout, byte_alignment=128)
            sDS = smem.allocate_tensor(self.dtype, sDS_layout, byte_alignment=128)
            sShift = smem.allocate_tensor(self.dtype, sShift_layout, byte_alignment=128)
            sP = smem.allocate_tensor(self.dtype, sP_layout, byte_alignment=128)
            sFK = smem.allocate_tensor(cutlass.Int32, sFK_layout, byte_alignment=16)

            if tidx < self.bm:
                q_m = q_start + tidx
                sFK[tidx] = mFirstK[b, q_m] if q_m < S else S
            cute.arch.barrier()

            lo_k = sFK[0]
            hi_fk = lo_k
            for m_i in cutlass.range_constexpr(1, self.bm):
                fk_i = sFK[m_i]
                if fk_i > hi_fk:
                    hi_fk = fk_i
            k_begin = (lo_k // self.bn) * self.bn
            k_end = min(q_start + self.bm, S)

            thr_mma_dq = tiled_mma_dq.get_slice(tidx)
            thr_mma_dr = tiled_mma_dr.get_slice(tidx)

            acc_dq = cute.make_rmem_tensor(
                thr_mma_dq.partition_shape_C((self.bm, self.head_dim)),
                cutlass.Float32,
            )
            acc_dq.fill(0.0)

            acc_dr = cute.make_rmem_tensor(
                thr_mma_dr.partition_shape_C((self.bm, self.d_rel)),
                cutlass.Float32,
            )
            acc_dr.fill(0.0)

            copy_atom_ldsm_a = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                self.dtype,
            )
            copy_atom_ldsm_b_t = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
                self.dtype,
            )
            copy_atom_ldsm_b_p = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2),
                self.dtype,
            )
            smem_tiled_copy_ds = cute.make_tiled_copy_A(copy_atom_ldsm_a, tiled_mma_dq)
            smem_tiled_copy_k = cute.make_tiled_copy_B(copy_atom_ldsm_b_t, tiled_mma_dq)
            smem_tiled_copy_shift = cute.make_tiled_copy_A(copy_atom_ldsm_a, tiled_mma_dr)
            smem_tiled_copy_p = cute.make_tiled_copy_B(copy_atom_ldsm_b_p, tiled_mma_dr)

            smem_thr_ds = smem_tiled_copy_ds.get_slice(tidx)
            smem_thr_k = smem_tiled_copy_k.get_slice(tidx)
            smem_thr_shift = smem_tiled_copy_shift.get_slice(tidx)
            smem_thr_p = smem_tiled_copy_p.get_slice(tidx)

            sK_T = cute.make_tensor(sK.iterator, cute.select(sK.layout, mode=[1, 0, 2]))

            tCrDS_1 = cute.make_rmem_tensor(thr_mma_dq.partition_shape_A((self.bm, 16)), self.dtype)
            tCrK_1 = cute.make_rmem_tensor(thr_mma_dq.partition_shape_B((self.head_dim, 16)), self.dtype)
            tCrShift_1 = cute.make_rmem_tensor(thr_mma_dr.partition_shape_A((self.bm, 16)), self.dtype)
            tCrP_1 = cute.make_rmem_tensor(thr_mma_dr.partition_shape_B((self.d_rel, 16)), self.dtype)

            tCsDS_cp = smem_thr_ds.partition_S(sDS)
            tCrDS_cp = smem_thr_ds.retile(tCrDS_1)
            tCsK_cp = smem_thr_k.partition_S(sK_T)
            tCrK_cp = smem_thr_k.retile(tCrK_1)
            tCsShift_cp = smem_thr_shift.partition_S(sShift)
            tCrShift_cp = smem_thr_shift.retile(tCrShift_1)
            tCsP_cp = smem_thr_p.partition_S(sP)
            tCrP_cp = smem_thr_p.retile(tCrP_1)

            thr_g2s_K = tcopy_K.get_slice(tidx)
            thr_g2s_DS = tcopy_dS.get_slice(tidx)
            thr_g2s_P = tcopy_P.get_slice(tidx)
            tKsK = thr_g2s_K.partition_D(sK)
            tDSsDS = thr_g2s_DS.partition_D(sDS)
            tPsP = thr_g2s_P.partition_D(sP)

            gK_bh = mK[b, h_kv, None, None]
            gDS_bh = mDS[b, h, None, None]

            num_k_tiles = (k_end - k_begin + self.bn - 1) // self.bn
            e_mask = EXTENT - 1

            atom_s128 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=128
            )
            sShift_8 = cute.logical_divide(sShift, (None, 8))
            zero_vec = cute.make_rmem_tensor((8,), self.dtype)
            zero_vec.fill(self.dtype(0.0))
            shift_vec_per_thr = (self.bm * (self.slice_k // 8)) // self.num_threads

            for stage in cutlass.range_constexpr(self.num_stages - 1):
                if stage < num_k_tiles:
                    start_n = k_begin + stage * self.bn
                    slot_start = start_n & e_mask
                    gK_tile = cute.local_tile(gK_bh, (self.bn, self.head_dim), (start_n // self.bn, 0))
                    gDS_tile = cute.local_tile(gDS_bh, (self.bm, self.bn), (pid_m, slot_start // self.bn))
                    tKgK = thr_g2s_K.partition_S(gK_tile)
                    tDSgDS = thr_g2s_DS.partition_S(gDS_tile)
                    cK = cute.local_tile(
                        cute.make_identity_tensor((S, self.head_dim)), (self.bn, self.head_dim), (start_n // self.bn, 0)
                    )
                    tKcK = thr_g2s_K.partition_S(cK)
                    cDS = cute.local_tile(
                        cute.make_identity_tensor((S, EXTENT)), (self.bm, self.bn), (pid_m, slot_start // self.bn)
                    )
                    tDScDS = thr_g2s_DS.partition_S(cDS)
                    for i in cutlass.range_constexpr(cute.size(tKgK, mode=[1])):
                        for j in cutlass.range_constexpr(cute.size(tKgK, mode=[2])):
                            if tKcK[0, i, j][0] < S:
                                cute.copy(tcopy_K, tKgK[None, i, j], tKsK[None, i, j, stage])
                    for i in cutlass.range_constexpr(cute.size(tDSgDS, mode=[1])):
                        for j in cutlass.range_constexpr(cute.size(tDSgDS, mode=[2])):
                            if tDScDS[0, i, j][0] < S:
                                cute.copy(tcopy_dS, tDSgDS[None, i, j], tDSsDS[None, i, j, stage])
                    d_base_s = cute.assume(q_start - start_n - self.bn, divby=32)
                    p_row = tidx // 8
                    p_col_vec = (tidx % 8) * 8
                    gP_ptr = cute.domain_offset((0, d_base_s), mP)
                    gP_tile = cute.local_tile(gP_ptr, (self.d_rel, self.slice_k), (0, 0))
                    tPgP = thr_g2s_P.partition_S(gP_tile)
                    for c_idx in cutlass.range_constexpr(cute.size(tPsP, mode=[2])):
                        d_off = d_base_s + p_col_vec + c_idx * 64
                        if d_off >= 0 and d_off < EXTENT:
                            cute.copy(tcopy_P, tPgP[None, 0, c_idx], tPsP[None, 0, c_idx, stage])
                        else:
                            for v_i in cutlass.range_constexpr(8):
                                sP[p_row, p_col_vec + c_idx * 64 + v_i, stage] = self.dtype(0.0)
                cute.arch.cp_async_commit_group()

            elems_per_thr = (self.bm * self.bn) // self.num_threads

            for tile_idx in range(num_k_tiles):
                cur_stage = tile_idx % self.num_stages
                next_tile = tile_idx + (self.num_stages - 1)
                next_stage = next_tile % self.num_stages
                start_n = k_begin + tile_idx * self.bn

                if next_tile < num_k_tiles:
                    n_start_next = k_begin + next_tile * self.bn
                    slot_next = n_start_next & e_mask
                    gK_next = cute.local_tile(gK_bh, (self.bn, self.head_dim), (n_start_next // self.bn, 0))
                    gDS_next = cute.local_tile(gDS_bh, (self.bm, self.bn), (pid_m, slot_next // self.bn))
                    tKgK_n = thr_g2s_K.partition_S(gK_next)
                    tDSgDS_n = thr_g2s_DS.partition_S(gDS_next)
                    cK_n = cute.local_tile(
                        cute.make_identity_tensor((S, self.head_dim)),
                        (self.bn, self.head_dim),
                        (n_start_next // self.bn, 0),
                    )
                    tKcK_n = thr_g2s_K.partition_S(cK_n)
                    cDS_n = cute.local_tile(
                        cute.make_identity_tensor((S, EXTENT)),
                        (self.bm, self.bn),
                        (pid_m, slot_next // self.bn),
                    )
                    tDScDS_n = thr_g2s_DS.partition_S(cDS_n)
                    for i in cutlass.range_constexpr(cute.size(tKgK_n, mode=[1])):
                        for j in cutlass.range_constexpr(cute.size(tKgK_n, mode=[2])):
                            if tKcK_n[0, i, j][0] < S:
                                cute.copy(tcopy_K, tKgK_n[None, i, j], tKsK[None, i, j, next_stage])
                    for i in cutlass.range_constexpr(cute.size(tDSgDS_n, mode=[1])):
                        for j in cutlass.range_constexpr(cute.size(tDSgDS_n, mode=[2])):
                            if tDScDS_n[0, i, j][0] < S:
                                cute.copy(tcopy_dS, tDSgDS_n[None, i, j], tDSsDS[None, i, j, next_stage])
                    d_base_n = cute.assume(q_start - n_start_next - self.bn, divby=32)
                    p_row = tidx // 8
                    p_col_vec = (tidx % 8) * 8
                    gP_ptr_n = cute.domain_offset((0, d_base_n), mP)
                    gP_tile_n = cute.local_tile(gP_ptr_n, (self.d_rel, self.slice_k), (0, 0))
                    tPgP_n = thr_g2s_P.partition_S(gP_tile_n)
                    for c_idx in cutlass.range_constexpr(cute.size(tPsP, mode=[2])):
                        d_off = d_base_n + p_col_vec + c_idx * 64
                        if d_off >= 0 and d_off < EXTENT:
                            cute.copy(tcopy_P, tPgP_n[None, 0, c_idx], tPsP[None, 0, c_idx, next_stage])
                        else:
                            for v_i in cutlass.range_constexpr(8):
                                sP[p_row, p_col_vec + c_idx * 64 + v_i, next_stage] = self.dtype(0.0)
                cute.arch.cp_async_commit_group()

                for idx in cutlass.range_constexpr(shift_vec_per_thr):
                    flat_vec = tidx + idx * self.num_threads
                    m_loc = flat_vec // (self.slice_k // 8)
                    k8 = flat_vec % (self.slice_k // 8)
                    cute.copy(atom_s128, zero_vec, sShift_8[m_loc, (None, k8)])

                cute.arch.cp_async_wait_group(self.num_stages - 1)
                cute.arch.barrier()

                is_interior = (
                    (start_n + self.bn - 1 <= q_start)
                    and (start_n >= hi_fk)
                    and (start_n + self.bn <= S)
                    and (q_start + self.bm <= S)
                )
                if is_interior:
                    for idx in cutlass.range_constexpr(elems_per_thr):
                        flat = tidx + idx * self.num_threads
                        m_loc = flat // self.bn
                        n_loc = flat % self.bn
                        sShift[m_loc, m_loc + self.bn - n_loc] = sDS[m_loc, n_loc, cur_stage]
                else:
                    for idx in cutlass.range_constexpr(elems_per_thr):
                        flat = tidx + idx * self.num_threads
                        m_loc = flat // self.bn
                        n_loc = flat % self.bn
                        q_idx = q_start + m_loc
                        k_idx = start_n + n_loc
                        val = sDS[m_loc, n_loc, cur_stage]
                        fk_m = sFK[m_loc]
                        is_valid = (k_idx <= q_idx) and (k_idx >= fk_m) and (k_idx < S) and (q_idx < S)
                        masked_val = val if is_valid else self.dtype(0.0)
                        sDS[m_loc, n_loc, cur_stage] = masked_val
                        sShift[m_loc, m_loc + self.bn - n_loc] = masked_val

                cute.arch.barrier()

                k_blocks_dq = self.bn // 16
                tCsDS_stage = tCsDS_cp[None, None, None, cur_stage]
                tCsK_stage = tCsK_cp[None, None, None, cur_stage]
                for kb in cutlass.range_constexpr(k_blocks_dq):
                    cute.copy(smem_tiled_copy_ds, tCsDS_stage[None, None, kb], tCrDS_cp[None, None, 0])
                    cute.copy(smem_tiled_copy_k, tCsK_stage[None, None, kb], tCrK_cp[None, None, 0])
                    cute.gemm(tiled_mma_dq, acc_dq, tCrDS_1, tCrK_1, acc_dq)

                k_blocks_dr = self.slice_k // 16
                tCsP_stage = tCsP_cp[None, None, None, cur_stage]
                for kb in cutlass.range_constexpr(k_blocks_dr):
                    cute.copy(smem_tiled_copy_shift, tCsShift_cp[None, None, kb], tCrShift_cp[None, None, 0])
                    cute.copy(smem_tiled_copy_p, tCsP_stage[None, None, kb], tCrP_cp[None, None, 0])
                    cute.gemm(tiled_mma_dr, acc_dr, tCrShift_1, tCrP_1, acc_dr)

                cute.arch.barrier()

            if self.num_stages > 1:
                cute.arch.cp_async_wait_group(0)

            gDQ_tile = cute.local_tile(mDQ[b, h, None, None], (self.bm, self.head_dim), (pid_m, 0))
            tCgDQ = thr_mma_dq.partition_C(gDQ_tile)
            cDQ_tile = cute.local_tile(cute.make_identity_tensor((S, self.head_dim)), (self.bm, self.head_dim), (pid_m, 0))
            tCcDQ = thr_mma_dq.partition_C(cDQ_tile)
            for i in cutlass.range_constexpr(cute.size(acc_dq)):
                if tCcDQ[i][0] < S:
                    tCgDQ[i] = (acc_dq[i] * SM_SCALE).to(self.dtype)

            gDR_tile = cute.local_tile(mDR[b, None, h, None], (self.bm, self.d_rel), (pid_m, 0))
            tCgDR = thr_mma_dr.partition_C(gDR_tile)
            cDR_tile = cute.local_tile(cute.make_identity_tensor((S, self.d_rel)), (self.bm, self.d_rel), (pid_m, 0))
            tCcDR = thr_mma_dr.partition_C(cDR_tile)
            for i in cutlass.range_constexpr(cute.size(acc_dr)):
                if tCcDR[i][0] < S:
                    tCgDR[i] = acc_dr[i].to(self.dtype)

    _KERNEL_CLASS = Sm120CuteBwdDqFromDsDr
    return _KERNEL_CLASS


def _torch_to_cutlass_dtype(dtype: torch.dtype):
    import cutlass  # noqa: PLC0415

    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    raise ValueError(f"Unsupported dtype for Sm120CuteBwdDqFromDsDr: {dtype}")


def compile_sm120_cute_dq_dr(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    num_heads: int,
    gqa_groups: int,
    extra_options: str = "",
) -> Any:
    """Compile (or fetch cached) symbolic-shape TVM-FFI `Sm120CuteBwdDqFromDsDr` kernel (32x32, 1-stage)."""
    key = (dtype, head_dim, d_rel, num_heads, gqa_groups)
    if not extra_options and key in _dq_dr_compile_cache:
        return _dq_dr_compile_cache[key]

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120")

    def _compile() -> Any:
        import cutlass  # noqa: PLC0415
        import cutlass.cute as cute  # noqa: PLC0415

        kernel_cls = _get_kernel_class()
        cutlass_dt = _torch_to_cutlass_dtype(dtype)
        op = kernel_cls(
            dtype=cutlass_dt,
            num_heads=num_heads,
            gqa_groups=gqa_groups,
            head_dim=head_dim,
            d_rel=d_rel,
            bm=CUTE_DQ_DR_BM,
            bn=CUTE_DQ_DR_BN,
            num_stages=CUTE_DQ_DR_NUM_STAGES,
        )

        sym_b = cute.sym_int32()
        sym_s = cute.sym_int32()
        sym_e = cute.sym_int32(divisibility=CUTE_DQ_DR_BN)
        h_kv = num_heads // gqa_groups

        def _s32() -> Any:
            return cute.sym_int32(divisibility=8)

        mDS = cute.runtime.make_fake_tensor(
            cutlass_dt, (sym_b, num_heads, sym_s, sym_e), stride=(_s32(), _s32(), _s32(), 1), assumed_align=16
        )
        mK = cute.runtime.make_fake_tensor(
            cutlass_dt, (sym_b, h_kv, sym_s, head_dim), stride=(_s32(), _s32(), _s32(), 1), assumed_align=16
        )
        mP = cute.runtime.make_fake_tensor(
            cutlass_dt, (d_rel, sym_e), stride=(_s32(), 1), assumed_align=16
        )
        mDQ = cute.runtime.make_fake_tensor(
            cutlass_dt, (sym_b, num_heads, sym_s, head_dim), stride=(_s32(), _s32(), head_dim, 1), assumed_align=16
        )
        mDR = cute.runtime.make_fake_tensor(
            cutlass_dt, (sym_b, sym_s, num_heads, d_rel), stride=(_s32(), num_heads * d_rel, d_rel, 1), assumed_align=16
        )
        mFirstK = cute.runtime.make_fake_tensor(
            cutlass.Int32, (sym_b, sym_s), stride=(cute.sym_int32(), 1), assumed_align=4
        )

        opts = "--enable-tvm-ffi"
        if not torch.cuda.is_available() and "--gpu-arch" not in extra_options:
            opts = f"{opts} --gpu-arch sm_120"
        if extra_options:
            opts = f"{opts} {extra_options}"

        return cute.compile(
            op,
            mDS,
            mK,
            mP,
            mDQ,
            mDR,
            mFirstK,
            cutlass.Int32(1024),
            cutlass.Int32(1024),
            cutlass.Float32(0.088388),
            cutlass.Int32(32),
            cutlass.Int32(8 * num_heads),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=opts,
        )

    if extra_options:
        return _compile()
    ensure_fa4_kernel_cache_env()
    compiled = load_or_compile_cute_dsl(
        "sm120_cute_dq_dr",
        (str(dtype), head_dim, d_rel, num_heads, gqa_groups),
        [__file__],
        _compile,
    )
    _dq_dr_compile_cache[key] = compiled
    return compiled


def _aligned_128b(t: torch.Tensor) -> bool:
    return (
        t.stride(-1) == 1
        and (t.data_ptr() & 15) == 0
        and all((t.stride(i) & 7) == 0 for i in range(t.dim() - 1))
    )


def _fits_int32_span(t: torch.Tensor) -> bool:
    span = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride(), strict=True) if size > 0)
    return span < (1 << 31)


def _should_use_ws_dq_dr(
    batch_size: int, seq_len: int, head_dim: int, d_rel: int, extent: int, mode: str
) -> bool:
    return (
        (mode != "auto" or batch_size * seq_len >= _WS_DQ_DR_AUTO_MIN_TOKENS)
        and seq_len >= _WS_DQ_DR_TILE_M
        and head_dim == 128
        and d_rel == 16
        and extent >= _WS_DQ_DR_TILE_N
        and (extent & (extent - 1)) == 0
    )


def can_use_sm120_cute_dq_dr(
    ds: torch.Tensor,
    key: torch.Tensor,
    proj: torch.Tensor,
    grad_q: torch.Tensor,
    grad_r: torch.Tensor,
    first_k: torch.Tensor,
) -> bool:
    """Return True iff fused SM120 CuTe-DSL ``bwd_dq_from_ds + dR`` should execute."""
    mode = cute_dq_dr_mode()
    if mode == "off":
        return False
    if torch.compiler.is_compiling():
        return False
    if not ds.is_cuda or not is_sm120_gpu(ds.device):
        return False
    if not _check_cute_deps():
        return False
    if ds.dtype not in _SUPPORTED_DTYPES:
        return False
    if (
        key.dtype != ds.dtype
        or proj.dtype != ds.dtype
        or grad_q.dtype != ds.dtype
        or grad_r.dtype != ds.dtype
        or first_k.dtype != torch.int32
    ):
        return False
    B, H, S, E_ds = ds.shape
    H_KV = key.shape[1]
    D = key.shape[3]
    D_REL, E = proj.shape
    if B <= 0 or H <= 0 or H_KV <= 0 or S <= 0 or H % H_KV != 0:
        return False
    if (S % CUTE_DQ_DR_BM) != 0 or (S % CUTE_DQ_DR_BN) != 0:
        return False
    if mode == "auto" and (B * S) < _CUTE_DQ_DR_AUTO_MIN_TOKENS:
        return False
    if D not in _SUPPORTED_HEAD_DIMS or D_REL not in _SUPPORTED_D_RELS:
        return False
    if E < CUTE_DQ_DR_BN or (E & (E - 1)) != 0:
        return False
    if E_ds < CUTE_DQ_DR_BN or (E_ds & (E_ds - 1)) != 0 or E_ds > E:
        return False
    use_ws = _should_use_ws_dq_dr(B, S, D, D_REL, E, mode)
    if not use_ws and E_ds != E:
        return False
    if key.shape != (B, H_KV, S, D) or proj.shape != (D_REL, E):
        return False
    if grad_q.shape != (B, H, S, D) or grad_r.shape != (B, S, H, D_REL) or first_k.shape != (B, S):
        return False
    if not (
        _aligned_128b(ds)
        and _aligned_128b(key)
        and _aligned_128b(proj)
        and _aligned_128b(grad_q)
        and _aligned_128b(grad_r)
        and grad_q.stride(2) == D
        and grad_r.stride(1) == H * D_REL
        and grad_r.stride(2) == D_REL
        and first_k.stride(-1) == 1
        and _fits_int32_span(ds)
        and _fits_int32_span(key)
        and _fits_int32_span(proj)
        and _fits_int32_span(grad_q)
        and _fits_int32_span(grad_r)
        and _fits_int32_span(first_k)
    ):
        return False
    if torch.cuda.is_current_stream_capturing():
        if _should_use_ws_dq_dr(B, S, D, D_REL, E, mode):
            if (ds.dtype, D, D_REL, H // H_KV) not in _ws_dq_dr_compile_cache:
                return False
        elif (ds.dtype, D, D_REL, H, H // H_KV) not in _dq_dr_compile_cache:
            return False
    return True


def _get_ws_dq_dr_kernel_class() -> type:
    """Lazily define `Sm120WSBwdDqFromDsDr` (12-warp TMA + 2-WG (4,1,1) ping-pong 128x64)."""
    global _WS_DQ_DR_KERNEL_CLASS
    if _WS_DQ_DR_KERNEL_CLASS is not None:
        return _WS_DQ_DR_KERNEL_CLASS

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")
    ensure_fa4_kernel_cache_env()
    import math  # noqa: PLC0415

    import cuda.bindings.driver as cuda  # noqa: PLC0415
    import cutlass  # noqa: PLC0415
    import cutlass.cute as cute  # noqa: PLC0415
    from cutlass import Float32, Int32  # noqa: PLC0415
    from cutlass.cute.nvgpu import cpasync, warp  # noqa: PLC0415
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait  # noqa: PLC0415
    from cutlass.utils import LayoutEnum  # noqa: PLC0415
    from flash_attn.cute import ampere_helpers as sm80_utils  # noqa: PLC0415
    from flash_attn.cute import pipeline as pipeline_custom  # noqa: PLC0415
    from flash_attn.cute import utils  # noqa: PLC0415
    from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned  # noqa: PLC0415
    from quack import copy_utils, layout_utils, sm90_utils  # noqa: PLC0415

    _WS_BARRIER_EPI = 1
    _WS_BARRIER_SCHED_WG0 = 2

    class Sm120WSBwdDqFromDsDr:
        """SM120 12-warp TMA + 2-WG (4,1,1) ping-pong fused ring ``bwd_dq_from_ds + dR`` (128x64)."""

        arch = 120

        def __init__(
            self,
            dtype: type[cutlass.Numeric] = cutlass.BFloat16,
            head_dim: int = 128,
            d_rel: int = 16,
            qhead_per_kvhead: int = 3,
            tile_m: int = _WS_DQ_DR_TILE_M,
            tile_n: int = _WS_DQ_DR_TILE_N,
            num_stages: int = 2,
            num_stages_p: int = 1,
        ) -> None:
            self.dtype = dtype
            self.head_dim = head_dim
            self.tile_hdim = int(math.ceil(head_dim / 16) * 16)
            self.d_rel = d_rel
            self.qhead_per_kvhead = qhead_per_kvhead
            self.tile_m = tile_m
            self.tile_n = tile_n
            self.num_stages = num_stages
            self.num_stages_p = num_stages_p

            self.num_mma_warps = 8
            self.num_mma_threads = 256
            self.num_threads_per_wg = 128
            self.tma_warp_id = 8
            self.num_threads = 384
            self.num_regs_load = 40
            self.num_regs_mma = 224
            self.buffer_align_bytes = 1024

        def _setup_attributes(self):
            self.sDS_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_n), stage=self.num_stages
            )
            self.sK_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_hdim), stage=self.num_stages
            )
            self.sP_chunk_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.d_rel, 32), stage=None
            )
            self.sP_chunks_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.d_rel, 32), stage=6 * self.num_stages_p
            )
            self.sScratch_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (16, 32), stage=3 * self.num_mma_warps
            )
            self.sdQ_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_hdim), stage=None
            )
            self.sdR_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.d_rel), stage=None
            )

        def _get_tiled_mma(self):
            mma_op = warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16))
            tiled_mma_dq = cute.make_tiled_mma(
                mma_op, (self.num_mma_warps, 1, 1), permutation_mnk=(self.num_mma_warps * 16, 16, 16)
            )
            tiled_mma_dr = cute.make_tiled_mma(mma_op, (1, 1, 1), permutation_mnk=(16, 16, 16))
            return tiled_mma_dq, tiled_mma_dr

        def _get_shared_storage_cls(self):
            cosize_sDS = cute.cosize(self.sDS_layout)
            cosize_sK_or_dQ = max(cute.cosize(self.sK_layout), cute.cosize(self.sdQ_layout))
            cosize_sScr_or_dR = max(cute.cosize(self.sScratch_layout), cute.cosize(self.sdR_layout))
            sDS_struct = cute.struct.Align[cute.struct.MemRange[self.dtype, cosize_sDS], self.buffer_align_bytes]
            sK_struct = cute.struct.Align[cute.struct.MemRange[self.dtype, cosize_sK_or_dQ], self.buffer_align_bytes]
            sP_chunks_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sP_chunks_layout)], self.buffer_align_bytes
            ]
            sScr_struct = cute.struct.Align[cute.struct.MemRange[self.dtype, cosize_sScr_or_dR], self.buffer_align_bytes]
            mbar_ds_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_k_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_p_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages_p * 2]

            @cute.struct
            class SharedStorage:
                mbar_ptr_DS: mbar_ds_struct
                mbar_ptr_K: mbar_k_struct
                mbar_ptr_P: mbar_p_struct
                sDS: sDS_struct
                sK: sK_struct
                sP_chunks: sP_chunks_struct
                sScratch: sScr_struct

            return SharedStorage

        @cute.jit
        def __call__(
            self,
            mDS: cute.Tensor,
            mK: cute.Tensor,
            mP: cute.Tensor,
            mdQ: cute.Tensor,
            mdR: cute.Tensor,
            mFirstK: cute.Tensor,
            softmax_scale: Float32,
            stream: cuda.CUstream = None,
        ):
            self._setup_attributes()
            SharedStorage = self._get_shared_storage_cls()
            tiled_mma_dq, tiled_mma_dr = self._get_tiled_mma()

            mDS, mK, mP, mdQ, mdR = [assume_tensor_aligned(t) for t in (mDS, mK, mP, mdQ, mdR)]

            mDS_t = cute.make_tensor(mDS.iterator, cute.select(mDS.layout, mode=[2, 3, 1, 0]))
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mdQ_t = cute.make_tensor(mdQ.iterator, cute.select(mdQ.layout, mode=[2, 3, 1, 0]))
            mdR_t = cute.make_tensor(mdR.iterator, cute.select(mdR.layout, mode=[1, 3, 2, 0]))

            tma_op_g2s = cpasync.CopyBulkTensorTileG2SOp()
            tma_op_s2g = cpasync.CopyBulkTensorTileS2GOp()

            tma_atom_DS, tma_tensor_DS = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mDS_t, cute.select(self.sDS_layout, mode=[0, 1]), (self.tile_m, self.tile_n), 1
            )
            tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mK_t, cute.select(self.sK_layout, mode=[0, 1]), (self.tile_n, self.tile_hdim), 1
            )
            tma_atom_P, tma_tensor_P = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mP, self.sP_chunk_layout, (self.d_rel, 32), 1
            )
            tma_atom_dQ, tma_tensor_dQ = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mdQ_t, self.sdQ_layout, (self.tile_m, self.tile_hdim), 1
            )
            tma_atom_dR, tma_tensor_dR = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mdR_t, self.sdR_layout, (self.tile_m, self.d_rel), 1
            )

            self.tma_bytes_DS = cute.size_in_bytes(self.dtype, cute.select(self.sDS_layout, mode=[0, 1]))
            self.tma_bytes_K = cute.size_in_bytes(self.dtype, cute.select(self.sK_layout, mode=[0, 1]))
            self.tma_bytes_P = 6 * cute.size_in_bytes(self.dtype, self.sP_chunk_layout)

            seq_len = cute.size(mDS_t.shape[0])
            ds_extent = cute.size(mDS_t.shape[1])
            extent = cute.size(mP.shape[1])
            num_heads = cute.size(mDS_t.shape[2])
            batch_size = cute.size(mDS_t.shape[3])
            num_m_blocks = cute.ceil_div(seq_len, self.tile_m)
            grid_dim = (num_m_blocks, num_heads, batch_size)

            self.kernel(
                tma_tensor_DS,
                tma_tensor_K,
                tma_tensor_P,
                tma_tensor_dQ,
                tma_tensor_dR,
                mFirstK,
                tma_atom_DS,
                tma_atom_K,
                tma_atom_P,
                tma_atom_dQ,
                tma_atom_dR,
                Float32(softmax_scale),
                Int32(seq_len),
                Int32(extent),
                Int32(ds_extent),
                self.sDS_layout,
                self.sK_layout,
                self.sP_chunks_layout,
                self.sScratch_layout,
                self.sdQ_layout,
                self.sdR_layout,
                tiled_mma_dq,
                tiled_mma_dr,
                SharedStorage,
            ).launch(grid=grid_dim, block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)

        @cute.kernel
        def kernel(
            self,
            mDS: cute.Tensor,
            mK: cute.Tensor,
            mP: cute.Tensor,
            mdQ: cute.Tensor,
            mdR: cute.Tensor,
            mFirstK: cute.Tensor,
            tma_atom_DS: cute.CopyAtom,
            tma_atom_K: cute.CopyAtom,
            tma_atom_P: cute.CopyAtom,
            tma_atom_dQ: cute.CopyAtom,
            tma_atom_dR: cute.CopyAtom,
            softmax_scale: Float32,
            seq_len: Int32,
            extent: Int32,
            ds_extent: Int32,
            sDS_layout: cute.ComposedLayout,
            sK_layout: cute.ComposedLayout,
            sP_chunks_layout: cute.ComposedLayout,
            sScratch_layout: cute.ComposedLayout,
            sdQ_layout: cute.ComposedLayout,
            sdR_layout: cute.ComposedLayout,
            tiled_mma_dq: cute.TiledMma,
            tiled_mma_dr: cute.TiledMma,
            SharedStorage: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx, head_idx, batch_idx = cute.arch.block_idx()
            gdx, _, _ = cute.arch.grid_dim()
            m_block = (gdx - 1) - bidx
            kv_head_idx = head_idx // self.qhead_per_kvhead

            if warp_idx == self.tma_warp_id:
                for tma_atom in (tma_atom_DS, tma_atom_K, tma_atom_P, tma_atom_dQ, tma_atom_dR):
                    cpasync.prefetch_descriptor(tma_atom)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tma_group = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
            mma_group = cutlass.pipeline.CooperativeGroup(
                cutlass.pipeline.Agent.Thread, self.num_mma_warps
            )
            pipeline_ds = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_DS.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_DS,
                defer_sync=True,
            )
            pipeline_k = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_K.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_K,
                defer_sync=True,
            )
            pipeline_p = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_P.data_ptr(),
                num_stages=self.num_stages_p,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_P,
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            sDS = storage.sDS.get_tensor(sDS_layout.outer, swizzle=sDS_layout.inner)
            sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
            sKt = layout_utils.transpose_view(sK)
            sdQ = storage.sK.get_tensor(sdQ_layout.outer, swizzle=sdQ_layout.inner)
            sP_chunks = storage.sP_chunks.get_tensor(
                sP_chunks_layout.outer, swizzle=sP_chunks_layout.inner
            )
            sScratch = storage.sScratch.get_tensor(
                sScratch_layout.outer, swizzle=sScratch_layout.inner
            )
            sdR = storage.sScratch.get_tensor(sdR_layout.outer, swizzle=sdR_layout.inner)

            q_start = m_block * self.tile_m
            lo_k = Int32(mFirstK[batch_idx, q_start])
            q_last = cutlass.min(q_start + self.tile_m - 1, seq_len - 1)
            hi_fk = Int32(mFirstK[batch_idx, q_last])
            n_block_min = lo_k // self.tile_n
            k_end = cutlass.min(q_start + self.tile_m, seq_len)
            n_block_max = cute.ceil_div(k_end, self.tile_n)
            n_tiles = cutlass.max(n_block_max - n_block_min, Int32(0))
            ds_extent_blocks = ds_extent // self.tile_n

            pipeline_init_wait(cluster_shape_mn=(1, 1))

            if warp_idx >= self.num_mma_warps:
                cute.arch.setmaxregister_decrease(self.num_regs_load)
                if warp_idx == self.tma_warp_id and n_tiles > 0:
                    mDS_cur = mDS[None, None, head_idx, batch_idx]
                    mK_cur = mK[None, None, kv_head_idx, batch_idx]
                    gDS = cute.local_tile(mDS_cur, (self.tile_m, self.tile_n), (m_block, None))
                    gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (None, 0))
                    gP_all = cute.local_tile(mP, (self.d_rel, 32), (0, None))
                    load_DS, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_DS, 0, cute.make_layout(1), gDS, sDS
                    )
                    load_K, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_K, 0, cute.make_layout(1), gK, sK
                    )
                    load_P, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_P, 0, cute.make_layout(1), gP_all, sP_chunks
                    )
                    max_p_chk = (extent // 32) - 1

                    ds_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    k_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    p_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages_p
                    )

                    for n_it in cutlass.range(n_tiles, unroll=1):
                        nb = n_block_min + n_it
                        slot_b = nb & (ds_extent_blocks - 1)
                        pipeline_ds.producer_acquire(ds_prod_state)
                        load_DS(
                            src_idx=slot_b,
                            dst_idx=ds_prod_state.index,
                            tma_bar_ptr=pipeline_ds.sync_object_full.get_barrier(ds_prod_state.index),
                        )
                        ds_prod_state.advance()

                        pipeline_k.producer_acquire(k_prod_state)
                        load_K(
                            src_idx=nb,
                            dst_idx=k_prod_state.index,
                            tma_bar_ptr=pipeline_k.sync_object_full.get_barrier(k_prod_state.index),
                        )
                        k_prod_state.advance()

                        pipeline_p.producer_acquire(p_prod_state)
                        p_bar_i = pipeline_p.sync_object_full.get_barrier(p_prod_state.index)
                        p_chk_base_i = (m_block * 2 - nb - 1) * 2
                        dst_base_i = p_prod_state.index * 6
                        for ci in cutlass.range_constexpr(6):
                            safe_pc_i = cutlass.max(
                                Int32(0), cutlass.min(p_chk_base_i + ci, max_p_chk)
                            )
                            load_P(src_idx=safe_pc_i, dst_idx=dst_base_i + ci, tma_bar_ptr=p_bar_i)
                        p_prod_state.advance()
            else:
                cute.arch.setmaxregister_increase(self.num_regs_mma)
                tidx, _, _ = cute.arch.thread_idx()
                wg_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_wg)
                lane_id = tidx % 32

                thr_mma_dq = tiled_mma_dq.get_slice(tidx)
                thr_mma_dr = tiled_mma_dr.get_slice(lane_id)

                tOrdS_dq = thr_mma_dq.make_fragment_A(thr_mma_dq.partition_A(sDS[None, None, 0]))
                tOrKt_dq = thr_mma_dq.make_fragment_B(thr_mma_dq.partition_B(sKt[None, None, 0]))
                acc_dQ = cute.make_rmem_tensor(
                    thr_mma_dq.partition_shape_C((self.tile_m, self.tile_hdim)), Float32
                )
                acc_dQ.fill(0.0)

                sScr_0 = sScratch[None, None, 0]
                sP_0 = sP_chunks[None, None, 0]
                tOrSh_dr = thr_mma_dr.make_fragment_A(thr_mma_dr.partition_A(sScr_0))
                tOrP_dr = thr_mma_dr.make_fragment_B(thr_mma_dr.partition_B(sP_0))
                acc_dR = cute.make_rmem_tensor(
                    thr_mma_dr.partition_shape_C((16, self.d_rel)), Float32
                )
                acc_dR.fill(0.0)

                smem_atom_Kmajor = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
                )
                smem_atom_Mmajor = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
                )
                smem_atom_R = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), self.dtype
                )
                smem_store_C = cute.make_copy_atom(
                    warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
                )

                smem_thr_dS_dq = utils.make_tiled_copy_A(smem_atom_Kmajor, tiled_mma_dq).get_slice(tidx)
                smem_thr_Kt_dq = utils.make_tiled_copy_B(smem_atom_Mmajor, tiled_mma_dq).get_slice(tidx)
                smem_thr_sh_dr = utils.make_tiled_copy_A(smem_atom_Kmajor, tiled_mma_dr).get_slice(lane_id)
                smem_thr_P_dr = utils.make_tiled_copy_B(smem_atom_R, tiled_mma_dr).get_slice(lane_id)

                tSsdS_dq = smem_thr_dS_dq.partition_S(sDS)
                tSsKt_dq = smem_thr_Kt_dq.partition_S(sKt)

                r_half = (lane_id // 16) * 8
                row_fk_w = cute.make_rmem_tensor(8, Int32)
                for r in cutlass.range_constexpr(8):
                    qr = q_start + warp_idx * 16 + r_half + r
                    row_fk_w[r] = Int32(mFirstK[batch_idx, qr]) if qr < seq_len else seq_len

                if n_tiles > 0 and wg_idx == 1:
                    cute.arch.barrier_arrive(
                        barrier_id=_WS_BARRIER_SCHED_WG0, number_of_threads=self.num_mma_threads
                    )

                ds_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )
                k_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )
                p_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages_p
                )

                atom_s128 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=128
                )
                zero_vec = cute.make_rmem_tensor((8,), self.dtype)
                zero_vec.fill(self.dtype(0.0))

                warp_d_bias = (warp_idx % 2) * 16 + 64
                scr_base = warp_idx * 3
                p_warp_off = warp_idx // 2
                q_warp_base = warp_idx * 16
                c_pair = (lane_id % 16) * 4

                for n_it in cutlass.range(n_tiles, unroll=1):
                    nb = n_block_min + n_it
                    k_start = nb * self.tile_n

                    pipeline_ds.consumer_wait(ds_cons_state)
                    ds_st = ds_cons_state.index

                    is_interior = (
                        (k_start + self.tile_n - 1 <= q_start)
                        and (k_start >= hi_fk)
                        and (k_start + self.tile_n <= seq_len)
                        and (q_start + self.tile_m <= seq_len)
                    )

                    for ci in cutlass.range_constexpr(3):
                        sScr_c8 = cute.logical_divide(sScratch[None, None, scr_base + ci], (None, 8))
                        for zi in cutlass.range_constexpr(2):
                            fz = lane_id + zi * 32
                            cute.copy(atom_s128, zero_vec, sScr_c8[fz // 4, (None, fz % 4)])
                    cute.arch.sync_warp()

                    if is_interior:
                        for r_i in cutlass.range_constexpr(8):
                            r_in_w = r_half + r_i
                            q_row = q_warp_base + r_in_w
                            for c_i in cutlass.range_constexpr(4):
                                k_loc = c_pair + c_i
                                d_off = r_in_w + warp_d_bias - k_loc
                                sScratch[r_in_w, d_off & 31, scr_base + (d_off >> 5)] = sDS[
                                    q_row, k_loc, ds_st
                                ]
                    else:
                        for r_i in cutlass.range_constexpr(8):
                            r_in_w = r_half + r_i
                            q_row = q_warp_base + r_in_w
                            qr = q_start + q_row
                            fk_q = row_fk_w[r_i]
                            for c_i in cutlass.range_constexpr(4):
                                k_loc = c_pair + c_i
                                kc = k_start + k_loc
                                ok = (kc <= qr) and (kc >= fk_q) and (kc < seq_len) and (qr < seq_len)
                                val = sDS[q_row, k_loc, ds_st] if ok else self.dtype(0.0)
                                sDS[q_row, k_loc, ds_st] = val
                                d_off = r_in_w + warp_d_bias - k_loc
                                sScratch[r_in_w, d_off & 31, scr_base + (d_off >> 5)] = val
                    cute.arch.sync_warp()

                    cute.arch.barrier(
                        barrier_id=_WS_BARRIER_SCHED_WG0 + wg_idx,
                        number_of_threads=self.num_mma_threads,
                    )
                    pipeline_k.consumer_wait(k_cons_state)
                    sm80_utils.gemm(
                        tiled_mma_dq,
                        acc_dQ,
                        tOrdS_dq,
                        tOrKt_dq,
                        tSsdS_dq[None, None, None, ds_st],
                        tSsKt_dq[None, None, None, k_cons_state.index],
                        smem_thr_dS_dq,
                        smem_thr_Kt_dq,
                    )
                    cute.arch.sync_warp()
                    pipeline_ds.consumer_release(ds_cons_state)
                    ds_cons_state.advance()
                    pipeline_k.consumer_release(k_cons_state)
                    k_cons_state.advance()

                    cute.arch.barrier_arrive(
                        barrier_id=_WS_BARRIER_SCHED_WG0 + (1 - wg_idx),
                        number_of_threads=self.num_mma_threads,
                    )

                    pipeline_p.consumer_wait(p_cons_state)
                    p_st_base = p_cons_state.index * 6
                    c0 = p_st_base + p_warp_off
                    for ci in cutlass.range_constexpr(3):
                        sm80_utils.gemm(
                            tiled_mma_dr,
                            acc_dR,
                            tOrSh_dr,
                            tOrP_dr,
                            smem_thr_sh_dr.partition_S(sScratch[None, None, scr_base + ci]),
                            smem_thr_P_dr.partition_S(sP_chunks[None, None, c0 + ci]),
                            smem_thr_sh_dr,
                            smem_thr_P_dr,
                        )
                    cute.arch.sync_warp()
                    pipeline_p.consumer_release(p_cons_state)
                    p_cons_state.advance()

                acc_dQ.store(acc_dQ.load() * softmax_scale)
                rdQ = cute.make_rmem_tensor_like(acc_dQ, self.dtype)
                rdR = cute.make_rmem_tensor_like(acc_dR, self.dtype)
                utils.cvt_f16(acc_dQ, rdQ)
                utils.cvt_f16(acc_dR, rdR)

                cute.arch.barrier(barrier_id=_WS_BARRIER_EPI, number_of_threads=self.num_mma_threads)
                smem_thr_st_dq = cute.make_tiled_copy_C(smem_store_C, tiled_mma_dq).get_slice(tidx)
                smem_store_dr = cute.make_copy_atom(
                    warp.StMatrix8x8x16bOp(transpose=False, num_matrices=2), self.dtype
                )
                smem_thr_st_dr = cute.make_tiled_copy_C(smem_store_dr, tiled_mma_dr).get_slice(lane_id)
                sdR_warp = cute.local_tile(sdR, (16, self.d_rel), (warp_idx, 0))
                cute.copy(smem_store_C, smem_thr_st_dq.retile(rdQ), smem_thr_st_dq.partition_D(sdQ))
                cute.copy(
                    smem_store_dr, smem_thr_st_dr.retile(rdR), smem_thr_st_dr.partition_D(sdR_warp)
                )
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=_WS_BARRIER_EPI, number_of_threads=self.num_mma_threads)

                if warp_idx == 0:
                    mdQ_cur = mdQ[None, None, head_idx, batch_idx]
                    mdR_cur = mdR[None, None, head_idx, batch_idx]
                    gdQ = cute.local_tile(mdQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                    gdR = cute.local_tile(mdR_cur, (self.tile_m, self.d_rel), (m_block, 0))
                    store_dQ, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_dQ, 0, cute.make_layout(1), sdQ, gdQ, single_stage=True
                    )
                    store_dR, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_dR, 0, cute.make_layout(1), sdR, gdR, single_stage=True
                    )
                    store_dQ()
                    store_dR()
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

    _WS_DQ_DR_KERNEL_CLASS = Sm120WSBwdDqFromDsDr
    return _WS_DQ_DR_KERNEL_CLASS


def compile_sm120_ws_dq_dr(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    extra_options: str = "",
) -> Any:
    """Compile (or fetch cached) symbolic-shape TVM-FFI `Sm120WSBwdDqFromDsDr` (128x64 TMA) kernel."""
    key = (dtype, head_dim, d_rel, gqa_groups)
    if not extra_options and key in _ws_dq_dr_compile_cache:
        return _ws_dq_dr_compile_cache[key]

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")

    def _compile() -> Any:
        import math  # noqa: PLC0415

        import cutlass  # noqa: PLC0415
        import cutlass.cute as cute  # noqa: PLC0415
        from cutlass import Float32  # noqa: PLC0415
        from quack.compile_utils import make_fake_stream  # noqa: PLC0415

        kernel_cls = _get_ws_dq_dr_kernel_class()
        cutlass_dt = _torch_to_cutlass_dtype(dtype)
        op = kernel_cls(
            dtype=cutlass_dt,
            head_dim=head_dim,
            d_rel=d_rel,
            qhead_per_kvhead=gqa_groups,
        )

        sym_b = cute.sym_int32()
        sym_h = cute.sym_int32()
        sym_hkv = cute.sym_int32()
        sym_s = cute.sym_int32()
        sym_e = cute.sym_int32(divisibility=_WS_DQ_DR_TILE_N)
        sym_ds_e = cute.sym_int32(divisibility=_WS_DQ_DR_TILE_N)

        def _s32() -> Any:
            return cute.sym_int32(divisibility=8)

        mDS = cute.runtime.make_fake_tensor(
            cutlass_dt, (sym_b, sym_h, sym_s, sym_ds_e), stride=(_s32(), _s32(), _s32(), 1), assumed_align=16
        )
        mK = cute.runtime.make_fake_tensor(
            cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), stride=(_s32(), _s32(), _s32(), 1), assumed_align=16
        )
        mP = cute.runtime.make_fake_tensor(
            cutlass_dt, (d_rel, sym_e), stride=(sym_e, 1), assumed_align=16
        )
        mDQ = cute.runtime.make_fake_tensor(
            cutlass_dt, (sym_b, sym_h, sym_s, head_dim), stride=(_s32(), _s32(), head_dim, 1), assumed_align=16
        )
        mDR = cute.runtime.make_fake_tensor(
            cutlass_dt, (sym_b, sym_s, sym_h, d_rel), stride=(_s32(), _s32(), d_rel, 1), assumed_align=16
        )
        mFirstK = cute.runtime.make_fake_tensor(
            cutlass.Int32, (sym_b, sym_s), stride=(cute.sym_int32(), 1), assumed_align=4
        )

        opts = "--enable-tvm-ffi"
        if not torch.cuda.is_available() and "--gpu-arch" not in extra_options:
            opts = f"{opts} --gpu-arch sm_120a"
        if extra_options:
            opts = f"{opts} {extra_options}"

        return cute.compile(
            op,
            mDS,
            mK,
            mP,
            mDQ,
            mDR,
            mFirstK,
            Float32(1.0 / math.sqrt(head_dim)),
            make_fake_stream(),
            options=opts,
        )

    if extra_options:
        return _compile()
    ensure_fa4_kernel_cache_env()
    compiled = load_or_compile_cute_dsl(
        "sm120_ws_dq_dr",
        (str(dtype), head_dim, d_rel, gqa_groups),
        [__file__],
        _compile,
    )
    _ws_dq_dr_compile_cache[key] = compiled
    return compiled


def launch_sm120_cute_dq_dr(
    ds: torch.Tensor,
    key: torch.Tensor,
    proj: torch.Tensor,
    grad_q: torch.Tensor,
    grad_r: torch.Tensor,
    first_k: torch.Tensor,
    scaling: float,
) -> None:
    """Launch compiled SM120 CuTe-DSL fused ``bwd_dq_from_ds + dR`` kernel."""
    B, H, S, _ = ds.shape
    H_KV = key.shape[1]
    D = key.shape[3]
    D_REL, E = proj.shape
    if _should_use_ws_dq_dr(B, S, D, D_REL, E, cute_dq_dr_mode()):
        compiled = compile_sm120_ws_dq_dr(
            dtype=ds.dtype,
            head_dim=D,
            d_rel=D_REL,
            gqa_groups=H // H_KV,
        )
        compiled(ds, key, proj, grad_q, grad_r, first_k, float(scaling))
        return
    compiled = compile_sm120_cute_dq_dr(
        dtype=ds.dtype,
        head_dim=D,
        d_rel=D_REL,
        num_heads=H,
        gqa_groups=H // H_KV,
    )
    grid_x = (S + CUTE_DQ_DR_BM - 1) // CUTE_DQ_DR_BM
    compiled(ds, key, proj, grad_q, grad_r, first_k, int(S), int(E), float(scaling), int(grid_x), int(B * H))


def warm_sm120_cute_dq_dr(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    num_heads: int,
    gqa_groups: int,
    device: torch.device,
) -> None:
    """Pre-compile symbolic SM120 CuTe-DSL fused ``bwd_dq_from_ds + dR`` kernels."""
    if cute_dq_dr_mode() == "off" or dtype not in _SUPPORTED_DTYPES:
        return
    if head_dim not in _SUPPORTED_HEAD_DIMS or d_rel not in _SUPPORTED_D_RELS:
        return
    if num_heads <= 0 or gqa_groups <= 0 or num_heads % gqa_groups != 0:
        return
    if not is_sm120_gpu(device) or not _check_cute_deps():
        return
    compile_sm120_ws_dq_dr(
        dtype=dtype,
        head_dim=head_dim,
        d_rel=d_rel,
        gqa_groups=gqa_groups,
    )
    compile_sm120_cute_dq_dr(
        dtype=dtype,
        head_dim=head_dim,
        d_rel=d_rel,
        num_heads=num_heads,
        gqa_groups=gqa_groups,
    )


def warpspec_dqdr_mode() -> str:
    """Return normalized mode for ``HALO_INKLING2_WARPSPEC_DQDR`` (``auto``/``on``/``off``)."""
    raw = (env_str("HALO_INKLING2_WARPSPEC_DQDR", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("1", "true", "on", "yes"):
        return "on"
    return "auto"


_warpspec_dqdr_mode = warpspec_dqdr_mode


def _check_warpspec_dqdr_deps() -> bool:
    global _WARPSPEC_DQDR_DEPS_AVAILABLE
    if _WARPSPEC_DQDR_DEPS_AVAILABLE is not None:
        return _WARPSPEC_DQDR_DEPS_AVAILABLE
    try:
        if not torch.cuda.is_available():
            os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")
        ensure_fa4_kernel_cache_env()
        import cuda.bindings.driver  # noqa: F401, PLC0415
        import cutlass  # noqa: F401, PLC0415
        import cutlass.cute  # noqa: F401, PLC0415
        from flash_attn.cute import ampere_helpers, pipeline, utils  # noqa: F401, PLC0415
        from quack import compile_utils, copy_utils, layout_utils, sm90_utils  # noqa: F401, PLC0415

        _WARPSPEC_DQDR_DEPS_AVAILABLE = True
    except Exception:
        _WARPSPEC_DQDR_DEPS_AVAILABLE = False
    return _WARPSPEC_DQDR_DEPS_AVAILABLE


def _get_warpspec_dqdr_kernel_class() -> type:
    """Lazily define `Sm120WarpSpecFactoredBwdDqDr` (12-warp TMA + 2-WG ping-pong factored ``bwd_dq + dR``)."""
    global _WARPSPEC_DQDR_KERNEL_CLASS
    if _WARPSPEC_DQDR_KERNEL_CLASS is not None:
        return _WARPSPEC_DQDR_KERNEL_CLASS

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")
    ensure_fa4_kernel_cache_env()
    import math  # noqa: PLC0415
    from typing import Optional  # noqa: PLC0415

    import cuda.bindings.driver as cuda  # noqa: PLC0415
    import cutlass  # noqa: PLC0415
    import cutlass.cute as cute  # noqa: PLC0415
    from cutlass import Float32, Int32, const_expr  # noqa: PLC0415
    from cutlass.cute.nvgpu import cpasync, warp  # noqa: PLC0415
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait  # noqa: PLC0415
    from cutlass.utils import LayoutEnum  # noqa: PLC0415
    from flash_attn.cute import ampere_helpers as sm80_utils  # noqa: PLC0415
    from flash_attn.cute import pipeline as pipeline_custom  # noqa: PLC0415
    from flash_attn.cute import utils  # noqa: PLC0415
    from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned  # noqa: PLC0415
    from quack import copy_utils, layout_utils, sm90_utils  # noqa: PLC0415

    _LOG2E = 1.4426950408889634
    _BARRIER_SCHED_WG0 = 1
    _BARRIER_SCHED_WG1 = 2
    _BARRIER_WG0_LOCAL = 3
    _BARRIER_WG1_LOCAL = 4
    _BARRIER_EPI = 5

    class Sm120WarpSpecFactoredBwdDqDr:
        """SM120 12-warp TMA + 2-WG Split-M ping-pong factored ``bwd_dq + dR`` (full & sliding)."""

        arch = 120

        def __init__(
            self,
            dtype: type[cutlass.Numeric] = cutlass.BFloat16,
            head_dim: int = 128,
            d_rel: int = 16,
            qhead_per_kvhead: int = 3,
            tile_m: int = _WARPSPEC_DQDR_TILE_M,
            tile_n: int = _WARPSPEC_DQDR_TILE_N,
            num_stages: int = 2,
            has_valid_mask: bool = False,
            window_fits_extent: bool = False,
            interior_fast: bool = False,
        ) -> None:
            self.dtype = dtype
            self.head_dim = head_dim
            self.tile_hdim = int(math.ceil(head_dim / 16) * 16)
            self.d_rel = d_rel
            self.qhead_per_kvhead = qhead_per_kvhead
            self.tile_m = tile_m
            self.tile_n = tile_n
            self.num_stages = num_stages
            self.has_valid_mask = has_valid_mask
            self.window_fits_extent = window_fits_extent
            self.interior_fast = interior_fast

            self.num_mma_warps = 8
            self.num_mma_threads = 256
            self.num_threads_per_wg = 128
            self.tma_warp_id = 8
            self.num_threads = 384
            self.num_regs_load = 40
            self.num_regs_mma = 224
            self.buffer_align_bytes = 1024

        def _setup_attributes(self):
            self.sQ_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_hdim), stage=None
            )
            self.sK_2s_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_hdim), stage=self.num_stages
            )
            self.sV_2s_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_hdim), stage=self.num_stages
            )
            self.sR_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.d_rel), stage=None
            )
            self.sP_chunk_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.d_rel, 32), stage=None
            )
            self.sP_chunks_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.d_rel, 32), stage=4 * self.num_stages
            )
            self.sScratch_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (32, 128), stage=2
            )

        def _get_tiled_mma(self):
            mma_op = warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16))
            perm_n = cute.make_layout((8, 2, 2), stride=(1, 16, 8))
            tiled_mma_qk = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, perm_n, 16))
            tiled_mma_dq = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, perm_n, 16))
            tiled_mma_dr = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, 16, 16))
            return tiled_mma_qk, tiled_mma_dq, tiled_mma_dr

        def _get_shared_storage_cls(self):
            cosize_sK_or_QdO = max(cute.cosize(self.sK_2s_layout), 2 * cute.cosize(self.sQ_layout))
            sK_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cosize_sK_or_QdO], self.buffer_align_bytes
            ]
            sV_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sV_2s_layout)], self.buffer_align_bytes
            ]
            sR_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sR_layout)], self.buffer_align_bytes
            ]
            sP_chunks_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sP_chunks_layout)],
                self.buffer_align_bytes,
            ]
            sScratch_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sScratch_layout)],
                self.buffer_align_bytes,
            ]
            mbar_qdo_struct = cute.struct.MemRange[cutlass.Int64, 2]
            mbar_k_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_v_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_p_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]

            @cute.struct
            class SharedStorage:
                mbar_ptr_QdO: mbar_qdo_struct
                mbar_ptr_K: mbar_k_struct
                mbar_ptr_V: mbar_v_struct
                mbar_ptr_P: mbar_p_struct
                sK: sK_struct
                sV: sV_struct
                sR: sR_struct
                sP_chunks: sP_chunks_struct
                sScratch: sScratch_struct

            return SharedStorage

        @cute.jit
        def __call__(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mR: cute.Tensor,
            mP: cute.Tensor,
            mdO: cute.Tensor,
            mLSE: cute.Tensor,
            mDelta: cute.Tensor,
            mdQ: cute.Tensor,
            mdR: cute.Tensor,
            mFirstK: cute.Tensor,
            mValid: Optional[cute.Tensor],  # noqa: UP045 - CuTe DSL requires this spelling.
            softmax_scale: Float32,
            stream: cuda.CUstream = None,
        ):
            self._setup_attributes()
            SharedStorage = self._get_shared_storage_cls()
            tiled_mma_qk, tiled_mma_dq, tiled_mma_dr = self._get_tiled_mma()

            mQ, mK, mV, mR, mP, mdO, mdQ, mdR = [
                assume_tensor_aligned(t) for t in (mQ, mK, mV, mR, mP, mdO, mdQ, mdR)
            ]

            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mV_t = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[2, 3, 1, 0]))
            mR_t = cute.make_tensor(mR.iterator, cute.select(mR.layout, mode=[1, 3, 2, 0]))
            mdO_t = cute.make_tensor(mdO.iterator, cute.select(mdO.layout, mode=[1, 3, 2, 0]))
            mdQ_t = cute.make_tensor(mdQ.iterator, cute.select(mdQ.layout, mode=[2, 3, 1, 0]))
            mdR_t = cute.make_tensor(mdR.iterator, cute.select(mdR.layout, mode=[1, 3, 2, 0]))

            tma_op_g2s = cpasync.CopyBulkTensorTileG2SOp()
            tma_op_s2g = cpasync.CopyBulkTensorTileS2GOp()

            tma_atom_Q, tma_tensor_Q = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mQ_t, self.sQ_layout, (self.tile_m, self.tile_hdim), 1
            )
            tma_atom_dO, tma_tensor_dO = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mdO_t, self.sQ_layout, (self.tile_m, self.tile_hdim), 1
            )
            tma_atom_R, tma_tensor_R = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mR_t, self.sR_layout, (self.tile_m, self.d_rel), 1
            )
            tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mK_t, cute.select(self.sK_2s_layout, mode=[0, 1]), (self.tile_n, self.tile_hdim), 1
            )
            tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mV_t, cute.select(self.sV_2s_layout, mode=[0, 1]), (self.tile_n, self.tile_hdim), 1
            )
            tma_atom_P, tma_tensor_P = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mP, self.sP_chunk_layout, (self.d_rel, 32), 1
            )
            tma_atom_dQ, tma_tensor_dQ = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mdQ_t, self.sQ_layout, (self.tile_m, self.tile_hdim), 1
            )
            tma_atom_dR, tma_tensor_dR = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mdR_t, self.sR_layout, (self.tile_m, self.d_rel), 1
            )

            self.tma_bytes_QdO = (
                2 * cute.size_in_bytes(self.dtype, self.sQ_layout)
                + cute.size_in_bytes(self.dtype, self.sR_layout)
            )
            self.tma_bytes_K = cute.size_in_bytes(self.dtype, cute.select(self.sK_2s_layout, mode=[0, 1]))
            self.tma_bytes_V = cute.size_in_bytes(self.dtype, cute.select(self.sV_2s_layout, mode=[0, 1]))
            self.tma_bytes_P = 4 * cute.size_in_bytes(self.dtype, self.sP_chunk_layout)

            seq_len = cute.size(mQ_t.shape[0])
            num_heads = cute.size(mQ_t.shape[2])
            batch_size = cute.size(mQ_t.shape[3])
            num_m_blocks = cute.ceil_div(seq_len, self.tile_m)
            grid_dim = (num_heads * batch_size, num_m_blocks, 1)
            qk_scale_log2 = Float32(softmax_scale * _LOG2E)

            self.kernel(
                tma_tensor_Q,
                tma_tensor_K,
                tma_tensor_V,
                tma_tensor_R,
                tma_tensor_P,
                tma_tensor_dO,
                mLSE,
                mDelta,
                tma_tensor_dQ,
                tma_tensor_dR,
                mFirstK,
                mValid,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_V,
                tma_atom_R,
                tma_atom_P,
                tma_atom_dO,
                tma_atom_dQ,
                tma_atom_dR,
                Float32(softmax_scale),
                qk_scale_log2,
                Int32(seq_len),
                Int32(cute.size(mP.shape[1])),
                Int32(num_heads),
                self.sK_2s_layout,
                self.sV_2s_layout,
                self.sQ_layout,
                self.sR_layout,
                self.sP_chunks_layout,
                self.sScratch_layout,
                tiled_mma_qk,
                tiled_mma_dq,
                tiled_mma_dr,
                SharedStorage,
            ).launch(
                grid=grid_dim,
                block=[self.num_threads, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mR: cute.Tensor,
            mP: cute.Tensor,
            mdO: cute.Tensor,
            mLSE: cute.Tensor,
            mDelta: cute.Tensor,
            mdQ: cute.Tensor,
            mdR: cute.Tensor,
            mFirstK: cute.Tensor,
            mValid: Optional[cute.Tensor],  # noqa: UP045 - CuTe DSL requires this spelling.
            tma_atom_Q: cute.CopyAtom,
            tma_atom_K: cute.CopyAtom,
            tma_atom_V: cute.CopyAtom,
            tma_atom_R: cute.CopyAtom,
            tma_atom_P: cute.CopyAtom,
            tma_atom_dO: cute.CopyAtom,
            tma_atom_dQ: cute.CopyAtom,
            tma_atom_dR: cute.CopyAtom,
            softmax_scale: Float32,
            qk_scale_log2: Float32,
            seq_len: Int32,
            extent: Int32,
            num_heads: Int32,
            sK_2s_layout: cute.ComposedLayout,
            sV_2s_layout: cute.ComposedLayout,
            sQ_layout: cute.ComposedLayout,
            sR_layout: cute.ComposedLayout,
            sP_chunks_layout: cute.ComposedLayout,
            sScratch_layout: cute.ComposedLayout,
            tiled_mma_qk: cute.TiledMma,
            tiled_mma_dq: cute.TiledMma,
            tiled_mma_dr: cute.TiledMma,
            SharedStorage: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bh_idx, bidy, _ = cute.arch.block_idx()
            _, gdy, _ = cute.arch.grid_dim()
            m_block = (gdy - 1) - bidy
            batch_idx = bh_idx // num_heads
            head_idx = bh_idx % num_heads
            kv_head_idx = head_idx // self.qhead_per_kvhead

            if warp_idx == self.tma_warp_id:
                for tma_atom in (
                    tma_atom_Q,
                    tma_atom_K,
                    tma_atom_V,
                    tma_atom_R,
                    tma_atom_P,
                    tma_atom_dO,
                    tma_atom_dQ,
                    tma_atom_dR,
                ):
                    cpasync.prefetch_descriptor(tma_atom)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tma_group = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
            mma_group = cutlass.pipeline.CooperativeGroup(
                cutlass.pipeline.Agent.Thread, self.num_mma_warps
            )
            pipeline_qdo = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_QdO.data_ptr(),
                num_stages=1,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_QdO,
                defer_sync=True,
            )
            pipeline_k = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_K.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_K,
                defer_sync=True,
            )
            pipeline_v = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_V.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_V,
                defer_sync=True,
            )
            pipeline_p = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_P.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_P,
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            sK = storage.sK.get_tensor(sK_2s_layout.outer, swizzle=sK_2s_layout.inner)
            sKt = layout_utils.transpose_view(sK)
            sV = storage.sV.get_tensor(sV_2s_layout.outer, swizzle=sV_2s_layout.inner)
            sQ = sK[None, None, 0]
            sdO = sK[None, None, 1]
            sdQ = sQ
            sR = storage.sR.get_tensor(sR_layout.outer, swizzle=sR_layout.inner)
            sdR = sR
            sP_chunks = storage.sP_chunks.get_tensor(
                sP_chunks_layout.outer, swizzle=sP_chunks_layout.inner
            )
            sP_chunks_t = layout_utils.transpose_view(sP_chunks)

            q_start = m_block * self.tile_m
            lo_k = Int32(mFirstK[batch_idx, q_start])
            n_block_min = lo_k // self.tile_n
            k_end = cutlass.min(q_start + self.tile_m, seq_len)
            n_block_max = cute.ceil_div(k_end, self.tile_n)
            n_tiles = cutlass.max(n_block_max - n_block_min, Int32(0))

            pipeline_init_wait(cluster_shape_mn=(1, 1))

            # Producer: WG2 (warps 8..11; warp 8 issues async TMA G2S).
            if warp_idx >= self.num_mma_warps:
                cute.arch.setmaxregister_decrease(self.num_regs_load)
                if warp_idx == self.tma_warp_id and n_tiles > 0:
                    mQ_cur = mQ[None, None, head_idx, batch_idx]
                    mdO_cur = mdO[None, None, head_idx, batch_idx]
                    mR_cur = mR[None, None, head_idx, batch_idx]
                    gQ = cute.local_tile(mQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                    gdO = cute.local_tile(mdO_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                    gR = cute.local_tile(mR_cur, (self.tile_m, self.d_rel), (m_block, 0))
                    load_Q, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_Q, 0, cute.make_layout(1), gQ, sQ, single_stage=True
                    )
                    load_dO, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_dO, 0, cute.make_layout(1), gdO, sdO, single_stage=True
                    )
                    load_R, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_R, 0, cute.make_layout(1), gR, sR, single_stage=True
                    )

                    qdo_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, 1
                    )
                    pipeline_qdo.producer_acquire(qdo_prod_state)
                    qdo_bar = pipeline_qdo.sync_object_full.get_barrier(0)
                    load_Q(tma_bar_ptr=qdo_bar)
                    load_dO(tma_bar_ptr=qdo_bar)
                    load_R(tma_bar_ptr=qdo_bar)

                    mK_cur = mK[None, None, kv_head_idx, batch_idx]
                    mV_cur = mV[None, None, kv_head_idx, batch_idx]
                    gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (None, 0))
                    gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdim), (None, 0))
                    gP_all = cute.local_tile(mP, (self.d_rel, 32), (0, None))
                    load_K, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_K, 0, cute.make_layout(1), gK, sK
                    )
                    load_V, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_V, 0, cute.make_layout(1), gV, sV
                    )
                    load_P, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_P, 0, cute.make_layout(1), gP_all, sP_chunks
                    )
                    max_p_chk = (extent // 32) - 1

                    k_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    v_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    p_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )

                    # Prefetch V[0] & P[0] while consumers drain sQ/sdO/sR -> registers.
                    n0 = n_block_min
                    k0_start = n0 * self.tile_n
                    pipeline_v.producer_acquire(v_prod_state)
                    load_V(
                        src_idx=n0,
                        dst_idx=v_prod_state.index,
                        tma_bar_ptr=pipeline_v.sync_object_full.get_barrier(v_prod_state.index),
                    )
                    v_prod_state.advance()

                    if const_expr(self.window_fits_extent) or (
                        q_start - (k0_start + self.tile_n - 1) < extent
                    ):
                        pipeline_p.producer_acquire(p_prod_state)
                        p_bar_0 = pipeline_p.sync_object_full.get_barrier(p_prod_state.index)
                        p_chk_base_0 = (m_block - n0 - 1) * 2
                        dst_base_0 = p_prod_state.index * 4
                        for ci in cutlass.range_constexpr(4):
                            safe_pc_0 = cutlass.max(
                                Int32(0), cutlass.min(p_chk_base_0 + ci, max_p_chk)
                            )
                            load_P(src_idx=safe_pc_0, dst_idx=dst_base_0 + ci, tma_bar_ptr=p_bar_0)
                        p_prod_state.advance()

                    qdo_prod_state.advance()
                    pipeline_qdo.producer_acquire(qdo_prod_state)

                    pipeline_k.producer_acquire(k_prod_state)
                    load_K(
                        src_idx=n0,
                        dst_idx=k_prod_state.index,
                        tma_bar_ptr=pipeline_k.sync_object_full.get_barrier(k_prod_state.index),
                    )
                    k_prod_state.advance()

                    for n_it in cutlass.range(1, n_tiles, unroll=1):
                        nb = n_block_min + n_it
                        k_start = nb * self.tile_n

                        pipeline_k.producer_acquire(k_prod_state)
                        load_K(
                            src_idx=nb,
                            dst_idx=k_prod_state.index,
                            tma_bar_ptr=pipeline_k.sync_object_full.get_barrier(k_prod_state.index),
                        )
                        k_prod_state.advance()

                        if const_expr(self.window_fits_extent) or (
                            q_start - (k_start + self.tile_n - 1) < extent
                        ):
                            pipeline_p.producer_acquire(p_prod_state)
                            p_bar_i = pipeline_p.sync_object_full.get_barrier(p_prod_state.index)
                            p_chk_base_i = (m_block - nb - 1) * 2
                            dst_base_i = p_prod_state.index * 4
                            for ci in cutlass.range_constexpr(4):
                                safe_pc_i = cutlass.max(
                                    Int32(0), cutlass.min(p_chk_base_i + ci, max_p_chk)
                                )
                                load_P(src_idx=safe_pc_i, dst_idx=dst_base_i + ci, tma_bar_ptr=p_bar_i)
                            p_prod_state.advance()

                        pipeline_v.producer_acquire(v_prod_state)
                        load_V(
                            src_idx=nb,
                            dst_idx=v_prod_state.index,
                            tma_bar_ptr=pipeline_v.sync_object_full.get_barrier(v_prod_state.index),
                        )
                        v_prod_state.advance()

            # Consumers: WG0 (warps 0..3, Q[0:32]) & WG1 (warps 4..7, Q[32:64]) Ping-Pong MMA.
            else:
                cute.arch.setmaxregister_increase(self.num_regs_mma)
                tidx, _, _ = cute.arch.thread_idx()
                wg_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_wg)
                tidx_wg = tidx % self.num_threads_per_wg

                thr_mma_qk = tiled_mma_qk.get_slice(tidx_wg)
                thr_mma_dq = tiled_mma_dq.get_slice(tidx_wg)
                thr_mma_dr = tiled_mma_dr.get_slice(tidx_wg)

                sQ_wg = cute.local_tile(sQ, (32, self.tile_hdim), (wg_idx, 0))
                sdO_wg = cute.local_tile(sdO, (32, self.tile_hdim), (wg_idx, 0))
                sR_wg = cute.local_tile(sR, (32, self.d_rel), (wg_idx, 0))

                sScratch = storage.sScratch.get_tensor(
                    sScratch_layout.outer, swizzle=sScratch_layout.inner
                )
                sScr_wg = sScratch[None, None, wg_idx]
                sdS_wg = cute.local_tile(sScr_wg, (32, self.tile_n), (0, 0))

                rQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ_wg))
                rdO = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sdO_wg))
                rR = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sR_wg))
                rK_qk = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK[None, None, 0]))
                rV_qk = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sV[None, None, 0]))

                acc_dQ = cute.make_rmem_tensor(
                    thr_mma_dq.partition_shape_C((32, self.tile_hdim)), Float32
                )
                acc_dR = cute.make_rmem_tensor(
                    thr_mma_dr.partition_shape_C((32, self.d_rel)), Float32
                )
                acc_dQ.fill(0.0)
                acc_dR.fill(0.0)

                acc_S = cute.make_rmem_tensor(
                    thr_mma_qk.partition_shape_C((32, self.tile_n)), Float32
                )
                acc_dP = cute.make_rmem_tensor(
                    thr_mma_qk.partition_shape_C((32, self.tile_n)), Float32
                )
                rDS_bf16 = cute.make_rmem_tensor_like(acc_S, self.dtype)

                smem_atom_Kmajor = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
                )
                smem_atom_Mmajor = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
                )
                smem_atom_R = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), self.dtype
                )
                smem_store_C = cute.make_copy_atom(
                    warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
                )

                smem_thr_Q = utils.make_tiled_copy_A(smem_atom_Kmajor, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_R = utils.make_tiled_copy_A(smem_atom_R, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_K_qk = utils.make_tiled_copy_B(smem_atom_Kmajor, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_V_qk = utils.make_tiled_copy_B(smem_atom_Kmajor, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_P_rp = utils.make_tiled_copy_B(smem_atom_Mmajor, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_st_C = cute.make_tiled_copy_C(smem_store_C, tiled_mma_qk).get_slice(tidx_wg)

                smem_thr_dS_dq = utils.make_tiled_copy_A(smem_atom_Kmajor, tiled_mma_dq).get_slice(tidx_wg)
                smem_thr_Kt_dq = utils.make_tiled_copy_B(smem_atom_Mmajor, tiled_mma_dq).get_slice(tidx_wg)
                smem_thr_sh_dr = utils.make_tiled_copy_A(smem_atom_Kmajor, tiled_mma_dr).get_slice(tidx_wg)
                smem_thr_P_dr = utils.make_tiled_copy_B(smem_atom_R, tiled_mma_dr).get_slice(tidx_wg)

                tSsK_qk = smem_thr_K_qk.partition_S(sK)
                tSsV_qk = smem_thr_V_qk.partition_S(sV)
                tSsdS_dq = smem_thr_dS_dq.partition_S(sdS_wg)
                tSsKt_dq = smem_thr_Kt_dq.partition_S(sKt)

                tOrdS_dq = thr_mma_dq.make_fragment_A(thr_mma_dq.partition_A(sdS_wg))
                tOrKt_dq = thr_mma_dq.make_fragment_B(thr_mma_dq.partition_B(sKt[None, None, 0]))

                sScr_chk0 = cute.local_tile(sScr_wg, (32, 32), (0, 0))
                sP_chk0 = sP_chunks[None, None, 0]
                sP_chk0_t = sP_chunks_t[None, None, 0]
                rP_rp = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sP_chk0_t))
                tOrSh_dr = thr_mma_dr.make_fragment_A(thr_mma_dr.partition_A(sScr_chk0))
                tOrP_dr = thr_mma_dr.make_fragment_B(thr_mma_dr.partition_B(sP_chk0))

                cS = cute.make_identity_tensor((32, self.tile_n))
                tScS_mn = layout_utils.reshape_acc_to_mn(thr_mma_qk.partition_C(cS))
                num_q_rows = cute.size(tScS_mn.shape[0])
                num_k_cols = cute.size(tScS_mn.shape[1])

                row_q_idx = cute.make_rmem_tensor(num_q_rows, Int32)
                row_q_loc = cute.make_rmem_tensor(num_q_rows, Int32)
                row_lse = cute.make_rmem_tensor(num_q_rows, Float32)
                row_delta = cute.make_rmem_tensor(num_q_rows, Float32)
                row_fk = cute.make_rmem_tensor(num_q_rows, Int32)
                for rq in cutlass.range_constexpr(num_q_rows):
                    q_loc = Int32(tScS_mn[rq, 0][0])
                    qr = q_start + wg_idx * 32 + q_loc
                    row_q_loc[rq] = q_loc
                    row_q_idx[rq] = qr
                    if qr < seq_len:
                        row_lse[rq] = Float32(mLSE[batch_idx, head_idx, qr])
                        row_delta[rq] = Float32(mDelta[batch_idx, head_idx, qr])
                        row_fk[rq] = Int32(mFirstK[batch_idx, qr])
                    else:
                        row_lse[rq] = Float32(0.0)
                        row_delta[rq] = Float32(0.0)
                        row_fk[rq] = seq_len

                if n_tiles > 0:
                    qdo_cons_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Consumer, 1
                    )
                    pipeline_qdo.consumer_wait(qdo_cons_state)
                    cute.copy(smem_atom_Kmajor, smem_thr_Q.partition_S(sQ_wg), smem_thr_Q.retile(rQ))
                    cute.copy(smem_atom_Kmajor, smem_thr_Q.partition_S(sdO_wg), smem_thr_Q.retile(rdO))
                    cute.copy(smem_atom_R, smem_thr_R.partition_S(sR_wg), smem_thr_R.retile(rR))
                    cute.arch.sync_warp()
                    pipeline_qdo.consumer_release(qdo_cons_state)

                    if wg_idx == 1:
                        cute.arch.barrier_arrive(
                            barrier_id=_BARRIER_SCHED_WG0, number_of_threads=self.num_mma_threads
                        )

                k_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )
                v_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )
                p_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )

                atom_s128 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=128
                )
                sScr_8 = cute.logical_divide(sScr_wg, (None, 8))
                zero_vec = cute.make_rmem_tensor((8,), self.dtype)
                zero_vec.fill(self.dtype(0.0))

                for n_it in cutlass.range(n_tiles, unroll=1):
                    nb = n_block_min + n_it
                    k_start = nb * self.tile_n
                    need_bias = const_expr(self.window_fits_extent) or (
                        q_start - (k_start + self.tile_n - 1) < extent
                    )

                    # Ping-pong Tensor Core turn: S = Q @ K^T and dP = dO @ V^T.
                    cute.arch.barrier(
                        barrier_id=_BARRIER_SCHED_WG0 + wg_idx,
                        number_of_threads=self.num_mma_threads,
                    )
                    pipeline_k.consumer_wait(k_cons_state)
                    acc_S.fill(0.0)
                    sm80_utils.gemm_rs(
                        thr_mma_qk,
                        acc_S,
                        rQ,
                        rK_qk,
                        tSsK_qk[None, None, None, k_cons_state.index],
                        smem_thr_K_qk,
                    )
                    pipeline_v.consumer_wait(v_cons_state)
                    acc_dP.fill(0.0)
                    sm80_utils.gemm_rs(
                        thr_mma_qk,
                        acc_dP,
                        rdO,
                        rV_qk,
                        tSsV_qk[None, None, None, v_cons_state.index],
                        smem_thr_V_qk,
                    )
                    cute.arch.sync_warp()
                    pipeline_v.consumer_release(v_cons_state)
                    v_cons_state.advance()

                    cute.arch.barrier_arrive(
                        barrier_id=_BARRIER_SCHED_WG0 + (1 - wg_idx),
                        number_of_threads=self.num_mma_threads,
                    )

                    acc_S.store(acc_S.load() * qk_scale_log2)

                    if need_bias:
                        acc_B32 = cute.make_rmem_tensor(
                            thr_mma_qk.partition_shape_C((32, 32)), Float32
                        )
                        rB32_bf16 = cute.make_rmem_tensor_like(acc_B32, self.dtype)
                        pipeline_p.consumer_wait(p_cons_state)
                        p_st_base_b = p_cons_state.index * 4
                        c0_b = p_st_base_b + wg_idx
                        for ci in cutlass.range_constexpr(3):
                            sScr_c = cute.local_tile(sScr_wg, (32, 32), (0, ci))
                            cute.copy(
                                smem_atom_Mmajor,
                                smem_thr_P_rp.partition_S(sP_chunks_t[None, None, c0_b + ci]),
                                smem_thr_P_rp.retile(rP_rp),
                            )
                            acc_B32.fill(0.0)
                            cute.gemm(tiled_mma_qk, acc_B32, rR, rP_rp, acc_B32)
                            utils.cvt_f16(acc_B32, rB32_bf16)
                            cute.copy(
                                smem_store_C,
                                smem_thr_st_C.retile(rB32_bf16),
                                smem_thr_st_C.partition_D(sScr_c),
                            )
                        cute.arch.barrier(
                            barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                            number_of_threads=self.num_threads_per_wg,
                        )

                    acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
                    acc_dP_mn = layout_utils.reshape_acc_to_mn(acc_dP)

                    interior = (
                        (k_start + self.tile_n <= seq_len)
                        and (q_start + self.tile_m <= seq_len)
                        and (q_start >= k_start + self.tile_n - 1)
                        and (Int32(mFirstK[batch_idx, cutlass.min(q_start + self.tile_m - 1, seq_len - 1)]) <= k_start)
                    ) if const_expr(self.interior_fast and not self.has_valid_mask) else False
                    if interior:
                        for ck in cutlass.range_constexpr(num_k_cols):
                            k_loc = Int32(tScS_mn[0, ck][1])
                            kc = k_start + k_loc
                            for rq in cutlass.range_constexpr(num_q_rows):
                                qr = row_q_idx[rq]
                                s_val = acc_S_mn[rq, ck]
                                if need_bias:
                                    if const_expr(self.window_fits_extent):  # noqa: SIM114
                                        d_off = row_q_loc[rq] + 64 - k_loc
                                        rel = Float32(sScr_wg[row_q_loc[rq], d_off])
                                        s_val = s_val + rel * Float32(_LOG2E)
                                    elif qr - kc < extent:
                                        d_off = row_q_loc[rq] + 64 - k_loc
                                        rel = Float32(sScr_wg[row_q_loc[rq], d_off])
                                        s_val = s_val + rel * Float32(_LOG2E)
                                p_val = cute.math.exp2(s_val - row_lse[rq], fastmath=True)
                                acc_S_mn[rq, ck] = p_val * (acc_dP_mn[rq, ck] - row_delta[rq])
                    else:
                        for ck in cutlass.range_constexpr(num_k_cols):
                            k_loc = Int32(tScS_mn[0, ck][1])
                            kc = k_start + k_loc
                            if const_expr(self.has_valid_mask):
                                k_ok = (kc < seq_len) and (Int32(mValid[batch_idx, kc]) > 0)
                            else:
                                k_ok = kc < seq_len
                            for rq in cutlass.range_constexpr(num_q_rows):
                                qr = row_q_idx[rq]
                                ok = k_ok and (kc <= qr) and (kc >= row_fk[rq])
                                s_val = acc_S_mn[rq, ck]
                                if need_bias:
                                    if const_expr(self.window_fits_extent):  # noqa: SIM114
                                        d_off = row_q_loc[rq] + 64 - k_loc
                                        rel = Float32(sScr_wg[row_q_loc[rq], d_off])
                                        s_val = s_val + rel * Float32(_LOG2E)
                                    elif qr - kc < extent:
                                        d_off = row_q_loc[rq] + 64 - k_loc
                                        rel = Float32(sScr_wg[row_q_loc[rq], d_off])
                                        s_val = s_val + rel * Float32(_LOG2E)
                                p_val = (
                                    cute.math.exp2(s_val - row_lse[rq], fastmath=True)
                                    if ok
                                    else Float32(0.0)
                                )
                                ds_val = (
                                    p_val * (acc_dP_mn[rq, ck] - row_delta[rq])
                                    if ok
                                    else Float32(0.0)
                                )
                                acc_S_mn[rq, ck] = ds_val

                    if need_bias:
                        cute.arch.barrier(
                            barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                            number_of_threads=self.num_threads_per_wg,
                        )

                    utils.cvt_f16(acc_S, rDS_bf16)
                    cute.copy(
                        smem_store_C,
                        smem_thr_st_C.retile(rDS_bf16),
                        smem_thr_st_C.partition_D(sdS_wg),
                    )
                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )

                    sm80_utils.gemm(
                        tiled_mma_dq,
                        acc_dQ,
                        tOrdS_dq,
                        tOrKt_dq,
                        tSsdS_dq,
                        tSsKt_dq[None, None, None, k_cons_state.index],
                        smem_thr_dS_dq,
                        smem_thr_Kt_dq,
                    )
                    cute.arch.sync_warp()
                    pipeline_k.consumer_release(k_cons_state)
                    k_cons_state.advance()

                    if need_bias:
                        cute.arch.barrier(
                            barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                            number_of_threads=self.num_threads_per_wg,
                        )
                        for z_i in cutlass.range_constexpr(3):
                            flat_z = tidx_wg + z_i * self.num_threads_per_wg
                            zr = flat_z // 12
                            zc8 = flat_z % 12
                            cute.copy(atom_s128, zero_vec, sScr_8[zr, (None, zc8)])
                        cute.arch.barrier(
                            barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                            number_of_threads=self.num_threads_per_wg,
                        )
                        for ck in cutlass.range_constexpr(num_k_cols):
                            k_loc = Int32(tScS_mn[0, ck][1])
                            kc = k_start + k_loc
                            for rq in cutlass.range_constexpr(num_q_rows):
                                qr = row_q_idx[rq]
                                if const_expr(self.window_fits_extent):  # noqa: SIM114
                                    sScr_wg[row_q_loc[rq], row_q_loc[rq] + 64 - k_loc] = self.dtype(
                                        acc_S_mn[rq, ck]
                                    )
                                elif (qr - kc < extent) and (kc <= qr) and (kc >= row_fk[rq]) and (kc < seq_len):
                                    sScr_wg[row_q_loc[rq], row_q_loc[rq] + 64 - k_loc] = self.dtype(
                                        acc_S_mn[rq, ck]
                                    )
                        cute.arch.barrier(
                            barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                            number_of_threads=self.num_threads_per_wg,
                        )
                        p_st_base = p_cons_state.index * 4
                        c0 = p_st_base + wg_idx
                        for ci in cutlass.range_constexpr(3):
                            sSh_c = cute.local_tile(sScr_wg, (32, 32), (0, ci))
                            sm80_utils.gemm(
                                tiled_mma_dr,
                                acc_dR,
                                tOrSh_dr,
                                tOrP_dr,
                                smem_thr_sh_dr.partition_S(sSh_c),
                                smem_thr_P_dr.partition_S(sP_chunks[None, None, c0 + ci]),
                                smem_thr_sh_dr,
                                smem_thr_P_dr,
                            )
                        cute.arch.sync_warp()
                        pipeline_p.consumer_release(p_cons_state)
                        p_cons_state.advance()

                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )

                # Epilogue: scale dQ by softmax_scale, store dQ & dR via StMatrix -> TMA S2G.
                acc_dQ.store(acc_dQ.load() * softmax_scale)
                rdQ = cute.make_rmem_tensor_like(acc_dQ, self.dtype)
                rdR = cute.make_rmem_tensor_like(acc_dR, self.dtype)
                utils.cvt_f16(acc_dQ, rdQ)
                utils.cvt_f16(acc_dR, rdR)

                cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)
                smem_thr_st_dq = cute.make_tiled_copy_C(smem_store_C, tiled_mma_dq).get_slice(tidx_wg)
                smem_store_dr = cute.make_copy_atom(
                    warp.StMatrix8x8x16bOp(transpose=False, num_matrices=2), self.dtype
                )
                smem_thr_st_dr = cute.make_tiled_copy_C(smem_store_dr, tiled_mma_dr).get_slice(tidx_wg)

                sdQ_wg = cute.local_tile(sdQ, (32, self.tile_hdim), (wg_idx, 0))
                sdR_wg = cute.local_tile(sdR, (32, self.d_rel), (wg_idx, 0))
                cute.copy(
                    smem_store_C, smem_thr_st_dq.retile(rdQ), smem_thr_st_dq.partition_D(sdQ_wg)
                )
                cute.copy(
                    smem_store_dr, smem_thr_st_dr.retile(rdR), smem_thr_st_dr.partition_D(sdR_wg)
                )
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)

                if warp_idx == 0:
                    mdQ_cur = mdQ[None, None, head_idx, batch_idx]
                    mdR_cur = mdR[None, None, head_idx, batch_idx]
                    gdQ = cute.local_tile(mdQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                    gdR = cute.local_tile(mdR_cur, (self.tile_m, self.d_rel), (m_block, 0))
                    store_dQ, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_dQ, 0, cute.make_layout(1), sdQ, gdQ, single_stage=True
                    )
                    store_dR, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_dR, 0, cute.make_layout(1), sdR, gdR, single_stage=True
                    )
                    store_dQ()
                    store_dR()
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

    _WARPSPEC_DQDR_KERNEL_CLASS = Sm120WarpSpecFactoredBwdDqDr
    return _WARPSPEC_DQDR_KERNEL_CLASS


def compile_sm120_warpspec_factored_dq_dr(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    window_fits_extent: bool,
    has_valid_mask: bool,
    interior_fast: bool,
    extra_options: str = "",
) -> Any:
    """Compile (or fetch cached) symbolic-shape TVM-FFI `Sm120WarpSpecFactoredBwdDqDr` kernel."""
    key = (dtype, head_dim, d_rel, gqa_groups, window_fits_extent, has_valid_mask, interior_fast)
    if not extra_options and key in _warpspec_dqdr_compile_cache:
        return _warpspec_dqdr_compile_cache[key]

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")

    def _compile() -> Any:
        import math  # noqa: PLC0415

        import cutlass  # noqa: PLC0415
        import cutlass.cute as cute  # noqa: PLC0415
        from cutlass import Float32  # noqa: PLC0415
        from quack.compile_utils import make_fake_stream, make_fake_tensor  # noqa: PLC0415

        kernel_cls = _get_warpspec_dqdr_kernel_class()
        cutlass_dt = _torch_to_cutlass_dtype(dtype)
        op = kernel_cls(
            dtype=cutlass_dt,
            head_dim=head_dim,
            d_rel=d_rel,
            qhead_per_kvhead=gqa_groups,
            tile_m=_WARPSPEC_DQDR_TILE_M,
            tile_n=_WARPSPEC_DQDR_TILE_N,
            num_stages=2,
            has_valid_mask=has_valid_mask,
            window_fits_extent=window_fits_extent,
            interior_fast=interior_fast,
        )

        sym_b = cute.sym_int32()
        sym_h = cute.sym_int32()
        sym_hkv = cute.sym_int32()
        sym_s = cute.sym_int32()
        sym_e = cute.sym_int32(divisibility=_WARPSPEC_DQDR_TILE_N)

        mQ = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s, head_dim), divisibility=8)
        mK = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mV = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mR = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, d_rel), divisibility=8)
        mP = make_fake_tensor(cutlass_dt, (d_rel, sym_e), divisibility=8)
        mdO = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, head_dim), divisibility=8)
        mLSE = make_fake_tensor(Float32, (sym_b, sym_h, sym_s), divisibility=1)
        mDelta = make_fake_tensor(Float32, (sym_b, sym_h, sym_s), divisibility=1)
        mdQ = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s, head_dim), divisibility=8)
        mdR = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, d_rel), divisibility=8)
        mFirstK = make_fake_tensor(cutlass.Int32, (sym_b, sym_s), divisibility=1, leading_dim=None)
        mValid = (
            make_fake_tensor(cutlass.Int8, (sym_b, sym_s), divisibility=1, leading_dim=None)
            if has_valid_mask
            else None
        )

        opts = "--enable-tvm-ffi"
        if not torch.cuda.is_available() and "--gpu-arch" not in extra_options:
            opts = f"{opts} --gpu-arch sm_120a"
        if extra_options:
            opts = f"{opts} {extra_options}"

        return cute.compile(
            op,
            mQ,
            mK,
            mV,
            mR,
            mP,
            mdO,
            mLSE,
            mDelta,
            mdQ,
            mdR,
            mFirstK,
            mValid,
            Float32(1.0 / math.sqrt(head_dim)),
            make_fake_stream(),
            options=opts,
        )

    if extra_options:
        return _compile()
    ensure_fa4_kernel_cache_env()
    compiled = load_or_compile_cute_dsl(
        "sm120_warpspec_factored_dq_dr",
        (str(dtype), head_dim, d_rel, gqa_groups, window_fits_extent, has_valid_mask, interior_fast),
        [__file__],
        _compile,
    )
    _warpspec_dqdr_compile_cache[key] = compiled
    return compiled


def can_use_sm120_warpspec_factored_dq_dr(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    grad_q: torch.Tensor,
    grad_r: torch.Tensor,
    first_k: torch.Tensor,
    valid: torch.Tensor | None,
    *,
    window_fits_extent: bool,
    auto_min_seq: int = WARPSPEC_DQDR_AUTO_MIN_SEQ,
    interior_fast: bool,
) -> bool:
    """Return True iff the warp-specialized factored ``bwd_dq + dR`` should execute: ``auto`` needs
    ``S >= auto_min_seq`` and a capture needs the ``interior_fast`` variant compiled already.
    """
    mode = _warpspec_dqdr_mode()
    if mode == "off":
        return False
    if torch.compiler.is_compiling():
        return False
    if not query.is_cuda or not is_sm120_gpu(query.device):
        return False
    if not _check_warpspec_dqdr_deps():
        return False
    if any(
        t.device != query.device
        for t in (key, value, rel_states, proj, grad_out, lse, delta, grad_q, grad_r, first_k)
    ) or (valid is not None and valid.device != query.device):
        return False
    if query.dtype not in _SUPPORTED_DTYPES:
        return False
    if (
        key.dtype != query.dtype
        or value.dtype != query.dtype
        or rel_states.dtype != query.dtype
        or proj.dtype != query.dtype
        or grad_out.dtype != query.dtype
        or grad_q.dtype != query.dtype
        or grad_r.dtype != query.dtype
        or lse.dtype != torch.float32
        or delta.dtype != torch.float32
        or first_k.dtype != torch.int32
    ):
        return False
    if valid is not None and valid.dtype != torch.int8:
        return False

    B, H, S, D = query.shape
    H_KV = key.shape[1]
    D_REL, E = proj.shape
    if B <= 0 or H <= 0 or H_KV <= 0 or S <= 0 or H % H_KV != 0:
        return False
    if mode == "auto" and auto_min_seq > S:
        return False
    if D not in _SUPPORTED_HEAD_DIMS or D_REL not in _SUPPORTED_D_RELS:
        return False
    if E < _WARPSPEC_DQDR_TILE_N or (E & (E - 1)) != 0:
        return False
    if key.shape != (B, H_KV, S, D) or value.shape != (B, H_KV, S, D):
        return False
    if rel_states.shape != (B, S, H, D_REL) or grad_out.shape != (B, S, H, D):
        return False
    if lse.shape != (B, H, S) or delta.shape != (B, H, S):
        return False
    if grad_q.shape != (B, H, S, D) or grad_r.shape != (B, S, H, D_REL):
        return False
    if first_k.shape != (B, S) or (valid is not None and valid.shape != (B, S)):
        return False
    if lse.stride(-1) != 1 or delta.stride(-1) != 1:
        return False
    if not (
        _aligned_128b(query)
        and _aligned_128b(key)
        and _aligned_128b(value)
        and _aligned_128b(rel_states)
        and _aligned_128b(proj)
        and _aligned_128b(grad_out)
        and _aligned_128b(grad_q)
        and _aligned_128b(grad_r)
    ):
        return False
    dev_ctx = torch.cuda.device(query.device) if query.device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        if torch.cuda.is_current_stream_capturing():
            cache_key = (
                query.dtype,
                D,
                D_REL,
                H // H_KV,
                window_fits_extent,
                valid is not None,
                interior_fast,
            )
            if cache_key not in _warpspec_dqdr_compile_cache:
                return False
    return True


def launch_sm120_warpspec_factored_dq_dr(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    grad_q: torch.Tensor,
    grad_r: torch.Tensor,
    first_k: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    *,
    window_fits_extent: bool,
    interior_fast: bool,
) -> None:
    """Launch compiled SM120 warp-specialized factored ``bwd_dq + dR`` kernel."""
    _, H, _, D = query.shape
    H_KV = key.shape[1]
    D_REL = proj.shape[0]
    dev_ctx = torch.cuda.device(query.device) if query.device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        compiled = compile_sm120_warpspec_factored_dq_dr(
            dtype=query.dtype,
            head_dim=D,
            d_rel=D_REL,
            gqa_groups=H // H_KV,
            window_fits_extent=window_fits_extent,
            has_valid_mask=valid is not None,
            interior_fast=interior_fast,
        )
        compiled(
            query,
            key,
            value,
            rel_states,
            proj,
            grad_out,
            lse,
            delta,
            grad_q,
            grad_r,
            first_k,
            valid,
            float(scaling),
        )


def warm_sm120_warpspec_factored_dq_dr(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    device: torch.device,
) -> None:
    """Pre-compile symbolic SM120 warp-specialized factored ``bwd_dq + dR`` kernels (sliding + full, unmasked + masked)."""
    if warpspec_dqdr_mode() == "off" or dtype not in _SUPPORTED_DTYPES:
        return
    if head_dim not in _SUPPORTED_HEAD_DIMS or d_rel not in _SUPPORTED_D_RELS:
        return
    if not is_sm120_gpu(device) or not _check_warpspec_dqdr_deps():
        return
    interior_fast_values = sorted(
        {
            inkling_attn_dq_interior_fast_enabled(INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ - 1),
            inkling_attn_dq_interior_fast_enabled(INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ),
        }
    )
    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        for interior_fast in interior_fast_values:
            for window_fits_extent in (True, False):
                for has_valid_mask in (False, True):
                    compile_sm120_warpspec_factored_dq_dr(
                        dtype=dtype,
                        head_dim=head_dim,
                        d_rel=d_rel,
                        gqa_groups=gqa_groups,
                        window_fits_extent=window_fits_extent,
                        has_valid_mask=has_valid_mask,
                        interior_fast=interior_fast,
                    )
