"""SM120 CuTe-DSL fused ring ``bwd_dq_from_ds + dR`` contraction kernel (32x32, 1-stage, 4 warps).

Computes ``dQ = scale * dS @ K`` and ``dR = dS_shifted @ P^T`` in one pass (`REG:128 STACK:0 LDG.E.U16:0`)
with symbolic shapes, dynamic strides, and TVM-FFI CUDA Graph compatibility.
"""

import logging
import os
from typing import Any

import torch

from halo.env import env_str
from halo.hardware import is_sm120_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env, load_or_compile_cute_dsl

logger = logging.getLogger(__name__)

CUTE_DQ_DR_BM = 32
CUTE_DQ_DR_BN = 32
CUTE_DQ_DR_NUM_STAGES = 1
_CUTE_DQ_DR_AUTO_MIN_TOKENS = 8192
_SUPPORTED_HEAD_DIMS = (128,)
_SUPPORTED_D_RELS = (16,)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

_CUTE_DEPS_AVAILABLE: bool | None = None
_KERNEL_CLASS: type | None = None
_dq_dr_compile_cache: dict[tuple[torch.dtype, int, int, int, int], Any] = {}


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
            self.slice_k = 128 if bn == 64 else 64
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
            shift_per_thr = (self.bm * self.slice_k) // self.num_threads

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

                for idx in cutlass.range_constexpr(shift_per_thr):
                    flat = tidx + idx * self.num_threads
                    m_loc = flat // self.slice_k
                    s_col = flat % self.slice_k
                    sShift[m_loc, s_col] = self.dtype(0.0)

                cute.arch.cp_async_wait_group(max(0, self.num_stages - 2))
                cute.arch.barrier()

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
    B, H, S, E = ds.shape
    H_KV = key.shape[1]
    D = key.shape[3]
    D_REL = proj.shape[0]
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
        cache_key = (ds.dtype, D, D_REL, H, H // H_KV)
        if cache_key not in _dq_dr_compile_cache:
            return False
    return True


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
    B, H, S, E = ds.shape
    H_KV = key.shape[1]
    D = key.shape[3]
    D_REL = proj.shape[0]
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
    """Pre-compile symbolic SM120 CuTe-DSL fused ``bwd_dq_from_ds + dR`` kernel."""
    if cute_dq_dr_mode() == "off" or dtype not in _SUPPORTED_DTYPES:
        return
    if head_dim not in _SUPPORTED_HEAD_DIMS or d_rel not in _SUPPORTED_D_RELS:
        return
    if num_heads <= 0 or gqa_groups <= 0 or num_heads % gqa_groups != 0:
        return
    if not is_sm120_gpu(device) or not _check_cute_deps():
        return
    compile_sm120_cute_dq_dr(
        dtype=dtype,
        head_dim=head_dim,
        d_rel=d_rel,
        num_heads=num_heads,
        gqa_groups=gqa_groups,
    )
