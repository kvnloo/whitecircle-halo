"""SM120 12-warp TMA + 2-WG ping-pong CuTe-DSL factored attention backward dK/dV (+ ring WRITE_DS).

Computes exact BF16/FP16 ``dK`` and ``dV`` with on-the-fly rank-16 ``R @ P`` relative bias and optional
``STG.E.128`` ring ``dS`` output (``REG:168 STACK:0 LOCAL:0 STL:0 LDL:0``, symbolic shapes, TVM-FFI).
"""

import contextlib
import logging
import math
import os
from typing import Any, Optional

import torch

from halo.env import env_str, inkling_dkdv_interior_fast_enabled, inkling_dkdv_lpt_enabled
from halo.hardware import is_sm120_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env, load_or_compile_cute_dsl

logger = logging.getLogger(__name__)

WARPSPEC_DKDV_TILE_M = 64
WARPSPEC_DKDV_TILE_N = 64
_WARPSPEC_DKDV_AUTO_MIN_TOKENS = 1024
_SUPPORTED_HEAD_DIMS = (128,)
_SUPPORTED_D_RELS = (16,)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_LOG2E = 1.4426950408889634

# Named hardware barriers (16 available per CTA: 0..15; barrier 0 reserved by CuTe).
_BARRIER_SCHED_WG0 = 1
_BARRIER_SCHED_WG1 = 2
_BARRIER_WG0_LOCAL = 3
_BARRIER_WG1_LOCAL = 4
_BARRIER_EPI = 5
_BARRIER_WORK = 6

_CUTE_DEPS_AVAILABLE: bool | None = None
_KERNEL_CLASS: type | None = None
_dkdv_compile_cache: dict[tuple[torch.dtype, int, int, int, int, bool, bool, bool, bool, bool], Any] = {}


def warpspec_dkdv_mode() -> str:
    """Return normalized mode for ``HALO_INKLING2_WARPSPEC_DKDV`` (``auto``/``on``/``off``)."""
    raw = (env_str("HALO_INKLING2_WARPSPEC_DKDV", "auto") or "auto").strip().lower()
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
            os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")
        ensure_fa4_kernel_cache_env()
        import cuda.bindings.driver  # noqa: F401, PLC0415
        import cutlass  # noqa: F401, PLC0415
        import cutlass.cute  # noqa: F401, PLC0415
        from flash_attn.cute import ampere_helpers, pipeline, utils  # noqa: F401, PLC0415
        from quack import compile_utils, copy_utils, layout_utils, sm90_utils  # noqa: F401, PLC0415

        _CUTE_DEPS_AVAILABLE = True
    except Exception:
        _CUTE_DEPS_AVAILABLE = False
    return _CUTE_DEPS_AVAILABLE


def _get_kernel_class() -> type:
    """Lazily define `Sm120WarpSpecFactoredBwdDkDv` so CPU-only environments import cleanly."""
    global _KERNEL_CLASS
    if _KERNEL_CLASS is not None:
        return _KERNEL_CLASS

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")
    ensure_fa4_kernel_cache_env()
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

    class Sm120WarpSpecFactoredBwdDkDv:
        """SM120 12-warp TMA + 2-WG Split-N ping-pong factored ``bwd_dkdv`` (+ ring ``WRITE_DS``)."""

        arch = 120

        def __init__(
            self,
            dtype: type[cutlass.Numeric] = cutlass.BFloat16,
            head_dim: int = 128,
            d_rel: int = 16,
            qhead_per_kvhead: int = 3,
            tile_m: int = WARPSPEC_DKDV_TILE_M,
            tile_n: int = WARPSPEC_DKDV_TILE_N,
            num_stages: int = 2,
            has_valid_mask: bool = False,
            window_fits_extent: bool = True,
            write_ds: bool = True,
            lpt: bool = False,
            interior_fast: bool = False,
        ):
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
            self.write_ds = write_ds
            self.lpt = lpt
            self.interior_fast = interior_fast

            self.num_wgs = 1 if tile_n == 32 else 2
            self.num_mma_warps = 4 * self.num_wgs
            self.num_mma_threads = 128 * self.num_wgs
            self.num_threads_per_wg = 128
            self.tma_warp_id = 4 * self.num_wgs
            self.num_threads = 128 * (self.num_wgs + 1)
            self.p_chunks_per_stage = 3 if self.num_wgs == 1 else 4
            self.num_regs_load = 40
            self.num_regs_mma = 224
            self.buffer_align_bytes = 1024

        def _setup_attributes(self):
            self.sKV_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_hdim), stage=None
            )
            self.sKV_2s_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_hdim), stage=2
            )
            self.sQ_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_hdim), stage=self.num_stages
            )
            self.sdO_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_hdim), stage=self.num_stages
            )
            self.sR_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.d_rel), stage=self.num_stages
            )
            self.sP_chunk_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.d_rel, 32), stage=None
            )
            self.sP_chunks_layout = sm90_utils.make_smem_layout(
                self.dtype,
                LayoutEnum.ROW_MAJOR,
                (self.d_rel, 32),
                stage=self.p_chunks_per_stage * self.num_stages,
            )
            self.sScratch_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (32, 64), stage=2 * self.num_wgs
            )

        def _get_tiled_mma(self):
            mma_op = warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16))
            perm_n = cute.make_layout((8, 2, 2), stride=(1, 16, 8))
            tiled_mma_kq = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, perm_n, 16))
            tiled_mma_dkv = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, perm_n, 16))
            return tiled_mma_kq, tiled_mma_dkv

        def _get_shared_storage_cls(self):
            cosize_sKV_pair = 2 * cute.cosize(self.sKV_layout)
            cosize_sQ_or_KV = max(cute.cosize(self.sQ_layout), cosize_sKV_pair)
            sQ_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cosize_sQ_or_KV], self.buffer_align_bytes
            ]
            sdO_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sdO_layout)], self.buffer_align_bytes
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

            mbar_kv_struct = cute.struct.MemRange[cutlass.Int64, 2]
            mbar_q_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_do_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_rp_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            vec_q_f32_struct = cute.struct.Align[
                cute.struct.MemRange[Float32, self.num_wgs * self.tile_m], 16
            ]
            vec_q_i32_struct = cute.struct.Align[
                cute.struct.MemRange[Int32, self.num_wgs * self.tile_m], 16
            ]

            @cute.struct
            class SharedStorage:
                mbar_ptr_KV: mbar_kv_struct
                mbar_ptr_Q: mbar_q_struct
                mbar_ptr_dO: mbar_do_struct
                mbar_ptr_RP: mbar_rp_struct
                sLSE: vec_q_f32_struct
                sDelta: vec_q_f32_struct
                sFirstK: vec_q_i32_struct
                sQ: sQ_struct
                sdO: sdO_struct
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
            mdK: cute.Tensor,
            mdV: cute.Tensor,
            mDS: Optional[cute.Tensor],  # noqa: UP045 - CuTe DSL requires this spelling.
            mFirstK: cute.Tensor,
            mLastQ: cute.Tensor,
            mValid: Optional[cute.Tensor],  # noqa: UP045 - CuTe DSL requires this spelling.
            softmax_scale: Float32,
            stream: cuda.CUstream = None,
        ):
            self._setup_attributes()
            SharedStorage = self._get_shared_storage_cls()
            tiled_mma_kq, tiled_mma_dkv = self._get_tiled_mma()

            mQ, mK, mV, mR, mP, mdO, mdK, mdV = [
                assume_tensor_aligned(t) for t in (mQ, mK, mV, mR, mP, mdO, mdK, mdV)
            ]
            if const_expr(mDS is not None):
                mDS = assume_tensor_aligned(mDS)

            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mV_t = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[2, 3, 1, 0]))
            mR_t = cute.make_tensor(mR.iterator, cute.select(mR.layout, mode=[1, 3, 2, 0]))
            mdO_t = cute.make_tensor(mdO.iterator, cute.select(mdO.layout, mode=[1, 3, 2, 0]))
            mdK_t = cute.make_tensor(mdK.iterator, cute.select(mdK.layout, mode=[2, 3, 1, 0]))
            mdV_t = cute.make_tensor(mdV.iterator, cute.select(mdV.layout, mode=[2, 3, 1, 0]))

            tma_op_g2s = cpasync.CopyBulkTensorTileG2SOp()
            tma_op_s2g = cpasync.CopyBulkTensorTileS2GOp()

            tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mK_t, self.sKV_layout, (self.tile_n, self.tile_hdim), 1
            )
            tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mV_t, self.sKV_layout, (self.tile_n, self.tile_hdim), 1
            )
            tma_atom_Q, tma_tensor_Q = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mQ_t, cute.select(self.sQ_layout, mode=[0, 1]), (self.tile_m, self.tile_hdim), 1
            )
            tma_atom_dO, tma_tensor_dO = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mdO_t, cute.select(self.sdO_layout, mode=[0, 1]), (self.tile_m, self.tile_hdim), 1
            )
            tma_atom_R, tma_tensor_R = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mR_t, cute.select(self.sR_layout, mode=[0, 1]), (self.tile_m, self.d_rel), 1
            )
            tma_atom_P, tma_tensor_P = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mP, self.sP_chunk_layout, (self.d_rel, 32), 1
            )
            tma_atom_dK, tma_tensor_dK = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mdK_t, self.sKV_layout, (self.tile_n, self.tile_hdim), 1
            )
            tma_atom_dV, tma_tensor_dV = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mdV_t, self.sKV_layout, (self.tile_n, self.tile_hdim), 1
            )

            self.tma_bytes_KV = 2 * cute.size_in_bytes(self.dtype, self.sKV_layout)
            self.tma_bytes_Q = cute.size_in_bytes(self.dtype, cute.select(self.sQ_layout, mode=[0, 1]))
            self.tma_bytes_dO = cute.size_in_bytes(self.dtype, cute.select(self.sdO_layout, mode=[0, 1]))
            self.tma_bytes_RP = cute.size_in_bytes(
                self.dtype, cute.select(self.sR_layout, mode=[0, 1])
            ) + self.p_chunks_per_stage * cute.size_in_bytes(self.dtype, self.sP_chunk_layout)

            seq_len = cute.size(mK_t.shape[0])
            num_kv_heads = cute.size(mK_t.shape[2])
            batch_size = cute.size(mK_t.shape[3])
            num_n_blocks = cute.ceil_div(seq_len, self.tile_n)
            n_group_size = cutlass.min(Int32(16), num_n_blocks)
            num_n_groups = cute.ceil_div(num_n_blocks, n_group_size)
            grid_dim = (188, 1, 1) if const_expr(self.lpt) else (n_group_size, num_kv_heads * batch_size, num_n_groups)

            qk_scale_log2 = Float32(softmax_scale * _LOG2E)
            ds_extent = cute.size(mDS.shape[3]) if const_expr(mDS is not None) else cute.size(mP.shape[1])
            self.kernel(
                tma_tensor_Q,
                tma_tensor_K,
                tma_tensor_V,
                tma_tensor_R,
                tma_tensor_P,
                tma_tensor_dO,
                mLSE,
                mDelta,
                tma_tensor_dK,
                tma_tensor_dV,
                mDS,
                mFirstK,
                mLastQ,
                mValid,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_V,
                tma_atom_R,
                tma_atom_P,
                tma_atom_dO,
                tma_atom_dK,
                tma_atom_dV,
                Float32(softmax_scale),
                qk_scale_log2,
                Int32(seq_len),
                Int32(cute.size(mP.shape[1])),
                Int32(ds_extent),
                Int32(num_kv_heads),
                Int32(num_n_blocks),
                Int32(n_group_size),
                self.sKV_2s_layout,
                self.sQ_layout,
                self.sdO_layout,
                self.sR_layout,
                self.sP_chunks_layout,
                self.sScratch_layout,
                tiled_mma_kq,
                tiled_mma_dkv,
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
            mdK: cute.Tensor,
            mdV: cute.Tensor,
            mDS: Optional[cute.Tensor],  # noqa: UP045 - CuTe DSL requires this spelling.
            mFirstK: cute.Tensor,
            mLastQ: cute.Tensor,
            mValid: Optional[cute.Tensor],  # noqa: UP045 - CuTe DSL requires this spelling.
            tma_atom_Q: cute.CopyAtom,
            tma_atom_K: cute.CopyAtom,
            tma_atom_V: cute.CopyAtom,
            tma_atom_R: cute.CopyAtom,
            tma_atom_P: cute.CopyAtom,
            tma_atom_dO: cute.CopyAtom,
            tma_atom_dK: cute.CopyAtom,
            tma_atom_dV: cute.CopyAtom,
            softmax_scale: Float32,
            qk_scale_log2: Float32,
            seq_len: Int32,
            extent: Int32,
            ds_extent: Int32,
            num_kv_heads: Int32,
            num_n_blocks: Int32,
            n_group_size: Int32,
            sKV_2s_layout: cute.ComposedLayout,
            sQ_layout: cute.ComposedLayout,
            sdO_layout: cute.ComposedLayout,
            sR_layout: cute.ComposedLayout,
            sP_chunks_layout: cute.ComposedLayout,
            sScratch_layout: cute.ComposedLayout,
            tiled_mma_kq: cute.TiledMma,
            tiled_mma_dkv: cute.TiledMma,
            SharedStorage: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            n_local, bh_grid, n_group = cute.arch.block_idx()
            num_jobs = num_n_blocks * num_kv_heads * cute.size(mK.shape[3])
            num_waves = cute.ceil_div(num_jobs, 188) if const_expr(self.lpt) else Int32(1)
            for wave in cutlass.range(num_waves, unroll=1):
                if const_expr(self.lpt):
                    work_id = n_local + wave * 188
                    bh_kv = work_id // num_n_blocks
                    n_index = work_id % num_n_blocks
                    n_block = n_index
                    is_active_n = work_id < num_jobs
                else:
                    bh_kv = bh_grid
                    n_block = n_group * n_group_size + n_local
                    is_active_n = n_block < num_n_blocks
                batch_idx = bh_kv // num_kv_heads
                kv_head_idx = bh_kv % num_kv_heads

                if warp_idx == self.tma_warp_id:
                    for tma_atom in (
                        tma_atom_Q,
                        tma_atom_K,
                        tma_atom_V,
                        tma_atom_R,
                        tma_atom_P,
                        tma_atom_dO,
                        tma_atom_dK,
                        tma_atom_dV,
                    ):
                        cpasync.prefetch_descriptor(tma_atom)

                smem = cutlass.utils.SmemAllocator()
                storage = smem.allocate(SharedStorage)

                tma_group = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
                mma_group = cutlass.pipeline.CooperativeGroup(
                    cutlass.pipeline.Agent.Thread, self.num_mma_warps
                )
                pipeline_kv = pipeline_custom.PipelineTmaAsync.create(
                    barrier_storage=storage.mbar_ptr_KV.data_ptr(),
                    num_stages=1,
                    producer_group=tma_group,
                    consumer_group=mma_group,
                    tx_count=self.tma_bytes_KV,
                    defer_sync=True,
                )
                pipeline_q = pipeline_custom.PipelineTmaAsync.create(
                    barrier_storage=storage.mbar_ptr_Q.data_ptr(),
                    num_stages=self.num_stages,
                    producer_group=tma_group,
                    consumer_group=mma_group,
                    tx_count=self.tma_bytes_Q,
                    defer_sync=True,
                )
                pipeline_do = pipeline_custom.PipelineTmaAsync.create(
                    barrier_storage=storage.mbar_ptr_dO.data_ptr(),
                    num_stages=self.num_stages,
                    producer_group=tma_group,
                    consumer_group=mma_group,
                    tx_count=self.tma_bytes_dO,
                    defer_sync=True,
                )
                pipeline_rp = pipeline_custom.PipelineTmaAsync.create(
                    barrier_storage=storage.mbar_ptr_RP.data_ptr(),
                    num_stages=self.num_stages,
                    producer_group=tma_group,
                    consumer_group=mma_group,
                    tx_count=self.tma_bytes_RP,
                    defer_sync=True,
                )
                pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

                sKV = storage.sQ.get_tensor(sKV_2s_layout.outer, swizzle=sKV_2s_layout.inner)
                sK = sKV[None, None, 0]
                sV = sKV[None, None, 1]
                sdK = sK
                sdV = sV

                sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
                sQt = layout_utils.transpose_view(sQ)
                sdO = storage.sdO.get_tensor(sdO_layout.outer, swizzle=sdO_layout.inner)
                sdOt = layout_utils.transpose_view(sdO)
                sR = storage.sR.get_tensor(sR_layout.outer, swizzle=sR_layout.inner)
                sP_chunks = storage.sP_chunks.get_tensor(
                    sP_chunks_layout.outer, swizzle=sP_chunks_layout.inner
                )
                sP_chunks_t = layout_utils.transpose_view(sP_chunks)

                k_start = n_block * self.tile_n
                last_n = cutlass.min(k_start + self.tile_n - 1, seq_len - 1)
                hi_q = Int32(mLastQ[batch_idx, last_n]) if is_active_n else Int32(-1)
                m_block_min = k_start // self.tile_m
                q_end = cutlass.min(hi_q + 1, seq_len)
                m_block_max = cute.ceil_div(q_end, self.tile_m)
                m_tiles = cutlass.max(m_block_max - m_block_min, Int32(0)) if is_active_n else Int32(0)
                ds_extent_blocks = ds_extent // self.tile_n
                slot_block = n_block & (ds_extent_blocks - 1)
                slot_start = slot_block * self.tile_n

                pipeline_init_wait(cluster_shape_mn=(1, 1))

                # Producer: WG2 (warps 8..11; warp 8 issues async TMA G2S).
                if warp_idx >= self.num_mma_warps:
                    cute.arch.setmaxregister_decrease(self.num_regs_load)
                    if warp_idx == self.tma_warp_id and is_active_n:
                        mK_cur = mK[None, None, kv_head_idx, batch_idx]
                        mV_cur = mV[None, None, kv_head_idx, batch_idx]
                        gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (n_block, 0))
                        gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdim), (n_block, 0))
                        load_K, _, _ = copy_utils.tma_get_copy_fn(
                            tma_atom_K, 0, cute.make_layout(1), gK, sK, single_stage=True
                        )
                        load_V, _, _ = copy_utils.tma_get_copy_fn(
                            tma_atom_V, 0, cute.make_layout(1), gV, sV, single_stage=True
                        )
                        kv_prod_state = pipeline_custom.make_pipeline_state(
                            cutlass.pipeline.PipelineUserType.Producer, 1
                        )
                        pipeline_kv.producer_acquire(kv_prod_state)
                        kv_bar = pipeline_kv.sync_object_full.get_barrier(0)
                        load_K(tma_bar_ptr=kv_bar)
                        load_V(tma_bar_ptr=kv_bar)

                        kv_prod_state.advance()
                        pipeline_kv.producer_acquire(kv_prod_state)

                        q_prod_state = pipeline_custom.make_pipeline_state(
                            cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                        )
                        do_prod_state = pipeline_custom.make_pipeline_state(
                            cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                        )
                        rp_prod_state = pipeline_custom.make_pipeline_state(
                            cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                        )

                        gP_all = cute.local_tile(mP, (self.d_rel, 32), (0, None))
                        load_P, _, _ = copy_utils.tma_get_copy_fn(
                            tma_atom_P, 0, cute.make_layout(1), gP_all, sP_chunks
                        )
                        max_p_chk = (extent // 32) - 1

                        for g in cutlass.range(self.qhead_per_kvhead, unroll=1):
                            head_idx = kv_head_idx * self.qhead_per_kvhead + g
                            mQ_cur = mQ[None, None, head_idx, batch_idx]
                            mdO_cur = mdO[None, None, head_idx, batch_idx]
                            mR_cur = mR[None, None, head_idx, batch_idx]
                            gQ = cute.local_tile(mQ_cur, (self.tile_m, self.tile_hdim), (None, 0))
                            gdO = cute.local_tile(mdO_cur, (self.tile_m, self.tile_hdim), (None, 0))
                            gR = cute.local_tile(mR_cur, (self.tile_m, self.d_rel), (None, 0))
                            load_Q, _, _ = copy_utils.tma_get_copy_fn(
                                tma_atom_Q, 0, cute.make_layout(1), gQ, sQ
                            )
                            load_dO, _, _ = copy_utils.tma_get_copy_fn(
                                tma_atom_dO, 0, cute.make_layout(1), gdO, sdO
                            )
                            load_R, _, _ = copy_utils.tma_get_copy_fn(
                                tma_atom_R, 0, cute.make_layout(1), gR, sR
                            )

                            for m_it in cutlass.range(m_tiles, unroll=1):
                                mb = m_block_min + m_it
                                q_start = mb * self.tile_m

                                pipeline_q.producer_acquire(q_prod_state)
                                load_Q(
                                    src_idx=mb,
                                    dst_idx=q_prod_state.index,
                                    tma_bar_ptr=pipeline_q.sync_object_full.get_barrier(
                                        q_prod_state.index
                                    ),
                                )
                                q_prod_state.advance()

                                if const_expr(self.window_fits_extent) or (
                                    q_start - (k_start + self.tile_n - 1) < extent
                                ):
                                    pipeline_rp.producer_acquire(rp_prod_state)
                                    rp_bar = pipeline_rp.sync_object_full.get_barrier(
                                        rp_prod_state.index
                                    )
                                    load_R(
                                        src_idx=mb, dst_idx=rp_prod_state.index, tma_bar_ptr=rp_bar
                                    )
                                    p_chk_base = (
                                        (mb - n_block - 1) * 2
                                        if const_expr(self.num_wgs == 2)
                                        else (mb * 2) - n_block - 1
                                    )
                                    dst_base = rp_prod_state.index * self.p_chunks_per_stage
                                    for ci in cutlass.range_constexpr(self.p_chunks_per_stage):
                                        safe_pc = cutlass.max(
                                            Int32(0), cutlass.min(p_chk_base + ci, max_p_chk)
                                        )
                                        load_P(
                                            src_idx=safe_pc,
                                            dst_idx=dst_base + ci,
                                            tma_bar_ptr=rp_bar,
                                        )
                                    rp_prod_state.advance()

                                pipeline_do.producer_acquire(do_prod_state)
                                load_dO(
                                    src_idx=mb,
                                    dst_idx=do_prod_state.index,
                                    tma_bar_ptr=pipeline_do.sync_object_full.get_barrier(
                                        do_prod_state.index
                                    ),
                                )
                                do_prod_state.advance()

                # Consumers: 1 WG (tile_n=32) or 2 WG Ping-Pong (tile_n=64) MMA.
                else:
                    cute.arch.setmaxregister_increase(self.num_regs_mma)
                    tidx, _, _ = cute.arch.thread_idx()
                    if const_expr(self.num_wgs == 2):
                        wg_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_wg)
                        tidx_wg = tidx % self.num_threads_per_wg
                        sK_wg = cute.local_tile(sK, (32, self.tile_hdim), (wg_idx, 0))
                        sV_wg = cute.local_tile(sV, (32, self.tile_hdim), (wg_idx, 0))
                    else:
                        wg_idx = Int32(0)
                        tidx_wg = tidx
                        sK_wg = sK
                        sV_wg = sV

                    thr_mma_kq = tiled_mma_kq.get_slice(tidx_wg)
                    thr_mma_dkv = tiled_mma_dkv.get_slice(tidx_wg)

                    sScratch = storage.sScratch.get_tensor(
                        sScratch_layout.outer, swizzle=sScratch_layout.inner
                    )
                    sScr0 = sScratch[None, None, wg_idx * 2]
                    sScr1 = sScratch[None, None, wg_idx * 2 + 1]
                    sP_wg = sScr0
                    sdS_wg = sScr1
                    vec_q_layout = cute.make_layout((self.num_wgs, self.tile_m), stride=(self.tile_m, 1))
                    sLSE_wg = storage.sLSE.get_tensor(vec_q_layout)[wg_idx, None]
                    sDelta_wg = storage.sDelta.get_tensor(vec_q_layout)[wg_idx, None]
                    sFirstK_wg = storage.sFirstK.get_tensor(vec_q_layout)[wg_idx, None]

                    rK = thr_mma_kq.make_fragment_A(thr_mma_kq.partition_A(sK_wg))
                    rV = thr_mma_kq.make_fragment_A(thr_mma_kq.partition_A(sV_wg))
                    rQ_kq = thr_mma_kq.make_fragment_B(thr_mma_kq.partition_B(sQ[None, None, 0]))
                    rdO_kq = thr_mma_kq.make_fragment_B(thr_mma_kq.partition_B(sdO[None, None, 0]))

                    acc_dK = cute.make_rmem_tensor(
                        thr_mma_dkv.partition_shape_C((32, self.tile_hdim)), Float32
                    )
                    acc_dV = cute.make_rmem_tensor(
                        thr_mma_dkv.partition_shape_C((32, self.tile_hdim)), Float32
                    )
                    acc_dK.fill(0.0)
                    acc_dV.fill(0.0)

                    acc_ST = cute.make_rmem_tensor(
                        thr_mma_kq.partition_shape_C((32, self.tile_m)), Float32
                    )
                    acc_dPT = cute.make_rmem_tensor(
                        thr_mma_kq.partition_shape_C((32, self.tile_m)), Float32
                    )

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

                    smem_thr_K = utils.make_tiled_copy_A(smem_atom_Kmajor, tiled_mma_kq).get_slice(
                        tidx_wg
                    )
                    smem_thr_Q_kq = utils.make_tiled_copy_B(smem_atom_Kmajor, tiled_mma_kq).get_slice(
                        tidx_wg
                    )
                    smem_thr_dO_kq = utils.make_tiled_copy_B(smem_atom_Kmajor, tiled_mma_kq).get_slice(
                        tidx_wg
                    )
                    smem_thr_R = utils.make_tiled_copy_A(smem_atom_R, tiled_mma_kq).get_slice(tidx_wg)
                    smem_thr_P_rp = utils.make_tiled_copy_B(smem_atom_Mmajor, tiled_mma_kq).get_slice(
                        tidx_wg
                    )
                    smem_thr_st_C = cute.make_tiled_copy_C(smem_store_C, tiled_mma_kq).get_slice(
                        tidx_wg
                    )

                    smem_thr_P_dkv = utils.make_tiled_copy_A(
                        smem_atom_Kmajor, tiled_mma_dkv
                    ).get_slice(tidx_wg)
                    smem_thr_dO_dkv = utils.make_tiled_copy_B(
                        smem_atom_Mmajor, tiled_mma_dkv
                    ).get_slice(tidx_wg)
                    smem_thr_Q_dkv = utils.make_tiled_copy_B(
                        smem_atom_Mmajor, tiled_mma_dkv
                    ).get_slice(tidx_wg)

                    tSsQ_kq = smem_thr_Q_kq.partition_S(sQ)
                    tSsdO_kq = smem_thr_dO_kq.partition_S(sdO)
                    tSsP_dkv = smem_thr_P_dkv.partition_S(sP_wg)
                    tSsdS_dkv = smem_thr_P_dkv.partition_S(sdS_wg)
                    tSsdO_dkv = smem_thr_dO_dkv.partition_S(sdOt)
                    tSsQ_dkv = smem_thr_Q_dkv.partition_S(sQt)

                    tOrP_dkv = thr_mma_dkv.make_fragment_A(thr_mma_dkv.partition_A(sP_wg))
                    tOrdO_dkv = thr_mma_dkv.make_fragment_B(
                        thr_mma_dkv.partition_B(sdOt[None, None, 0])
                    )
                    tOrQ_dkv = thr_mma_dkv.make_fragment_B(thr_mma_dkv.partition_B(sQt[None, None, 0]))

                    sR_h0_0 = cute.local_tile(sR[None, None, 0], (32, self.d_rel), (0, 0))
                    sP_chk_0 = sP_chunks_t[None, None, 0]
                    rR_rp = thr_mma_kq.make_fragment_A(thr_mma_kq.partition_A(sR_h0_0))
                    rP_rp = thr_mma_kq.make_fragment_B(thr_mma_kq.partition_B(sP_chk_0))

                    kv_cons_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Consumer, 1
                    )
                    if is_active_n:
                        pipeline_kv.consumer_wait(kv_cons_state)
                        cute.copy(smem_atom_Kmajor, smem_thr_K.partition_S(sK_wg), smem_thr_K.retile(rK))
                        cute.copy(smem_atom_Kmajor, smem_thr_K.partition_S(sV_wg), smem_thr_K.retile(rV))
                        cute.arch.sync_warp()
                        pipeline_kv.consumer_release(kv_cons_state)

                    cST = cute.make_identity_tensor((32, self.tile_m))
                    tScST_mn = layout_utils.reshape_acc_to_mn(thr_mma_kq.partition_C(cST))
                    num_k_rows = cute.size(tScST_mn.shape[0])
                    num_q_cols = cute.size(tScST_mn.shape[1])
                    k_row_32_sub = cute.make_rmem_tensor(num_k_rows, Int32)
                    k_row_idx = cute.make_rmem_tensor(num_k_rows, Int32)
                    k_valid = cute.make_rmem_tensor(num_k_rows, Int32)
                    for rk in cutlass.range_constexpr(num_k_rows):
                        n_loc = Int32(tScST_mn[rk, 0][0])
                        kr = k_start + wg_idx * 32 + n_loc
                        k_row_32_sub[rk] = 32 - n_loc
                        k_row_idx[rk] = kr
                        if kr < seq_len:
                            if const_expr(self.has_valid_mask):
                                k_valid[rk] = Int32(Int32(mValid[batch_idx, kr]) > 0)
                            else:
                                k_valid[rk] = Int32(1)
                        else:
                            k_valid[rk] = Int32(0)

                    q_cons_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                    )
                    do_cons_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                    )
                    rp_cons_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                    )

                    rC_bf16 = cute.make_rmem_tensor_like(acc_ST, self.dtype)

                    if const_expr(self.num_wgs == 2):  # noqa: SIM102
                        if m_tiles > 0:  # noqa: SIM102
                            if wg_idx == 1:
                                cute.arch.barrier_arrive(
                                    barrier_id=_BARRIER_SCHED_WG0, number_of_threads=self.num_mma_threads
                                )

                    for g in cutlass.range(self.qhead_per_kvhead, unroll=1):
                        head_idx = kv_head_idx * self.qhead_per_kvhead + g
                        for m_it in cutlass.range(m_tiles, unroll=1):
                            mb = m_block_min + m_it
                            q_start = mb * self.tile_m

                            # Hoist LSE / Delta / FirstK global loads to top of m_it to overlap with R@P + K@Q^T + V@dO^T.
                            lse_reg = Float32(0.0)
                            delta_reg = Float32(0.0)
                            fk_reg = seq_len
                            if tidx_wg < self.tile_m:
                                q_load = q_start + tidx_wg
                                if q_load < seq_len:
                                    lse_reg = Float32(mLSE[batch_idx, head_idx, q_load])
                                    delta_reg = Float32(mDelta[batch_idx, head_idx, q_load])
                                    fk_reg = Int32(mFirstK[batch_idx, q_load])

                            need_bias = const_expr(self.window_fits_extent) or (
                                q_start - (k_start + self.tile_n - 1) < extent
                            )
                            if need_bias:
                                acc_B32 = cute.make_rmem_tensor(
                                    thr_mma_kq.partition_shape_C((32, 32)), Float32
                                )
                                rB32_bf16 = cute.make_rmem_tensor_like(acc_B32, self.dtype)
                                pipeline_rp.consumer_wait(rp_cons_state)
                                rp_st = rp_cons_state.index
                                sR_st = sR[None, None, rp_st]
                                p_st_base = rp_st * self.p_chunks_per_stage
                                c0 = p_st_base + ((1 - wg_idx) if const_expr(self.num_wgs == 2) else 0)
                                c1 = c0 + 1
                                c2 = c0 + 2

                                sScr0_L = cute.local_tile(sScr0, (32, 32), (0, 0))
                                sScr0_R = cute.local_tile(sScr0, (32, 32), (0, 1))
                                sScr1_L = cute.local_tile(sScr1, (32, 32), (0, 0))
                                sScr1_R = cute.local_tile(sScr1, (32, 32), (0, 1))

                                sR_h0 = cute.local_tile(sR_st, (32, self.d_rel), (0, 0))
                                cute.copy(
                                    smem_atom_R, smem_thr_R.partition_S(sR_h0), smem_thr_R.retile(rR_rp)
                                )
                                cute.copy(
                                    smem_atom_Mmajor,
                                    smem_thr_P_rp.partition_S(sP_chunks_t[None, None, c0]),
                                    smem_thr_P_rp.retile(rP_rp),
                                )
                                acc_B32.fill(0.0)
                                cute.gemm(tiled_mma_kq, acc_B32, rR_rp, rP_rp, acc_B32)
                                utils.cvt_f16(acc_B32, rB32_bf16)
                                cute.copy(
                                    smem_store_C,
                                    smem_thr_st_C.retile(rB32_bf16),
                                    smem_thr_st_C.partition_D(sScr0_L),
                                )

                                cute.copy(
                                    smem_atom_Mmajor,
                                    smem_thr_P_rp.partition_S(sP_chunks_t[None, None, c1]),
                                    smem_thr_P_rp.retile(rP_rp),
                                )
                                acc_B32.fill(0.0)
                                cute.gemm(tiled_mma_kq, acc_B32, rR_rp, rP_rp, acc_B32)
                                utils.cvt_f16(acc_B32, rB32_bf16)
                                cute.copy(
                                    smem_store_C,
                                    smem_thr_st_C.retile(rB32_bf16),
                                    smem_thr_st_C.partition_D(sScr0_R),
                                )

                                sR_h1 = cute.local_tile(sR_st, (32, self.d_rel), (1, 0))
                                cute.copy(
                                    smem_atom_R, smem_thr_R.partition_S(sR_h1), smem_thr_R.retile(rR_rp)
                                )
                                acc_B32.fill(0.0)
                                cute.gemm(tiled_mma_kq, acc_B32, rR_rp, rP_rp, acc_B32)
                                utils.cvt_f16(acc_B32, rB32_bf16)
                                cute.copy(
                                    smem_store_C,
                                    smem_thr_st_C.retile(rB32_bf16),
                                    smem_thr_st_C.partition_D(sScr1_L),
                                )

                                cute.copy(
                                    smem_atom_Mmajor,
                                    smem_thr_P_rp.partition_S(sP_chunks_t[None, None, c2]),
                                    smem_thr_P_rp.retile(rP_rp),
                                )
                                acc_B32.fill(0.0)
                                cute.gemm(tiled_mma_kq, acc_B32, rR_rp, rP_rp, acc_B32)
                                utils.cvt_f16(acc_B32, rB32_bf16)
                                cute.copy(
                                    smem_store_C,
                                    smem_thr_st_C.retile(rB32_bf16),
                                    smem_thr_st_C.partition_D(sScr1_R),
                                )

                                cute.arch.sync_warp()
                                pipeline_rp.consumer_release(rp_cons_state)
                                rp_cons_state.advance()

                            # Ping-pong Tensor Core turn: K @ Q^T and V @ dO^T.
                            if const_expr(self.num_wgs == 2):
                                cute.arch.barrier(
                                    barrier_id=_BARRIER_SCHED_WG0 + wg_idx,
                                    number_of_threads=self.num_mma_threads,
                                )
                            pipeline_q.consumer_wait(q_cons_state)
                            acc_ST.fill(0.0)
                            sm80_utils.gemm_rs(
                                thr_mma_kq,
                                acc_ST,
                                rK,
                                rQ_kq,
                                tSsQ_kq[None, None, None, q_cons_state.index],
                                smem_thr_Q_kq,
                            )
                            pipeline_do.consumer_wait(do_cons_state)
                            acc_dPT.fill(0.0)
                            sm80_utils.gemm_rs(
                                thr_mma_kq,
                                acc_dPT,
                                rV,
                                rdO_kq,
                                tSsdO_kq[None, None, None, do_cons_state.index],
                                smem_thr_dO_kq,
                            )
                            if const_expr(self.num_wgs == 2):
                                cute.arch.barrier_arrive(
                                    barrier_id=_BARRIER_SCHED_WG0 + (1 - wg_idx),
                                    number_of_threads=self.num_mma_threads,
                                )

                            if tidx_wg < self.tile_m:
                                sLSE_wg[tidx_wg] = lse_reg
                                sDelta_wg[tidx_wg] = delta_reg
                                sFirstK_wg[tidx_wg] = fk_reg
                            cute.arch.barrier(
                                barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                number_of_threads=self.num_threads_per_wg,
                            )
                            acc_ST.store(acc_ST.load() * qk_scale_log2)
                            acc_ST_mn = layout_utils.reshape_acc_to_mn(acc_ST)
                            acc_dPT_mn = layout_utils.reshape_acc_to_mn(acc_dPT)
                            # The largest first_k of a tile is its last query's (cummax on document starts/window).
                            # A full query tile in that key's band needs no per-element validity predicates.
                            interior = (
                                (k_start + self.tile_n <= seq_len)
                                and (q_start + self.tile_m <= seq_len)
                                and (q_start >= k_start + self.tile_n - 1)
                                and (sFirstK_wg[self.tile_m - 1] <= k_start)
                            ) if const_expr(self.interior_fast and not self.has_valid_mask) else False

                            if interior:
                                bias_all = q_start + self.tile_m - 1 - k_start < extent
                                for cq in cutlass.range_constexpr(num_q_cols):
                                    m_loc = Int32(tScST_mn[0, cq][1])
                                    qc = q_start + m_loc
                                    lse2 = sLSE_wg[m_loc]
                                    di = sDelta_wg[m_loc]
                                    m_sub = m_loc & 31
                                    scr_st = wg_idx * 2 + (m_loc >> 5)
                                    for rk in cutlass.range_constexpr(num_k_rows):
                                        s_val = acc_ST_mn[rk, cq]
                                        if need_bias:
                                            d_col = m_sub + k_row_32_sub[rk]
                                            if const_expr(self.window_fits_extent):  # noqa: SIM114
                                                rel = Float32(sScratch[m_sub, d_col, scr_st])
                                                s_val = s_val + rel * Float32(_LOG2E)
                                            elif bias_all or qc - k_row_idx[rk] < extent:
                                                rel = Float32(sScratch[m_sub, d_col, scr_st])
                                                s_val = s_val + rel * Float32(_LOG2E)
                                        p_val = cute.math.exp2(s_val - lse2, fastmath=True)
                                        ds_val = p_val * (acc_dPT_mn[rk, cq] - di)
                                        acc_ST_mn[rk, cq] = p_val
                                        acc_dPT_mn[rk, cq] = ds_val
                            else:
                                for cq in cutlass.range_constexpr(num_q_cols):
                                    m_loc = Int32(tScST_mn[0, cq][1])
                                    qc = q_start + m_loc
                                    if qc < seq_len:
                                        lse2 = sLSE_wg[m_loc]
                                        di = sDelta_wg[m_loc]
                                        fk = sFirstK_wg[m_loc]
                                        m_sub = m_loc & 31
                                        scr_st = wg_idx * 2 + (m_loc >> 5)
                                        for rk in cutlass.range_constexpr(num_k_rows):
                                            kr = k_row_idx[rk]
                                            ok = (k_valid[rk] != 0) and (kr <= qc) and (kr >= fk)
                                            s_val = acc_ST_mn[rk, cq]
                                            if need_bias:
                                                d_col = m_sub + k_row_32_sub[rk]
                                                if const_expr(self.window_fits_extent):  # noqa: SIM114
                                                    rel = Float32(sScratch[m_sub, d_col, scr_st])
                                                    s_val = s_val + rel * Float32(_LOG2E)
                                                elif qc - kr < extent:
                                                    rel = Float32(sScratch[m_sub, d_col, scr_st])
                                                    s_val = s_val + rel * Float32(_LOG2E)
                                            p_val = (
                                                cute.math.exp2(s_val - lse2, fastmath=True)
                                                if ok
                                                else Float32(0.0)
                                            )
                                            ds_val = p_val * (acc_dPT_mn[rk, cq] - di)
                                            acc_ST_mn[rk, cq] = p_val
                                            acc_dPT_mn[rk, cq] = ds_val
                                    else:
                                        for rk in cutlass.range_constexpr(num_k_rows):
                                            acc_ST_mn[rk, cq] = Float32(0.0)
                                            acc_dPT_mn[rk, cq] = Float32(0.0)

                            if need_bias:
                                cute.arch.barrier(
                                    barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                    number_of_threads=self.num_threads_per_wg,
                                )

                            utils.cvt_f16(acc_ST, rC_bf16)
                            cute.copy(
                                smem_store_C,
                                smem_thr_st_C.retile(rC_bf16),
                                smem_thr_st_C.partition_D(sP_wg),
                            )
                            utils.cvt_f16(acc_dPT, rC_bf16)
                            cute.copy(
                                smem_store_C,
                                smem_thr_st_C.retile(rC_bf16),
                                smem_thr_st_C.partition_D(sdS_wg),
                            )
                            cute.arch.barrier(
                                barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                number_of_threads=self.num_threads_per_wg,
                            )

                            sm80_utils.gemm(
                                tiled_mma_dkv,
                                acc_dV,
                                tOrP_dkv,
                                tOrdO_dkv,
                                tSsP_dkv,
                                tSsdO_dkv[None, None, None, do_cons_state.index],
                                smem_thr_P_dkv,
                                smem_thr_dO_dkv,
                            )
                            cute.arch.sync_warp()
                            pipeline_do.consumer_release(do_cons_state)
                            do_cons_state.advance()

                            sm80_utils.gemm(
                                tiled_mma_dkv,
                                acc_dK,
                                tOrP_dkv,
                                tOrQ_dkv,
                                tSsdS_dkv,
                                tSsQ_dkv[None, None, None, q_cons_state.index],
                                smem_thr_P_dkv,
                                smem_thr_Q_dkv,
                            )
                            cute.arch.sync_warp()
                            pipeline_q.consumer_release(q_cons_state)
                            q_cons_state.advance()

                            if const_expr(self.write_ds and self.window_fits_extent and mDS is not None):
                                hi_fk_loc = cutlass.min(self.tile_m - 1, seq_len - 1 - q_start)
                                hi_fk = sFirstK_wg[hi_fk_loc]
                                is_interior = (
                                    (k_start + self.tile_n <= seq_len)
                                    and (k_start + self.tile_n - 1 <= q_start)
                                    and (k_start >= hi_fk)
                                )
                                q_sub = tidx_wg // 4
                                k_sub = (tidx_wg % 4) * 8
                                k_col = wg_idx * 32 + k_sub
                                g_k = k_start + k_col
                                g_slot = slot_start + k_col
                                atom_g128 = cute.make_copy_atom(
                                    cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=128
                                )
                                mDS_8 = cute.logical_divide(mDS, (None, None, None, 8))
                                g_slot_8 = g_slot // 8
                                for half in cutlass.range_constexpr(2):
                                    qr = q_sub + half * 32
                                    gq = q_start + qr
                                    if (gq < seq_len) and (g_k <= gq) and (g_k < seq_len):
                                        fk_q = Int32(0) if is_interior else sFirstK_wg[qr]
                                        if is_interior or (
                                            (g_k + 7 <= gq) and (g_k >= fk_q) and (g_k + 7 < seq_len)
                                        ):
                                            v_vec = cute.make_rmem_tensor((8,), self.dtype)
                                            for j in cutlass.range_constexpr(8):
                                                v_vec[j] = sdS_wg[k_sub + j, qr]
                                            cute.copy(
                                                atom_g128,
                                                v_vec,
                                                mDS_8[batch_idx, gq, head_idx, (None, g_slot_8)],
                                            )
                                        elif g_k + 7 >= fk_q:
                                            for j in cutlass.range(8, unroll=1):
                                                gk = g_k + j
                                                if (gk < seq_len) and (gk <= gq) and (gk >= fk_q):
                                                    mDS[batch_idx, gq, head_idx, g_slot + j] = sdS_wg[
                                                        k_sub + j, qr
                                                    ]
                            cute.arch.barrier(
                                barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                number_of_threads=self.num_threads_per_wg,
                            )

                    # Epilogue: scale dK by softmax_scale, store dK/dV via StMatrix -> TMA S2G.
                    if is_active_n:
                        acc_dK.store(acc_dK.load() * softmax_scale)
                        rdK = cute.make_rmem_tensor_like(acc_dK, self.dtype)
                        rdV = cute.make_rmem_tensor_like(acc_dV, self.dtype)
                        utils.cvt_f16(acc_dK, rdK)
                        utils.cvt_f16(acc_dV, rdV)

                        cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)
                        smem_thr_st_dkv = cute.make_tiled_copy_C(smem_store_C, tiled_mma_dkv).get_slice(
                            tidx_wg
                        )
                        if const_expr(self.num_wgs == 2):
                            sdK_wg = cute.local_tile(sdK, (32, self.tile_hdim), (wg_idx, 0))
                            sdV_wg = cute.local_tile(sdV, (32, self.tile_hdim), (wg_idx, 0))
                        else:
                            sdK_wg = sdK
                            sdV_wg = sdV
                        cute.copy(
                            smem_store_C, smem_thr_st_dkv.retile(rdK), smem_thr_st_dkv.partition_D(sdK_wg)
                        )
                        cute.copy(
                            smem_store_C, smem_thr_st_dkv.retile(rdV), smem_thr_st_dkv.partition_D(sdV_wg)
                        )
                        cute.arch.fence_view_async_shared()
                        cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)

                        if warp_idx == 0:
                            mdK_cur = mdK[None, None, kv_head_idx, batch_idx]
                            mdV_cur = mdV[None, None, kv_head_idx, batch_idx]
                            gdK = cute.local_tile(mdK_cur, (self.tile_n, self.tile_hdim), (n_block, 0))
                            gdV = cute.local_tile(mdV_cur, (self.tile_n, self.tile_hdim), (n_block, 0))
                            store_dK, _, _ = copy_utils.tma_get_copy_fn(
                                tma_atom_dK, 0, cute.make_layout(1), sdK, gdK, single_stage=True
                            )
                            store_dV, _, _ = copy_utils.tma_get_copy_fn(
                                tma_atom_dV, 0, cute.make_layout(1), sdV, gdV, single_stage=True
                            )
                            store_dK()
                            store_dV()
                            cute.arch.cp_async_bulk_commit_group()
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                if const_expr(self.lpt):
                    cute.arch.barrier(barrier_id=_BARRIER_WORK, number_of_threads=self.num_threads)

    _KERNEL_CLASS = Sm120WarpSpecFactoredBwdDkDv
    return _KERNEL_CLASS


def _torch_to_cutlass_dtype(dtype: torch.dtype):
    import cutlass  # noqa: PLC0415

    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    raise ValueError(f"Unsupported dtype for Sm120WarpSpecFactoredBwdDkDv: {dtype}")


def _select_dkdv_tile_n(seq_len: int, num_kv_heads: int, batch_size: int) -> int:
    num_n_blocks_64 = (seq_len + WARPSPEC_DKDV_TILE_N - 1) // WARPSPEC_DKDV_TILE_N
    return 32 if num_n_blocks_64 * num_kv_heads * batch_size <= 192 else WARPSPEC_DKDV_TILE_N


def compile_sm120_warpspec_factored_dkdv(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    window_fits_extent: bool,
    write_ds: bool,
    has_valid_mask: bool,
    tile_n: int = WARPSPEC_DKDV_TILE_N,
    lpt: bool | None = None,
    interior_fast: bool | None = None,
    extra_options: str = "",
) -> Any:
    """Compile (or fetch cached) symbolic-shape TVM-FFI `Sm120WarpSpecFactoredBwdDkDv` kernel."""
    lpt = inkling_dkdv_lpt_enabled() if lpt is None else lpt
    interior_fast = inkling_dkdv_interior_fast_enabled() if interior_fast is None else interior_fast
    key = (dtype, head_dim, d_rel, gqa_groups, tile_n, window_fits_extent, write_ds, has_valid_mask, lpt, interior_fast)
    if not extra_options and key in _dkdv_compile_cache:
        return _dkdv_compile_cache[key]

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")

    def _compile() -> Any:
        import cutlass  # noqa: PLC0415
        import cutlass.cute as cute  # noqa: PLC0415
        from cutlass import Float32  # noqa: PLC0415
        from quack.compile_utils import make_fake_stream, make_fake_tensor  # noqa: PLC0415

        kernel_cls = _get_kernel_class()
        cutlass_dt = _torch_to_cutlass_dtype(dtype)
        op = kernel_cls(
            dtype=cutlass_dt,
            head_dim=head_dim,
            d_rel=d_rel,
            qhead_per_kvhead=gqa_groups,
            tile_m=WARPSPEC_DKDV_TILE_M,
            tile_n=tile_n,
            num_stages=2,
            has_valid_mask=has_valid_mask,
            window_fits_extent=window_fits_extent,
            write_ds=write_ds,
            lpt=lpt,
            interior_fast=interior_fast,
        )

        sym_b = cute.sym_int32()
        sym_h = cute.sym_int32()
        sym_hkv = cute.sym_int32()
        sym_s = cute.sym_int32()
        sym_e = cute.sym_int32(divisibility=tile_n)
        sym_ds_e = cute.sym_int32(divisibility=tile_n)

        mQ = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s, head_dim), divisibility=8)
        mK = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mV = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mR = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, d_rel), divisibility=8)
        mP = make_fake_tensor(cutlass_dt, (d_rel, sym_e), divisibility=8)
        mdO = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, head_dim), divisibility=8)
        mLSE = make_fake_tensor(Float32, (sym_b, sym_h, sym_s), divisibility=1)
        mDelta = make_fake_tensor(Float32, (sym_b, sym_h, sym_s), divisibility=1)
        mdK = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mdV = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mDS = (
            make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, sym_ds_e), divisibility=8)
            if write_ds
            else None
        )
        mFirstK = make_fake_tensor(cutlass.Int32, (sym_b, sym_s), divisibility=1, leading_dim=None)
        mLastQ = make_fake_tensor(cutlass.Int32, (sym_b, sym_s), divisibility=1, leading_dim=None)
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
            mdK,
            mdV,
            mDS,
            mFirstK,
            mLastQ,
            mValid,
            Float32(1.0 / math.sqrt(head_dim)),
            make_fake_stream(),
            options=opts,
        )

    if extra_options:
        return _compile()
    ensure_fa4_kernel_cache_env()
    compiled = load_or_compile_cute_dsl(
        "sm120_warpspec_factored_dkdv",
        (str(dtype), head_dim, d_rel, gqa_groups, tile_n, window_fits_extent, write_ds, has_valid_mask, lpt, interior_fast),
        [__file__],
        _compile,
    )
    _dkdv_compile_cache[key] = compiled
    return compiled


def _tma_aligned_128b(t: torch.Tensor) -> bool:
    return (
        t.stride(-1) == 1
        and (t.data_ptr() & 15) == 0
        and all((t.stride(i) & 7) == 0 for i in range(t.dim() - 1))
    )


def can_use_sm120_warpspec_factored_dkdv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    grad_k: torch.Tensor,
    grad_v: torch.Tensor,
    ds_bsh: torch.Tensor | None,
    first_k: torch.Tensor,
    last_q: torch.Tensor,
    valid: torch.Tensor | None,
    *,
    use_ring: bool,
    window_fits_extent: bool,
    write_ds: bool,
) -> bool:
    """Return True iff SM120 warp-specialized factored ``bwd_dkdv`` should execute."""
    mode = warpspec_dkdv_mode()
    if mode == "off":
        return False
    if write_ds and not (use_ring and window_fits_extent and ds_bsh is not None):
        return False
    if torch.compiler.is_compiling():
        return False
    if not query.is_cuda or not is_sm120_gpu(query.device):
        return False
    if not _check_cute_deps():
        return False
    if query.dtype not in _SUPPORTED_DTYPES:
        return False
    if (
        key.dtype != query.dtype
        or value.dtype != query.dtype
        or rel_states.dtype != query.dtype
        or proj.dtype != query.dtype
        or grad_out.dtype != query.dtype
        or grad_k.dtype != query.dtype
        or grad_v.dtype != query.dtype
        or lse.dtype != torch.float32
        or delta.dtype != torch.float32
        or first_k.dtype != torch.int32
        or last_q.dtype != torch.int32
    ):
        return False
    if write_ds and (ds_bsh is None or ds_bsh.dtype != query.dtype):
        return False
    if valid is not None and valid.dtype != torch.int8:
        return False

    B, H, S, D = query.shape
    H_KV = key.shape[1]
    D_REL, E = proj.shape
    if B <= 0 or H <= 0 or H_KV <= 0 or S <= 0 or H % H_KV != 0:
        return False
    if mode == "auto" and (B * S) < _WARPSPEC_DKDV_AUTO_MIN_TOKENS:
        return False
    if D not in _SUPPORTED_HEAD_DIMS or D_REL not in _SUPPORTED_D_RELS:
        return False
    if E < WARPSPEC_DKDV_TILE_N or (E & (E - 1)) != 0:
        return False
    if key.shape != (B, H_KV, S, D) or value.shape != (B, H_KV, S, D):
        return False
    if rel_states.shape != (B, S, H, D_REL) or grad_out.shape != (B, S, H, D):
        return False
    if lse.shape != (B, H, S) or delta.shape != (B, H, S):
        return False
    if grad_k.shape != (B, H_KV, S, D) or grad_v.shape != (B, H_KV, S, D):
        return False
    if first_k.shape != (B, S) or last_q.shape != (B, S):
        return False
    if valid is not None and valid.shape != (B, S):
        return False
    if write_ds:
        if ds_bsh is None or ds_bsh.dim() != 4 or ds_bsh.shape[:3] != (B, S, H):
            return False
        ds_E = ds_bsh.shape[3]
        if ds_E < WARPSPEC_DKDV_TILE_N or (ds_E & (ds_E - 1)) != 0 or ds_E > E:
            return False
    if lse.stride(-1) != 1 or delta.stride(-1) != 1:
        return False
    if not (
        _tma_aligned_128b(query)
        and _tma_aligned_128b(key)
        and _tma_aligned_128b(value)
        and _tma_aligned_128b(rel_states)
        and _tma_aligned_128b(proj)
        and _tma_aligned_128b(grad_out)
        and _tma_aligned_128b(grad_k)
        and _tma_aligned_128b(grad_v)
    ):
        return False
    if write_ds and (ds_bsh is None or not _tma_aligned_128b(ds_bsh)):
        return False
    if torch.cuda.is_current_stream_capturing():
        tile_n = _select_dkdv_tile_n(S, H_KV, B)
        cache_key = (
            query.dtype,
            D,
            D_REL,
            H // H_KV,
            tile_n,
            window_fits_extent,
            write_ds,
            valid is not None,
            inkling_dkdv_lpt_enabled(),
            inkling_dkdv_interior_fast_enabled(),
        )
        if cache_key not in _dkdv_compile_cache:
            return False
    return True


def launch_sm120_warpspec_factored_dkdv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    grad_k: torch.Tensor,
    grad_v: torch.Tensor,
    ds_bsh: torch.Tensor | None,
    first_k: torch.Tensor,
    last_q: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    *,
    window_fits_extent: bool,
    write_ds: bool,
) -> None:
    """Launch compiled SM120 warp-specialized factored ``bwd_dkdv`` kernel."""
    B, H, S, D = query.shape
    H_KV = key.shape[1]
    D_REL = proj.shape[0]
    tile_n = _select_dkdv_tile_n(S, H_KV, B)
    compiled = compile_sm120_warpspec_factored_dkdv(
        dtype=query.dtype,
        head_dim=D,
        d_rel=D_REL,
        gqa_groups=H // H_KV,
        window_fits_extent=window_fits_extent,
        write_ds=write_ds,
        has_valid_mask=valid is not None,
        tile_n=tile_n,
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
        grad_k,
        grad_v,
        ds_bsh if write_ds else None,
        first_k,
        last_q,
        valid,
        float(scaling),
    )


def warm_sm120_warpspec_factored_dkdv(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    device: torch.device,
) -> None:
    """Pre-compile symbolic SM120 warp-specialized factored ``bwd_dkdv`` kernels (sliding + full, unmasked + masked)."""
    if warpspec_dkdv_mode() == "off" or dtype not in _SUPPORTED_DTYPES:
        return
    if head_dim not in _SUPPORTED_HEAD_DIMS or d_rel not in _SUPPORTED_D_RELS:
        return
    if not is_sm120_gpu(device) or not _check_cute_deps():
        return
    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        for tile_n in (WARPSPEC_DKDV_TILE_N, 32):
            for window_fits_extent, write_ds in ((True, True), (True, False), (False, False)):
                for has_valid_mask in (False, True):
                    compile_sm120_warpspec_factored_dkdv(
                        dtype=dtype,
                        head_dim=head_dim,
                        d_rel=d_rel,
                        gqa_groups=gqa_groups,
                        window_fits_extent=window_fits_extent,
                        write_ds=write_ds,
                        has_valid_mask=has_valid_mask,
                        tile_n=tile_n,
                    )
