"""SM120 Q-stationary 12-warp TMA + 2-WG ping-pong CuTe-DSL full-layer attention bwd_dq + dR.

Computes exact BF16/FP16 ``dQ`` and optional rank-16 ``dR`` with on-the-fly ``R @ P`` for ``S > E``
full causal layers with zero global atomics and zero ``bias_bsh`` HBM buffer (95 KB SMEM).
"""

import logging
import math
import os
from typing import Any, Optional

import torch

from halo.env import (
    INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ,
    inkling_attn_dq_interior_fast_enabled,
    inkling_cute_full_dq_mode,
)
from halo.hardware import is_sm120_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env, load_or_compile_cute_dsl

logger = logging.getLogger(__name__)

WARPSPEC_BWD_DQ_TILE_M = 64
WARPSPEC_BWD_DQ_TILE_N = 64
_WARPSPEC_BWD_DQ_AUTO_MIN_TOKENS = 2048
_SUPPORTED_HEAD_DIMS = (128,)
_SUPPORTED_D_RELS = (16,)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_REACHABLE_GRAD_MASKS = ((True, True), (True, False), (False, True))
_LOG2E = 1.4426950408889634

# Named hardware barriers (16 available per CTA: 0..15; barrier 0 reserved by CuTe).
_BARRIER_SCHED_WG0 = 1
_BARRIER_SCHED_WG1 = 2
_BARRIER_WG0_LOCAL = 3
_BARRIER_WG1_LOCAL = 4
_BARRIER_EPI = 5

_cute_deps_available: bool | None = None
_kernel_class: type | None = None
_bwd_dq_compile_cache: dict[tuple[torch.dtype, int, int, int, bool, bool, bool, bool], Any] = {}


def cute_full_dq_mode() -> str:
    """Return normalized mode for ``HALO_INKLING_CUTE_FULL_DQ`` (``auto``/``on``/``off``)."""
    return inkling_cute_full_dq_mode()


def _check_cute_deps() -> bool:
    global _cute_deps_available
    if _cute_deps_available is not None:
        return _cute_deps_available
    try:
        if not torch.cuda.is_available():
            os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")
        ensure_fa4_kernel_cache_env()
        import cuda.bindings.driver  # noqa: F401, PLC0415
        import cutlass  # noqa: F401, PLC0415
        import cutlass.cute  # noqa: F401, PLC0415
        from flash_attn.cute import ampere_helpers, pipeline, utils  # noqa: F401, PLC0415
        from quack import compile_utils, copy_utils, layout_utils, sm90_utils  # noqa: F401, PLC0415

        _cute_deps_available = True
    except Exception:
        _cute_deps_available = False
    return _cute_deps_available


def _get_kernel_class() -> type:
    """Lazily define ``Sm120WarpSpecFactoredBwdDq`` so CPU-only environments import cleanly."""
    global _kernel_class
    if _kernel_class is not None:
        return _kernel_class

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

    class Sm120WarpSpecFactoredBwdDq:
        """SM120 Q-stationary 12-warp TMA + 2-WG Split-M ping-pong full-layer ``bwd(dQ, dR)``."""

        arch = 120

        def __init__(
            self,
            dtype: type[cutlass.Numeric] = cutlass.BFloat16,
            head_dim: int = 128,
            d_rel: int = 16,
            qhead_per_kvhead: int = 3,
            tile_m: int = WARPSPEC_BWD_DQ_TILE_M,
            tile_n: int = WARPSPEC_BWD_DQ_TILE_N,
            num_stages: int = 2,
            has_valid_mask: bool = False,
            compute_dq: bool = True,
            compute_dr: bool = True,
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
            self.compute_dq = compute_dq
            self.compute_dr = compute_dr
            self.interior_fast = interior_fast

            self.num_mma_warps = 8
            self.num_mma_threads = 256
            self.num_threads_per_wg = 128
            self.tma_warp_id = 8
            self.num_threads = 384
            self.num_regs_load = 40
            self.num_regs_mma = 232
            self.buffer_align_bytes = 1024

        def _setup_attributes(self):
            # Startup sQ (16 KB) and sdO (16 KB) alias sK[0] and sV[0] before K/V streaming begins;
            # epilogue sdQ (16 KB) aliases sK[0] after K streaming finishes.
            # sLSE/sDelta/sFirstK (768 B) fit inside the 1 KB header padding before 1024B-aligned sK.
            # Total SMEM: 1 (hdr+row_meta) + 32 (sK) + 32 (sV) + 2 (sR) + 8 (sP_chunks) + 16 (sScratch)
            # + 4 (sAccDR when compute_dr) = 95 KB (97,280 B <= 101,376 B SM120 cap).
            self.sRowMeta_layout = cute.make_layout((self.tile_m,), stride=(1,))
            self.dr_elems_per_thread = (32 * self.d_rel) // self.num_threads_per_wg
            self.sAccDR_layout = cute.make_layout(
                (2, self.num_threads_per_wg, self.dr_elems_per_thread),
                stride=(
                    self.num_threads_per_wg * self.dr_elems_per_thread,
                    1,
                    self.num_threads_per_wg,
                ),
            )
            self.sQ_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_hdim), stage=None
            )
            self.sK_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_hdim), stage=self.num_stages
            )
            self.sV_layout = sm90_utils.make_smem_layout(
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
                self.dtype, LayoutEnum.ROW_MAJOR, (32, 64), stage=4
            )

        def _get_tiled_mma(self):
            mma_op = warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16))
            perm_n = cute.make_layout((8, 2, 2), stride=(1, 16, 8))
            tiled_mma_qk = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, perm_n, 16))
            tiled_mma_dq = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, perm_n, 16))
            tiled_mma_dr = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, 16, 16))
            return tiled_mma_qk, tiled_mma_dq, tiled_mma_dr

        def _get_shared_storage_cls(self):
            sLSE_struct = cute.struct.MemRange[Float32, self.tile_m]
            sDelta_struct = cute.struct.MemRange[Float32, self.tile_m]
            sFirstK_struct = cute.struct.MemRange[Int32, self.tile_m]
            sK_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sK_layout)], self.buffer_align_bytes
            ]
            sV_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sV_layout)], self.buffer_align_bytes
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
            dr_smem_elems = (
                2 * self.num_threads_per_wg * self.dr_elems_per_thread if self.compute_dr else 1
            )
            sAccDR_struct = cute.struct.Align[
                cute.struct.MemRange[Float32, dr_smem_elems],
                16,
            ]

            mbar_qdo_struct = cute.struct.MemRange[cutlass.Int64, 2]
            mbar_k_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_v_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_rp_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]

            @cute.struct
            class SharedStorage:
                mbar_ptr_QDO: mbar_qdo_struct
                mbar_ptr_K: mbar_k_struct
                mbar_ptr_V: mbar_v_struct
                mbar_ptr_RP: mbar_rp_struct
                sLSE: sLSE_struct
                sDelta: sDelta_struct
                sFirstK: sFirstK_struct
                sK: sK_struct
                sV: sV_struct
                sR: sR_struct
                sP_chunks: sP_chunks_struct
                sScratch: sScratch_struct
                sAccDR: sAccDR_struct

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
            mdR: Optional[cute.Tensor],  # noqa: UP045
            mFirstK: cute.Tensor,
            mValid: Optional[cute.Tensor],  # noqa: UP045
            softmax_scale: Float32,
            stream: cuda.CUstream = None,
        ):
            self._setup_attributes()
            SharedStorage = self._get_shared_storage_cls()
            tiled_mma_qk, tiled_mma_dq, tiled_mma_dr = self._get_tiled_mma()

            mQ, mK, mV, mR, mP, mdO, mdQ = [
                assume_tensor_aligned(t) for t in (mQ, mK, mV, mR, mP, mdO, mdQ)
            ]
            if const_expr(mdR is not None):
                mdR = assume_tensor_aligned(mdR)

            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mV_t = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[2, 3, 1, 0]))
            mR_t = cute.make_tensor(mR.iterator, cute.select(mR.layout, mode=[1, 3, 2, 0]))
            mdO_t = cute.make_tensor(mdO.iterator, cute.select(mdO.layout, mode=[1, 3, 2, 0]))
            mdQ_t = cute.make_tensor(mdQ.iterator, cute.select(mdQ.layout, mode=[2, 3, 1, 0]))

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
                tma_op_g2s, mK_t, cute.select(self.sK_layout, mode=[0, 1]), (self.tile_n, self.tile_hdim), 1
            )
            tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mV_t, cute.select(self.sV_layout, mode=[0, 1]), (self.tile_n, self.tile_hdim), 1
            )
            tma_atom_P, tma_tensor_P = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mP, self.sP_chunk_layout, (self.d_rel, 32), 1
            )
            tma_atom_dQ, tma_tensor_dQ = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mdQ_t, self.sQ_layout, (self.tile_m, self.tile_hdim), 1
            )

            self.tma_bytes_QDO = 2 * cute.size_in_bytes(
                self.dtype, self.sQ_layout
            ) + cute.size_in_bytes(self.dtype, self.sR_layout)
            self.tma_bytes_K = cute.size_in_bytes(self.dtype, cute.select(self.sK_layout, mode=[0, 1]))
            self.tma_bytes_V = cute.size_in_bytes(self.dtype, cute.select(self.sV_layout, mode=[0, 1]))
            self.tma_bytes_P = 4 * cute.size_in_bytes(self.dtype, self.sP_chunk_layout)

            seq_len = cute.size(mQ_t.shape[0])
            num_heads = cute.size(mQ_t.shape[2])
            batch_size = cute.size(mQ_t.shape[3])
            num_m_blocks = cute.ceil_div(seq_len, self.tile_m)
            grid_dim = (num_heads, batch_size, num_m_blocks)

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
                mdR,
                mFirstK,
                mValid,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_V,
                tma_atom_R,
                tma_atom_P,
                tma_atom_dO,
                tma_atom_dQ,
                Float32(softmax_scale),
                qk_scale_log2,
                Int32(seq_len),
                Int32(cute.size(mP.shape[1])),
                Int32(num_m_blocks),
                self.sK_layout,
                self.sV_layout,
                self.sR_layout,
                self.sP_chunks_layout,
                self.sScratch_layout,
                self.sRowMeta_layout,
                self.sAccDR_layout,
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
            mdR: Optional[cute.Tensor],  # noqa: UP045
            mFirstK: cute.Tensor,
            mValid: Optional[cute.Tensor],  # noqa: UP045
            tma_atom_Q: cute.CopyAtom,
            tma_atom_K: cute.CopyAtom,
            tma_atom_V: cute.CopyAtom,
            tma_atom_R: cute.CopyAtom,
            tma_atom_P: cute.CopyAtom,
            tma_atom_dO: cute.CopyAtom,
            tma_atom_dQ: cute.CopyAtom,
            softmax_scale: Float32,
            qk_scale_log2: Float32,
            seq_len: Int32,
            extent: Int32,
            num_m_blocks: Int32,
            sK_layout: cute.ComposedLayout,
            sV_layout: cute.ComposedLayout,
            sR_layout: cute.ComposedLayout,
            sP_chunks_layout: cute.ComposedLayout,
            sScratch_layout: cute.ComposedLayout,
            sRowMeta_layout: cute.Layout,
            sAccDR_layout: cute.Layout,
            tiled_mma_qk: cute.TiledMma,
            tiled_mma_dq: cute.TiledMma,
            tiled_mma_dr: cute.TiledMma,
            SharedStorage: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            head_idx, batch_idx, bid_m = cute.arch.block_idx()
            kv_head_idx = head_idx // self.qhead_per_kvhead
            # Reverse-M launch order schedules the heaviest causal tiles first to avoid uneven tail occupancy.
            m_block = (num_m_blocks - Int32(1)) - bid_m

            if warp_idx == self.tma_warp_id:
                for tma_atom in (
                    tma_atom_Q,
                    tma_atom_K,
                    tma_atom_V,
                    tma_atom_R,
                    tma_atom_P,
                    tma_atom_dO,
                    tma_atom_dQ,
                ):
                    cpasync.prefetch_descriptor(tma_atom)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tma_group = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
            mma_group = cutlass.pipeline.CooperativeGroup(
                cutlass.pipeline.Agent.Thread, self.num_mma_warps
            )
            pipeline_qdo = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_QDO.data_ptr(),
                num_stages=1,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_QDO,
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
            pipeline_rp = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_RP.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_P,
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            # Startup sQ / sdO alias sK[0] / sV[0]; epilogue sdQ aliases sK[0].
            sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
            sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
            sQ = sK[None, None, 0]
            sdO = sV[None, None, 0]

            sR = storage.sR.get_tensor(sR_layout.outer, swizzle=sR_layout.inner)
            sP_chunks = storage.sP_chunks.get_tensor(
                sP_chunks_layout.outer, swizzle=sP_chunks_layout.inner
            )

            q_start = m_block * self.tile_m
            q_last = cutlass.min(q_start + self.tile_m - Int32(1), seq_len - Int32(1))
            lo_k = Int32(mFirstK[batch_idx, q_start])
            n_block_min = lo_k // self.tile_n
            n_block_max = cute.ceil_div(q_last + Int32(1), self.tile_n)
            n_tiles = cutlass.max(n_block_max - n_block_min, Int32(0))

            pipeline_init_wait(cluster_shape_mn=(1, 1))

            # Producer: WG2 (warps 8..11; warp 8 issues async TMA G2S).
            if warp_idx >= self.num_mma_warps:
                cute.arch.setmaxregister_decrease(self.num_regs_load)
                if warp_idx == self.tma_warp_id:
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

                    # Wait until all 8 MMA warps copy sQ/sdO/sR -> registers before streaming K/V into sK/sV.
                    qdo_prod_state.advance()
                    pipeline_qdo.producer_acquire(qdo_prod_state)

                    k_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    v_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    rp_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )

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
                    max_p_chk = (extent // 32) - Int32(1)

                    for n_it in cutlass.range(n_tiles, unroll=1):
                        nb = n_block_min + n_it
                        k_start = nb * self.tile_n

                        pipeline_k.producer_acquire(k_prod_state)
                        load_K(
                            src_idx=nb,
                            dst_idx=k_prod_state.index,
                            tma_bar_ptr=pipeline_k.sync_object_full.get_barrier(
                                k_prod_state.index
                            ),
                        )
                        k_prod_state.advance()

                        if q_start - (k_start + self.tile_n - Int32(1)) < extent:
                            pipeline_rp.producer_acquire(rp_prod_state)
                            rp_bar = pipeline_rp.sync_object_full.get_barrier(
                                rp_prod_state.index
                            )
                            p_chk_base = (m_block - nb - Int32(1)) * Int32(2)
                            dst_base = rp_prod_state.index * Int32(4)
                            for ci in cutlass.range_constexpr(4):
                                safe_pc = cutlass.max(
                                    Int32(0), cutlass.min(p_chk_base + Int32(ci), max_p_chk)
                                )
                                load_P(
                                    src_idx=safe_pc,
                                    dst_idx=dst_base + Int32(ci),
                                    tma_bar_ptr=rp_bar,
                                )
                            rp_prod_state.advance()

                        pipeline_v.producer_acquire(v_prod_state)
                        load_V(
                            src_idx=nb,
                            dst_idx=v_prod_state.index,
                            tma_bar_ptr=pipeline_v.sync_object_full.get_barrier(
                                v_prod_state.index
                            ),
                        )
                        v_prod_state.advance()

            # Consumers: WG0 (warps 0..3, Q[0:32]) & WG1 (warps 4..7, Q[32:64]) Ping-Pong MMA.
            else:
                cute.arch.setmaxregister_increase(self.num_regs_mma)
                tidx, _, _ = cute.arch.thread_idx()
                wg_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_wg)
                tidx_wg = tidx % self.num_threads_per_wg
                row_base = wg_idx * Int32(32)
                q_wg_base = q_start + row_base

                thr_mma_qk = tiled_mma_qk.get_slice(tidx_wg)
                thr_mma_dq = tiled_mma_dq.get_slice(tidx_wg)
                thr_mma_dr = tiled_mma_dr.get_slice(tidx_wg)

                sLSE = storage.sLSE.get_tensor(sRowMeta_layout)
                sDelta = storage.sDelta.get_tensor(sRowMeta_layout)
                sFirstK = storage.sFirstK.get_tensor(sRowMeta_layout)

                # Overlap stationary Q-row metadata loads (LSE/Delta/FirstK -> header padding SMEM)
                # and per-thread sAccDR zeroing with the startup Q/dO/R TMA transfer.
                if tidx_wg < Int32(32):
                    qr_init = q_wg_base + tidx_wg
                    row_slot_init = row_base + tidx_wg
                    if qr_init < seq_len:
                        sLSE[row_slot_init] = Float32(mLSE[batch_idx, head_idx, qr_init])
                        sDelta[row_slot_init] = Float32(mDelta[batch_idx, head_idx, qr_init])
                        sFirstK[row_slot_init] = Int32(mFirstK[batch_idx, qr_init])
                    else:
                        sLSE[row_slot_init] = Float32(0.0)
                        sDelta[row_slot_init] = Float32(0.0)
                        sFirstK[row_slot_init] = seq_len

                sAccDR = None
                if const_expr(self.compute_dr and mdR is not None):
                    sAccDR = storage.sAccDR.get_tensor(sAccDR_layout)
                    for i_dr in cutlass.range_constexpr(self.dr_elems_per_thread):
                        sAccDR[wg_idx, tidx_wg, i_dr] = Float32(0.0)

                sQ_wg = cute.local_tile(sQ, (32, self.tile_hdim), (wg_idx, 0))
                sdO_wg = cute.local_tile(sdO, (32, self.tile_hdim), (wg_idx, 0))

                sScratch = storage.sScratch.get_tensor(
                    sScratch_layout.outer, swizzle=sScratch_layout.inner
                )
                sScr0 = sScratch[None, None, wg_idx * Int32(2)]
                sScr1 = sScratch[None, None, wg_idx * Int32(2) + Int32(1)]
                sdS_wg = sScr1

                rQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ_wg))
                rdO = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sdO_wg))

                acc_dQ = None
                if const_expr(self.compute_dq):
                    acc_dQ = cute.make_rmem_tensor(
                        thr_mma_dq.partition_shape_C((32, self.tile_hdim)), Float32
                    )
                    acc_dQ.fill(0.0)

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

                smem_thr_Q = utils.make_tiled_copy_A(smem_atom_Kmajor, tiled_mma_qk).get_slice(
                    tidx_wg
                )
                smem_thr_K_qk = utils.make_tiled_copy_B(smem_atom_Kmajor, tiled_mma_qk).get_slice(
                    tidx_wg
                )
                smem_thr_st_C = cute.make_tiled_copy_C(smem_store_C, tiled_mma_qk).get_slice(
                    tidx_wg
                )

                tSsK_qk = smem_thr_K_qk.partition_S(sK)
                tSsV_qk = smem_thr_K_qk.partition_S(sV)

                # Startup: load stationary Q_wg and dO_wg into registers (sR stays immutable in SMEM).
                qdo_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, 1
                )
                pipeline_qdo.consumer_wait(qdo_cons_state)
                cute.copy(smem_atom_Kmajor, smem_thr_Q.partition_S(sQ_wg), smem_thr_Q.retile(rQ))
                cute.copy(smem_atom_Kmajor, smem_thr_Q.partition_S(sdO_wg), smem_thr_Q.retile(rdO))
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                pipeline_qdo.consumer_release(qdo_cons_state)
                cute.arch.barrier(
                    barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                    number_of_threads=self.num_threads_per_wg,
                )

                cS = cute.make_identity_tensor((32, self.tile_n))
                tScS_mn = layout_utils.reshape_acc_to_mn(thr_mma_qk.partition_C(cS))
                num_q_rows = cute.size(tScS_mn.shape[0])
                num_k_cols = cute.size(tScS_mn.shape[1])

                k_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )
                v_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )
                rp_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )

                if n_tiles > Int32(0):  # noqa: SIM102
                    if wg_idx == Int32(1):
                        cute.arch.barrier_arrive(
                            barrier_id=_BARRIER_SCHED_WG0, number_of_threads=self.num_mma_threads
                        )

                for n_it in cutlass.range(n_tiles, unroll=1):
                    nb = n_block_min + n_it
                    k_start = nb * self.tile_n
                    need_bias = q_start - (k_start + self.tile_n - Int32(1)) < extent

                    if need_bias:
                        pipeline_rp.consumer_wait(rp_cons_state)
                        rp_st = rp_cons_state.index
                        c0_rp = rp_st * Int32(4) + wg_idx
                        c1_rp = c0_rp + Int32(1)
                        c2_rp = c0_rp + Int32(2)

                        sR_wg = cute.local_tile(sR, (32, self.d_rel), (wg_idx, 0))
                        sP_chunks_t = layout_utils.transpose_view(sP_chunks)
                        sScr0_L = cute.local_tile(sScr0, (32, 32), (0, 0))
                        sScr0_R = cute.local_tile(sScr0, (32, 32), (0, 1))
                        sScr1_L = cute.local_tile(sScr1, (32, 32), (0, 0))
                        smem_thr_R = utils.make_tiled_copy_A(smem_atom_R, tiled_mma_qk).get_slice(
                            tidx_wg
                        )
                        smem_thr_P_rp = utils.make_tiled_copy_B(
                            smem_atom_Mmajor, tiled_mma_qk
                        ).get_slice(tidx_wg)
                        rR = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sR_wg))
                        rP_rp = thr_mma_qk.make_fragment_B(
                            thr_mma_qk.partition_B(sP_chunks_t[None, None, 0])
                        )
                        acc_B32 = cute.make_rmem_tensor(
                            thr_mma_qk.partition_shape_C((32, 32)), Float32
                        )
                        rB32_bf16 = cute.make_rmem_tensor_like(acc_B32, self.dtype)

                        cute.copy(
                            smem_atom_R, smem_thr_R.partition_S(sR_wg), smem_thr_R.retile(rR)
                        )

                        cute.copy(
                            smem_atom_Mmajor,
                            smem_thr_P_rp.partition_S(sP_chunks_t[None, None, c0_rp]),
                            smem_thr_P_rp.retile(rP_rp),
                        )
                        acc_B32.fill(0.0)
                        cute.gemm(tiled_mma_qk, acc_B32, rR, rP_rp, acc_B32)
                        utils.cvt_f16(acc_B32, rB32_bf16)
                        cute.copy(
                            smem_store_C,
                            smem_thr_st_C.retile(rB32_bf16),
                            smem_thr_st_C.partition_D(sScr0_L),
                        )

                        cute.copy(
                            smem_atom_Mmajor,
                            smem_thr_P_rp.partition_S(sP_chunks_t[None, None, c1_rp]),
                            smem_thr_P_rp.retile(rP_rp),
                        )
                        acc_B32.fill(0.0)
                        cute.gemm(tiled_mma_qk, acc_B32, rR, rP_rp, acc_B32)
                        utils.cvt_f16(acc_B32, rB32_bf16)
                        cute.copy(
                            smem_store_C,
                            smem_thr_st_C.retile(rB32_bf16),
                            smem_thr_st_C.partition_D(sScr0_R),
                        )

                        cute.copy(
                            smem_atom_Mmajor,
                            smem_thr_P_rp.partition_S(sP_chunks_t[None, None, c2_rp]),
                            smem_thr_P_rp.retile(rP_rp),
                        )
                        acc_B32.fill(0.0)
                        cute.gemm(tiled_mma_qk, acc_B32, rR, rP_rp, acc_B32)
                        utils.cvt_f16(acc_B32, rB32_bf16)
                        cute.copy(
                            smem_store_C,
                            smem_thr_st_C.retile(rB32_bf16),
                            smem_thr_st_C.partition_D(sScr1_L),
                        )

                        cute.arch.fence_view_async_shared()
                        if const_expr(not (self.compute_dr and mdR is not None)):
                            cute.arch.sync_warp()
                            pipeline_rp.consumer_release(rp_cons_state)
                            rp_cons_state.advance()

                    # Ping-pong Tensor Core turn: Q @ K^T and dO @ V^T.
                    acc_S = cute.make_rmem_tensor(
                        thr_mma_qk.partition_shape_C((32, self.tile_n)), Float32
                    )
                    acc_dP = cute.make_rmem_tensor(
                        thr_mma_qk.partition_shape_C((32, self.tile_n)), Float32
                    )
                    rKV_qk = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK[None, None, 0]))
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
                        rKV_qk,
                        tSsK_qk[None, None, None, k_cons_state.index],
                        smem_thr_K_qk,
                    )
                    pipeline_v.consumer_wait(v_cons_state)
                    acc_dP.fill(0.0)
                    sm80_utils.gemm_rs(
                        thr_mma_qk,
                        acc_dP,
                        rdO,
                        rKV_qk,
                        tSsV_qk[None, None, None, v_cons_state.index],
                        smem_thr_K_qk,
                    )
                    cute.arch.barrier_arrive(
                        barrier_id=_BARRIER_SCHED_WG0 + (Int32(1) - wg_idx),
                        number_of_threads=self.num_mma_threads,
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    pipeline_v.consumer_release(v_cons_state)
                    v_cons_state.advance()

                    if need_bias:
                        cute.arch.barrier(
                            barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                            number_of_threads=self.num_threads_per_wg,
                        )
                    acc_S.store(acc_S.load() * qk_scale_log2)
                    acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
                    acc_dP_mn = layout_utils.reshape_acc_to_mn(acc_dP)

                    interior = (
                        (k_start + self.tile_n <= seq_len)
                        and (q_start + self.tile_m <= seq_len)
                        and (q_start >= k_start + self.tile_n - 1)
                        and (Int32(mFirstK[batch_idx, cutlass.min(q_start + self.tile_m - 1, seq_len - 1)]) <= k_start)
                    ) if const_expr(self.interior_fast and not self.has_valid_mask) else False
                    if interior:
                        for rq in cutlass.range_constexpr(num_q_rows):
                            m_loc_r = Int32(tScS_mn[rq, 0][0])
                            row_slot_r = row_base + m_loc_r
                            qr = q_wg_base + m_loc_r
                            lse2_r = Float32(sLSE[row_slot_r])
                            di_r = Float32(sDelta[row_slot_r])
                            for ck in cutlass.range_constexpr(num_k_cols):
                                n_loc_c = Int32(tScS_mn[0, ck][1])
                                kc = k_start + n_loc_c
                                s_val = acc_S_mn[rq, ck]
                                if need_bias:  # noqa: SIM102
                                    if qr - kc < extent:
                                        d_col = m_loc_r + Int32(64) - n_loc_c
                                        rel_val = Float32(
                                            sScr1[m_loc_r, d_col - Int32(64)]
                                            if d_col >= Int32(64)
                                            else sScr0[m_loc_r, d_col]
                                        )
                                        s_val = s_val + rel_val * Float32(_LOG2E)
                                p_val = cute.math.exp2(s_val - lse2_r, fastmath=True)
                                acc_dP_mn[rq, ck] = p_val * (acc_dP_mn[rq, ck] - di_r)
                    else:
                        for rq in cutlass.range_constexpr(num_q_rows):
                            m_loc_r = Int32(tScS_mn[rq, 0][0])
                            qr = q_wg_base + m_loc_r
                            row_slot_r = row_base + m_loc_r
                            lse2_r = Float32(sLSE[row_slot_r])
                            di_r = Float32(sDelta[row_slot_r])
                            fk_r = Int32(sFirstK[row_slot_r])
                            q_in_bounds = qr < seq_len
                            for ck in cutlass.range_constexpr(num_k_cols):
                                n_loc_c = Int32(tScS_mn[0, ck][1])
                                kc = k_start + n_loc_c
                                if const_expr(self.has_valid_mask and mValid is not None):
                                    k_valid_i = Int32(0)
                                    if kc < seq_len:
                                        k_valid_i = Int32(Int32(mValid[batch_idx, kc]) > Int32(0))
                                    k_valid_ok = k_valid_i != Int32(0)
                                else:
                                    k_valid_ok = kc < seq_len
                                ok = k_valid_ok and q_in_bounds and (kc <= qr) and (kc >= fk_r)
                                s_val = acc_S_mn[rq, ck]
                                if need_bias:  # noqa: SIM102
                                    if ok and (qr - kc < extent):
                                        d_col = m_loc_r + Int32(64) - n_loc_c
                                        rel_val = Float32(
                                            sScr1[m_loc_r, d_col - Int32(64)]
                                            if d_col >= Int32(64)
                                            else sScr0[m_loc_r, d_col]
                                        )
                                        s_val = s_val + rel_val * Float32(_LOG2E)
                                p_val = (
                                    cute.math.exp2(s_val - lse2_r, fastmath=True)
                                    if ok
                                    else Float32(0.0)
                                )
                                # Masked values must not multiply arbitrary future V values into dS.
                                ds_val = (
                                    p_val * (acc_dP_mn[rq, ck] - di_r) if ok else Float32(0.0)
                                )
                                acc_dP_mn[rq, ck] = ds_val

                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )
                    rC_bf16 = cute.make_rmem_tensor_like(acc_dP, self.dtype)
                    utils.cvt_f16(acc_dP, rC_bf16)
                    cute.copy(
                        smem_store_C,
                        smem_thr_st_C.retile(rC_bf16),
                        smem_thr_st_C.partition_D(sdS_wg),
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )

                    # 3rd GEMM: acc_dQ += dS_wg @ K, then release sK stage.
                    if const_expr(self.compute_dq):
                        sKt = layout_utils.transpose_view(sK)
                        smem_thr_dS_dq = utils.make_tiled_copy_A(
                            smem_atom_Kmajor, tiled_mma_dq
                        ).get_slice(tidx_wg)
                        smem_thr_K_dq = utils.make_tiled_copy_B(
                            smem_atom_Mmajor, tiled_mma_dq
                        ).get_slice(tidx_wg)
                        tOrdS_dq = thr_mma_dq.make_fragment_A(thr_mma_dq.partition_A(sdS_wg))
                        tOrK_dq = thr_mma_dq.make_fragment_B(
                            thr_mma_dq.partition_B(sKt[None, None, 0])
                        )
                        sm80_utils.gemm(
                            tiled_mma_dq,
                            acc_dQ,
                            tOrdS_dq,
                            tOrK_dq,
                            smem_thr_dS_dq.partition_S(sdS_wg),
                            smem_thr_K_dq.partition_S(sKt)[None, None, None, k_cons_state.index],
                            smem_thr_dS_dq,
                            smem_thr_K_dq,
                        )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    pipeline_k.consumer_release(k_cons_state)
                    k_cons_state.advance()

                    # Fused exact dR via bank-conflict-free SMEM accumulator (in-extent tiles only:
                    # <=12.5% at 8k, 6.25% at 16k, 3.1% at 32k). Reuses dead sScr0 (32x64) in two passes.
                    if const_expr(self.compute_dr and mdR is not None):  # noqa: SIM102
                        if need_bias:
                            c0_dr = rp_cons_state.index * Int32(4) + wg_idx
                            c1_dr = c0_dr + Int32(1)
                            c2_dr = c0_dr + Int32(2)

                            acc_dR = cute.make_rmem_tensor(
                                thr_mma_dr.partition_shape_C((32, self.d_rel)), Float32
                            )
                            for i_dr in cutlass.range_constexpr(self.dr_elems_per_thread):
                                acc_dR[i_dr] = Float32(sAccDR[wg_idx, tidx_wg, i_dr])

                            sScr0_L_dr = cute.local_tile(sScr0, (32, 32), (0, 0))
                            sScr0_R_dr = cute.local_tile(sScr0, (32, 32), (0, 1))
                            smem_tiled_copy_shift_dr = cute.make_tiled_copy_A(
                                smem_atom_Kmajor, tiled_mma_dr
                            )
                            smem_tiled_copy_p_dr = cute.make_tiled_copy_B(
                                smem_atom_R, tiled_mma_dr
                            )
                            smem_thr_shift_dr = smem_tiled_copy_shift_dr.get_slice(tidx_wg)
                            smem_thr_p_dr = smem_tiled_copy_p_dr.get_slice(tidx_wg)
                            tCsShift_L = smem_thr_shift_dr.partition_S(sScr0_L_dr)
                            tCsShift_R = smem_thr_shift_dr.partition_S(sScr0_R_dr)
                            tCsP_dr = smem_thr_p_dr.partition_S(sP_chunks)
                            tCrShift_1 = cute.make_rmem_tensor(
                                thr_mma_dr.partition_shape_A((32, 16)), self.dtype
                            )
                            tCrP_dr_1 = cute.make_rmem_tensor(
                                thr_mma_dr.partition_shape_B((self.d_rel, 16)), self.dtype
                            )
                            tCrShift_cp = smem_thr_shift_dr.retile(tCrShift_1)
                            tCrP_dr_cp = smem_thr_p_dr.retile(tCrP_dr_1)

                            m_base = tidx_wg // Int32(64)
                            n_sc = tidx_wg % Int32(64)
                            k_sc = k_start + n_sc
                            k_sc_ok = k_sc < seq_len

                            # Pass 0: d_col in [0..63] against P chunks c0_dr and c1_dr.
                            for idx_z0 in cutlass.range(16, unroll=1):
                                sScr0[m_base + idx_z0 * Int32(2), n_sc] = self.dtype(0.0)
                            cute.arch.barrier(
                                barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                number_of_threads=self.num_threads_per_wg,
                            )
                            for idx_s0 in cutlass.range(16, unroll=1):
                                m_sc0 = m_base + idx_s0 * Int32(2)
                                q_sc0 = q_wg_base + m_sc0
                                d_sc0 = m_sc0 + Int32(64) - n_sc
                                if (
                                    k_sc_ok
                                    and (d_sc0 < Int32(64))
                                    and (q_sc0 < seq_len)
                                    and (k_sc <= q_sc0)
                                    and ((q_sc0 - k_sc) < extent)
                                ):
                                    sScr0[m_sc0, d_sc0] = sdS_wg[m_sc0, n_sc]
                            cute.arch.fence_view_async_shared()
                            cute.arch.barrier(
                                barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                number_of_threads=self.num_threads_per_wg,
                            )

                            tCsP_0 = tCsP_dr[None, None, None, c0_dr]
                            tCsP_1 = tCsP_dr[None, None, None, c1_dr]
                            for kb0 in cutlass.range_constexpr(2):
                                cute.copy(
                                    smem_tiled_copy_shift_dr,
                                    tCsShift_L[None, None, kb0],
                                    tCrShift_cp[None, None, 0],
                                )
                                cute.copy(
                                    smem_tiled_copy_p_dr,
                                    tCsP_0[None, None, kb0],
                                    tCrP_dr_cp[None, None, 0],
                                )
                                cute.gemm(tiled_mma_dr, acc_dR, tCrShift_1, tCrP_dr_1, acc_dR)
                            for kb1 in cutlass.range_constexpr(2):
                                cute.copy(
                                    smem_tiled_copy_shift_dr,
                                    tCsShift_R[None, None, kb1],
                                    tCrShift_cp[None, None, 0],
                                )
                                cute.copy(
                                    smem_tiled_copy_p_dr,
                                    tCsP_1[None, None, kb1],
                                    tCrP_dr_cp[None, None, 0],
                                )
                                cute.gemm(tiled_mma_dr, acc_dR, tCrShift_1, tCrP_dr_1, acc_dR)

                            cute.arch.barrier(
                                barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                number_of_threads=self.num_threads_per_wg,
                            )

                            # Pass 1: d_col in [64..95] against P chunk c2_dr (reuses sScr0_L 32x32).
                            m_z1_base = tidx_wg // Int32(32)
                            n_z1 = tidx_wg % Int32(32)
                            for idx_z1 in cutlass.range(8, unroll=1):
                                sScr0[m_z1_base + idx_z1 * Int32(4), n_z1] = self.dtype(0.0)
                            cute.arch.barrier(
                                barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                number_of_threads=self.num_threads_per_wg,
                            )
                            for idx_s1 in cutlass.range(16, unroll=1):
                                m_sc1 = m_base + idx_s1 * Int32(2)
                                q_sc1 = q_wg_base + m_sc1
                                d_sc1 = m_sc1 + Int32(64) - n_sc
                                if (
                                    k_sc_ok
                                    and (d_sc1 >= Int32(64))
                                    and (q_sc1 < seq_len)
                                    and (k_sc <= q_sc1)
                                    and ((q_sc1 - k_sc) < extent)
                                ):
                                    sScr0[m_sc1, d_sc1 - Int32(64)] = sdS_wg[m_sc1, n_sc]
                            cute.arch.fence_view_async_shared()
                            cute.arch.barrier(
                                barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                                number_of_threads=self.num_threads_per_wg,
                            )

                            tCsP_2 = tCsP_dr[None, None, None, c2_dr]
                            for kb2 in cutlass.range_constexpr(2):
                                cute.copy(
                                    smem_tiled_copy_shift_dr,
                                    tCsShift_L[None, None, kb2],
                                    tCrShift_cp[None, None, 0],
                                )
                                cute.copy(
                                    smem_tiled_copy_p_dr,
                                    tCsP_2[None, None, kb2],
                                    tCrP_dr_cp[None, None, 0],
                                )
                                cute.gemm(tiled_mma_dr, acc_dR, tCrShift_1, tCrP_dr_1, acc_dR)

                            for i_dr in cutlass.range_constexpr(self.dr_elems_per_thread):
                                sAccDR[wg_idx, tidx_wg, i_dr] = Float32(acc_dR[i_dr])

                            cute.arch.fence_view_async_shared()
                            cute.arch.sync_warp()
                            pipeline_rp.consumer_release(rp_cons_state)
                            rp_cons_state.advance()

                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )

                # Epilogue: zero-atomic coalesced write of dQ (TMA S2G aliasing sK[0]) and dR (4 elems/thread).
                if const_expr(self.compute_dq):
                    acc_dQ.store(acc_dQ.load() * softmax_scale)
                    rdQ = cute.make_rmem_tensor_like(acc_dQ, self.dtype)
                    utils.cvt_f16(acc_dQ, rdQ)

                    cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)
                    smem_thr_st_dq = cute.make_tiled_copy_C(smem_store_C, tiled_mma_dq).get_slice(
                        tidx_wg
                    )
                    sdQ = sK[None, None, 0]
                    sdQ_wg = cute.local_tile(sdQ, (32, self.tile_hdim), (wg_idx, 0))
                    cute.copy(
                        smem_store_C,
                        smem_thr_st_dq.retile(rdQ),
                        smem_thr_st_dq.partition_D(sdQ_wg),
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)

                    if warp_idx == Int32(0):
                        mdQ_cur = mdQ[None, None, head_idx, batch_idx]
                        gdQ = cute.local_tile(mdQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                        store_dQ, _, _ = copy_utils.tma_get_copy_fn(
                            tma_atom_dQ, 0, cute.make_layout(1), sdQ, gdQ, single_stage=True
                        )
                        store_dQ()
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)

                if const_expr(self.compute_dr and mdR is not None):
                    cDR = cute.make_identity_tensor((32, self.d_rel))
                    tCcDR = thr_mma_dr.partition_C(cDR)
                    gDR_bh = mdR[batch_idx, None, head_idx, None]
                    for i_dr in cutlass.range_constexpr(self.dr_elems_per_thread):
                        q_out = q_wg_base + Int32(tCcDR[i_dr][0])
                        if q_out < seq_len:
                            r_out = Int32(tCcDR[i_dr][1])
                            gDR_bh[q_out, r_out] = Float32(sAccDR[wg_idx, tidx_wg, i_dr]).to(
                                self.dtype
                            )

    _kernel_class = Sm120WarpSpecFactoredBwdDq
    return _kernel_class


def _torch_to_cutlass_dtype(dtype: torch.dtype):
    import cutlass  # noqa: PLC0415

    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    raise ValueError(f"Unsupported dtype for Sm120WarpSpecFactoredBwdDq: {dtype}")


def compile_sm120_warpspec_factored_bwd_dq(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    compute_dq: bool,
    compute_dr: bool,
    has_valid_mask: bool,
    interior_fast: bool,
    extra_options: str = "",
) -> Any:
    """Compile (or fetch cached) symbolic-shape TVM-FFI ``Sm120WarpSpecFactoredBwdDq`` kernel."""
    key = (dtype, head_dim, d_rel, gqa_groups, compute_dq, compute_dr, has_valid_mask, interior_fast)
    if not extra_options and key in _bwd_dq_compile_cache:
        return _bwd_dq_compile_cache[key]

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
            tile_m=WARPSPEC_BWD_DQ_TILE_M,
            tile_n=WARPSPEC_BWD_DQ_TILE_N,
            num_stages=2,
            has_valid_mask=has_valid_mask,
            compute_dq=compute_dq,
            compute_dr=compute_dr,
            interior_fast=interior_fast,
        )

        sym_b = cute.sym_int32()
        sym_h = cute.sym_int32()
        sym_hkv = cute.sym_int32()
        sym_s = cute.sym_int32()
        sym_e = cute.sym_int32(divisibility=WARPSPEC_BWD_DQ_TILE_N)

        mQ = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s, head_dim), divisibility=8)
        mK = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mV = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mR = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, d_rel), divisibility=8)
        mP = make_fake_tensor(cutlass_dt, (d_rel, sym_e), divisibility=8)
        mdO = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, head_dim), divisibility=8)
        mLSE = make_fake_tensor(Float32, (sym_b, sym_h, sym_s), divisibility=1)
        mDelta = make_fake_tensor(Float32, (sym_b, sym_h, sym_s), divisibility=1)
        mdQ = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s, head_dim), divisibility=8)
        mdR = (
            make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, d_rel), divisibility=8)
            if compute_dr
            else None
        )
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
        "sm120_warpspec_factored_bwd_dq",
        (str(dtype), head_dim, d_rel, gqa_groups, compute_dq, compute_dr, has_valid_mask, interior_fast),
        [__file__],
        _compile,
    )
    _bwd_dq_compile_cache[key] = compiled
    return compiled


def _tma_aligned_128b(t: torch.Tensor) -> bool:
    elem = t.element_size()
    stride_align = max(1, 16 // elem)
    return (
        t.stride(-1) == 1
        and (t.data_ptr() & 15) == 0
        and all((t.stride(i) & (stride_align - 1)) == 0 for i in range(t.dim() - 1))
    )


def _fits_int32_span(t: torch.Tensor) -> bool:
    span = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride(), strict=True) if size > 0)
    return span < (1 << 31)


def can_use_sm120_warpspec_factored_bwd_dq(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    first_k: torch.Tensor,
    valid: torch.Tensor | None,
    *,
    window_fits_extent: bool,
    compute_dq: bool,
    compute_dr: bool,
) -> bool:
    """Return True iff Q-stationary SM120 warp-specialized full-layer ``bwd_dq + dR`` should execute."""
    mode = cute_full_dq_mode()
    if mode == "off":
        return False
    if window_fits_extent or not (compute_dq or compute_dr):
        return False
    forced = mode == "on"

    def _reject_runtime(reason: str) -> bool:
        if forced:
            raise RuntimeError(
                f"HALO_INKLING_CUTE_FULL_DQ=on cannot run Q-stationary full-layer bwd_dq: {reason}"
            )
        return False

    def _reject_value(reason: str) -> bool:
        if forced:
            raise ValueError(
                f"HALO_INKLING_CUTE_FULL_DQ=on unsupported full-layer bwd_dq geometry/layout: {reason}"
            )
        return False

    if torch.compiler.is_compiling():
        return _reject_runtime("torch.compile tracing is active")
    if not query.is_cuda or not is_sm120_gpu(query.device):
        return _reject_runtime(f"requires an SM120 CUDA device, got {query.device}")
    if not _check_cute_deps():
        return _reject_runtime("CuTe-DSL / quack / flash_attn.cute dependencies are not installed")
    tensors = (query, key, value, rel_states, proj, grad_out, lse, delta, first_k)
    if any(t.device != query.device for t in tensors) or (
        valid is not None and valid.device != query.device
    ):
        return _reject_value(f"all tensors must reside on {query.device}")
    if query.dtype not in _SUPPORTED_DTYPES:
        return _reject_value(
            f"unsupported query dtype {query.dtype}; expected one of {_SUPPORTED_DTYPES}"
        )
    if (
        key.dtype != query.dtype
        or value.dtype != query.dtype
        or rel_states.dtype != query.dtype
        or proj.dtype != query.dtype
        or grad_out.dtype != query.dtype
        or lse.dtype != torch.float32
        or delta.dtype != torch.float32
        or first_k.dtype != torch.int32
    ):
        return _reject_value("mismatched operand dtypes")
    if valid is not None and valid.dtype != torch.int8:
        return _reject_value(f"valid mask must be int8, got {valid.dtype}")

    B, H, S, D = query.shape
    H_KV = key.shape[1]
    D_REL, E = proj.shape
    if B <= 0 or H <= 0 or H_KV <= 0 or S <= 0 or H % H_KV != 0:
        return _reject_value(f"invalid dims B={B}, H={H}, H_KV={H_KV}, S={S}")
    if mode == "auto" and (B * S) < _WARPSPEC_BWD_DQ_AUTO_MIN_TOKENS:
        return False
    if D not in _SUPPORTED_HEAD_DIMS or D_REL not in _SUPPORTED_D_RELS:
        return _reject_value(
            f"D={D}, D_REL={D_REL} unsupported (expected D in {_SUPPORTED_HEAD_DIMS}, D_REL in {_SUPPORTED_D_RELS})"
        )
    if E < WARPSPEC_BWD_DQ_TILE_N or (E & (E - 1)) != 0:
        return _reject_value(f"extent E={E} must be a power of two >= {WARPSPEC_BWD_DQ_TILE_N}")
    if key.shape != (B, H_KV, S, D) or value.shape != (B, H_KV, S, D):
        return _reject_value(
            f"key/value shape mismatch: key={tuple(key.shape)}, value={tuple(value.shape)}"
        )
    if rel_states.shape != (B, S, H, D_REL) or grad_out.shape != (B, S, H, D):
        return _reject_value(
            f"rel_states/grad_out shape mismatch: rel={tuple(rel_states.shape)}, grad_out={tuple(grad_out.shape)}"
        )
    if lse.shape != (B, H, S) or delta.shape != (B, H, S):
        return _reject_value(
            f"lse/delta shape mismatch: lse={tuple(lse.shape)}, delta={tuple(delta.shape)}"
        )
    if first_k.shape != (B, S):
        return _reject_value(f"first_k shape {tuple(first_k.shape)} != ({B}, {S})")
    if valid is not None and valid.shape != (B, S):
        return _reject_value(f"valid mask shape {tuple(valid.shape)} != ({B}, {S})")
    if lse.stride(-1) != 1 or delta.stride(-1) != 1:
        return _reject_value("lse and delta must be contiguous along the last dimension")
    if not (
        _tma_aligned_128b(query)
        and _tma_aligned_128b(key)
        and _tma_aligned_128b(value)
        and _tma_aligned_128b(rel_states)
        and _tma_aligned_128b(proj)
        and _tma_aligned_128b(grad_out)
    ):
        return _reject_value("TMA 16-byte pointer/stride alignment requirement not met")
    if not all(_fits_int32_span(t) for t in tensors):
        return _reject_value("input tensor span exceeds int32 indexing range")
    if valid is not None and not _fits_int32_span(valid):
        return _reject_value("valid mask span exceeds int32 indexing range")
    if compute_dq and (B * H * S * D) >= (1 << 31):
        return _reject_value("grad_q element count exceeds int32 indexing range")
    if compute_dr and (B * S * H * D_REL) >= (1 << 31):
        return _reject_value("grad_r element count exceeds int32 indexing range")
    with torch.cuda.device(query.device):
        if torch.cuda.is_current_stream_capturing():
            cache_key = (
                query.dtype,
                D,
                D_REL,
                H // H_KV,
                compute_dq,
                compute_dr,
                valid is not None,
                inkling_attn_dq_interior_fast_enabled(S),
            )
            if cache_key not in _bwd_dq_compile_cache:
                return _reject_runtime(
                    f"uncached kernel {cache_key} cannot JIT-compile during CUDA Graph capture; "
                    "pre-warm via warm_sm120_warpspec_factored_bwd_dq()"
                )
    return True


def launch_sm120_warpspec_factored_bwd_dq(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    grad_q: torch.Tensor | None,
    grad_r: torch.Tensor | None,
    first_k: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
) -> None:
    """Launch compiled SM120 Q-stationary warp-specialized full-layer ``bwd_dq + dR`` kernel."""
    _, H, _, D = query.shape
    H_KV = key.shape[1]
    D_REL = proj.shape[0]
    compute_dq = grad_q is not None
    compute_dr = grad_r is not None
    # When compute_dq=False, mdQ is never written; pass `query` so the TMA descriptor stays concrete without allocation.
    grad_q_arg = grad_q if grad_q is not None else query
    with torch.cuda.device(query.device):
        compiled = compile_sm120_warpspec_factored_bwd_dq(
            dtype=query.dtype,
            head_dim=D,
            d_rel=D_REL,
            gqa_groups=H // H_KV,
            compute_dq=compute_dq,
            compute_dr=compute_dr,
            has_valid_mask=valid is not None,
            interior_fast=inkling_attn_dq_interior_fast_enabled(query.shape[-2]),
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
            grad_q_arg,
            grad_r,
            first_k,
            valid,
            float(scaling),
        )


def warm_sm120_warpspec_factored_bwd_dq(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    device: torch.device,
) -> None:
    """Pre-compile all reachable symbolic SM120 Q-stationary full-layer ``bwd_dq + dR`` variants."""
    if cute_full_dq_mode() == "off" or dtype not in _SUPPORTED_DTYPES:
        return
    if head_dim not in _SUPPORTED_HEAD_DIMS or d_rel not in _SUPPORTED_D_RELS:
        return
    if not is_sm120_gpu(device) or not _check_cute_deps():
        return
    interior_fast_values = sorted(
        {
            inkling_attn_dq_interior_fast_enabled(INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ - 1),
            inkling_attn_dq_interior_fast_enabled(INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ),
        }
    )
    with torch.cuda.device(device):
        for interior_fast in interior_fast_values:
            for compute_dq, compute_dr in _REACHABLE_GRAD_MASKS:
                for has_valid_mask in (False, True):
                    compile_sm120_warpspec_factored_bwd_dq(
                        dtype=dtype,
                        head_dim=head_dim,
                        d_rel=d_rel,
                        gqa_groups=gqa_groups,
                        compute_dq=compute_dq,
                        compute_dr=compute_dr,
                        has_valid_mask=has_valid_mask,
                        interior_fast=interior_fast,
                    )
