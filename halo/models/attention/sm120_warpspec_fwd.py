"""SM120 warp-specialized CuTe-DSL relative-bias attention forward (TMA + 2-WG ping-pong MMA).

Compiles once per ``(dtype, head_dim, gqa_groups, window_fits_extent, has_valid_mask)`` with symbolic
shapes and dynamic strides via TVM-FFI (``REG:168 STACK:0 LOCAL:0``, CUDA Graph safe).
"""

import contextlib
import logging
import math
import os
from typing import Any, Optional

import torch

from halo.env import env_str
from halo.hardware import is_sm120_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env, load_or_compile_cute_dsl

logger = logging.getLogger(__name__)

_LOG2E = 1.4426950408889634
_BARRIER_EPI = 1
_BARRIER_SCHED_WG0 = 2
_BARRIER_SCHED_WG1 = 3

WARPSPEC_FWD_TILE_M = 128
WARPSPEC_FWD_TILE_N = 64
_SUPPORTED_HEAD_DIMS = (128,)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

_CUTE_DEPS_AVAILABLE: bool | None = None
_KERNEL_CLASS: type | None = None
_FACTORED_KERNEL_CLASS: type | None = None
_fwd_compile_cache: dict[tuple[torch.dtype, int, int, bool, bool], Any] = {}
_factored_fwd_compile_cache: dict[tuple[torch.dtype, int, int, int, bool, bool], Any] = {}


def warpspec_factored_fwd_mode() -> str:
    """Return normalized mode for ``HALO_INKLING2_WARPSPEC_FACTORED_FWD`` (``auto``/``on``/``off``)."""
    raw = (env_str("HALO_INKLING2_WARPSPEC_FACTORED_FWD", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("1", "true", "on", "yes"):
        return "on"
    return "auto"


def warpspec_fwd_enabled() -> bool:
    """Whether SM120 warp-specialized CuTe-DSL attention forward is enabled (`auto` default)."""
    raw = (env_str("HALO_INKLING2_WARPSPEC_FWD", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return False
    return raw in ("auto", "1", "true", "on", "yes")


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
    """Lazily define `Sm120WarpSpecAttnFwd` so CPU-only environments without CuTe-DSL import cleanly."""
    global _KERNEL_CLASS
    if _KERNEL_CLASS is not None:
        return _KERNEL_CLASS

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

    class Sm120WarpSpecAttnFwd:
        """SM120 Warp-Specialized Attention Forward (1 TMA warp + 2x4-warp Ping-Pong MMA, 128x64)."""

        arch = 120

        def __init__(
            self,
            dtype: type[cutlass.Numeric] = cutlass.BFloat16,
            head_dim: int = 128,
            qhead_per_kvhead: int = 3,
            tile_m: int = WARPSPEC_FWD_TILE_M,
            tile_n: int = WARPSPEC_FWD_TILE_N,
            num_stages: int = 2,
            has_valid_mask: bool = False,
            window_fits_extent: bool = True,
        ):
            self.dtype = dtype
            self.head_dim = head_dim
            self.tile_hdim = int(math.ceil(head_dim / 16) * 16)
            self.qhead_per_kvhead = qhead_per_kvhead
            self.tile_m = tile_m
            self.tile_n = tile_n
            self.num_stages = num_stages
            self.has_valid_mask = has_valid_mask
            self.window_fits_extent = window_fits_extent

            # 2 MMA warpgroups (8 warps = 256 threads) + 1 Producer warpgroup (4 warps = 128 threads) = 384 threads.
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
            self.sK_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_hdim), stage=self.num_stages
            )
            self.sV_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_n, self.tile_hdim), stage=self.num_stages
            )
            self.sBias_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_n), stage=self.num_stages
            )
            self.sO_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_hdim), stage=None
            )

        def _get_tiled_mma(self):
            mma_op = warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16))
            tiled_mma_qk = cute.make_tiled_mma(
                mma_op,
                (self.num_mma_warps, 1, 1),
                permutation_mnk=(self.num_mma_warps * 16, 16, 16),
            )
            tiled_mma_pv = cute.make_tiled_mma(
                mma_op,
                (self.num_mma_warps, 1, 1),
                permutation_mnk=(self.num_mma_warps * 16, 16, 16),
            )
            return tiled_mma_qk, tiled_mma_pv

        def _get_shared_storage_cls(self):
            cosize_sQV = max(cute.cosize(self.sQ_layout), cute.cosize(self.sV_layout))
            sQV_struct = cute.struct.Align[cute.struct.MemRange[self.dtype, cosize_sQV], self.buffer_align_bytes]
            sK_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sK_layout)], self.buffer_align_bytes
            ]
            sBias_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sBias_layout)], self.buffer_align_bytes
            ]
            mbar_q_struct = cute.struct.MemRange[cutlass.Int64, 2]
            mbar_k_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_v_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_b_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]

            @cute.struct
            class SharedStorage:
                mbar_ptr_Q: mbar_q_struct
                mbar_ptr_K: mbar_k_struct
                mbar_ptr_V: mbar_v_struct
                mbar_ptr_Bias: mbar_b_struct
                sQ: sQV_struct
                sK: sK_struct
                sBias: sBias_struct

            return SharedStorage

        @cute.jit
        def __call__(
            self,
            mQ: cute.Tensor,  # (B, H, S, D)
            mK: cute.Tensor,  # (B, H_KV, S, D)
            mV: cute.Tensor,  # (B, H_KV, S, D)
            mBias: cute.Tensor,  # (B, S, H, EXTENT)
            mSinks: cute.Tensor,  # (B, H, S)
            mFirstK: cute.Tensor,  # (B, S) Int32
            mValid: Optional[cute.Tensor],  # (B, S) Int8 or None
            mO: cute.Tensor,  # (B, S, H, D)
            mLSE: cute.Tensor,  # (B, H, S) Float32
            softmax_scale: Float32,
            stream: cuda.CUstream = None,
        ):
            self._setup_attributes()
            SharedStorage = self._get_shared_storage_cls()
            tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()

            mQ, mK, mV, mBias, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mBias, mO)]

            # Permute to (S, D, H, B) for Q/K/V/O and (S, EXTENT, H, B) for Bias.
            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mV_t = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[2, 3, 1, 0]))
            mBias_t = cute.make_tensor(mBias.iterator, cute.select(mBias.layout, mode=[1, 3, 2, 0]))
            mO_t = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[1, 3, 2, 0]))

            tma_op_g2s = cpasync.CopyBulkTensorTileG2SOp()
            tma_op_s2g = cpasync.CopyBulkTensorTileS2GOp()

            tma_atom_Q, tma_tensor_Q = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mQ_t, self.sQ_layout, (self.tile_m, self.tile_hdim), 1
            )
            tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
                tma_op_g2s,
                mK_t,
                cute.select(self.sK_layout, mode=[0, 1]),
                (self.tile_n, self.tile_hdim),
                1,
            )
            tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
                tma_op_g2s,
                mV_t,
                cute.select(self.sV_layout, mode=[0, 1]),
                (self.tile_n, self.tile_hdim),
                1,
            )
            tma_atom_Bias, tma_tensor_Bias = cpasync.make_tiled_tma_atom(
                tma_op_g2s,
                mBias_t,
                cute.select(self.sBias_layout, mode=[0, 1]),
                (self.tile_m, self.tile_n),
                1,
            )
            tma_atom_O, tma_tensor_O = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mO_t, self.sO_layout, (self.tile_m, self.tile_hdim), 1
            )

            self.tma_bytes_Q = cute.size_in_bytes(self.dtype, self.sQ_layout)
            self.tma_bytes_K = cute.size_in_bytes(self.dtype, cute.select(self.sK_layout, mode=[0, 1]))
            self.tma_bytes_V = cute.size_in_bytes(self.dtype, cute.select(self.sV_layout, mode=[0, 1]))
            self.tma_bytes_Bias = cute.size_in_bytes(
                self.dtype, cute.select(self.sBias_layout, mode=[0, 1])
            )

            seq_len = cute.size(mQ_t.shape[0])
            num_heads = cute.size(mQ_t.shape[2])
            batch_size = cute.size(mQ_t.shape[3])
            num_m_blocks = cute.ceil_div(seq_len, self.tile_m)

            # Reverse-M grid so longest causal blocks launch first across SMs.
            grid_dim = (num_m_blocks, num_heads, batch_size)
            softmax_scale_log2 = Float32(softmax_scale * _LOG2E)

            self.kernel(
                tma_tensor_Q,
                tma_tensor_K,
                tma_tensor_V,
                tma_tensor_Bias,
                mSinks,
                mFirstK,
                mValid,
                tma_tensor_O,
                mLSE,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_V,
                tma_atom_Bias,
                tma_atom_O,
                softmax_scale_log2,
                Int32(seq_len),
                Int32(cute.size(mBias_t.shape[1])),
                self.sQ_layout,
                self.sK_layout,
                self.sV_layout,
                self.sBias_layout,
                self.sO_layout,
                tiled_mma_qk,
                tiled_mma_pv,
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
            mBias: cute.Tensor,
            mSinks: cute.Tensor,
            mFirstK: cute.Tensor,
            mValid: Optional[cute.Tensor],
            mO: cute.Tensor,
            mLSE: cute.Tensor,
            tma_atom_Q: cute.CopyAtom,
            tma_atom_K: cute.CopyAtom,
            tma_atom_V: cute.CopyAtom,
            tma_atom_Bias: cute.CopyAtom,
            tma_atom_O: cute.CopyAtom,
            softmax_scale_log2: Float32,
            seq_len: Int32,
            extent: Int32,
            sQ_layout: cute.ComposedLayout,
            sK_layout: cute.ComposedLayout,
            sV_layout: cute.ComposedLayout,
            sBias_layout: cute.ComposedLayout,
            sO_layout: cute.ComposedLayout,
            tiled_mma_qk: cute.TiledMma,
            tiled_mma_pv: cute.TiledMma,
            SharedStorage: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx, bidy, bidz = cute.arch.block_idx()
            gdx, _, _ = cute.arch.grid_dim()
            m_block = (gdx - 1) - bidx
            head_idx = bidy
            batch_idx = bidz
            kv_head_idx = head_idx // self.qhead_per_kvhead

            if warp_idx == self.tma_warp_id:
                for tma_atom in (tma_atom_Q, tma_atom_K, tma_atom_V, tma_atom_Bias, tma_atom_O):
                    cpasync.prefetch_descriptor(tma_atom)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tma_group = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
            mma_group = cutlass.pipeline.CooperativeGroup(
                cutlass.pipeline.Agent.Thread, self.num_mma_warps
            )
            pipeline_q = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_Q.data_ptr(),
                num_stages=1,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_Q,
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
            pipeline_b = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_Bias.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_Bias,
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
            sV = storage.sQ.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
            sVt = layout_utils.transpose_view(sV)
            sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
            sBias = storage.sBias.get_tensor(sBias_layout.outer, swizzle=sBias_layout.inner)
            sO = storage.sK.get_tensor(sO_layout.outer, swizzle=sO_layout.inner)

            q_start = m_block * self.tile_m
            lo_k = Int32(mFirstK[batch_idx, q_start])
            n_block_min = lo_k // self.tile_n
            k_end = cutlass.min(q_start + self.tile_m, seq_len)
            n_block_max = cute.ceil_div(k_end, self.tile_n)
            n_tiles = cutlass.max(n_block_max - n_block_min, Int32(0))
            extent_blocks = extent // self.tile_n

            pipeline_init_wait(cluster_shape_mn=(1, 1))

            # Producer: WG2 (warps 8..11; warp 8 issues async TMA G2S).
            if warp_idx >= self.num_mma_warps:
                cute.arch.setmaxregister_decrease(self.num_regs_load)
                if warp_idx == self.tma_warp_id:
                    mQ_cur = mQ[None, None, head_idx, batch_idx]
                    gQ = cute.local_tile(mQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                    load_Q, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_Q, 0, cute.make_layout(1), gQ, sQ, single_stage=True
                    )

                    mK_cur = mK[None, None, kv_head_idx, batch_idx]
                    mV_cur = mV[None, None, kv_head_idx, batch_idx]
                    mBias_cur = mBias[None, None, head_idx, batch_idx]
                    gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (None, 0))
                    gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdim), (None, 0))
                    gBias = cute.local_tile(mBias_cur, (self.tile_m, self.tile_n), (m_block, None))

                    load_K, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_K, 0, cute.make_layout(1), gK, sK
                    )
                    load_V, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_V, 0, cute.make_layout(1), gV, sV
                    )
                    load_Bias, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_Bias, 0, cute.make_layout(1), gBias, sBias
                    )

                    q_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, 1
                    )
                    pipeline_q.producer_acquire(q_prod_state)
                    load_Q(tma_bar_ptr=pipeline_q.sync_object_full.get_barrier(0))

                    k_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    v_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    b_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )

                    if n_tiles > 0:
                        # Overlap K[0] and Bias[0] TMA with consumer sQ -> rQ copy.
                        n0 = n_block_min
                        pipeline_k.producer_acquire(k_prod_state)
                        load_K(
                            src_idx=n0,
                            dst_idx=k_prod_state.index,
                            tma_bar_ptr=pipeline_k.sync_object_full.get_barrier(k_prod_state.index),
                        )
                        k_prod_state.advance()

                        if const_expr(self.window_fits_extent) or (
                            q_start - (n0 * self.tile_n + self.tile_n - 1) < extent
                        ):
                            slot0 = n0 & (extent_blocks - 1)
                            pipeline_b.producer_acquire(b_prod_state)
                            load_Bias(
                                src_idx=slot0,
                                dst_idx=b_prod_state.index,
                                tma_bar_ptr=pipeline_b.sync_object_full.get_barrier(b_prod_state.index),
                            )
                            b_prod_state.advance()

                        # Wait for consumers to finish sQ -> rQ before overwriting sQ with V[0].
                        q_prod_state.advance()
                        pipeline_q.producer_acquire(q_prod_state)
                        pipeline_v.producer_acquire(v_prod_state)
                        load_V(
                            src_idx=n0,
                            dst_idx=v_prod_state.index,
                            tma_bar_ptr=pipeline_v.sync_object_full.get_barrier(v_prod_state.index),
                        )
                        v_prod_state.advance()

                        for n_it in cutlass.range(1, n_tiles, unroll=1):
                            nb = n_block_min + n_it
                            pipeline_k.producer_acquire(k_prod_state)
                            load_K(
                                src_idx=nb,
                                dst_idx=k_prod_state.index,
                                tma_bar_ptr=pipeline_k.sync_object_full.get_barrier(k_prod_state.index),
                            )
                            k_prod_state.advance()

                            if const_expr(self.window_fits_extent) or (
                                q_start - (nb * self.tile_n + self.tile_n - 1) < extent
                            ):
                                slot = nb & (extent_blocks - 1)
                                pipeline_b.producer_acquire(b_prod_state)
                                load_Bias(
                                    src_idx=slot,
                                    dst_idx=b_prod_state.index,
                                    tma_bar_ptr=pipeline_b.sync_object_full.get_barrier(b_prod_state.index),
                                )
                                b_prod_state.advance()

                            pipeline_v.producer_acquire(v_prod_state)
                            load_V(
                                src_idx=nb,
                                dst_idx=v_prod_state.index,
                                tma_bar_ptr=pipeline_v.sync_object_full.get_barrier(v_prod_state.index),
                            )
                            v_prod_state.advance()

            # Consumers: Warps 0..7 (WG0 = 0..3, WG1 = 4..7) Ping-Pong MMA + Softmax.
            else:
                cute.arch.setmaxregister_increase(self.num_regs_mma)
                tidx, _, _ = cute.arch.thread_idx()
                wg_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_wg)

                thr_mma_qk = tiled_mma_qk.get_slice(tidx)
                thr_mma_pv = tiled_mma_pv.get_slice(tidx)

                tSrQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ))
                tSrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK[None, None, 0]))
                tOrVt = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sVt[None, None, 0]))

                acc_O = cute.make_rmem_tensor(
                    thr_mma_pv.partition_shape_C((self.tile_m, self.tile_hdim)), Float32
                )
                acc_O.fill(0.0)
                acc_S = cute.make_rmem_tensor(
                    thr_mma_qk.partition_shape_C((self.tile_m, self.tile_n)), Float32
                )

                smem_atom_QK = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
                )
                smem_atom_V = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
                )
                smem_thr_copy_Q = utils.make_tiled_copy_A(smem_atom_QK, tiled_mma_qk).get_slice(tidx)
                smem_thr_copy_K = utils.make_tiled_copy_B(smem_atom_QK, tiled_mma_qk).get_slice(tidx)
                smem_thr_copy_V = utils.make_tiled_copy_B(smem_atom_V, tiled_mma_pv).get_slice(tidx)
                smem_thr_copy_Bias = utils.make_tiled_copy_A(smem_atom_QK, tiled_mma_pv).get_slice(tidx)

                tSsQ = smem_thr_copy_Q.partition_S(sQ)
                tSsK = smem_thr_copy_K.partition_S(sK)
                tOsVt = smem_thr_copy_V.partition_S(sVt)
                tSsBias = smem_thr_copy_Bias.partition_S(sBias)
                tSrBias = thr_mma_pv.make_fragment_A(thr_mma_pv.partition_A(sBias[None, None, 0]))
                tSrBias_copy_view = smem_thr_copy_Bias.retile(tSrBias)

                q_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, 1
                )
                pipeline_q.consumer_wait(q_cons_state)
                cute.copy(smem_thr_copy_Q, tSsQ, smem_thr_copy_Q.retile(tSrQ))
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                pipeline_q.consumer_release(q_cons_state)

                cS = cute.make_identity_tensor((self.tile_m, self.tile_n))
                tScS = thr_mma_qk.partition_C(cS)
                tScS_mn = layout_utils.reshape_acc_to_mn(tScS)
                num_rows = cute.size(tScS_mn.shape[0])
                row_max = cute.make_rmem_tensor(num_rows, Float32)
                row_sum = cute.make_rmem_tensor(num_rows, Float32)
                row_first_k = cute.make_rmem_tensor(num_rows, Int32)
                row_q_idx = cute.make_rmem_tensor(num_rows, Int32)

                for r in cutlass.range_constexpr(num_rows):
                    qr = q_start + Int32(tScS_mn[r, 0][0])
                    row_q_idx[r] = qr
                    if qr < seq_len:
                        sink_val = Float32(mSinks[batch_idx, head_idx, qr])
                        row_max[r] = sink_val * Float32(_LOG2E)
                        row_first_k[r] = Int32(mFirstK[batch_idx, qr])
                    else:
                        row_max[r] = Float32(0.0)
                        row_first_k[r] = seq_len
                    row_sum[r] = Float32(1.0)

                k_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )
                v_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )
                b_cons_state = pipeline_custom.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.num_stages
                )

                if n_tiles > 0:  # noqa: SIM102
                    if wg_idx == 1:
                        cute.arch.barrier_arrive(
                            barrier_id=_BARRIER_SCHED_WG0, number_of_threads=self.num_mma_threads
                        )

                for n_it in cutlass.range(n_tiles, unroll=1):
                    nb = n_block_min + n_it
                    k_start = nb * self.tile_n

                    # 1) Ping-pong Tensor Core turn: acc_S = Q @ K^T.
                    cute.arch.barrier(
                        barrier_id=_BARRIER_SCHED_WG0 + wg_idx,
                        number_of_threads=self.num_mma_threads,
                    )
                    pipeline_k.consumer_wait(k_cons_state)
                    acc_S.fill(0.0)
                    sm80_utils.gemm_rs(
                        thr_mma_qk,
                        acc_S,
                        tSrQ,
                        tSrK,
                        tSsK[None, None, None, k_cons_state.index],
                        smem_thr_copy_K,
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    pipeline_k.consumer_release(k_cons_state)
                    k_cons_state.advance()

                    # Hand Tensor Cores to peer WG while this WG runs Bias + Softmax.
                    cute.arch.barrier_arrive(
                        barrier_id=_BARRIER_SCHED_WG0 + (1 - wg_idx),
                        number_of_threads=self.num_mma_threads,
                    )

                    # 2) Scale acc_S, inject ring Bias via ldmatrix, apply causal/FirstK/Valid mask.
                    acc_S.store(acc_S.load() * softmax_scale_log2)
                    need_bias = const_expr(self.window_fits_extent) or (
                        q_start - (k_start + self.tile_n - 1) < extent
                    )
                    if need_bias:
                        pipeline_b.consumer_wait(b_cons_state)
                        cute.copy(
                            smem_thr_copy_Bias,
                            tSsBias[None, None, None, b_cons_state.index],
                            tSrBias_copy_view,
                        )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        pipeline_b.consumer_release(b_cons_state)
                        b_cons_state.advance()

                        acc_S_frg = layout_utils.reshape_acc_to_frgA(acc_S)
                        bias_f32 = tSrBias.load().to(Float32) * Float32(_LOG2E)
                        if const_expr(self.window_fits_extent):
                            acc_S_frg.store(acc_S_frg.load() + bias_f32)
                        else:
                            tSrBias_mn = layout_utils.reshape_acc_to_mn(
                                cute.make_tensor(
                                    tSrBias.iterator,
                                    cute.make_layout(acc_S.layout.shape, stride=acc_S.layout.stride),
                                )
                            )
                            acc_S_mn_b = layout_utils.reshape_acc_to_mn(acc_S)
                            for r in cutlass.range_constexpr(num_rows):
                                qr = row_q_idx[r]
                                for c in cutlass.range_constexpr(cute.size(acc_S_mn_b.shape[1])):
                                    kc = k_start + Int32(tScS_mn[r, c][1])
                                    if qr - kc < extent:
                                        acc_S_mn_b[r, c] = (
                                            acc_S_mn_b[r, c] + Float32(tSrBias_mn[r, c]) * Float32(_LOG2E)
                                        )

                    acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
                    ncol = cute.size(acc_S_mn.shape[1])
                    if const_expr(self.has_valid_mask):
                        for c in cutlass.range_constexpr(ncol):
                            kc = k_start + Int32(tScS_mn[0, c][1])
                            v_ok = (kc < seq_len) and (Int32(mValid[batch_idx, kc]) > 0)
                            for r in cutlass.range_constexpr(num_rows):
                                qr = row_q_idx[r]
                                fk = row_first_k[r]
                                if not (v_ok and (kc <= qr) and (kc >= fk)):
                                    acc_S_mn[r, c] = -Float32.inf
                    else:
                        for r in cutlass.range_constexpr(num_rows):
                            qr = row_q_idx[r]
                            fk = row_first_k[r]
                            for c in cutlass.range_constexpr(ncol):
                                kc = k_start + Int32(tScS_mn[r, c][1])
                                if not ((kc <= qr) and (kc >= fk) and (kc < seq_len)):
                                    acc_S_mn[r, c] = -Float32.inf

                    # 3) Online softmax + acc_O rescale.
                    acc_O_mn = layout_utils.reshape_acc_to_mn(acc_O)
                    for r in cutlass.range_constexpr(num_rows):
                        row_vals = acc_S_mn[r, None].load()
                        m_cur = utils.fmax_reduce(row_vals, init_val=row_max[r], arch=120)
                        m_ij = cute.arch.warp_reduction_max(m_cur, threads_in_group=4)
                        alpha = cute.math.exp2(row_max[r] - m_ij, fastmath=True)
                        p_vals = cute.math.exp2(row_vals - m_ij, fastmath=True)
                        p_sum_local = utils.fadd_reduce(p_vals, arch=120)
                        p_sum = cute.arch.warp_reduction_sum(p_sum_local, threads_in_group=4)
                        acc_S_mn[r, None].store(p_vals)
                        row_sum[r] = row_sum[r] * alpha + p_sum
                        row_max[r] = m_ij
                        acc_O_mn[r, None].store(acc_O_mn[r, None].load() * alpha)

                    tOrP_f32 = layout_utils.reshape_acc_to_frgA(acc_S)
                    tOrP = cute.make_rmem_tensor_like(tOrP_f32, self.dtype)
                    utils.cvt_f16(tOrP_f32, tOrP)

                    # 4) acc_O += P @ V.
                    pipeline_v.consumer_wait(v_cons_state)
                    sm80_utils.gemm_rs(
                        thr_mma_pv,
                        acc_O,
                        tOrP,
                        tOrVt,
                        tOsVt[None, None, None, v_cons_state.index],
                        smem_thr_copy_V,
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    pipeline_v.consumer_release(v_cons_state)
                    v_cons_state.advance()

                # Finalize O = acc_O / row_sum and base-2 LSE = row_max + log2(row_sum).
                acc_O_mn = layout_utils.reshape_acc_to_mn(acc_O)
                for r in cutlass.range_constexpr(num_rows):
                    inv_l = Float32(1.0) / row_sum[r]
                    acc_O_mn[r, None].store(acc_O_mn[r, None].load() * inv_l)

                cO = cute.make_identity_tensor((self.tile_m, self.tile_hdim))
                tOcO_mn = layout_utils.reshape_acc_to_mn(thr_mma_pv.partition_C(cO))
                if tOcO_mn[0, 0][1] == 0:
                    for r in cutlass.range_constexpr(num_rows):
                        qr = row_q_idx[r]
                        if qr < seq_len:
                            lse2 = row_max[r] + cute.math.log2(row_sum[r], fastmath=True)
                            mLSE[batch_idx, head_idx, qr] = lse2

                # Epilogue: R->S into sO (aliased with sK) via StMatrix, then TMA S->G.
                rO = cute.make_fragment_like(acc_O, self.dtype)
                utils.cvt_f16(acc_O, rO)
                cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)
                smem_store_atom = cute.make_copy_atom(
                    warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
                )
                smem_thr_copy_O = cute.make_tiled_copy_C(smem_store_atom, tiled_mma_pv).get_slice(tidx)
                cute.copy(smem_store_atom, smem_thr_copy_O.retile(rO), smem_thr_copy_O.partition_D(sO))

                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)
                if warp_idx == 0:
                    mO_cur = mO[None, None, head_idx, batch_idx]
                    gO = cute.local_tile(mO_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                    store_O, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_O, 0, cute.make_layout(1), sO, gO, single_stage=True
                    )
                    store_O()
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

    _KERNEL_CLASS = Sm120WarpSpecAttnFwd
    return _KERNEL_CLASS


def _torch_to_cutlass_dtype(dtype: torch.dtype):
    import cutlass  # noqa: PLC0415

    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    raise ValueError(f"Unsupported dtype for Sm120WarpSpecAttnFwd: {dtype}")


def compile_sm120_warpspec_fwd(
    *,
    dtype: torch.dtype,
    head_dim: int,
    gqa_groups: int,
    window_fits_extent: bool,
    has_valid_mask: bool,
    extra_options: str = "",
) -> Any:
    """Compile (or fetch cached) symbolic-shape TVM-FFI `Sm120WarpSpecAttnFwd` kernel."""
    key = (dtype, head_dim, gqa_groups, window_fits_extent, has_valid_mask)
    if not extra_options and key in _fwd_compile_cache:
        return _fwd_compile_cache[key]

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")

    def _compile() -> Any:
        import cutlass  # noqa: PLC0415
        import cutlass.cute as cute  # noqa: PLC0415
        from cutlass import Float32  # noqa: PLC0415
        from quack.compile_utils import make_fake_stream, make_fake_tensor  # noqa: PLC0415

        kernel_cls = _get_kernel_class()
        cutlass_dt = _torch_to_cutlass_dtype(dtype)
        fa = kernel_cls(
            dtype=cutlass_dt,
            head_dim=head_dim,
            qhead_per_kvhead=gqa_groups,
            tile_m=WARPSPEC_FWD_TILE_M,
            tile_n=WARPSPEC_FWD_TILE_N,
            num_stages=2,
            has_valid_mask=has_valid_mask,
            window_fits_extent=window_fits_extent,
        )

        sym_b = cute.sym_int32()
        sym_h = cute.sym_int32()
        sym_hkv = cute.sym_int32()
        sym_s = cute.sym_int32()
        sym_e = cute.sym_int32(divisibility=WARPSPEC_FWD_TILE_N)

        mQ = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s, head_dim), divisibility=8)
        mK = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mV = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mBias = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, sym_e), divisibility=8)
        # mSinks may be contiguous [B, H, S] OR transposed [B, S, H].transpose(1, 2) -> fully dynamic strides!
        mSinks = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s), divisibility=1, leading_dim=None)
        mFirstK = make_fake_tensor(cutlass.Int32, (sym_b, sym_s), divisibility=1, leading_dim=None)
        mValid = (
            make_fake_tensor(cutlass.Int8, (sym_b, sym_s), divisibility=1, leading_dim=None)
            if has_valid_mask
            else None
        )
        mO = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, head_dim), divisibility=8)
        mLSE = make_fake_tensor(cutlass.Float32, (sym_b, sym_h, sym_s), divisibility=1)

        opts = "--enable-tvm-ffi"
        if not torch.cuda.is_available() and "--gpu-arch" not in extra_options:
            opts = f"{opts} --gpu-arch sm_120a"
        if extra_options:
            opts = f"{opts} {extra_options}"

        return cute.compile(
            fa,
            mQ,
            mK,
            mV,
            mBias,
            mSinks,
            mFirstK,
            mValid,
            mO,
            mLSE,
            Float32(1.0 / math.sqrt(head_dim)),
            make_fake_stream(),
            options=opts,
        )

    if extra_options:
        return _compile()
    ensure_fa4_kernel_cache_env()
    compiled = load_or_compile_cute_dsl(
        "sm120_warpspec_fwd",
        (str(dtype), head_dim, gqa_groups, window_fits_extent, has_valid_mask),
        [__file__],
        _compile,
    )
    _fwd_compile_cache[key] = compiled
    return compiled


def _tma_aligned_bf16_fp16(t: torch.Tensor) -> bool:
    """Verify TMA 16-byte base alignment, unit inner stride, and 8-element outer stride divisibility."""
    return (
        t.stride(-1) == 1
        and (t.data_ptr() & 15) == 0
        and all((t.stride(i) & 7) == 0 for i in range(t.dim() - 1))
    )


def can_use_sm120_warpspec_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias_bsh: torch.Tensor,
    sinks_3d: torch.Tensor,
    first_k: torch.Tensor,
    valid: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    use_ring: bool,
    window_fits_extent: bool,
) -> bool:
    """Return True iff the call can safely run on SM120 warp-specialized TMA CuTe-DSL forward."""
    if not warpspec_fwd_enabled() or not use_ring:
        return False
    if torch.compiler.is_compiling():
        return False
    if not query.is_cuda or not is_sm120_gpu(query.device):
        return False
    if not _check_cute_deps():
        return False
    if any(
        t.device != query.device
        for t in (key, value, bias_bsh, sinks_3d, first_k, out, lse)
    ) or (valid is not None and valid.device != query.device):
        return False
    if query.dtype not in _SUPPORTED_DTYPES:
        return False
    if (
        key.dtype != query.dtype
        or value.dtype != query.dtype
        or bias_bsh.dtype != query.dtype
        or sinks_3d.dtype != query.dtype
        or out.dtype != query.dtype
        or lse.dtype != torch.float32
        or first_k.dtype != torch.int32
    ):
        return False
    if valid is not None and valid.dtype != torch.int8:
        return False
    B, H, S, D = query.shape
    H_KV = key.shape[1]
    E = bias_bsh.shape[-1]
    if D not in _SUPPORTED_HEAD_DIMS or B <= 0 or H <= 0 or H_KV <= 0 or S <= 0:
        return False
    if H % H_KV != 0:
        return False
    if key.shape != (B, H_KV, S, D) or value.shape != (B, H_KV, S, D):
        return False
    if bias_bsh.shape != (B, S, H, E) or out.shape != (B, S, H, D):
        return False
    if sinks_3d.shape != (B, H, S) or lse.shape != (B, H, S) or first_k.shape != (B, S):
        return False
    if valid is not None and valid.shape != (B, S):
        return False
    if E < WARPSPEC_FWD_TILE_N or (E & (E - 1)) != 0:
        return False
    if lse.stride(-1) != 1:
        return False
    if not (
        _tma_aligned_bf16_fp16(query)
        and _tma_aligned_bf16_fp16(key)
        and _tma_aligned_bf16_fp16(value)
        and _tma_aligned_bf16_fp16(bias_bsh)
        and _tma_aligned_bf16_fp16(out)
    ):
        return False
    # Never trigger a cold CuTe-DSL JIT compile inside CUDA Graph capture.
    if torch.cuda.is_current_stream_capturing():
        cache_key = (query.dtype, D, H // H_KV, window_fits_extent, valid is not None)
        if cache_key not in _fwd_compile_cache:
            return False
    return True


def launch_sm120_warpspec_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias_bsh: torch.Tensor,
    sinks_3d: torch.Tensor,
    first_k: torch.Tensor,
    valid: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    scaling: float,
    *,
    window_fits_extent: bool,
) -> None:
    """Launch compiled SM120 warp-specialized TMA forward writing `out` and base-2 `lse`."""
    _, H, _, D = query.shape
    H_KV = key.shape[1]
    compiled = compile_sm120_warpspec_fwd(
        dtype=query.dtype,
        head_dim=D,
        gqa_groups=H // H_KV,
        window_fits_extent=window_fits_extent,
        has_valid_mask=valid is not None,
    )
    compiled(query, key, value, bias_bsh, sinks_3d, first_k, valid, out, lse, float(scaling))


def warm_sm120_warpspec_fwd(
    *,
    dtype: torch.dtype,
    head_dim: int,
    gqa_groups: int,
    device: torch.device,
) -> None:
    """Pre-compile symbolic SM120 warp-specialized forward kernels (sliding + full, unmasked + masked)."""
    if not warpspec_fwd_enabled() or dtype not in _SUPPORTED_DTYPES or head_dim not in _SUPPORTED_HEAD_DIMS:
        return
    if not is_sm120_gpu(device) or not _check_cute_deps():
        return
    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        for window_fits_extent in (True, False):
            for has_valid_mask in (False, True):
                compile_sm120_warpspec_fwd(
                    dtype=dtype,
                    head_dim=head_dim,
                    gqa_groups=gqa_groups,
                    window_fits_extent=window_fits_extent,
                    has_valid_mask=has_valid_mask,
                )


_FACTORED_FWD_TILE_M = 64
_FACTORED_FWD_TILE_N = 64


def _get_factored_kernel_class() -> type:
    """Lazily define `Sm120WarpSpecFactoredAttnFwd` (64x64 12-warp TMA + 2-WG ping-pong factored fwd)."""
    global _FACTORED_KERNEL_CLASS
    if _FACTORED_KERNEL_CLASS is not None:
        return _FACTORED_KERNEL_CLASS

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

    _BARRIER_WG0_LOCAL = 4
    _BARRIER_WG1_LOCAL = 5

    class Sm120WarpSpecFactoredAttnFwd:
        """SM120 12-warp TMA + 2-WG Split-M ping-pong factored Attention Forward (64x64, on-the-fly ``R @ P``)."""

        arch = 120

        def __init__(
            self,
            dtype: type[cutlass.Numeric] = cutlass.BFloat16,
            head_dim: int = 128,
            d_rel: int = 16,
            qhead_per_kvhead: int = 3,
            tile_m: int = _FACTORED_FWD_TILE_M,
            tile_n: int = _FACTORED_FWD_TILE_N,
            num_stages: int = 2,
            has_valid_mask: bool = False,
            window_fits_extent: bool = True,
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
                self.dtype, LayoutEnum.ROW_MAJOR, (32, 128), stage=2
            )
            self.sO_layout = sm90_utils.make_smem_layout(
                self.dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_hdim), stage=None
            )

        def _get_tiled_mma(self):
            mma_op = warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16))
            perm_n = cute.make_layout((8, 2, 2), stride=(1, 16, 8))
            tiled_mma_qk = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, perm_n, 16))
            tiled_mma_pv = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(32, perm_n, 16))
            return tiled_mma_qk, tiled_mma_pv

        def _get_shared_storage_cls(self):
            cosize_sQV = max(cute.cosize(self.sQ_layout), cute.cosize(self.sV_layout))
            cosize_sScrR = max(cute.cosize(self.sScratch_layout), cute.cosize(self.sR_layout))
            sQV_struct = cute.struct.Align[cute.struct.MemRange[self.dtype, cosize_sQV], self.buffer_align_bytes]
            sK_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sK_layout)], self.buffer_align_bytes
            ]
            sP_chunks_struct = cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(self.sP_chunks_layout)], self.buffer_align_bytes
            ]
            sScrR_struct = cute.struct.Align[cute.struct.MemRange[self.dtype, cosize_sScrR], self.buffer_align_bytes]
            reduce_struct = cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 32], 16]
            mbar_q_struct = cute.struct.MemRange[cutlass.Int64, 2]
            mbar_k_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_v_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            mbar_p_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]

            @cute.struct
            class SharedStorage:
                mbar_ptr_Q: mbar_q_struct
                mbar_ptr_K: mbar_k_struct
                mbar_ptr_V: mbar_v_struct
                mbar_ptr_P: mbar_p_struct
                sRowMax: reduce_struct
                sRowSum: reduce_struct
                sQ: sQV_struct
                sK: sK_struct
                sP_chunks: sP_chunks_struct
                sScratch: sScrR_struct

            return SharedStorage

        @cute.jit
        def __call__(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mR: cute.Tensor,
            mP: cute.Tensor,
            mSinks: cute.Tensor,
            mFirstK: cute.Tensor,
            mValid: Optional[cute.Tensor],
            mO: cute.Tensor,
            mLSE: cute.Tensor,
            softmax_scale: Float32,
            stream: cuda.CUstream = None,
        ):
            self._setup_attributes()
            SharedStorage = self._get_shared_storage_cls()
            tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()

            mQ, mK, mV, mR, mP, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mR, mP, mO)]

            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mV_t = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[2, 3, 1, 0]))
            mR_t = cute.make_tensor(mR.iterator, cute.select(mR.layout, mode=[1, 3, 2, 0]))
            mO_t = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[1, 3, 2, 0]))

            tma_op_g2s = cpasync.CopyBulkTensorTileG2SOp()
            tma_op_s2g = cpasync.CopyBulkTensorTileS2GOp()

            tma_atom_Q, tma_tensor_Q = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mQ_t, self.sQ_layout, (self.tile_m, self.tile_hdim), 1
            )
            tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
                tma_op_g2s,
                mK_t,
                cute.select(self.sK_layout, mode=[0, 1]),
                (self.tile_n, self.tile_hdim),
                1,
            )
            tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
                tma_op_g2s,
                mV_t,
                cute.select(self.sV_layout, mode=[0, 1]),
                (self.tile_n, self.tile_hdim),
                1,
            )
            tma_atom_R, tma_tensor_R = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mR_t, self.sR_layout, (self.tile_m, self.d_rel), 1
            )
            tma_atom_P, tma_tensor_P = cpasync.make_tiled_tma_atom(
                tma_op_g2s, mP, self.sP_chunk_layout, (self.d_rel, 32), 1
            )
            tma_atom_O, tma_tensor_O = cpasync.make_tiled_tma_atom(
                tma_op_s2g, mO_t, self.sO_layout, (self.tile_m, self.tile_hdim), 1
            )

            self.tma_bytes_QR = (
                cute.size_in_bytes(self.dtype, self.sQ_layout)
                + cute.size_in_bytes(self.dtype, self.sR_layout)
            )
            self.tma_bytes_K = cute.size_in_bytes(self.dtype, cute.select(self.sK_layout, mode=[0, 1]))
            self.tma_bytes_V = cute.size_in_bytes(self.dtype, cute.select(self.sV_layout, mode=[0, 1]))
            self.tma_bytes_P = 4 * cute.size_in_bytes(self.dtype, self.sP_chunk_layout)

            seq_len = cute.size(mQ_t.shape[0])
            num_heads = cute.size(mQ_t.shape[2])
            batch_size = cute.size(mQ_t.shape[3])
            num_m_blocks = cute.ceil_div(seq_len, self.tile_m)
            grid_dim = (num_m_blocks, num_heads, batch_size)
            softmax_scale_log2 = Float32(softmax_scale * _LOG2E)

            self.kernel(
                tma_tensor_Q,
                tma_tensor_K,
                tma_tensor_V,
                tma_tensor_R,
                tma_tensor_P,
                mSinks,
                mFirstK,
                mValid,
                tma_tensor_O,
                mLSE,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_V,
                tma_atom_R,
                tma_atom_P,
                tma_atom_O,
                softmax_scale_log2,
                Int32(seq_len),
                Int32(cute.size(mP.shape[1])),
                self.sQ_layout,
                self.sK_layout,
                self.sV_layout,
                self.sR_layout,
                self.sP_chunks_layout,
                self.sScratch_layout,
                self.sO_layout,
                tiled_mma_qk,
                tiled_mma_pv,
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
            mSinks: cute.Tensor,
            mFirstK: cute.Tensor,
            mValid: Optional[cute.Tensor],
            mO: cute.Tensor,
            mLSE: cute.Tensor,
            tma_atom_Q: cute.CopyAtom,
            tma_atom_K: cute.CopyAtom,
            tma_atom_V: cute.CopyAtom,
            tma_atom_R: cute.CopyAtom,
            tma_atom_P: cute.CopyAtom,
            tma_atom_O: cute.CopyAtom,
            softmax_scale_log2: Float32,
            seq_len: Int32,
            extent: Int32,
            sQ_layout: cute.ComposedLayout,
            sK_layout: cute.ComposedLayout,
            sV_layout: cute.ComposedLayout,
            sR_layout: cute.ComposedLayout,
            sP_chunks_layout: cute.ComposedLayout,
            sScratch_layout: cute.ComposedLayout,
            sO_layout: cute.ComposedLayout,
            tiled_mma_qk: cute.TiledMma,
            tiled_mma_pv: cute.TiledMma,
            SharedStorage: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx, bidy, bidz = cute.arch.block_idx()
            gdx, _, _ = cute.arch.grid_dim()
            m_block = (gdx - 1) - bidx
            head_idx = bidy
            batch_idx = bidz
            kv_head_idx = head_idx // self.qhead_per_kvhead

            if warp_idx == self.tma_warp_id:
                for tma_atom in (tma_atom_Q, tma_atom_K, tma_atom_V, tma_atom_R, tma_atom_P, tma_atom_O):
                    cpasync.prefetch_descriptor(tma_atom)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tma_group = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
            mma_group = cutlass.pipeline.CooperativeGroup(
                cutlass.pipeline.Agent.Thread, self.num_mma_warps
            )
            pipeline_q = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_Q.data_ptr(),
                num_stages=1,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=self.tma_bytes_QR,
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

            sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
            sV = storage.sQ.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
            sVt = layout_utils.transpose_view(sV)
            sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
            sO = storage.sK.get_tensor(sO_layout.outer, swizzle=sO_layout.inner)
            sP_chunks = storage.sP_chunks.get_tensor(
                sP_chunks_layout.outer, swizzle=sP_chunks_layout.inner
            )
            sP_chunks_t = layout_utils.transpose_view(sP_chunks)
            sScratch = storage.sScratch.get_tensor(sScratch_layout.outer, swizzle=sScratch_layout.inner)
            sR = storage.sScratch.get_tensor(sR_layout.outer, swizzle=sR_layout.inner)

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
                    mR_cur = mR[None, None, head_idx, batch_idx]
                    gQ = cute.local_tile(mQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                    gR = cute.local_tile(mR_cur, (self.tile_m, self.d_rel), (m_block, 0))
                    load_Q, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_Q, 0, cute.make_layout(1), gQ, sQ, single_stage=True
                    )
                    load_R, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_R, 0, cute.make_layout(1), gR, sR, single_stage=True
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
                    max_p_chk = (extent // 32) - 1

                    q_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, 1
                    )
                    pipeline_q.producer_acquire(q_prod_state)
                    qr_bar = pipeline_q.sync_object_full.get_barrier(0)
                    load_Q(tma_bar_ptr=qr_bar)
                    load_R(tma_bar_ptr=qr_bar)

                    k_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    v_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    p_prod_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Producer, self.num_stages
                    )

                    n0 = n_block_min
                    pipeline_k.producer_acquire(k_prod_state)
                    load_K(
                        src_idx=n0,
                        dst_idx=k_prod_state.index,
                        tma_bar_ptr=pipeline_k.sync_object_full.get_barrier(k_prod_state.index),
                    )
                    k_prod_state.advance()

                    if const_expr(self.window_fits_extent) or (
                        q_start - (n0 * self.tile_n + self.tile_n - 1) < extent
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

                    q_prod_state.advance()
                    pipeline_q.producer_acquire(q_prod_state)
                    pipeline_v.producer_acquire(v_prod_state)
                    load_V(
                        src_idx=n0,
                        dst_idx=v_prod_state.index,
                        tma_bar_ptr=pipeline_v.sync_object_full.get_barrier(v_prod_state.index),
                    )
                    v_prod_state.advance()

                    for n_it in cutlass.range(1, n_tiles, unroll=1):
                        nb = n_block_min + n_it
                        pipeline_k.producer_acquire(k_prod_state)
                        load_K(
                            src_idx=nb,
                            dst_idx=k_prod_state.index,
                            tma_bar_ptr=pipeline_k.sync_object_full.get_barrier(k_prod_state.index),
                        )
                        k_prod_state.advance()

                        if const_expr(self.window_fits_extent) or (
                            q_start - (nb * self.tile_n + self.tile_n - 1) < extent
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

            # Consumers: WG0 (warps 0..3, Q[0:32]) & WG1 (warps 4..7, Q[32:64]) Split-M Ping-Pong.
            else:
                cute.arch.setmaxregister_increase(self.num_regs_mma)
                tidx, _, _ = cute.arch.thread_idx()
                wg_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_wg)
                tidx_wg = tidx % self.num_threads_per_wg
                warp_in_wg = tidx_wg // 32
                n_warp_idx = warp_in_wg // 2
                lane_id = tidx_wg % 32

                thr_mma_qk = tiled_mma_qk.get_slice(tidx_wg)
                thr_mma_pv = tiled_mma_pv.get_slice(tidx_wg)

                sQ_wg = cute.local_tile(sQ, (32, self.tile_hdim), (wg_idx, 0))
                sR_wg = cute.local_tile(sR, (32, self.d_rel), (wg_idx, 0))
                sScr_wg = sScratch[None, None, wg_idx]
                sP_wg = cute.local_tile(sScr_wg, (32, self.tile_n), (0, 0))

                red_layout = cute.make_layout((2, 2, 32), stride=(64, 32, 1))
                sRowMax_wg = storage.sRowMax.get_tensor(red_layout)[wg_idx, None, None]
                sRowSum_wg = storage.sRowSum.get_tensor(red_layout)[wg_idx, None, None]

                rQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ_wg))
                rK_qk = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK[None, None, 0]))
                rR = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sR_wg))
                rP_rp = thr_mma_qk.make_fragment_B(
                    thr_mma_qk.partition_B(sP_chunks_t[None, None, 0])
                )
                tOrP_pv = thr_mma_pv.make_fragment_A(thr_mma_pv.partition_A(sP_wg))
                tOrVt_pv = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sVt[None, None, 0]))

                acc_O = cute.make_rmem_tensor(
                    thr_mma_pv.partition_shape_C((32, self.tile_hdim)), Float32
                )
                acc_O.fill(0.0)
                acc_S = cute.make_rmem_tensor(
                    thr_mma_qk.partition_shape_C((32, self.tile_n)), Float32
                )
                rP_bf16 = cute.make_rmem_tensor_like(acc_S, self.dtype)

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
                smem_thr_K = utils.make_tiled_copy_B(smem_atom_Kmajor, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_R = utils.make_tiled_copy_A(smem_atom_R, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_P_rp = utils.make_tiled_copy_B(smem_atom_Mmajor, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_st_C = cute.make_tiled_copy_C(smem_store_C, tiled_mma_qk).get_slice(tidx_wg)
                smem_thr_P_pv = utils.make_tiled_copy_A(smem_atom_Kmajor, tiled_mma_pv).get_slice(tidx_wg)
                smem_thr_Vt_pv = utils.make_tiled_copy_B(smem_atom_Mmajor, tiled_mma_pv).get_slice(tidx_wg)

                tSsK = smem_thr_K.partition_S(sK)
                tSsP_pv = smem_thr_P_pv.partition_S(sP_wg)
                tOsVt_pv = smem_thr_Vt_pv.partition_S(sVt)

                cS = cute.make_identity_tensor((32, self.tile_n))
                tScS_mn = layout_utils.reshape_acc_to_mn(thr_mma_qk.partition_C(cS))
                num_rows = cute.size(tScS_mn.shape[0])
                ncol = cute.size(tScS_mn.shape[1])
                row_max = cute.make_rmem_tensor(num_rows, Float32)
                row_sum = cute.make_rmem_tensor(num_rows, Float32)
                row_first_k = cute.make_rmem_tensor(num_rows, Int32)
                row_q_idx = cute.make_rmem_tensor(num_rows, Int32)
                row_q_loc = cute.make_rmem_tensor(num_rows, Int32)

                for r in cutlass.range_constexpr(num_rows):
                    q_loc = Int32(tScS_mn[r, 0][0])
                    qr = q_start + wg_idx * 32 + q_loc
                    row_q_loc[r] = q_loc
                    row_q_idx[r] = qr
                    if qr < seq_len:
                        sink_val = Float32(mSinks[batch_idx, head_idx, qr])
                        row_max[r] = sink_val * Float32(_LOG2E)
                        row_first_k[r] = Int32(mFirstK[batch_idx, qr])
                    else:
                        row_max[r] = Float32(0.0)
                        row_first_k[r] = seq_len
                    row_sum[r] = Float32(1.0)

                if n_tiles > 0:
                    q_cons_state = pipeline_custom.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Consumer, 1
                    )
                    pipeline_q.consumer_wait(q_cons_state)
                    cute.copy(smem_atom_Kmajor, smem_thr_Q.partition_S(sQ_wg), smem_thr_Q.retile(rQ))
                    cute.copy(smem_atom_R, smem_thr_R.partition_S(sR_wg), smem_thr_R.retile(rR))
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    pipeline_q.consumer_release(q_cons_state)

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

                for n_it in cutlass.range(n_tiles, unroll=1):
                    nb = n_block_min + n_it
                    k_start = nb * self.tile_n

                    # 1) Ping-pong Tensor Core turn: acc_S = Q @ K^T.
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
                        tSsK[None, None, None, k_cons_state.index],
                        smem_thr_K,
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    pipeline_k.consumer_release(k_cons_state)
                    k_cons_state.advance()

                    cute.arch.barrier_arrive(
                        barrier_id=_BARRIER_SCHED_WG0 + (1 - wg_idx),
                        number_of_threads=self.num_mma_threads,
                    )

                    # 2) Scale acc_S, compute 1-pass R @ P -> BF16 bias into sScr_wg, inject into acc_S.
                    acc_S.store(acc_S.load() * softmax_scale_log2)
                    acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)

                    need_bias = const_expr(self.window_fits_extent) or (
                        q_start - (k_start + self.tile_n - 1) < extent
                    )
                    if need_bias:
                        acc_B32 = cute.make_rmem_tensor(
                            thr_mma_qk.partition_shape_C((32, 32)), Float32
                        )
                        rB32_bf16 = cute.make_rmem_tensor_like(acc_B32, self.dtype)
                        pipeline_p.consumer_wait(p_cons_state)
                        p_st_base = p_cons_state.index * 4
                        c0 = p_st_base + wg_idx
                        for ci in cutlass.range_constexpr(3):
                            sScr_c = cute.local_tile(sScr_wg, (32, 32), (0, ci))
                            cute.copy(
                                smem_atom_Mmajor,
                                smem_thr_P_rp.partition_S(sP_chunks_t[None, None, c0 + ci]),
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
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        pipeline_p.consumer_release(p_cons_state)
                        p_cons_state.advance()
                        cute.arch.barrier(
                            barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                            number_of_threads=self.num_threads_per_wg,
                        )
                        for r in cutlass.range_constexpr(num_rows):
                            q_loc = row_q_loc[r]
                            qr = row_q_idx[r]
                            for c in cutlass.range_constexpr(ncol):
                                k_loc = Int32(tScS_mn[0, c][1])
                                d_off = q_loc + 64 - k_loc
                                if const_expr(self.window_fits_extent):  # noqa: SIM114
                                    acc_S_mn[r, c] = (
                                        acc_S_mn[r, c] + Float32(sScr_wg[q_loc, d_off]) * Float32(_LOG2E)
                                    )
                                elif qr - (k_start + k_loc) < extent:
                                    acc_S_mn[r, c] = (
                                        acc_S_mn[r, c] + Float32(sScr_wg[q_loc, d_off]) * Float32(_LOG2E)
                                    )
                        cute.arch.barrier(
                            barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                            number_of_threads=self.num_threads_per_wg,
                        )

                    # Mask
                    if const_expr(self.has_valid_mask):
                        for c in cutlass.range_constexpr(ncol):
                            kc = k_start + Int32(tScS_mn[0, c][1])
                            v_ok = (kc < seq_len) and (Int32(mValid[batch_idx, kc]) > 0)
                            for r in cutlass.range_constexpr(num_rows):
                                qr = row_q_idx[r]
                                fk = row_first_k[r]
                                if not (v_ok and (kc <= qr) and (kc >= fk)):
                                    acc_S_mn[r, c] = -Float32.inf
                    else:
                        for r in cutlass.range_constexpr(num_rows):
                            qr = row_q_idx[r]
                            fk = row_first_k[r]
                            for c in cutlass.range_constexpr(ncol):
                                kc = k_start + Int32(tScS_mn[r, c][1])
                                if not ((kc <= qr) and (kc >= fk) and (kc < seq_len)):
                                    acc_S_mn[r, c] = -Float32.inf

                    # 3) Online softmax across the 2 N-warps via sRowMax_wg / sRowSum_wg.
                    row_m_local = cute.make_rmem_tensor(num_rows, Float32)
                    for r in cutlass.range_constexpr(num_rows):
                        row_vals = acc_S_mn[r, None].load()
                        m_cur = utils.fmax_reduce(row_vals, init_val=row_max[r], arch=120)
                        m_w = cute.arch.warp_reduction_max(m_cur, threads_in_group=4)
                        row_m_local[r] = m_w
                        if (lane_id % 4) == 0:
                            sRowMax_wg[n_warp_idx, row_q_loc[r]] = m_w
                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )
                    acc_O_mn = layout_utils.reshape_acc_to_mn(acc_O)
                    for r in cutlass.range_constexpr(num_rows):
                        q_loc = row_q_loc[r]
                        m_ij = cute.arch.fmax(sRowMax_wg[0, q_loc], sRowMax_wg[1, q_loc])
                        alpha = cute.math.exp2(row_max[r] - m_ij, fastmath=True)
                        p_vals = cute.math.exp2(acc_S_mn[r, None].load() - m_ij, fastmath=True)
                        p_sum_local = utils.fadd_reduce(p_vals, arch=120)
                        p_sum_w = cute.arch.warp_reduction_sum(p_sum_local, threads_in_group=4)
                        acc_S_mn[r, None].store(p_vals)
                        row_max[r] = m_ij
                        acc_O_mn[r, None].store(acc_O_mn[r, None].load() * alpha)
                        row_sum[r] = row_sum[r] * alpha
                        if (lane_id % 4) == 0:
                            sRowSum_wg[n_warp_idx, q_loc] = p_sum_w
                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )
                    for r in cutlass.range_constexpr(num_rows):
                        q_loc = row_q_loc[r]
                        row_sum[r] = row_sum[r] + sRowSum_wg[0, q_loc] + sRowSum_wg[1, q_loc]

                    # 4) StMatrix P -> sP_wg, then acc_O += P @ V.
                    utils.cvt_f16(acc_S, rP_bf16)
                    cute.copy(
                        smem_store_C,
                        smem_thr_st_C.retile(rP_bf16),
                        smem_thr_st_C.partition_D(sP_wg),
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )

                    pipeline_v.consumer_wait(v_cons_state)
                    sm80_utils.gemm(
                        tiled_mma_pv,
                        acc_O,
                        tOrP_pv,
                        tOrVt_pv,
                        tSsP_pv,
                        tOsVt_pv[None, None, None, v_cons_state.index],
                        smem_thr_P_pv,
                        smem_thr_Vt_pv,
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    pipeline_v.consumer_release(v_cons_state)
                    v_cons_state.advance()
                    cute.arch.barrier(
                        barrier_id=_BARRIER_WG0_LOCAL + wg_idx,
                        number_of_threads=self.num_threads_per_wg,
                    )

                # Finalize O = acc_O / row_sum and base-2 LSE = row_max + log2(row_sum).
                acc_O_mn = layout_utils.reshape_acc_to_mn(acc_O)
                for r in cutlass.range_constexpr(num_rows):
                    inv_l = Float32(1.0) / row_sum[r]
                    acc_O_mn[r, None].store(acc_O_mn[r, None].load() * inv_l)

                cO = cute.make_identity_tensor((32, self.tile_hdim))
                tOcO_mn = layout_utils.reshape_acc_to_mn(thr_mma_pv.partition_C(cO))
                if tOcO_mn[0, 0][1] == 0:
                    for r in cutlass.range_constexpr(num_rows):
                        qr = row_q_idx[r]
                        if qr < seq_len:
                            lse2 = row_max[r] + cute.math.log2(row_sum[r], fastmath=True)
                            mLSE[batch_idx, head_idx, qr] = lse2

                # Epilogue: R->S into sO (aliased with sK) via StMatrix, then TMA S->G.
                rO = cute.make_fragment_like(acc_O, self.dtype)
                utils.cvt_f16(acc_O, rO)
                cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)
                smem_thr_st_O = cute.make_tiled_copy_C(smem_store_C, tiled_mma_pv).get_slice(tidx_wg)
                sO_wg = cute.local_tile(sO, (32, self.tile_hdim), (wg_idx, 0))
                cute.copy(smem_store_C, smem_thr_st_O.retile(rO), smem_thr_st_O.partition_D(sO_wg))

                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=_BARRIER_EPI, number_of_threads=self.num_mma_threads)
                if warp_idx == 0:
                    mO_cur = mO[None, None, head_idx, batch_idx]
                    gO = cute.local_tile(mO_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
                    store_O, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_O, 0, cute.make_layout(1), sO, gO, single_stage=True
                    )
                    store_O()
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

    _FACTORED_KERNEL_CLASS = Sm120WarpSpecFactoredAttnFwd
    return _FACTORED_KERNEL_CLASS


def compile_sm120_warpspec_factored_fwd(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    window_fits_extent: bool,
    has_valid_mask: bool,
    extra_options: str = "",
) -> Any:
    """Compile (or fetch cached) symbolic-shape TVM-FFI `Sm120WarpSpecFactoredAttnFwd` kernel."""
    key = (dtype, head_dim, d_rel, gqa_groups, window_fits_extent, has_valid_mask)
    if not extra_options and key in _factored_fwd_compile_cache:
        return _factored_fwd_compile_cache[key]

    if not torch.cuda.is_available():
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")

    def _compile() -> Any:
        import cutlass  # noqa: PLC0415
        import cutlass.cute as cute  # noqa: PLC0415
        from cutlass import Float32  # noqa: PLC0415
        from quack.compile_utils import make_fake_stream, make_fake_tensor  # noqa: PLC0415

        kernel_cls = _get_factored_kernel_class()
        cutlass_dt = _torch_to_cutlass_dtype(dtype)
        fa = kernel_cls(
            dtype=cutlass_dt,
            head_dim=head_dim,
            d_rel=d_rel,
            qhead_per_kvhead=gqa_groups,
            tile_m=_FACTORED_FWD_TILE_M,
            tile_n=_FACTORED_FWD_TILE_N,
            num_stages=2,
            has_valid_mask=has_valid_mask,
            window_fits_extent=window_fits_extent,
        )

        sym_b = cute.sym_int32()
        sym_h = cute.sym_int32()
        sym_hkv = cute.sym_int32()
        sym_s = cute.sym_int32()
        sym_e = cute.sym_int32(divisibility=_FACTORED_FWD_TILE_N)

        mQ = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s, head_dim), divisibility=8)
        mK = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mV = make_fake_tensor(cutlass_dt, (sym_b, sym_hkv, sym_s, head_dim), divisibility=8)
        mR = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, d_rel), divisibility=8)
        mP = make_fake_tensor(cutlass_dt, (d_rel, sym_e), divisibility=8)
        mSinks = make_fake_tensor(cutlass_dt, (sym_b, sym_h, sym_s), divisibility=1, leading_dim=None)
        mFirstK = make_fake_tensor(cutlass.Int32, (sym_b, sym_s), divisibility=1, leading_dim=None)
        mValid = (
            make_fake_tensor(cutlass.Int8, (sym_b, sym_s), divisibility=1, leading_dim=None)
            if has_valid_mask
            else None
        )
        mO = make_fake_tensor(cutlass_dt, (sym_b, sym_s, sym_h, head_dim), divisibility=8)
        mLSE = make_fake_tensor(cutlass.Float32, (sym_b, sym_h, sym_s), divisibility=1)

        opts = "--enable-tvm-ffi"
        if not torch.cuda.is_available() and "--gpu-arch" not in extra_options:
            opts = f"{opts} --gpu-arch sm_120a"
        if extra_options:
            opts = f"{opts} {extra_options}"

        return cute.compile(
            fa,
            mQ,
            mK,
            mV,
            mR,
            mP,
            mSinks,
            mFirstK,
            mValid,
            mO,
            mLSE,
            Float32(1.0 / math.sqrt(head_dim)),
            make_fake_stream(),
            options=opts,
        )

    if extra_options:
        return _compile()
    ensure_fa4_kernel_cache_env()
    compiled = load_or_compile_cute_dsl(
        "sm120_warpspec_factored_fwd",
        (str(dtype), head_dim, d_rel, gqa_groups, window_fits_extent, has_valid_mask),
        [__file__],
        _compile,
    )
    _factored_fwd_compile_cache[key] = compiled
    return compiled


def can_use_sm120_warpspec_factored_fwd(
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
    *,
    use_ring: bool,
    window_fits_extent: bool,
) -> bool:
    """Return True iff on-the-fly factored SM120 warp-specialized TMA forward should execute."""
    mode = warpspec_factored_fwd_mode()
    if mode == "off" or not warpspec_fwd_enabled():
        return False
    if mode == "auto" and not use_ring:
        return False
    if torch.compiler.is_compiling():
        return False
    if not query.is_cuda or not is_sm120_gpu(query.device):
        return False
    if not _check_cute_deps():
        return False
    if any(
        t.device != query.device
        for t in (key, value, rel_states, proj, sinks_3d, first_k, out, lse)
    ) or (valid is not None and valid.device != query.device):
        return False
    if query.dtype not in _SUPPORTED_DTYPES:
        return False
    if (
        key.dtype != query.dtype
        or value.dtype != query.dtype
        or rel_states.dtype != query.dtype
        or proj.dtype != query.dtype
        or sinks_3d.dtype != query.dtype
        or out.dtype != query.dtype
        or lse.dtype != torch.float32
        or first_k.dtype != torch.int32
    ):
        return False
    if valid is not None and valid.dtype != torch.int8:
        return False
    B, H, S, D = query.shape
    H_KV = key.shape[1]
    D_REL, E = proj.shape
    if D not in _SUPPORTED_HEAD_DIMS or D_REL != 16 or B <= 0 or H <= 0 or H_KV <= 0 or S <= 0:
        return False
    if H % H_KV != 0:
        return False
    if key.shape != (B, H_KV, S, D) or value.shape != (B, H_KV, S, D):
        return False
    if rel_states.shape != (B, S, H, D_REL) or out.shape != (B, S, H, D):
        return False
    if sinks_3d.shape != (B, H, S) or lse.shape != (B, H, S) or first_k.shape != (B, S):
        return False
    if valid is not None and valid.shape != (B, S):
        return False
    if E < WARPSPEC_FWD_TILE_N or (E & (E - 1)) != 0:
        return False
    if lse.stride(-1) != 1:
        return False
    if not (
        _tma_aligned_bf16_fp16(query)
        and _tma_aligned_bf16_fp16(key)
        and _tma_aligned_bf16_fp16(value)
        and _tma_aligned_bf16_fp16(rel_states)
        and _tma_aligned_bf16_fp16(proj)
        and _tma_aligned_bf16_fp16(out)
    ):
        return False
    dev_ctx = torch.cuda.device(query.device) if query.device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        if torch.cuda.is_current_stream_capturing():
            cache_key = (query.dtype, D, D_REL, H // H_KV, window_fits_extent, valid is not None)
            if cache_key not in _factored_fwd_compile_cache:
                return False
    return True


def launch_sm120_warpspec_factored_fwd(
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
) -> None:
    """Launch compiled SM120 warp-specialized factored TMA forward."""
    _, H, _, D = query.shape
    H_KV = key.shape[1]
    D_REL = proj.shape[0]
    dev_ctx = torch.cuda.device(query.device) if query.device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        compiled = compile_sm120_warpspec_factored_fwd(
            dtype=query.dtype,
            head_dim=D,
            d_rel=D_REL,
            gqa_groups=H // H_KV,
            window_fits_extent=window_fits_extent,
            has_valid_mask=valid is not None,
        )
        compiled(query, key, value, rel_states, proj, sinks_3d, first_k, valid, out, lse, float(scaling))


def warm_sm120_warpspec_factored_fwd(
    *,
    dtype: torch.dtype,
    head_dim: int,
    d_rel: int,
    gqa_groups: int,
    device: torch.device,
) -> None:
    """Pre-compile symbolic SM120 warp-specialized factored forward kernels (sliding + full, unmasked + masked)."""
    if (
        warpspec_factored_fwd_mode() == "off"
        or not warpspec_fwd_enabled()
        or dtype not in _SUPPORTED_DTYPES
        or head_dim not in _SUPPORTED_HEAD_DIMS
        or d_rel != 16
    ):
        return
    if not is_sm120_gpu(device) or not _check_cute_deps():
        return
    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with dev_ctx:
        for window_fits_extent in (True, False):
            for has_valid_mask in (False, True):
                compile_sm120_warpspec_factored_fwd(
                    dtype=dtype,
                    head_dim=head_dim,
                    d_rel=d_rel,
                    gqa_groups=gqa_groups,
                    window_fits_extent=window_fits_extent,
                    has_valid_mask=has_valid_mask,
                )
