"""Static-shape CUDA Graph capture & replay wrapper for Inkling-2-Mini's 48-effective-layer
text decoder stack (``Inkling2LoopTextModel``).

Captures the entire 24-physical / 48-effective-layer forward + backward pass (all 240 LoRA
adapters, 48 attention blocks, 48 MoE blocks, 192 short convs, 192 message gates, 191 block
residuals) into TWO ``cudaGraphLaunch`` calls (~20 us host overhead vs ~600+ ms eager
Python launch starvation), while keeping ``embed_tokens``, ``lm_head`` / dynamic masked-token
compacted FP32 CE, and ``causal_mask_mapping`` construction cleanly OUTSIDE the graph.

Safety guarantees:
  - Single-GPU SM120 training only (skips FSDP/EP/TP/CP/PP and eval/no_grad/cache/router_logits).
  - Reads exact per-layer ``layer.gradient_checkpointing`` flags (compatible with Tier 3's
    ``DynamicCheckpointingControllerCallback``); skips capture when ANY layer is checkpointed,
    and immediately frees any cached graph pool if dynamic tightening re-enables checkpointing.
  - Calls ``torch.cuda.empty_cache()`` after side-stream warmup and right before capture so the
    private graph pool reuses freed activation memory cleanly with zero extra peak VRAM.
  - Detaches frozen leaf ``inputs_embeds`` (``is_leaf and grad_fn is None``) when uncheckpointed
    so Layer 0 skips wasted input-grad backprop (mathematically identical for LoRA; full fine-tune
    has ``grad_fn is not None`` and is untouched).
  - Precomputes ``causal_mask_mapping`` OUTSIDE the graph (zero ``attention_mask.all()`` D2H syncs).
  - Zero-sync ``B == 1`` path: skips ``positions_restart`` host sync completely because Inkling-2's
    short convs, dynamic short convs, and Triton attention compute document masks dynamically on
    GPU from ``s_pos`` inside ``fwd_graph`` (one captured graph works for both single-doc and packed
    multi-doc batches).
  - First uncheckpointed step (Step 3) runs eager; second uncheckpointed step (Step 4) captures
    and replays Steps 4..N (100% captured before ``recording.py``'s ``MEASURED_FROM_STEP = 6``).
  - Graceful try/except fallback to eager on any capture error (releases pool & caches cleanly).
  - Env override: ``HALO_DECODER_CUDA_GRAPHS=0`` disables completely for clean A/B comparison.
"""

from __future__ import annotations

import logging
import os
import types
from typing import Any

import torch
import torch.nn as nn

from halo.hardware import is_sm120_gpu
from halo.models.attention.inkling2_relative_triton import clear_capture_bounds_cache

logger = logging.getLogger(__name__)

_MIN_FREE_VRAM_BYTES = 4 * (1024**3)
_MAX_CACHED_SHAPES = 2
_FAILED = object()


def _build_graphed_autograd_fn(
    fwd_graph: torch.cuda.CUDAGraph,
    bwd_graph: torch.cuda.CUDAGraph,
    static_user_inputs: tuple[torch.Tensor, ...],
    static_out: torch.Tensor,
    static_grad_out: torch.Tensor,
    static_grads: tuple[torch.Tensor | None, ...],
    n_user_inputs: int,
    clone_grads: bool,
):
    class _GraphedDecoderFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *all_inputs: torch.Tensor) -> torch.Tensor:
            for i in range(n_user_inputs):
                src = all_inputs[i]
                dst = static_user_inputs[i]
                if dst.data_ptr() != src.data_ptr():
                    dst.copy_(src)
            fwd_graph.replay()
            return static_out.detach()

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_out: torch.Tensor):
            if static_grad_out.data_ptr() != grad_out.data_ptr():
                static_grad_out.copy_(grad_out)
            bwd_graph.replay()
            if clone_grads:
                return tuple(g.detach().clone() if g is not None else None for g in static_grads)
            return tuple(g.detach() if g is not None else None for g in static_grads)

    return _GraphedDecoderFn


class _CapturedEntry:
    __slots__ = (
        "fwd_graph",
        "bwd_graph",
        "static_user_inputs",
        "static_out",
        "static_grad_out",
        "static_grads",
        "trainable_params",
        "fn_cls",
    )

    def __init__(
        self,
        fwd_graph,
        bwd_graph,
        static_user_inputs,
        static_out,
        static_grad_out,
        static_grads,
        trainable_params,
        clone_grads: bool,
    ):
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.static_user_inputs = static_user_inputs
        self.static_out = static_out
        self.static_grad_out = static_grad_out
        self.static_grads = static_grads
        self.trainable_params = trainable_params
        self.fn_cls = _build_graphed_autograd_fn(
            fwd_graph,
            bwd_graph,
            static_user_inputs,
            static_out,
            static_grad_out,
            static_grads,
            len(static_user_inputs),
            clone_grads,
        )


def _find_inkling2_text_model(model: nn.Module) -> nn.Module | None:
    """Locate ``Inkling2LoopTextModel`` inside PEFT / conditional-generation wrappers."""
    for mod in model.modules():
        if type(mod).__name__ == "Inkling2LoopTextModel":
            return mod
    return None


def _any_layer_checkpointed(text_model: nn.Module) -> bool:
    layers = getattr(text_model, "layers", None)
    if not layers:
        return bool(getattr(text_model, "gradient_checkpointing", False))
    return any(bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers)


def _build_causal_mask_mapping(
    text_model: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | dict | None,
    position_ids: torch.Tensor,
) -> dict[str, torch.Tensor | None]:
    """Precompute ``causal_mask_mapping`` OUTSIDE the CUDA graph so ``attention_mask.all()``
    never triggers a D2H sync inside graph capture/replay."""
    if isinstance(attention_mask, dict):
        return attention_mask
    import transformers.models.inkling2_loop.modeling_inkling2_loop as m

    mask_kwargs = {
        "config": text_model.config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": None,
        "position_ids": position_ids,
    }
    return {
        "full_attention": m.create_causal_mask(**mask_kwargs),
        "sliding_attention": m.create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": m.create_recurrent_attention_mask(**mask_kwargs),
    }


def _seed_bgt1_nonpacked_cache(pos: torch.Tensor) -> None:
    """For ``B > 1`` non-packed batches, pre-populate ``_RESTARTS_CACHE[pos] = False`` so
    ``_layer_crossing_taps`` never runs ``positions_restart`` (D2H sync) inside graph capture."""
    try:
        from halo.models.families import inkling2 as ink2
    except Exception:
        return
    if hasattr(ink2, "_RESTARTS_CACHE") and hasattr(ink2, "_tensor_cache_set"):
        ink2._tensor_cache_set(ink2._RESTARTS_CACHE, pos, False)


def _clear_pos_caches(pos: torch.Tensor) -> None:
    """Drop capture-scoped Python dict references to graph-private-pool tensors derived from ``pos``."""
    clear_capture_bounds_cache()
    try:
        from halo.models.families import inkling2 as ink2
    except Exception:
        return
    tid = id(pos)
    for attr in ("_SEQ_IDX_CACHE", "_CONV_WINDOW_MASK_CACHE", "_RESTARTS_CACHE", "_CROSSING_TAPS_CACHE"):
        tbl = getattr(ink2, attr, None)
        if isinstance(tbl, dict):
            tbl.pop(tid, None)


def install_inkling2_decoder_cuda_graphs(
    model: nn.Module,
    *,
    clone_grads: bool = False,
) -> bool:
    """Install static-shape 48L decoder CUDA Graph capture on ``Inkling2LoopTextModel``."""
    if os.environ.get("HALO_DECODER_CUDA_GRAPHS", "1") == "0":
        return False
    if not is_sm120_gpu():
        return False

    text_model = _find_inkling2_text_model(model)
    if text_model is None:
        return False
    if getattr(text_model, "_halo_cuda_graph_installed", False):
        return True

    orig_forward = text_model.forward
    # key -> int (eager warmup count) | _CapturedEntry | _FAILED
    _graph_cache: dict[tuple, Any] = {}

    def _release_captured_graphs() -> None:
        had_captured = any(isinstance(v, _CapturedEntry) for v in _graph_cache.values())
        if had_captured:
            _graph_cache.clear()
            clear_capture_bounds_cache()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    def _capture_entry(
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        full_mask: torch.Tensor | None,
        sliding_mask: torch.Tensor | None,
        linear_mask: torch.Tensor | None,
        seed_bgt1_nonpacked: bool,
    ) -> _CapturedEntry:
        device = inputs_embeds.device
        trainable_params = tuple(p for p in text_model.parameters() if p.requires_grad)
        if not trainable_params:
            raise RuntimeError("No trainable parameters inside Inkling2LoopTextModel")

        # Separate warmup tensors so `s_pos` enters `torch.cuda.graph` completely fresh for
        # `_document_seq_idx`, `_document_conv_window_mask`, and `_capture_bounds_cache`.
        w_embeds = inputs_embeds.detach().clone().requires_grad_(inputs_embeds.requires_grad)
        w_pos = position_ids.detach().clone()
        if seed_bgt1_nonpacked:
            _seed_bgt1_nonpacked_cache(w_pos)
        w_full = full_mask.detach().clone() if full_mask is not None else None
        w_sliding = (
            w_full
            if sliding_mask is full_mask
            else (sliding_mask.detach().clone() if sliding_mask is not None else None)
        )
        w_linear = (
            w_full
            if linear_mask is full_mask
            else (
                w_sliding
                if linear_mask is sliding_mask
                else (linear_mask.detach().clone() if linear_mask is not None else None)
            )
        )
        w_mask_map = {"full_attention": w_full, "sliding_attention": w_sliding, "linear_attention": w_linear}
        w_grad_targets = ([w_embeds] if w_embeds.requires_grad else []) + list(trainable_params)

        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else torch.bfloat16

        # 1 side-stream warmup iteration to initialize side-stream cuBLAS/Triton handles without mutating p.grad.
        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with (
                torch.cuda.stream(side_stream),
                torch.amp.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype, cache_enabled=False),
            ):
                w_out = orig_forward(
                    input_ids=None,
                    attention_mask=w_mask_map,
                    position_ids=w_pos,
                    cache=None,
                    inputs_embeds=w_embeds,
                    use_cache=False,
                ).last_hidden_state
                w_grad_out = torch.zeros_like(w_out)
                _ = torch.autograd.grad(w_out, w_grad_targets, grad_outputs=w_grad_out, allow_unused=True)
                del w_out, w_grad_out, w_embeds, w_full, w_sliding, w_linear, w_mask_map, w_grad_targets
        finally:
            _clear_pos_caches(w_pos)
            del w_pos
        torch.cuda.current_stream(device).wait_stream(side_stream)
        torch.cuda.synchronize(device)
        # Return default-allocator cached activation blocks before reserving private CUDA Graph pool.
        torch.cuda.empty_cache()

        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < _MIN_FREE_VRAM_BYTES:
            raise RuntimeError(
                f"Insufficient free VRAM after empty_cache ({free_bytes / 2**30:.1f} GiB < "
                f"{_MIN_FREE_VRAM_BYTES / 2**30:.1f} GiB)"
            )

        # Fresh static input tensors for capture (never seen during warmup).
        s_embeds = inputs_embeds.detach().clone().requires_grad_(inputs_embeds.requires_grad)
        s_pos = position_ids.detach().clone()
        if seed_bgt1_nonpacked:
            _seed_bgt1_nonpacked_cache(s_pos)
        static_user: list[torch.Tensor] = [s_embeds, s_pos]

        s_full = full_mask.detach().clone() if full_mask is not None else None
        if s_full is not None:
            static_user.append(s_full)
        if sliding_mask is full_mask:
            s_sliding = s_full
        elif sliding_mask is not None:
            s_sliding = sliding_mask.detach().clone()
            static_user.append(s_sliding)
        else:
            s_sliding = None

        if linear_mask is full_mask:
            s_linear = s_full
        elif linear_mask is sliding_mask:
            s_linear = s_sliding
        elif linear_mask is not None:
            s_linear = linear_mask.detach().clone()
            static_user.append(s_linear)
        else:
            s_linear = None

        static_mask_map = {
            "full_attention": s_full,
            "sliding_attention": s_sliding,
            "linear_attention": s_linear,
        }

        grad_targets: list[torch.Tensor] = []
        target_slots: list[int] = []
        for idx, t in enumerate(static_user):
            if t.requires_grad:
                grad_targets.append(t)
                target_slots.append(idx)
        param_offset = len(static_user)
        for idx, p in enumerate(trainable_params):
            grad_targets.append(p)
            target_slots.append(param_offset + idx)
        total_slots = len(static_user) + len(trainable_params)

        def _run_fwd() -> torch.Tensor:
            out = orig_forward(
                input_ids=None,
                attention_mask=static_mask_map,
                position_ids=s_pos,
                cache=None,
                inputs_embeds=s_embeds,
                use_cache=False,
            )
            return out.last_hidden_state

        pool = torch.cuda.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        try:
            with torch.amp.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype, cache_enabled=False):
                with torch.cuda.graph(fwd_graph, pool=pool):
                    static_out = _run_fwd()

                static_grad_out = torch.zeros_like(static_out)
                with torch.cuda.graph(bwd_graph, pool=pool):
                    raw_grads = torch.autograd.grad(
                        static_out, grad_targets, grad_outputs=static_grad_out, allow_unused=True
                    )
        finally:
            # Drop all capture-scoped Python cache references so nothing holds graph-pool tensors outside the entry.
            _clear_pos_caches(s_pos)

        full_grads: list[torch.Tensor | None] = [None] * total_slots
        for slot, g in zip(target_slots, raw_grads, strict=True):
            full_grads[slot] = g

        return _CapturedEntry(
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            static_user_inputs=tuple(static_user),
            static_out=static_out.detach(),
            static_grad_out=static_grad_out,
            static_grads=tuple(full_grads),
            trainable_params=trainable_params,
            clone_grads=clone_grads,
        )

    def graphed_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        any_ckpt = _any_layer_checkpointed(self)
        if any_ckpt:
            # If dynamic checkpointing re-tightened, immediately release any graph memory pool.
            _release_captured_graphs()

        cfg = getattr(self, "config", None)
        eff_use_cache = bool(use_cache if use_cache is not None else getattr(cfg, "use_cache", False))
        eff_router_logits = bool(
            kwargs.get("output_router_logits")
            if kwargs.get("output_router_logits") is not None
            else getattr(cfg, "output_router_logits", False)
        )
        eff_attentions = bool(
            kwargs.get("output_attentions")
            if kwargs.get("output_attentions") is not None
            else getattr(cfg, "output_attentions", False)
        )
        eff_hidden_states = bool(
            kwargs.get("output_hidden_states")
            if kwargs.get("output_hidden_states") is not None
            else getattr(cfg, "output_hidden_states", False)
        )

        if (
            any_ckpt
            or not self.training
            or not torch.is_grad_enabled()
            or cache is not None
            or kwargs.get("past_key_values") is not None
            or eff_use_cache
            or eff_router_logits
            or eff_attentions
            or eff_hidden_states
            or kwargs.get("return_dict", True) is False
            or torch.compiler.is_compiling()
            or (inputs_embeds is not None and not inputs_embeds.is_cuda)
            or (input_ids is not None and not input_ids.is_cuda)
        ):
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        # Layer-0 frozen-input backward cut: enable_input_require_grads sets requires_grad=True on a frozen
        # embedding leaf solely for reentrant checkpointing; when uncheckpointed, detaching skips Layer-0 dX_in.
        if inputs_embeds.is_leaf and inputs_embeds.grad_fn is None and inputs_embeds.requires_grad:
            inputs_embeds = inputs_embeds.detach()

        pos_was_none = position_ids is None
        if pos_was_none:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

        # For B == 1 ([1, S]), Inkling-2's convs & Triton attention compute all document masks on GPU with ZERO
        # D2H syncs regardless of whether position_ids restarts. Only check restarts on B > 1 with explicit pos_ids.
        b_is_one = inputs_embeds.shape[0] == 1 and position_ids.shape[0] == 1
        seed_bgt1_nonpacked = False
        if not b_is_one:
            if not pos_was_none:
                from halo.models.segment_markers import positions_restart

                if bool(positions_restart(position_ids)):
                    # Multi-row packed batches are rejected by Inkling-2's conv path; let eager raise cleanly.
                    return orig_forward(
                        input_ids=None,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        cache=None,
                        inputs_embeds=inputs_embeds,
                        use_cache=False,
                        **kwargs,
                    )
            seed_bgt1_nonpacked = True

        mask_map = _build_causal_mask_mapping(self, inputs_embeds, attention_mask, position_ids)
        full_mask = mask_map.get("full_attention")
        sliding_mask = mask_map.get("sliding_attention")
        linear_mask = mask_map.get("linear_attention")

        if getattr(self, "_forward_hooks", None) or getattr(self, "_forward_pre_hooks", None):
            return orig_forward(
                input_ids=None,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=inputs_embeds,
                use_cache=False,
                **kwargs,
            )

        key = (
            tuple(inputs_embeds.shape),
            inputs_embeds.dtype,
            bool(inputs_embeds.requires_grad),
            tuple(position_ids.shape),
            position_ids.dtype,
            seed_bgt1_nonpacked,
            tuple(full_mask.shape) if full_mask is not None else None,
            sliding_mask is full_mask,
            tuple(sliding_mask.shape) if sliding_mask is not None else None,
            linear_mask is full_mask,
            linear_mask is sliding_mask,
            tuple(linear_mask.shape) if linear_mask is not None else None,
        )

        entry = _graph_cache.get(key)
        if entry is _FAILED:
            return orig_forward(
                input_ids=None,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=inputs_embeds,
                use_cache=False,
                **kwargs,
            )

        # First uncheckpointed step (e.g. Step 3 right after Tier 3 relaxes GC): run eager to warm no-ckpt path.
        if entry is None:
            if len(_graph_cache) >= _MAX_CACHED_SHAPES:
                return orig_forward(
                    input_ids=None,
                    attention_mask=mask_map,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=inputs_embeds,
                    use_cache=False,
                    **kwargs,
                )
            _graph_cache[key] = 1
            return orig_forward(
                input_ids=None,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=inputs_embeds,
                use_cache=False,
                **kwargs,
            )

        # Second uncheckpointed step (Step 4): capture fwd + bwd CUDA Graphs!
        if isinstance(entry, int):
            try:
                entry = _capture_entry(
                    inputs_embeds, position_ids, full_mask, sliding_mask, linear_mask, seed_bgt1_nonpacked
                )
                _graph_cache[key] = entry
                logger.info(
                    f"✓ Captured 48L Inkling2LoopTextModel CUDA Graph for shape={tuple(inputs_embeds.shape)} "
                    f"({len(entry.trainable_params)} trainable params, clone_grads={clone_grads})"
                )
            except Exception as exc:
                logger.warning(
                    f"Inkling2LoopTextModel CUDA Graph capture skipped for shape={tuple(inputs_embeds.shape)} "
                    f"(falling back to eager): {type(exc).__name__}: {exc}"
                )
                _graph_cache[key] = _FAILED
                clear_capture_bounds_cache()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return orig_forward(
                    input_ids=None,
                    attention_mask=mask_map,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=inputs_embeds,
                    use_cache=False,
                    **kwargs,
                )

        live_user: list[torch.Tensor] = [inputs_embeds, position_ids]
        if full_mask is not None:
            live_user.append(full_mask)
        if sliding_mask is not None and sliding_mask is not full_mask:
            live_user.append(sliding_mask)
        if linear_mask is not None and linear_mask is not full_mask and linear_mask is not sliding_mask:
            live_user.append(linear_mask)

        from transformers.modeling_outputs import MoeModelOutputWithPast

        last_hidden = entry.fn_cls.apply(*live_user, *entry.trainable_params)
        return MoeModelOutputWithPast(last_hidden_state=last_hidden, cache=None)

    text_model.forward = types.MethodType(graphed_forward, text_model)
    text_model._halo_cuda_graph_installed = True
    return True
