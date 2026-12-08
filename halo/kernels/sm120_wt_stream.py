"""Two-slot async PCIe streamer for frozen SM120 backward transposed weights (``W^T`` and blocked scales).

Packs each decoder layer's backward ``W^T`` tensors into one 256-byte-aligned pinned host buffer and double-buffers
them through two static GPU slots on a dedicated copy stream so CUDA Graph capture and replay remain bit-exact."""

from __future__ import annotations

import ctypes
import gc
import logging
import sys
import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from halo.env import muse_stream_wt_auto_min_ckpt, muse_stream_wt_min_host_free_gb

logger = logging.getLogger(__name__)

_ALIGN_BYTES = 256
_NUM_SLOTS = 2
_DECIMAL_GB = 1_000_000_000
_PROC_MEMINFO_PATH = "/proc/meminfo"
_PROC_SELF_CGROUP_PATH = "/proc/self/cgroup"
_CGROUP_V2_DIR = "/sys/fs/cgroup"
_CGROUP_V1_MEM_DIR = "/sys/fs/cgroup/memory"
_UNBOUNDED_CGROUP_LIMIT = 1 << 60
_DECODER_LAYER_LIST_ATTRS = ("layers", "h", "layer")
_TEXT_BACKBONE_ATTRS = ("language_model", "thinker", "base_model", "model", "transformer")
_FINAL_NORM_ATTRS = ("norm", "final_layernorm", "ln_f")

# Active streamers keyed by id(backbone) -> Sm120WtPcieStreamer (weakref-finalized when backbone is GC'd).
_model_streamers: dict[int, Sm120WtPcieStreamer] = {}
# Reverse lookup from frozen weight id -> weakref(Sm120WtPcieStreamer) for O(1) backward dispatch.
_weight_streamers: dict[int, weakref.ReferenceType[Sm120WtPcieStreamer]] = {}


@dataclass(frozen=True)
class QuantizedMatrix:
    """Blocked-SF quantized 2-D matrix ``[rows, cols]`` quantized along ``cols`` (``quant_dim=-1``)."""

    qdata: torch.Tensor
    scale: torch.Tensor
    quant_format: str
    per_tensor_scale: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        extra = (
            0
            if self.per_tensor_scale is None
            else self.per_tensor_scale.numel() * self.per_tensor_scale.element_size()
        )
        return self.qdata.numel() * self.qdata.element_size() + self.scale.numel() * self.scale.element_size() + extra


@dataclass(frozen=True)
class _TensorLayout:
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class _WeightPackLayout:
    weight_id: int
    weight_ref: weakref.ReferenceType[torch.Tensor]
    fingerprint: tuple
    quant_format: str
    qdata: _TensorLayout
    scale: _TensorLayout
    per_tensor_scale: _TensorLayout | None


@dataclass(frozen=True)
class _StreamedLayerRecord:
    stream_idx: int
    layer_index: int
    host_blob: torch.Tensor
    nbytes: int
    weights: tuple[_WeightPackLayout, ...]


def _align_up(value: int, alignment: int = _ALIGN_BYTES) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _as_flat_u8(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def _view_from_slot(slot_u8: torch.Tensor, layout: _TensorLayout) -> torch.Tensor:
    return slot_u8[layout.offset : layout.offset + layout.nbytes].view(layout.dtype).view(layout.shape)


def _in_backward_graph_task() -> bool:
    return torch._C._current_graph_task_id() != -1


def _first_floating_tensor(args: tuple, kwargs: dict[str, Any]) -> torch.Tensor | None:
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return arg
    for key in ("hidden_states", "inputs_embeds"):
        val = kwargs.get(key)
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            return val
    for val in kwargs.values():
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            return val
    return None


def _first_grad_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output if output.requires_grad else None
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor) and item.requires_grad:
                return item
    return None


def resolve_text_decoder_backbone_and_layers(model: nn.Module) -> tuple[nn.Module, list[nn.Module]] | None:
    """Resolve ``(backbone, decoder_layers)`` for the primary text decoder stack, skipping media sub-towers."""
    candidate: nn.Module | None = model
    seen: set[int] = set()
    while isinstance(candidate, nn.Module) and id(candidate) not in seen:
        seen.add(id(candidate))
        for layer_attr in _DECODER_LAYER_LIST_ATTRS:
            layer_list = candidate._modules.get(layer_attr)
            if isinstance(layer_list, nn.Module):
                layers = list(layer_list.children())
                if layers:
                    return candidate, layers
        next_attr = next(
            (
                attr
                for attr in _TEXT_BACKBONE_ATTRS
                if isinstance((child := candidate._modules.get(attr)), nn.Module) and id(child) not in seen
            ),
            None,
        )
        if next_attr is None:
            return None
        candidate = candidate._modules[next_attr]
    return None


def _find_output_head_modules(model: nn.Module, backbone: nn.Module) -> list[nn.Module]:
    """Return output-head / final-norm modules whose backward start precedes the last decoder layer."""
    found: list[nn.Module] = []
    seen: set[int] = set()
    owners: list[nn.Module] = [model]
    base_model = getattr(model, "base_model", None)
    if isinstance(base_model, nn.Module):
        owners.append(base_model)
        inner = getattr(base_model, "model", None)
        if isinstance(inner, nn.Module):
            owners.append(inner)
    for owner in owners:
        getter = getattr(owner, "get_output_embeddings", None)
        if callable(getter):
            try:
                head = getter()
            except (AttributeError, NotImplementedError):
                head = None
            if isinstance(head, nn.Module) and id(head) not in seen:
                seen.add(id(head))
                found.append(head)
        head_attr = getattr(owner, "lm_head", None)
        if isinstance(head_attr, nn.Module) and id(head_attr) not in seen:
            seen.add(id(head_attr))
            found.append(head_attr)
    for norm_attr in _FINAL_NORM_ATTRS:
        norm = getattr(backbone, norm_attr, None)
        if isinstance(norm, nn.Module) and id(norm) not in seen:
            seen.add(id(norm))
            found.append(norm)
    return found


def _parse_proc_mem_available_bytes(meminfo_path: str = _PROC_MEMINFO_PATH) -> int | None:
    try:
        with open(meminfo_path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        value = int(parts[1])
                        unit = parts[2].lower() if len(parts) >= 3 else "kb"
                        scale = 1024 if unit == "kb" else (1024 * 1024 if unit == "mb" else 1)
                        return max(0, value * scale)
    except (OSError, ValueError):
        return None
    return None


def _parse_proc_self_cgroup_paths(proc_cgroup_path: str = _PROC_SELF_CGROUP_PATH) -> tuple[str | None, str | None]:
    v2_path: str | None = None
    v1_mem_path: str | None = None
    try:
        with open(proc_cgroup_path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(":", 2)
                if len(parts) != 3:
                    continue
                hier_id, controllers, rel = parts
                if hier_id == "0" and controllers == "":
                    v2_path = rel
                elif "memory" in controllers.split(","):
                    v1_mem_path = rel
    except OSError:
        return None, None
    return v2_path, v1_mem_path


def _cgroup_ancestor_dirs(mount_root: str, rel_path: str | None) -> list[str]:
    dirs = [mount_root]
    if not rel_path:
        return dirs
    cur = mount_root.rstrip("/")
    for part in rel_path.split("/"):
        if part and part not in (".", ".."):
            cur = f"{cur}/{part}"
            dirs.append(cur)
    return dirs


def _cgroup_reclaimable_file_bytes(stats: dict[str, int], *, is_v1: bool) -> int:
    """Clean evictable file page cache from cgroup ``memory.stat`` (excludes anon, shmem, unevictable, and dirty)."""
    if is_v1:
        if "total_inactive_file" in stats or "total_active_file" in stats:
            evictable = stats.get("total_inactive_file", 0) + stats.get("total_active_file", 0)
            dirty = stats.get("total_dirty", 0) + stats.get("total_writeback", 0)
            return max(0, evictable - dirty)
        if "inactive_file" in stats or "active_file" in stats:
            evictable = stats.get("inactive_file", 0) + stats.get("active_file", 0)
            dirty = stats.get("dirty", 0) + stats.get("writeback", 0)
            return max(0, evictable - dirty)
        if "total_cache" in stats:
            non_evict = (
                stats.get("total_shmem", 0)
                + stats.get("total_unevictable", 0)
                + stats.get("total_dirty", 0)
                + stats.get("total_writeback", 0)
            )
            return max(0, stats["total_cache"] - non_evict)
        if "cache" in stats:
            non_evict = (
                stats.get("shmem", 0) + stats.get("unevictable", 0) + stats.get("dirty", 0) + stats.get("writeback", 0)
            )
            return max(0, stats["cache"] - non_evict)
        return 0
    if "inactive_file" in stats or "active_file" in stats:
        evictable = stats.get("inactive_file", 0) + stats.get("active_file", 0)
        dirty = stats.get("file_dirty", 0) + stats.get("file_writeback", 0)
        return max(0, evictable - dirty)
    if "file" in stats:
        non_evict = (
            stats.get("shmem", 0)
            + stats.get("unevictable", 0)
            + stats.get("file_dirty", 0)
            + stats.get("file_writeback", 0)
        )
        return max(0, stats["file"] - non_evict)
    return 0


def _read_cgroup_dir_available_bytes(
    cgroup_dir: str,
    *,
    max_file: str,
    current_file: str,
    is_v1: bool,
) -> int | None:
    try:
        with open(f"{cgroup_dir}/{max_file}", encoding="utf-8") as fh:
            raw_max = fh.read().strip()
        if not raw_max or raw_max == "max":
            return None
        mem_max = int(raw_max)
        if mem_max <= 0 or mem_max >= _UNBOUNDED_CGROUP_LIMIT:
            return None
        with open(f"{cgroup_dir}/{current_file}", encoding="utf-8") as fh:
            mem_current = int(fh.read().strip())
    except (OSError, ValueError):
        return None
    reclaimable_file = 0
    try:
        stats: dict[str, int] = {}
        with open(f"{cgroup_dir}/memory.stat", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        stats[parts[0]] = max(0, int(parts[1]))
                    except ValueError:
                        continue
        reclaimable_file = _cgroup_reclaimable_file_bytes(stats, is_v1=is_v1)
    except OSError:
        pass
    effective_used = max(0, mem_current - reclaimable_file)
    return max(0, mem_max - effective_used)


def _parse_cgroup_hierarchy_available_bytes(
    mount_root: str,
    rel_path: str | None,
    *,
    max_file: str,
    current_file: str,
    is_v1: bool,
) -> int | None:
    tightest: int | None = None
    for ancestor in _cgroup_ancestor_dirs(mount_root, rel_path):
        avail = _read_cgroup_dir_available_bytes(
            ancestor,
            max_file=max_file,
            current_file=current_file,
            is_v1=is_v1,
        )
        if avail is not None:
            tightest = avail if tightest is None else min(tightest, avail)
    return tightest


def find_host_mem_available_bytes(
    *,
    meminfo_path: str = _PROC_MEMINFO_PATH,
    cgroup_v2_dir: str = _CGROUP_V2_DIR,
    cgroup_v1_dir: str = _CGROUP_V1_MEM_DIR,
    proc_cgroup_path: str = _PROC_SELF_CGROUP_PATH,
) -> int | None:
    """Return estimated available host RAM in bytes from Linux ``/proc/meminfo`` ``MemAvailable``, bounded by the
    tightest finite cgroup v2 or v1 memory cap along the process's ancestor hierarchy (crediting clean evictable
    file page cache from ``memory.stat``), or ``None`` if unreadable."""
    v2_rel, v1_rel = _parse_proc_self_cgroup_paths(proc_cgroup_path)
    candidates = [
        _parse_proc_mem_available_bytes(meminfo_path),
        _parse_cgroup_hierarchy_available_bytes(
            cgroup_v2_dir,
            v2_rel,
            max_file="memory.max",
            current_file="memory.current",
            is_v1=False,
        ),
        _parse_cgroup_hierarchy_available_bytes(
            cgroup_v1_dir,
            v1_rel,
            max_file="memory.limit_in_bytes",
            current_file="memory.usage_in_bytes",
            is_v1=True,
        ),
    ]
    valid = [c for c in candidates if c is not None]
    return min(valid) if valid else None


def release_host_heap_to_os() -> bool:
    """Run Python GC and (on Linux glibc) ``malloc_trim(0)`` so freed model-load CPU heap pages return to the OS
    before pinning multi-GB host slabs. Returns ``True`` when ``malloc_trim`` reports freed pages, else ``False``."""
    gc.collect()
    if sys.platform != "linux":
        return False
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim = getattr(libc, "malloc_trim", None)
        if trim is None:
            return False
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        return bool(trim(0))
    except (OSError, AttributeError):
        return False


def should_enable_sm120_wt_streaming(
    mode: str,
    *,
    need_ckpt: int,
    predicted_peak_bytes: int,
    budget_bytes: int,
    auto_min_ckpt: int | None = None,
) -> bool:
    """Whether PCIe ``W^T`` streaming should activate under ``mode`` (``auto`` / ``on`` / ``off``).

    In ``auto`` mode, keeps ``W^T`` resident on GPU with zero transfer overhead whenever VRAM fits with fewer than
    ``auto_min_ckpt`` (default ``HALO_MUSE_STREAM_WT_AUTO_MIN_CKPT=12``) checkpointed layers and stays within budget,
    activating streaming only when sustained memory pressure forces heavy checkpointing or exceeds budget.
    """
    if mode == "off":
        return False
    if mode == "on":
        return True
    min_ckpt = muse_stream_wt_auto_min_ckpt() if auto_min_ckpt is None else max(1, int(auto_min_ckpt))
    return need_ckpt >= min_ckpt or predicted_peak_bytes > budget_bytes


def estimate_packed_layer_bytes(matrices: Sequence[QuantizedMatrix]) -> int:
    """Exact 256-byte-aligned flat byte footprint for one decoder layer's backward ``W^T`` matrices."""
    offset = 0
    for mat in matrices:
        offset = _align_up(offset) + _tensor_nbytes(mat.qdata)
        offset = _align_up(offset) + _tensor_nbytes(mat.scale)
        if mat.per_tensor_scale is not None:
            offset = _align_up(offset) + _tensor_nbytes(mat.per_tensor_scale)
    return _align_up(offset)


def _pack_layer_record(
    *,
    stream_idx: int,
    layer_index: int,
    entries: Sequence[tuple[torch.Tensor, tuple, QuantizedMatrix]],
    use_pinned: bool,
) -> _StreamedLayerRecord:
    """Pack one layer's ``bwd_t`` tensors into a single 256-byte-aligned contiguous CPU ``uint8`` buffer."""
    layouts: list[_WeightPackLayout] = []
    offset = 0
    for weight, fingerprint, mat in entries:
        q_off = _align_up(offset)
        q_nb = _tensor_nbytes(mat.qdata)
        q_layout = _TensorLayout(q_off, q_nb, tuple(mat.qdata.shape), mat.qdata.dtype)
        offset = q_off + q_nb

        s_off = _align_up(offset)
        s_nb = _tensor_nbytes(mat.scale)
        s_layout = _TensorLayout(s_off, s_nb, tuple(mat.scale.shape), mat.scale.dtype)
        offset = s_off + s_nb

        pts_layout: _TensorLayout | None = None
        if mat.per_tensor_scale is not None:
            p_off = _align_up(offset)
            p_nb = _tensor_nbytes(mat.per_tensor_scale)
            pts_layout = _TensorLayout(p_off, p_nb, tuple(mat.per_tensor_scale.shape), mat.per_tensor_scale.dtype)
            offset = p_off + p_nb

        layouts.append(
            _WeightPackLayout(
                weight_id=id(weight),
                weight_ref=weakref.ref(weight),
                fingerprint=fingerprint,
                quant_format=mat.quant_format,
                qdata=q_layout,
                scale=s_layout,
                per_tensor_scale=pts_layout,
            )
        )

    total_nbytes = _align_up(offset)
    host_blob = torch.empty((total_nbytes,), dtype=torch.uint8, device="cpu", pin_memory=use_pinned)
    with torch.no_grad():
        for (_weight, _fp, mat), layout in zip(entries, layouts, strict=True):
            host_blob[layout.qdata.offset : layout.qdata.offset + layout.qdata.nbytes].copy_(
                _as_flat_u8(mat.qdata), non_blocking=use_pinned and mat.qdata.is_cuda
            )
            host_blob[layout.scale.offset : layout.scale.offset + layout.scale.nbytes].copy_(
                _as_flat_u8(mat.scale), non_blocking=use_pinned and mat.scale.is_cuda
            )
            if mat.per_tensor_scale is not None and layout.per_tensor_scale is not None:
                p_lay = layout.per_tensor_scale
                host_blob[p_lay.offset : p_lay.offset + p_lay.nbytes].copy_(
                    _as_flat_u8(mat.per_tensor_scale), non_blocking=use_pinned and mat.per_tensor_scale.is_cuda
                )

    return _StreamedLayerRecord(
        stream_idx=stream_idx,
        layer_index=layer_index,
        host_blob=host_blob,
        nbytes=total_nbytes,
        weights=tuple(layouts),
    )


class Sm120WtPcieStreamer:
    """Double-buffered async PCIe streamer for per-layer frozen backward ``W^T`` tensors.

    Maintains two static GPU slot buffers (``slot = stream_idx & 1``) whose addresses stay constant across steps so
    CUDA Graph capture and replay work without reallocation. Every slot write waits on the prior consumer's
    ``done_event`` (only once that slot has been consumed in the current backward pass, keeping all captured events
    strictly internal to the graph) and every slot read waits on the producer's ``ready_event``.
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        backbone: nn.Module,
        layer_modules: Sequence[nn.Module],
        layer_records: Sequence[_StreamedLayerRecord],
        device: torch.device,
        freed_gpu_bytes: int,
    ) -> None:
        if not layer_records:
            raise ValueError("Sm120WtPcieStreamer requires at least one streamed layer record.")
        self.backbone_id = id(backbone)
        self.model_id = id(model)
        self.device = device
        self.freed_gpu_bytes = freed_gpu_bytes
        self._layers: tuple[_StreamedLayerRecord, ...] = tuple(layer_records)
        self._slot_capacity_bytes = max(rec.nbytes for rec in self._layers)
        self._gpu_slots: tuple[torch.Tensor, torch.Tensor] = (
            torch.empty((self._slot_capacity_bytes,), dtype=torch.uint8, device=device),
            torch.empty((self._slot_capacity_bytes,), dtype=torch.uint8, device=device),
        )
        self._is_cuda = device.type == "cuda"
        self._copy_stream = torch.cuda.Stream(device=device) if self._is_cuda else None
        self._start_event = torch.cuda.Event() if self._is_cuda else None
        self._ready_events = (torch.cuda.Event(), torch.cuda.Event()) if self._is_cuda else None
        self._done_events = (torch.cuda.Event(), torch.cuda.Event()) if self._is_cuda else None

        self._weight_to_stream_idx: dict[int, int] = {}
        self._weight_fingerprints: dict[int, tuple] = {}
        self._slot_views: dict[int, QuantizedMatrix] = {}
        for rec in self._layers:
            slot_u8 = self._gpu_slots[rec.stream_idx & 1]
            for w_layout in rec.weights:
                wid = w_layout.weight_id
                self._weight_to_stream_idx[wid] = rec.stream_idx
                self._weight_fingerprints[wid] = w_layout.fingerprint
                pts_view = (
                    None if w_layout.per_tensor_scale is None else _view_from_slot(slot_u8, w_layout.per_tensor_scale)
                )
                self._slot_views[wid] = QuantizedMatrix(
                    qdata=_view_from_slot(slot_u8, w_layout.qdata),
                    scale=_view_from_slot(slot_u8, w_layout.scale),
                    quant_format=w_layout.quant_format,
                    per_tensor_scale=pts_view,
                )

        # Per-backward-pass synchronization state (reset cleanly at each new autograd graph task).
        self._bwd_task_id: int = -1
        self._bwd_started: bool = False
        self._has_pending_forward: bool = False
        self._last_forward_layer_idx: int = len(self._layers) - 1
        self._active_layer_idx: int | None = None
        self._slot_in_flight: list[int | None] = [None, None]
        self._slot_waited: list[bool] = [False, False]
        self._slot_consumed_in_pass: list[bool] = [False, False]
        self._layer_input_requires_grad: list[bool] = [idx > 0 for idx in range(len(self._layers))]
        self._trace_events: list[tuple[str, int, int]] | None = None
        self._hook_handles: list[Any] = []
        self._install_hooks(model, backbone, layer_modules)

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    @property
    def num_weights(self) -> int:
        return len(self._slot_views)

    @property
    def weight_ids(self) -> tuple[int, ...]:
        return tuple(self._weight_to_stream_idx)

    @property
    def gpu_slot_bytes(self) -> int:
        return self._slot_capacity_bytes * _NUM_SLOTS

    @property
    def pinned_host_bytes(self) -> int:
        return sum(rec.nbytes for rec in self._layers)

    @property
    def net_saved_gpu_bytes(self) -> int:
        return self.freed_gpu_bytes - self.gpu_slot_bytes

    @property
    def gpu_slot_data_ptrs(self) -> tuple[int, int]:
        return (int(self._gpu_slots[0].data_ptr()), int(self._gpu_slots[1].data_ptr()))

    def enable_trace(self, *, clear: bool = True) -> list[tuple[str, int, int]]:
        """Enable event/transfer trace recording for verification and return the live trace list."""
        if clear or self._trace_events is None:
            self._trace_events = []
        return self._trace_events

    def disable_trace(self) -> None:
        self._trace_events = None

    def reset_backward_state(self) -> None:
        """Reset per-backward-pass tracking state (pure Python; emits no CUDA work)."""
        self._bwd_task_id = -1
        self._bwd_started = False
        self._active_layer_idx = None
        self._slot_in_flight[0] = None
        self._slot_in_flight[1] = None
        self._slot_waited[0] = False
        self._slot_waited[1] = False
        self._slot_consumed_in_pass[0] = False
        self._slot_consumed_in_pass[1] = False

    def on_backward_start(self, *, first_stream_idx: int | None = None) -> None:
        """Fork ``copy_stream`` from the active compute stream and prefetch the first backward layer (default last)."""
        self._sync_backward_task()
        if self._bwd_started:
            return
        self._bwd_started = True
        self._fork_copy_stream()
        target = self._last_forward_layer_idx if first_stream_idx is None else first_stream_idx
        if 0 <= target < len(self._layers):
            self._enqueue_layer_h2d(target)

    def on_layer_backward_enter(self, stream_idx: int) -> None:
        """Complete the prior layer's slot use, wait for ``stream_idx``'s slot, and prefetch ``stream_idx - 1``."""
        self._sync_backward_task()
        if not self._bwd_started:
            self.on_backward_start(first_stream_idx=stream_idx)

        if self._active_layer_idx is not None and self._active_layer_idx != stream_idx:
            self._record_slot_done(self._active_layer_idx)

        slot = stream_idx & 1
        if self._slot_in_flight[slot] != stream_idx:
            self._enqueue_layer_h2d(stream_idx)
        if not self._slot_waited[slot]:
            self._wait_slot_ready(stream_idx, slot)

        self._active_layer_idx = stream_idx
        if stream_idx > 0 and self._layer_input_requires_grad[stream_idx]:
            self._enqueue_layer_h2d(stream_idx - 1)
        else:
            self._has_pending_forward = False

    def resolve_weight(
        self,
        weight_id: int,
        device: torch.device,
        *,
        expected_fingerprint: tuple | None = None,
    ) -> QuantizedMatrix | None:
        """Return the static GPU slot view for ``weight_id``, ensuring its layer's H2D transfer is ready."""
        stream_idx = self._weight_to_stream_idx.get(weight_id)
        if stream_idx is None or device != self.device:
            return None
        if expected_fingerprint is not None and self._weight_fingerprints.get(weight_id) != expected_fingerprint:
            return None

        self._sync_backward_task()
        slot = stream_idx & 1
        if self._slot_in_flight[slot] != stream_idx or not self._slot_waited[slot]:
            if not self._bwd_started:
                self._bwd_started = True
                self._fork_copy_stream()
            if (
                self._active_layer_idx is not None
                and self._active_layer_idx != stream_idx
                and (self._active_layer_idx & 1) == slot
            ):
                self._record_slot_done(self._active_layer_idx)
            if self._slot_in_flight[slot] != stream_idx:
                self._enqueue_layer_h2d(stream_idx)
            if not self._slot_waited[slot]:
                self._wait_slot_ready(stream_idx, slot)
            self._active_layer_idx = stream_idx

        if self._trace_events is not None:
            self._trace_events.append(("read", stream_idx, slot))
        return self._slot_views[weight_id]

    def rekey_weight(self, weight_id: int, new_fingerprint: tuple) -> None:
        if weight_id in self._weight_fingerprints:
            self._weight_fingerprints[weight_id] = new_fingerprint

    def invalidate_weight(self, weight_id: int) -> None:
        self._weight_to_stream_idx.pop(weight_id, None)
        self._weight_fingerprints.pop(weight_id, None)
        self._slot_views.pop(weight_id, None)

    def materialize_gpu_bwd_t(self) -> dict[int, tuple[torch.Tensor, tuple, QuantizedMatrix]]:
        """Reconstruct standalone GPU ``QuantizedMatrix`` copies from pinned host blobs (lossless deactivation)."""
        restored: dict[int, tuple[torch.Tensor, tuple, QuantizedMatrix]] = {}
        with torch.no_grad():
            for rec in self._layers:
                blob_dev = rec.host_blob.to(device=self.device, non_blocking=False)
                for w_layout in rec.weights:
                    wid = w_layout.weight_id
                    if wid not in self._weight_to_stream_idx:
                        continue
                    weight = w_layout.weight_ref()
                    if weight is None:
                        continue
                    qdata = _view_from_slot(blob_dev, w_layout.qdata).clone()
                    scale = _view_from_slot(blob_dev, w_layout.scale).clone()
                    pts = (
                        None
                        if w_layout.per_tensor_scale is None
                        else _view_from_slot(blob_dev, w_layout.per_tensor_scale).clone()
                    )
                    restored[wid] = (
                        weight,
                        self._weight_fingerprints[wid],
                        QuantizedMatrix(
                            qdata=qdata,
                            scale=scale,
                            quant_format=w_layout.quant_format,
                            per_tensor_scale=pts,
                        ),
                    )
                del blob_dev
        return restored

    def join_copy_stream(self) -> bool:
        """Join any outstanding ``copy_stream`` work back into the active compute stream (capture-end safety guard).

        Returns ``True`` if an explicit stream join was emitted, or ``False`` when every copy was already joined."""
        has_unwaited = any(self._slot_in_flight[s] is not None and not self._slot_waited[s] for s in range(_NUM_SLOTS))
        if not self._bwd_started or not has_unwaited:
            return False
        if self._trace_events is not None:
            self._trace_events.append(("join_copy_stream", -1, -1))
        if self._is_cuda:
            assert self._copy_stream is not None
            torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
        self._slot_waited[0] = True
        self._slot_waited[1] = True
        return True

    def remove_hooks(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def _sync_backward_task(self) -> None:
        task_id = torch._C._current_graph_task_id()
        if task_id != -1 and self._bwd_task_id == -1:
            self.reset_backward_state()
            self._bwd_task_id = task_id
            self_ref = weakref.ref(self)

            def _clear_bwd_task() -> None:
                live = self_ref()
                if live is not None and live._bwd_task_id == task_id:
                    live._bwd_task_id = -1

            torch.autograd.Variable._execution_engine.queue_callback(_clear_bwd_task)

    def _fork_copy_stream(self) -> None:
        if self._trace_events is not None:
            self._trace_events.append(("fork", -1, -1))
        if self._is_cuda:
            assert self._copy_stream is not None and self._start_event is not None
            compute_stream = torch.cuda.current_stream(self.device)
            self._start_event.record(compute_stream)
            self._copy_stream.wait_event(self._start_event)

    def _record_slot_done(self, stream_idx: int) -> None:
        slot = stream_idx & 1
        if self._trace_events is not None:
            self._trace_events.append(("record_done", stream_idx, slot))
        if self._is_cuda:
            assert self._done_events is not None
            self._done_events[slot].record(torch.cuda.current_stream(self.device))
        self._slot_consumed_in_pass[slot] = True

    def _enqueue_layer_h2d(self, stream_idx: int) -> None:
        rec = self._layers[stream_idx]
        slot = stream_idx & 1
        if self._slot_consumed_in_pass[slot]:
            if self._trace_events is not None:
                self._trace_events.append(("wait_done", stream_idx, slot))
            if self._is_cuda:
                assert self._copy_stream is not None and self._done_events is not None
                self._copy_stream.wait_event(self._done_events[slot])
        if self._trace_events is not None:
            self._trace_events.append(("copy_h2d", stream_idx, slot))
        if self._is_cuda:
            assert self._copy_stream is not None and self._ready_events is not None
            with torch.cuda.stream(self._copy_stream):
                self._gpu_slots[slot][: rec.nbytes].copy_(rec.host_blob, non_blocking=True)
                self._ready_events[slot].record(self._copy_stream)
        else:
            self._gpu_slots[slot][: rec.nbytes].copy_(rec.host_blob, non_blocking=False)
        self._slot_in_flight[slot] = stream_idx
        self._slot_waited[slot] = False

    def _wait_slot_ready(self, stream_idx: int, slot: int) -> None:
        if self._trace_events is not None:
            self._trace_events.append(("wait_ready", stream_idx, slot))
        if self._is_cuda:
            assert self._ready_events is not None
            torch.cuda.current_stream(self.device).wait_event(self._ready_events[slot])
        self._slot_waited[slot] = True

    def _install_hooks(self, model: nn.Module, backbone: nn.Module, layer_modules: Sequence[nn.Module]) -> None:
        self_ref = weakref.ref(self)

        def _backbone_pre_hook(_mod: nn.Module, _args: tuple) -> None:
            if _in_backward_graph_task() or not torch.is_grad_enabled():
                return
            streamer = self_ref()
            if streamer is not None:
                streamer._last_forward_layer_idx = -1
                streamer._has_pending_forward = False
                streamer._bwd_task_id = -1

        self._hook_handles.append(backbone.register_forward_pre_hook(_backbone_pre_hook))

        for rec in self._layers:
            layer = layer_modules[rec.layer_index]
            s_idx = rec.stream_idx

            def _make_layer_fwd_hook(stream_idx: int) -> Callable:
                def _layer_fwd_hook(_mod: nn.Module, args: tuple, kwargs: dict[str, Any], output: Any) -> None:
                    if _in_backward_graph_task() or not torch.is_grad_enabled():
                        return
                    streamer = self_ref()
                    if streamer is None:
                        return
                    inp = _first_floating_tensor(args, kwargs)
                    streamer._layer_input_requires_grad[stream_idx] = (
                        bool(inp.requires_grad) if inp is not None else (stream_idx > 0)
                    )
                    out_t = _first_grad_tensor(output)
                    if out_t is not None:
                        streamer._has_pending_forward = True
                        if stream_idx > streamer._last_forward_layer_idx:
                            streamer._last_forward_layer_idx = stream_idx

                        def _bwd_enter_hook(_grad: torch.Tensor) -> None:
                            live = self_ref()
                            if live is not None:
                                live.on_layer_backward_enter(stream_idx)

                        out_t.register_hook(_bwd_enter_hook)

                return _layer_fwd_hook

            self._hook_handles.append(layer.register_forward_hook(_make_layer_fwd_hook(s_idx), with_kwargs=True))

        for head_mod in _find_output_head_modules(model, backbone):

            def _head_fwd_hook(_mod: nn.Module, _args: tuple, output: Any) -> None:
                if _in_backward_graph_task() or not torch.is_grad_enabled():
                    return
                out_t = _first_grad_tensor(output)
                if out_t is None:
                    return

                def _head_bwd_hook(_grad: torch.Tensor) -> None:
                    live = self_ref()
                    if live is not None and live._has_pending_forward:
                        live.on_backward_start()

                out_t.register_hook(_head_bwd_hook)

            self._hook_handles.append(head_mod.register_forward_hook(_head_fwd_hook))


def _streamer_key(model: nn.Module) -> int:
    resolved = resolve_text_decoder_backbone_and_layers(model)
    return id(resolved[0]) if resolved is not None else id(model)


def _cleanup_model_streamer(backbone_id: int) -> None:
    streamer = _model_streamers.pop(backbone_id, None)
    if streamer is None:
        return
    streamer.remove_hooks()
    for wid in list(streamer._weight_to_stream_idx):
        ref = _weight_streamers.get(wid)
        if ref is not None and (ref() is None or ref() is streamer):
            _weight_streamers.pop(wid, None)


def register_sm120_wt_streamer(backbone: nn.Module, streamer: Sm120WtPcieStreamer) -> None:
    """Register ``streamer`` keyed by ``backbone`` and all its streamed weights with automatic GC cleanup."""
    backbone_id = id(backbone)
    prev = _model_streamers.get(backbone_id)
    if prev is not None and prev is not streamer:
        _cleanup_model_streamer(backbone_id)
    _model_streamers[backbone_id] = streamer
    s_ref = weakref.ref(streamer)
    for wid in streamer._weight_to_stream_idx:
        _weight_streamers[wid] = s_ref
    weakref.finalize(backbone, _cleanup_model_streamer, backbone_id)


def unregister_sm120_wt_streamer(model: nn.Module) -> Sm120WtPcieStreamer | None:
    """Unregister and detach hooks for ``model``'s streamer, returning it if one was active."""
    key = _streamer_key(model)
    streamer = _model_streamers.pop(key, None)
    if streamer is None:
        return None
    streamer.remove_hooks()
    for wid in list(streamer._weight_to_stream_idx):
        ref = _weight_streamers.get(wid)
        if ref is not None and (ref() is None or ref() is streamer):
            _weight_streamers.pop(wid, None)
    return streamer


def find_sm120_wt_streamer(model: nn.Module) -> Sm120WtPcieStreamer | None:
    """Return the active :class:`Sm120WtPcieStreamer` for ``model``, or ``None`` if inactive."""
    return _model_streamers.get(_streamer_key(model))


def is_sm120_wt_streaming_active(model: nn.Module | None = None) -> bool:
    """Whether PCIe ``W^T`` streaming is active on ``model`` (or any live model when ``model`` is ``None``)."""
    if model is None:
        return bool(_model_streamers)
    return _streamer_key(model) in _model_streamers


def sm120_wt_stream_stats(model: nn.Module | None = None) -> tuple[int, int, int, int]:
    """Return ``(streamed_layers, streamed_weights, gpu_slot_bytes, pinned_host_bytes)``."""
    streamers: Iterable[Sm120WtPcieStreamer]
    if model is not None:
        found = _model_streamers.get(_streamer_key(model))
        streamers = () if found is None else (found,)
    else:
        streamers = tuple(_model_streamers.values())
    return (
        sum(s.num_layers for s in streamers),
        sum(s.num_weights for s in streamers),
        sum(s.gpu_slot_bytes for s in streamers),
        sum(s.pinned_host_bytes for s in streamers),
    )


def notify_sm120_wt_backward_start(device: torch.device | None = None) -> None:
    """Kick off async layer ``K-1`` ``W^T`` H2D prefetch at the start of backward (e.g. LM-head / chunked-CE entry)."""
    if not _model_streamers:
        return
    for streamer in tuple(_model_streamers.values()):
        if (device is None or streamer.device == device) and streamer._has_pending_forward:
            streamer.on_backward_start()


def join_sm120_wt_copy_streams(device: torch.device | None = None) -> int:
    """Ensure every active streamer on ``device`` has joined its ``copy_stream`` into the active compute stream before
    ``capture_end()``. Returns the number of streamers that required an explicit join."""
    if not _model_streamers:
        return 0
    joined = 0
    for streamer in tuple(_model_streamers.values()):
        if (device is None or streamer.device == device) and streamer.join_copy_stream():
            joined += 1
    return joined


def resolve_streamed_sm120_bwd_t(
    weight: torch.Tensor,
    device: torch.device,
    *,
    expected_fingerprint: tuple | None = None,
) -> QuantizedMatrix | None:
    """Look up and ensure GPU readiness for a streamed frozen backward ``W^T`` tensor."""
    ref = _weight_streamers.get(id(weight))
    if ref is None:
        return None
    streamer = ref()
    if streamer is None:
        _weight_streamers.pop(id(weight), None)
        return None
    return streamer.resolve_weight(id(weight), device, expected_fingerprint=expected_fingerprint)


def rekey_streamed_sm120_weight(weight_id: int, new_fingerprint: tuple) -> None:
    ref = _weight_streamers.get(weight_id)
    if ref is None:
        return
    streamer = ref()
    if streamer is not None:
        streamer.rekey_weight(weight_id, new_fingerprint)


def invalidate_streamed_sm120_weight(weight_id: int) -> None:
    ref = _weight_streamers.pop(weight_id, None)
    if ref is None:
        return
    streamer = ref()
    if streamer is not None:
        streamer.invalidate_weight(weight_id)


def clear_sm120_wt_streamers() -> None:
    """Detach and clear every active PCIe ``W^T`` streamer."""
    for model_id in list(_model_streamers):
        _cleanup_model_streamer(model_id)
    _weight_streamers.clear()


def build_sm120_wt_streamer(
    model: nn.Module,
    *,
    layer_cached_entries: Sequence[tuple[int, Sequence[tuple[torch.Tensor, tuple, QuantizedMatrix]]]],
    backbone: nn.Module,
    layer_modules: Sequence[nn.Module],
    device: torch.device,
    use_pinned: bool,
    min_savings_bytes: int = 1,
    min_host_free_bytes: int | None = None,
    host_mem_available_bytes: int | None = None,
    on_packed_before_slot_alloc: Callable[[], None] | None = None,
) -> tuple[Sm120WtPcieStreamer | None, int]:
    """Pack per-layer ``bwd_t`` tensors directly into pinned host blobs, verify host ``MemAvailable`` headroom before
    pinning, release resident GPU ``bwd_t`` via ``on_packed_before_slot_alloc`` before allocating the two static GPU
    slots (zero transient VRAM spike), and return ``(streamer, net_saved_gpu_bytes)`` or ``(None, 0)``."""
    if not layer_cached_entries:
        return None, 0
    total_bwd_bytes = sum(mat.nbytes for _, entries in layer_cached_entries for _, _, mat in entries)
    layer_packed_sizes = [
        estimate_packed_layer_bytes([mat for _, _, mat in entries]) for _, entries in layer_cached_entries
    ]
    max_layer_packed = max(layer_packed_sizes)
    required_pinned_bytes = sum(layer_packed_sizes)
    projected_savings = total_bwd_bytes - (_NUM_SLOTS * max_layer_packed)
    if projected_savings < min_savings_bytes:
        return None, 0

    if use_pinned:
        release_host_heap_to_os()

    margin_bytes = (
        int(muse_stream_wt_min_host_free_gb() * _DECIMAL_GB)
        if min_host_free_bytes is None
        else max(0, int(min_host_free_bytes))
    )
    if margin_bytes > 0 and (use_pinned or host_mem_available_bytes is not None):
        avail_bytes = (
            find_host_mem_available_bytes()
            if host_mem_available_bytes is None
            else max(0, int(host_mem_available_bytes))
        )
        required_host_bytes = required_pinned_bytes + margin_bytes
        if avail_bytes is not None and avail_bytes < required_host_bytes:
            logger.warning(
                "Skipping SM120 PCIe W^T streaming (host MemAvailable %.2f GB < %.2f GB required: "
                "%.2f GB pinned W^T + %.2f GB headroom; override via HALO_MUSE_STREAM_WT_MIN_HOST_FREE_GB); "
                "keeping W^T resident on GPU.",
                avail_bytes / _DECIMAL_GB,
                required_host_bytes / _DECIMAL_GB,
                required_pinned_bytes / _DECIMAL_GB,
                margin_bytes / _DECIMAL_GB,
            )
            return None, 0

    records: list[_StreamedLayerRecord] = []
    try:
        for stream_idx, (layer_index, entries) in enumerate(layer_cached_entries):
            records.append(
                _pack_layer_record(
                    stream_idx=stream_idx,
                    layer_index=layer_index,
                    entries=entries,
                    use_pinned=use_pinned,
                )
            )
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
    except (RuntimeError, MemoryError) as exc:
        records.clear()
        logger.warning(
            "Skipping SM120 PCIe W^T streaming (pinned host allocation failed: %s: %s); keeping W^T resident on GPU.",
            type(exc).__name__,
            exc,
        )
        return None, 0

    # Drop the loop variable's strong reference to the final layer's GPU bwd_t packs before releasing cache & slots.
    entries = None
    if on_packed_before_slot_alloc is not None:
        on_packed_before_slot_alloc()

    streamer = Sm120WtPcieStreamer(
        model=model,
        backbone=backbone,
        layer_modules=layer_modules,
        layer_records=records,
        device=device,
        freed_gpu_bytes=total_bwd_bytes,
    )
    return streamer, streamer.net_saved_gpu_bytes
