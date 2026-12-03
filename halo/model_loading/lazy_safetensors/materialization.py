"""Materializing a planned safetensors checkpoint onto a meta shell, key by key; the expert disk layout is the EP
planner's knowledge and arrives here as plans."""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import math
import os
import queue
import struct
import threading
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from functools import partial

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import PreTrainedModel

from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.checkpoint_coverage import verify_checkpoint_coverage
from halo.model_loading.dtype import reject_fp8_tensor
from halo.model_loading.lazy_safetensors.conversion import FanIn
from halo.models.introspection.param_roles import fp32_pinned_names

logger = logging.getLogger(__name__)

_ORIG_SAFE_OPEN = safe_open
_PINNED_PREFETCH_MIN_BYTES = 4 * 1024 * 1024
_PINNED_CHUNK_BYTES = 16 * 1024 * 1024
_PINNED_SLOTS = 12
_PINNED_WORKERS = 8
_COALESCE_MAX_GAP_BYTES = 262144

_SAFETENSORS_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class WeightAction(Enum):
    EXPERT_SHARD = "expert_shard"
    REPLICATE = "replicate"
    IGNORE = "ignore"


@dataclass
class WeightPlan:
    action: WeightAction
    shard_file: str
    disk_key: str
    model_key: str
    shard_dim: int = 0
    shard_start: int = 0
    shard_end: int = 0
    # Hub-conversion ops applied after the ranged read; a leading fan-in reads its siblings the same way.
    ops: tuple = ()
    # Full extent the model expects along ``shard_dim`` (the config's expert count); 0 is unknown.
    shard_total: int = 0

    @property
    def disk_keys(self) -> tuple[str, ...]:
        """Every checkpoint key this plan reads: its own, then a fan-in's siblings."""
        return (self.disk_key, *(sibling for op in self.ops if isinstance(op, FanIn) for sibling in op.siblings))


def materialize_weight_plan(plan: WeightPlan, read: Callable[[str, WeightPlan], torch.Tensor]) -> torch.Tensor:
    """Read a plan and replay its conversion ops through the caller's whole/ranged tensor reader."""
    tensor = read(plan.disk_key, plan)
    for op in plan.ops:
        if isinstance(op, FanIn):
            tensor = op.combine(tensor, [read(sibling, plan) for sibling in op.siblings])
        else:
            tensor = op(tensor)
    return tensor


def _resolve_owner(model: nn.Module, key: str) -> tuple[nn.Module, str]:
    owner, _, attr = key.rpartition(".")
    return model.get_submodule(owner), attr


def _target_tensor(model: nn.Module, key: str):
    """The live object currently at ``key`` on ``model``, or ``None`` when the path does not resolve."""
    try:
        owner, attr = _resolve_owner(model, key)
    except AttributeError:
        return None
    return getattr(owner, attr, None)


def _verify_live_shape(
    live: object,
    model_key: str,
    source: str,
    tensor: torch.Tensor,
    shard_dim: int | None = None,
    shard_len: int | None = None,
) -> None:
    if not isinstance(live, torch.Tensor):
        raise RuntimeError(
            f"Lazy load: planned model key {model_key!r} (from {source}) resolves to no tensor on "
            f"the model shell — the plan and the model tree disagree about this key."
        )
    expected = list(live.shape)
    if shard_dim is not None and shard_len is not None:
        expected[shard_dim] = shard_len
    if list(tensor.shape) == expected:
        return
    sliced = "" if shard_dim is None else f" (dim {shard_dim} = this rank's {shard_len}-expert slice)"
    raise RuntimeError(
        f"Lazy load: tensor from {source} has shape {tuple(tensor.shape)} but model tensor "
        f"{model_key!r} expects {tuple(expected)}{sliced}. The checkpoint does not match the "
        f"config.json the model was built from (e.g. a patch_vocab-grown checkpoint paired with "
        f"the base config, or a changed intermediate_size / expert count)."
    )


def verify_loaded_shape(
    model: nn.Module,
    model_key: str,
    source: str,
    tensor: torch.Tensor,
    shard_dim: int | None = None,
    shard_len: int | None = None,
) -> None:
    """Refuse a tensor whose shape disagrees with the live target's, since the lazy path installs the disk tensor and
    the checkpoint's shape would win. ``shard_dim``/``shard_len`` also catch a checkpoint with fewer experts than the
    config, where a ranged read past the end returns fewer rows instead of raising."""
    _verify_live_shape(_target_tensor(model, model_key), model_key, source, tensor, shard_dim, shard_len)


def _assign_to_resolved_owner(
    owner: nn.Module,
    attr: str,
    old: object,
    key: str,
    tensor: torch.Tensor,
    *,
    preserve_parameter: bool = False,
) -> None:
    if isinstance(old, nn.Parameter):
        if preserve_parameter:
            if type(old) is not nn.Parameter or type(old.data) is not torch.Tensor or old.is_meta:
                raise TypeError(f"Cannot replace storage of {key!r}: expected a real, plain pre-wrapper parameter.")
            old.data = tensor
        else:
            setattr(owner, attr, nn.Parameter(tensor, requires_grad=old.requires_grad))
    elif attr in dict(owner.named_buffers(recurse=False)):
        owner.register_buffer(attr, tensor)
    else:
        setattr(owner, attr, tensor)


def assign_tensor_to_model(model: nn.Module, key: str, tensor: torch.Tensor, *, preserve_parameter: bool = False):
    """Install a real tensor, optionally retaining a pre-wrapper plain parameter's tied aliases."""
    owner, attr = _resolve_owner(model, key)
    _assign_to_resolved_owner(
        owner, attr, getattr(owner, attr, None), key, tensor, preserve_parameter=preserve_parameter
    )


def _read_safetensors_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        return 8 + header_len, json.loads(fp.read(header_len))


def _read_key_spec(plan: WeightPlan) -> tuple[int, int, int] | None:
    if plan.action != WeightAction.EXPERT_SHARD:
        return None
    return (plan.shard_dim, plan.shard_start, plan.shard_end)


def _prefetch_cuda_tensors(
    model_path: str,
    weight_map: dict[str, str],
    live: list[WeightPlan],
    device: str,
) -> tuple[dict[tuple, torch.Tensor], Counter] | None:
    """Coalesce contiguous safetensors spans across worker threads into pinned memory and stream async H2D."""
    reads: dict[tuple, tuple[str, WeightPlan, tuple[int, int, int] | None]] = {}
    uses: Counter = Counter()
    for plan in live:
        spec = _read_key_spec(plan)
        for disk_key in plan.disk_keys:
            rkey = (disk_key, spec)
            uses[rkey] += 1
            if rkey not in reads:
                shard_file = weight_map.get(disk_key)
                if shard_file is None:
                    raise RuntimeError(
                        f"Lazy load: planned checkpoint key {disk_key!r} (for model tensor {plan.model_key!r}) "
                        f"is absent from the safetensors index at {model_path}."
                    )
                reads[rkey] = (shard_file, plan, spec)

    headers: dict[str, tuple[int, dict]] = {}
    for shard_file in sorted({sf for sf, _, _ in reads.values()}):
        headers[shard_file] = _read_safetensors_header(os.path.join(model_path, shard_file))

    requests_by_shard: dict[str, list[tuple[int, int, tuple, torch.dtype, tuple[int, ...]]]] = defaultdict(list)
    total_bytes = 0
    for rkey, (shard_file, plan, spec) in reads.items():
        disk_key = rkey[0]
        data_base, hdr = headers[shard_file]
        meta = hdr.get(disk_key)
        if meta is None:
            return None
        dt = _SAFETENSORS_TO_TORCH_DTYPE.get(meta["dtype"])
        if dt is None:
            continue
        shape = tuple(meta["shape"])
        s0, s1 = meta["data_offsets"]
        if spec is not None:
            shard_dim, shard_start, shard_end = spec
            if plan.shard_total and shape[shard_dim] != plan.shard_total:
                raise RuntimeError(
                    f"Lazy load: checkpoint key {disk_key!r} holds {shape[shard_dim]} "
                    f"experts on dim {shard_dim}, but the config declares {plan.shard_total}. "
                    f"The expert-parallel split covers only the config's count, so the extra experts "
                    f"would be dropped in silence. Load this checkpoint with its own config.json."
                )
            if shard_dim != 0:
                continue
            actual_start = min(shard_start, shape[0])
            actual_end = min(shard_end, shape[0])
            rows = max(0, actual_end - actual_start)
            row_bytes = math.prod(shape[1:]) * dt.itemsize
            shape = (rows, *shape[1:])
            byte_start = data_base + s0 + actual_start * row_bytes
            byte_end = byte_start + rows * row_bytes
        else:
            byte_start = data_base + s0
            byte_end = data_base + s1
        total_bytes += byte_end - byte_start
        requests_by_shard[shard_file].append((byte_start, byte_end, rkey, dt, shape))

    if total_bytes < _PINNED_PREFETCH_MIN_BYTES:
        return None

    preloaded: dict[tuple, torch.Tensor] = {}
    spans: list[tuple[str, int, int, list[tuple[int, int, torch.Tensor]]]] = []
    max_span_bytes = 0
    for shard_file, items in requests_by_shard.items():
        shard_path = os.path.join(model_path, shard_file)
        items.sort(key=lambda item: item[0])
        cur_start: int | None = None
        cur_end = 0
        cur_copies: list[tuple[int, int, torch.Tensor]] = []
        for byte_start, byte_end, rkey, dt, shape in items:
            nb = byte_end - byte_start
            gpu_tensor = torch.empty(shape, dtype=dt, device=device)
            preloaded[rkey] = gpu_tensor
            if nb == 0:
                continue
            gpu_bytes = gpu_tensor.view(-1).view(torch.uint8)
            off = 0
            while off < nb:
                abs_s = byte_start + off
                take = min(_PINNED_CHUNK_BYTES, nb - off)
                if (
                    cur_start is not None
                    and (abs_s + take - cur_start) <= _PINNED_CHUNK_BYTES
                    and (abs_s - cur_end) <= _COALESCE_MAX_GAP_BYTES
                ):
                    cur_copies.append((abs_s - cur_start, take, gpu_bytes[off : off + take]))
                    cur_end = abs_s + take
                else:
                    if cur_start is not None:
                        span_len = cur_end - cur_start
                        max_span_bytes = max(max_span_bytes, span_len)
                        spans.append((shard_path, cur_start, span_len, cur_copies))
                    cur_start = abs_s
                    cur_end = abs_s + take
                    cur_copies = [(0, take, gpu_bytes[off : off + take])]
                off += take
        if cur_start is not None:
            span_len = cur_end - cur_start
            max_span_bytes = max(max_span_bytes, span_len)
            spans.append((shard_path, cur_start, span_len, cur_copies))

    if not spans:
        return preloaded, uses

    n_slots = min(_PINNED_SLOTS, len(spans))
    n_workers = min(_PINNED_WORKERS, len(spans))
    pbufs = [torch.empty(max_span_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(n_slots)]
    pmvs = [memoryview(b.numpy()) for b in pbufs]
    copy_stream = torch.cuda.current_stream(device)
    events = [torch.cuda.Event() for _ in range(n_slots)]
    used = [False] * n_slots
    free_q: queue.Queue[int] = queue.Queue()
    for i in range(n_slots):
        free_q.put(i)
    ready_q: queue.Queue[tuple[int, list[tuple[int, int, torch.Tensor]] | Exception]] = queue.Queue()
    work_q: queue.Queue[tuple[str, int, int, list[tuple[int, int, torch.Tensor]]] | None] = queue.Queue()

    def _worker() -> None:
        with contextlib.ExitStack() as stack:
            fps: dict[str, object] = {}
            while True:
                item = work_q.get()
                if item is None:
                    break
                path, read_off, read_sz, copies = item
                sid = free_q.get()
                try:
                    if used[sid]:
                        events[sid].synchronize()
                    fp = fps.get(path)
                    if fp is None:
                        fp = fps[path] = stack.enter_context(open(path, "rb", buffering=0))  # noqa: SIM115, PTH123
                    fp.seek(read_off)
                    mv = pmvs[sid][:read_sz]
                    pos = 0
                    while pos < read_sz:
                        n = fp.readinto(mv[pos:])
                        if not n:
                            raise EOFError(f"Unexpected EOF reading {path} at offset {read_off + pos}")
                        pos += n
                except Exception as exc:
                    ready_q.put((sid, exc))
                else:
                    ready_q.put((sid, copies))

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for span in spans:
        work_q.put(span)
    for _ in range(n_workers):
        work_q.put(None)

    first_error: Exception | None = None
    try:
        for _ in range(len(spans)):
            sid, payload = ready_q.get()
            if isinstance(payload, Exception):
                if first_error is None:
                    first_error = payload
                free_q.put(sid)
                continue
            pbuf = pbufs[sid]
            for rel_off, sz, g_view in payload:
                g_view.copy_(pbuf[rel_off : rel_off + sz], non_blocking=True)
            events[sid].record(copy_stream)
            used[sid] = True
            free_q.put(sid)
    finally:
        for t in threads:
            t.join()
        copy_stream.synchronize()
    if first_error is not None:
        raise first_error
    return preloaded, uses


class SafetensorsWeightLoader:
    """Materializes weight plans from a checkpoint whose index is ``weight_map``. Plan-named shards open before any
    read, so a missing one fails first; a shard reached only through a fan-in sibling opens on first use."""

    def __init__(self, model_path: str, weight_map: dict[str, str], device: str = "cpu"):
        self._model_path = model_path
        self._weight_map = weight_map
        self._device = device
        self._handles: dict = {}

    def load_into_model(
        self,
        model: nn.Module,
        plans: list[WeightPlan],
        dtype: torch.dtype | None = None,
        keep_fp32: frozenset[str] = frozenset(),
    ):
        """Assign every non-``IGNORE`` plan's tensor, shape-checked. Float parameters take ``dtype`` (FSDP2 rejects
        mixed dtypes in one shard group) except the ``keep_fp32`` masters; a float buffer keeps its stored dtype unless
        the family pins it."""
        pinned = fp32_pinned_names(model, include_buffers=True)
        live = [plan for plan in plans if plan.action != WeightAction.IGNORE]
        is_cuda = self._device.startswith("cuda") and torch.cuda.is_available()
        try:
            for shard_file in sorted({plan.shard_file for plan in live}):
                self._handle(shard_file)
            prefetched: dict[tuple, torch.Tensor] = {}
            uses: Counter = Counter()
            if is_cuda and safe_open is _ORIG_SAFE_OPEN:
                result = _prefetch_cuda_tensors(self._model_path, self._weight_map, live, self._device)
                if result is not None:
                    prefetched, uses = result

            def _read_plan_tensor(disk_key: str, plan: WeightPlan) -> torch.Tensor:
                rkey = (disk_key, _read_key_spec(plan))
                if rkey in prefetched:
                    uses[rkey] -= 1
                    return prefetched.pop(rkey) if uses[rkey] <= 0 else prefetched[rkey]
                return self._read(disk_key, plan)

            expert_sharded = 0
            for plan in live:
                # Ops act on non-shard dims (asserted at planning), so the ranged reads stay valid.
                tensor = materialize_weight_plan(plan, _read_plan_tensor)
                sharded = plan.action == WeightAction.EXPERT_SHARD
                try:
                    owner, attr = _resolve_owner(model, plan.model_key)
                    old = getattr(owner, attr, None)
                except AttributeError:
                    owner = attr = old = None
                _verify_live_shape(
                    old,
                    plan.model_key,
                    f"checkpoint key(s) {plan.disk_keys}",
                    tensor,
                    shard_dim=plan.shard_dim if sharded else None,
                    shard_len=plan.shard_end - plan.shard_start if sharded else None,
                )
                if tensor.is_floating_point() and isinstance(old, nn.Parameter):
                    reject_fp8_tensor(plan.model_key, tensor, dtype)
                    if dtype is not None:
                        tensor = tensor.to(torch.float32 if plan.model_key in keep_fp32 else dtype)
                elif tensor.is_floating_point() and plan.model_key in pinned:
                    tensor = tensor.to(torch.float32)
                _assign_to_resolved_owner(owner, attr, old, plan.model_key, tensor)
                expert_sharded += sharded
            if is_cuda:
                torch.cuda.current_stream(self._device).synchronize()
            logger.info(f"Loaded {len(live)} parameters ({expert_sharded} expert-sharded) to device={self._device}")
        finally:
            self._handles.clear()

    def _handle(self, shard_file: str):
        handle = self._handles.get(shard_file)
        if handle is None:
            handle = self._handles[shard_file] = safe_open(
                os.path.join(self._model_path, shard_file), framework="pt", device=self._device
            )
        return handle

    def _read(self, disk_key: str, plan: WeightPlan) -> torch.Tensor:
        """``disk_key`` read the way ``plan`` reads its own key: whole, or this rank's expert slice."""
        shard_file = self._weight_map.get(disk_key)
        if shard_file is None:
            raise RuntimeError(
                f"Lazy load: planned checkpoint key {disk_key!r} (for model tensor {plan.model_key!r}) "
                f"is absent from the safetensors index at {self._model_path}."
            )
        s = self._handle(shard_file).get_slice(disk_key)
        if plan.action != WeightAction.EXPERT_SHARD:
            return s[...]

        shape = s.get_shape()
        if plan.shard_total and shape[plan.shard_dim] != plan.shard_total:
            # A longer axis satisfies the ranged reads without error and no rank would own the extra
            # experts; a shorter one returns fewer rows and is caught by the post-read shape check.
            raise RuntimeError(
                f"Lazy load: checkpoint key {disk_key!r} holds {shape[plan.shard_dim]} "
                f"experts on dim {plan.shard_dim}, but the config declares {plan.shard_total}. "
                f"The expert-parallel split covers only the config's count, so the extra experts "
                f"would be dropped in silence. Load this checkpoint with its own config.json."
            )
        idx = [slice(None)] * len(shape)
        idx[plan.shard_dim] = slice(plan.shard_start, plan.shard_end)
        return s[tuple(idx)]


def materialize_empty_like(model: nn.Module, key: str, device: str, dtype: torch.dtype | None) -> None:
    """Give ``key`` uninitialized storage shaped like its meta tensor. A float parameter takes the run's dtype; a
    buffer keeps its own, since integer indices would be corrupted and a float one may be fp32 by design."""
    owner, attr = _resolve_owner(model, key)
    old = getattr(owner, attr)
    follows_run_dtype = dtype is not None and old.is_floating_point() and isinstance(old, nn.Parameter)
    target_dtype = dtype if follows_run_dtype else old.dtype
    assign_tensor_to_model(model, key, torch.empty_like(old, device=device, dtype=target_dtype))


def stranded_on_meta(model: nn.Module, context: str) -> str | None:
    """Why a parameter or buffer of a loaded ``model`` is still on meta, or ``None``. Equal layer shapes hide one until
    the first forward, and allocating it would train uninitialized memory."""
    stranded = sorted(name for name, tensor in model.state_dict().items() if tensor is not None and tensor.is_meta)
    if not stranded:
        return None
    return (
        f"{context}: {len(stranded)} parameter(s)/buffer(s) were never materialized and remain on the meta device, "
        f"so they would train as garbage or fail at the first forward. First few: {stranded[:KEY_PREVIEW_COUNT]}."
    )


def _nearest_init_weights(model: nn.Module, owner: str) -> Callable[[nn.Module], None]:
    """The ``_init_weights`` of the closest ``PreTrainedModel`` at or above ``owner``, as ``from_pretrained`` dispatches
    them: a composite's own knows nothing of a parameter its tower declares and leaves it uninitialized."""
    init_weights, module = model._init_weights, model
    for name in owner.split(".") if owner else ():
        module = getattr(module, name)
        if isinstance(module, PreTrainedModel):
            init_weights = module._init_weights
    return init_weights


def init_checkpoint_absent_modules(
    model: nn.Module,
    planned: set[str],
    device: str,
    context: str,
    *,
    dtype: torch.dtype | None = None,
) -> list[str]:
    """Random-init live tensors the checkpoint lacks, identically on every rank; returns their keys. A partially absent
    module raises, as ``_init_weights`` writes all its parameters; an absence in the backbone raises through the
    coverage gate."""
    # keep_vars, so a tied tensor is one object under both names: the post-load tie_weights() restores the
    # shadow, and drawing it here would allocate a second vocab-sized tensor only to discard it.
    state = model.state_dict(keep_vars=True)
    planned_tensors = {id(state[key]) for key in planned if key in state}
    absent = sorted(key for key, value in state.items() if key not in planned and id(value) not in planned_tensors)
    if not absent:
        return []

    by_owner: dict[str, set[str]] = defaultdict(set)
    for key in absent:
        by_owner[key.rpartition(".")[0]].add(key)

    # Partial absence first: every partially absent module is also an unexpected one, so the coverage gate
    # would otherwise mask the more specific diagnosis.
    for owner, keys in sorted(by_owner.items()):
        owned = {f"{owner}.{name}" if owner else name for name in model.get_submodule(owner).state_dict()}
        if owned - set(absent):
            raise RuntimeError(
                f"{context}: module {owner!r} is only PARTIALLY absent from the checkpoint "
                f"({len(keys)} of {len(owned)} tensors missing), so initializing it would overwrite "
                f"the tensors that did load, and skipping it would leave the rest on the meta "
                f"device. Missing: {sorted(keys)[:KEY_PREVIEW_COUNT]}."
            )

    verify_checkpoint_coverage(model, absent, source=context)

    if not callable(getattr(model, "_init_weights", None)):
        raise RuntimeError(
            f"{context}: {len(absent)} live tensor(s) are absent from the checkpoint and "
            f"{type(model).__name__} exposes no _init_weights to initialize them the way "
            f"from_pretrained would. First few: {absent[:KEY_PREVIEW_COUNT]}."
        )

    for owner, keys in sorted(by_owner.items()):
        module = model.get_submodule(owner)
        for key in sorted(keys):
            materialize_empty_like(model, key, device, dtype)
        module.apply(_nearest_init_weights(model, owner))

    logger.info(
        f"{context}: initialized {len(absent)} tensor(s) absent from the checkpoint: {absent[:KEY_PREVIEW_COUNT]}"
    )
    return absent


def stream_planned_weights(
    model: nn.Module,
    plans: list[WeightPlan],
    planned: set[str],
    *,
    model_path: str,
    weight_map: dict[str, str],
    device: str,
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    run: Callable[[Callable[[], object]], object],
    label: str,
) -> None:
    """A lazy load's tail: random-init what the checkpoint lacks, then stream ``plans``. Each step goes through
    ``run``, the caller's deferred-failure guard, since both raise rank-locally between its collectives."""
    # Before the stream, with the planned set final: a task head the checkpoint lacks (``score`` on a CausalLM
    # base) is nobody else's to initialize, and the trainer's meta sweep would hand it per-rank garbage.
    run(partial(init_checkpoint_absent_modules, model, planned, device, label, dtype=dtype))
    loader = SafetensorsWeightLoader(model_path, weight_map, device=device)
    run(partial(loader.load_into_model, model, plans, dtype=dtype, keep_fp32=keep_fp32))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
