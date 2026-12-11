"""Tiny header-free C11 helper for parallel EOS append, truncation, mask fill, and O(1) bitset BFD/wrapped packing.

Compiles lazily in ~80–120 ms with zero C++ STL / <immintrin.h> / <pthread.h> dependencies, overlapping with
tokenizer loading so compilation adds 0 ms to the critical path. Thread parallelism is driven by Python
``ThreadPoolExecutor`` releasing the GIL through ``ctypes.CDLL``.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from halo.data.native_data_lib import load_native_data_lib
from halo.env import env_flag

logger = logging.getLogger(__name__)

_FAST_C_OPS_ENV = "HALO_FAST_C_OPS"
_SRC_PATH = Path(__file__).with_name("fast_c_ops.c")
_INT32_MAX = (1 << 31) - 1

_lock = threading.Lock()
_lib: ctypes.CDLL | None = None
_compiled_attempted = False
_build_error: str | None = None
_pending_proc: subprocess.Popen[str] | None = None
_pending_tmp_so: Path | None = None
_pending_so_path: Path | None = None
_atexit_registered = False


def _reap_proc(proc: subprocess.Popen[str] | None, tmp_so: Path | None) -> None:
    """Terminate, reap, and unlink temp files for a timed-out or abandoned compiler subprocess."""
    if proc is not None:
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
    if tmp_so is not None:
        tmp_so.unlink(missing_ok=True)


def cancel_compile_async() -> None:
    """Terminate and reap any pending background compiler subprocess and unlink its temp output."""
    global _pending_proc, _pending_tmp_so, _pending_so_path
    with _lock:
        proc = _pending_proc
        tmp_so = _pending_tmp_so
        _pending_proc = None
        _pending_tmp_so = None
        _pending_so_path = None
    _reap_proc(proc, tmp_so)


class _BufOwner:
    """Keeps a ``halo_alloc_buf`` allocation alive while a zero-copy ``pa.foreign_buffer`` references it."""

    __slots__ = ("_ptr", "_nbytes", "_used_mmap", "_free_fn")

    def __init__(self, ptr: int, nbytes: int, used_mmap: int, free_fn: Any) -> None:
        self._ptr = ptr
        self._nbytes = nbytes
        self._used_mmap = used_mmap
        self._free_fn = free_fn

    def __del__(
        self,
        _c_vp: Any = ctypes.c_void_p,
        _c_sz: Any = ctypes.c_size_t,
        _c_i32: Any = ctypes.c_int32,
        _sup: Any = contextlib.suppress,
    ) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            with _sup(Exception):
                self._free_fn(_c_vp(ptr), _c_sz(self._nbytes), _c_i32(self._used_mmap))


def _alloc_foreign_array(lib: ctypes.CDLL, count: int, pa_type: pa.DataType, elem_bytes: int) -> tuple[int, pa.Array]:
    """Allocate a hugepage-backed buffer wrapped as a zero-copy PyArrow primitive array."""
    nbytes = count * elem_bytes
    if nbytes == 0:
        return 0, pa.array([], type=pa_type)
    used_mmap = ctypes.c_int32(0)
    ptr = int(lib.halo_alloc_buf(nbytes, ctypes.byref(used_mmap)) or 0)
    if ptr == 0:
        raise MemoryError(f"halo_alloc_buf({nbytes}) failed")
    owner = _BufOwner(ptr, nbytes, int(used_mmap.value), lib.halo_free_buf)
    buf = pa.foreign_buffer(ptr, nbytes, owner)
    return ptr, pa.Array.from_buffers(pa_type, count, [None, buf])


def fast_c_ops_enabled() -> bool:
    """Whether the header-free C11 EOS/packing helper is enabled."""
    return env_flag(_FAST_C_OPS_ENV, default=True)


def _detect_cc() -> str | None:
    for candidate in ("gcc", "cc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _bind_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_sz = ctypes.c_size_t
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_vpp = ctypes.POINTER(ctypes.c_void_p)

    lib.halo_alloc_buf.argtypes = [c_sz, c_i32p]
    lib.halo_alloc_buf.restype = c_vp

    lib.halo_free_buf.argtypes = [c_vp, c_sz, c_i32]
    lib.halo_free_buf.restype = None

    lib.halo_count_eos_range.argtypes = [c_vp, c_i64, c_i64, c_i32, c_i32, c_i64p, c_i64p]
    lib.halo_count_eos_range.restype = None

    lib.halo_copy_eos_range.argtypes = [
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
        c_i64,
        c_i64,
        c_vp,
        c_i32,
        c_vp,
        c_vp,
    ]
    lib.halo_copy_eos_range.restype = None

    lib.halo_pack_create.argtypes = [
        c_i32,
        c_vpp,
        c_vpp,
        c_i32p,
        c_i64p,
        c_i32p,
        c_i64,
        c_i32,
        c_i32,
        c_i64,
        c_i32,
        c_i32,
    ]
    lib.halo_pack_create.restype = c_vp

    lib.halo_pack_num_batches.argtypes = [c_vp]
    lib.halo_pack_num_batches.restype = c_i64

    lib.halo_pack_plan_range.argtypes = [c_vp, c_i64, c_i64]
    lib.halo_pack_plan_range.restype = c_i32

    lib.halo_pack_finalize_plans.argtypes = [c_vp, c_i64p, c_i64p, c_i64p]
    lib.halo_pack_finalize_plans.restype = c_i32

    lib.halo_pack_write_offsets.argtypes = [c_vp, c_vp, c_i32, c_vp]
    lib.halo_pack_write_offsets.restype = None

    lib.halo_pack_gather_range.argtypes = [c_vp, c_i64, c_i64, c_vpp, c_vp, c_i32]
    lib.halo_pack_gather_range.restype = None

    lib.halo_pack_free.argtypes = [c_vp]
    lib.halo_pack_free.restype = None
    return lib


def _so_cache_path() -> Path | None:
    if not _SRC_PATH.is_file():
        return None
    digest = hashlib.sha256(_SRC_PATH.read_bytes()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "halo_fast_c_ops"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"fast_c_ops_{digest}.so"


def start_compile_async() -> None:
    """Spawn the C11 compiler subprocess immediately (outside Python's GIL) before tokenizer loading."""
    global _pending_proc, _pending_tmp_so, _pending_so_path, _atexit_registered
    if not fast_c_ops_enabled() or _lib is not None:
        return
    with _lock:
        if _lib is not None or _compiled_attempted or _pending_proc is not None:
            return
        cc = _detect_cc()
        so_path = _so_cache_path()
        if cc is None or so_path is None or so_path.is_file():
            return
        tmp_so = so_path.parent / f".fast_c_ops_{os.getpid()}_{threading.get_ident()}.so"
        cmd = [cc, "-O2", "-pipe", "-std=c11", "-shared", "-fPIC", str(_SRC_PATH), "-o", str(tmp_so)]
        with contextlib.suppress(OSError):
            _pending_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            _pending_tmp_so = tmp_so
            _pending_so_path = so_path
            if not _atexit_registered:
                atexit.register(cancel_compile_async)
                _atexit_registered = True


def load_fast_c_ops() -> ctypes.CDLL | None:
    """Compile (once per launch temp dir) and load ``fast_c_ops.c``, returning ``None`` on failure."""
    global _lib, _compiled_attempted, _build_error, _pending_proc, _pending_tmp_so, _pending_so_path
    if not fast_c_ops_enabled():
        return None
    if _lib is not None:
        return _lib
    with _lock:
        if _lib is not None:
            return _lib
        if _compiled_attempted:
            return None
        if _detect_cc() is None:
            _compiled_attempted = True
            _build_error = "no C compiler"
            return None
        unified = load_native_data_lib(init_unicode=False)
        if unified is not None:
            _compiled_attempted = True
            _lib = unified
            return _lib
        _compiled_attempted = True
        proc: subprocess.Popen[str] | None = None
        tmp_so: Path | None = None
        try:
            if _pending_proc is not None:
                proc = _pending_proc
                tmp_so = _pending_tmp_so
                so_path = _pending_so_path
                _pending_proc = None
                _pending_tmp_so = None
                _pending_so_path = None
                try:
                    _, stderr = proc.communicate(timeout=30)
                except subprocess.TimeoutExpired as exc:
                    _reap_proc(proc, tmp_so)
                    _build_error = f"cc timed out: {exc}"
                    return None
                if proc.returncode != 0 or tmp_so is None or so_path is None or not tmp_so.is_file():
                    _build_error = (stderr or f"cc exited {proc.returncode}").strip()
                    _reap_proc(proc, tmp_so)
                    return None
                os.replace(tmp_so, so_path)
                tmp_so = None
                proc = None
            else:
                cc = _detect_cc()
                so_path = _so_cache_path()
                if cc is None or so_path is None:
                    _build_error = "no C compiler or fast_c_ops.c missing"
                    return None
                if not so_path.is_file():
                    tmp_so = so_path.parent / f".fast_c_ops_{os.getpid()}_{threading.get_ident()}.so"
                    cmd = [cc, "-O2", "-pipe", "-std=c11", "-shared", "-fPIC", str(_SRC_PATH), "-o", str(tmp_so)]
                    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
                    if res.returncode != 0 or not tmp_so.is_file():
                        _build_error = res.stderr.strip() or f"cc exited {res.returncode}"
                        tmp_so.unlink(missing_ok=True)
                        logger.debug("fast_c_ops compile failed: %s", _build_error)
                        return None
                    os.replace(tmp_so, so_path)
                    tmp_so = None
            _lib = _bind_lib(ctypes.CDLL(str(so_path)))
            return _lib
        except Exception as exc:
            _reap_proc(proc, tmp_so)
            _build_error = f"{type(exc).__name__}: {exc}"
            logger.debug("fast_c_ops load failed: %s", _build_error)
            return None


def is_fast_c_ops_available() -> bool:
    """True when ``fast_c_ops.c`` compiled and loaded cleanly."""
    return load_fast_c_ops() is not None


def _numpy_append_eos_fallback(
    in_offsets: np.ndarray,
    in_values_u32: np.ndarray,
    *,
    cap_tokens: int | None,
    eos_id: int | None,
    emit_mask: bool,
    num_threads: int,
) -> pa.Table:
    """Pure-NumPy multi-threaded fallback when no C compiler is present."""
    n_rows = len(in_offsets) - 1
    in_vals = in_values_u32.view(np.int32)
    add_eos = eos_id is not None

    if cap_tokens is None and add_eos:
        lengths = np.diff(in_offsets)
        new_off = in_offsets + np.arange(n_rows + 1, dtype=np.int64)
        total = int(new_off[-1])
        out_vals = np.empty(total, dtype=np.int32)
        workers = max(1, min(num_threads, 16, max(1, n_rows // 256)))
        step = (n_rows + workers - 1) // workers

        def _fill_chunk(k: int) -> None:
            s = k * step
            e = min(n_rows, s + step)
            if s >= e:
                return
            in_s, in_e = int(in_offsets[s]), int(in_offsets[e])
            out_s, out_e = int(new_off[s]), int(new_off[e])
            eos_pos = new_off[s + 1 : e + 1] - out_s - 1
            sub = out_vals[out_s:out_e]
            sub[eos_pos] = eos_id
            mask = np.ones(out_e - out_s, dtype=np.bool_)
            mask[eos_pos] = False
            sub[mask] = in_vals[in_s:in_e]

        if workers == 1:
            _fill_chunk(0)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_fill_chunk, range(workers)))
        if total <= _INT32_MAX:
            off_arr = pa.array(new_off.astype(np.int32))
            ids_arr: pa.Array = pa.ListArray.from_arrays(off_arr, pa.array(out_vals))
        else:
            off_arr = pa.array(new_off)
            ids_arr = pa.LargeListArray.from_arrays(off_arr, pa.array(out_vals))
        cols: dict[str, pa.Array] = {"input_ids": ids_arr}
        if emit_mask:
            mask_vals = pa.array(np.ones(total, dtype=np.int8))
            cols["attention_mask"] = (
                pa.ListArray.from_arrays(off_arr, mask_vals)
                if total <= _INT32_MAX
                else pa.LargeListArray.from_arrays(off_arr, mask_vals)
            )
        return pa.table(cols)

    # General fallback with truncation or no EOS
    rows_ids: list[np.ndarray] = []
    for i in range(n_rows):
        s, e = int(in_offsets[i]), int(in_offsets[i + 1])
        row = in_vals[s:e]
        if cap_tokens is not None and len(row) > cap_tokens:
            row = row[:cap_tokens]
        if add_eos:
            row = np.append(row, np.int32(eos_id))
        if len(row) > 0:
            rows_ids.append(row)
    if not rows_ids:
        empty: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            empty["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(empty)
    lengths = np.fromiter((len(r) for r in rows_ids), dtype=np.int64, count=len(rows_ids))
    out_off = np.empty(len(rows_ids) + 1, dtype=np.int64)
    out_off[0] = 0
    np.cumsum(lengths, out=out_off[1:])
    total = int(out_off[-1])
    out_vals = np.concatenate(rows_ids).astype(np.int32, copy=False)
    off_arr = pa.array(out_off.astype(np.int32)) if total <= _INT32_MAX else pa.array(out_off)
    cls = pa.ListArray if total <= _INT32_MAX else pa.LargeListArray
    cols = {"input_ids": cls.from_arrays(off_arr, pa.array(out_vals))}
    if emit_mask:
        cols["attention_mask"] = cls.from_arrays(off_arr, pa.array(np.ones(total, dtype=np.int8)))
    return pa.table(cols)


def flat_tokens_to_arrow_table(
    in_offsets: np.ndarray,
    in_values_u32: np.ndarray,
    *,
    cap_tokens: int | None = None,
    eos_id: int | None = None,
    emit_mask: bool = True,
    num_threads: int = 1,
) -> pa.Table:
    """Convert flat ``(int64 offsets, uint32 values)`` token buffers to an Arrow Table with optional truncation,
    appended EOS, empty-row filtering, and ``attention_mask``."""
    in_offsets = np.ascontiguousarray(in_offsets, dtype=np.int64)
    in_values_u32 = np.ascontiguousarray(in_values_u32, dtype=np.uint32)
    n_rows = len(in_offsets) - 1
    if n_rows <= 0:
        empty: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            empty["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(empty)

    lib = load_fast_c_ops()
    if lib is None:
        return _numpy_append_eos_fallback(
            in_offsets,
            in_values_u32,
            cap_tokens=cap_tokens,
            eos_id=eos_id,
            emit_mask=emit_mask,
            num_threads=num_threads,
        )

    c_cap = -1 if cap_tokens is None else int(cap_tokens)
    has_eos = 1 if eos_id is not None else 0
    c_eos = int(eos_id) if eos_id is not None else 0
    workers = max(1, min(num_threads, 16, max(1, n_rows // 256)))

    step = (n_rows + workers - 1) // workers
    slices = [(k * step, min(n_rows, (k + 1) * step)) for k in range(workers) if k * step < n_rows]
    in_off_ptr = in_offsets.ctypes.data
    in_val_ptr = in_values_u32.ctypes.data

    # Fast exact count when no truncation and EOS is appended (every row kept, length = orig + 1).
    if cap_tokens is None and has_eos:
        row_bases = [s for s, _ in slices]
        tok_bases = [int(in_offsets[s]) + s for s, _ in slices]
        total_rows = n_rows
        total_tokens = int(in_offsets[n_rows]) + n_rows
    else:
        kept_counts = [0] * len(slices)
        tok_counts = [0] * len(slices)

        def _count_one(idx: int) -> None:
            s, e = slices[idx]
            k_out = ctypes.c_int64(0)
            t_out = ctypes.c_int64(0)
            lib.halo_count_eos_range(in_off_ptr, s, e, c_cap, has_eos, ctypes.byref(k_out), ctypes.byref(t_out))
            kept_counts[idx] = k_out.value
            tok_counts[idx] = t_out.value

        if len(slices) == 1:
            _count_one(0)
        else:
            with ThreadPoolExecutor(max_workers=len(slices)) as pool:
                list(pool.map(_count_one, range(len(slices))))

        row_bases = []
        tok_bases = []
        total_rows = 0
        total_tokens = 0
        for kc, tc in zip(kept_counts, tok_counts, strict=True):
            row_bases.append(total_rows)
            tok_bases.append(total_tokens)
            total_rows += kc
            total_tokens += tc

    if total_rows == 0:
        empty = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            empty["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(empty)

    large_off = 1 if total_tokens > _INT32_MAX else 0
    out_off_np = np.empty(total_rows + 1, dtype=np.int64 if large_off else np.int32)
    out_off_np[0] = 0
    out_val_ptr, out_val_arr = _alloc_foreign_array(lib, total_tokens, pa.int32(), 4)
    out_mask_ptr, out_mask_arr = _alloc_foreign_array(lib, total_tokens, pa.int8(), 1) if emit_mask else (0, None)
    out_off_ptr = out_off_np.ctypes.data

    def _copy_one(idx: int) -> None:
        s, e = slices[idx]
        lib.halo_copy_eos_range(
            in_off_ptr,
            in_val_ptr,
            s,
            e,
            c_cap,
            c_eos,
            has_eos,
            row_bases[idx],
            tok_bases[idx],
            out_off_ptr,
            large_off,
            out_val_ptr,
            out_mask_ptr,
        )

    if len(slices) == 1:
        _copy_one(0)
    else:
        with ThreadPoolExecutor(max_workers=len(slices)) as pool:
            list(pool.map(_copy_one, range(len(slices))))

    off_arr = pa.array(out_off_np)
    list_cls = pa.LargeListArray if large_off else pa.ListArray
    cols: dict[str, pa.Array] = {"input_ids": list_cls.from_arrays(off_arr, out_val_arr)}
    if out_mask_arr is not None:
        cols["attention_mask"] = list_cls.from_arrays(off_arr, out_mask_arr)
    return pa.table(cols)


def can_pack_arrow_table_fast(table: pa.Table, strategy: str) -> bool:
    """True when ``table`` can be packed by the C11 O(1) bitset/wrapped kernel."""
    if strategy not in ("bfd", "bfd_split", "wrapped"):
        return False
    if table.num_columns == 0 or not is_fast_c_ops_available():
        return False
    for col in table.columns:
        ftype = col.type
        if not (pa.types.is_list(ftype) or pa.types.is_large_list(ftype)):
            return False
        vtype = ftype.value_type
        if not (pa.types.is_integer(vtype) or pa.types.is_floating(vtype)):
            return False
        if col.null_count != 0:
            return False
    return True


def _overflow_code(strategy: str) -> int:
    if strategy in ("bfd", "truncate"):
        return 0
    if strategy in ("bfd_split", "split"):
        return 1
    if strategy == "wrapped":
        return 2
    raise ValueError(f"Unsupported packing strategy/overflow mode: {strategy!r}")


def pack_flat_tokens_bfd_arrow(
    in_offsets: np.ndarray,
    in_values_u32: np.ndarray,
    seq_length: int,
    *,
    strategy: str = "bfd",
    eos_id: int | None = None,
    batch_size: int = 1000,
    num_threads: int = 1,
) -> pa.Table | None:
    """Fused virtual-EOS + O(1) hierarchical-bitset BFD/wrapped pack directly from flat ``gigatoken`` buffers.

    Zero intermediate full-corpus EOS copy; returns ``pa.Table({"input_ids", "seq_lengths"})`` bit-exact to TRL
    ``_pack_bfd`` / Halo ``_pack_wrapped_with_document_lengths``, or ``None`` if the C11 helper is unavailable.
    """
    lib = load_fast_c_ops()
    if lib is None:
        return None
    in_offsets = np.ascontiguousarray(in_offsets, dtype=np.int64)
    in_values_u32 = np.ascontiguousarray(in_values_u32, dtype=np.uint32)
    num_rows = len(in_offsets) - 1
    mode = _overflow_code(strategy)
    seq_len_dtype = np.int32 if mode == 2 else np.int64
    seq_len_pa_type = pa.int32() if mode == 2 else pa.int64()

    if num_rows <= 0:
        return pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(pa.int32())),
                "seq_lengths": pa.array([], type=pa.list_(seq_len_pa_type)),
            }
        )

    val_ptrs = (ctypes.c_void_p * 1)(in_values_u32.ctypes.data)
    off_ptrs = (ctypes.c_void_p * 1)(in_offsets.ctypes.data)
    is_large = (ctypes.c_int32 * 1)(1)
    arr_offs = (ctypes.c_int64 * 1)(0)
    elem_bytes = (ctypes.c_int32 * 1)(4)

    ctx = lib.halo_pack_create(
        1,
        val_ptrs,
        off_ptrs,
        is_large,
        arr_offs,
        elem_bytes,
        num_rows,
        seq_length,
        mode,
        batch_size,
        int(eos_id) if eos_id is not None else 0,
        1 if eos_id is not None else 0,
    )
    if not ctx:
        return None
    try:
        n_batches = lib.halo_pack_num_batches(ctx)
        workers = max(1, min(num_threads, 16, int(n_batches)))
        ranges = [
            ((n_batches * t) // workers, (n_batches * (t + 1)) // workers)
            for t in range(workers)
            if (n_batches * t) // workers < (n_batches * (t + 1)) // workers
        ]

        if len(ranges) == 1:
            rc = lib.halo_pack_plan_range(ctx, ranges[0][0], ranges[0][1])
            if rc != 0:
                return None
        else:
            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                rcs = list(pool.map(lambda r: lib.halo_pack_plan_range(ctx, r[0], r[1]), ranges))
            if any(rc != 0 for rc in rcs):
                return None

        c_bins = ctypes.c_int64(0)
        c_elems = ctypes.c_int64(0)
        c_frags = ctypes.c_int64(0)
        if lib.halo_pack_finalize_plans(ctx, ctypes.byref(c_bins), ctypes.byref(c_elems), ctypes.byref(c_frags)) != 0:
            return None

        num_bins = c_bins.value
        total_elems = c_elems.value
        total_frags = c_frags.value
        if num_bins == 0:
            return pa.table(
                {
                    "input_ids": pa.array([], type=pa.list_(pa.int32())),
                    "seq_lengths": pa.array([], type=pa.list_(seq_len_pa_type)),
                }
            )

        large_out = 1 if total_elems > _INT32_MAX else 0
        out_col_off = np.empty(num_bins + 1, dtype=np.int64 if large_out else np.int32)
        out_sl_off = np.empty(num_bins + 1, dtype=np.int32)
        lib.halo_pack_write_offsets(ctx, out_col_off.ctypes.data, large_out, out_sl_off.ctypes.data)

        out_ids_ptr, out_ids_arr = _alloc_foreign_array(lib, total_elems, pa.int32(), 4)
        out_sl_vals = np.empty(total_frags, dtype=seq_len_dtype)
        out_col_ptrs = (ctypes.c_void_p * 1)(out_ids_ptr)
        sl_elem_bytes = 4 if mode == 2 else 8

        if len(ranges) == 1 or total_elems < 65536:
            lib.halo_pack_gather_range(ctx, 0, n_batches, out_col_ptrs, out_sl_vals.ctypes.data, sl_elem_bytes)
        else:
            gather_workers = max(1, min(num_threads, 16, int(n_batches)))
            g_ranges = [
                ((n_batches * t) // gather_workers, (n_batches * (t + 1)) // gather_workers)
                for t in range(gather_workers)
                if (n_batches * t) // gather_workers < (n_batches * (t + 1)) // gather_workers
            ]
            with ThreadPoolExecutor(max_workers=len(g_ranges)) as pool:
                list(
                    pool.map(
                        lambda r: lib.halo_pack_gather_range(
                            ctx, r[0], r[1], out_col_ptrs, out_sl_vals.ctypes.data, sl_elem_bytes
                        ),
                        g_ranges,
                    )
                )

        ids_cls = pa.LargeListArray if large_out else pa.ListArray
        ids_arr = ids_cls.from_arrays(pa.array(out_col_off), out_ids_arr)
        sl_arr = pa.ListArray.from_arrays(pa.array(out_sl_off), pa.array(out_sl_vals, type=seq_len_pa_type))
        return pa.table({"input_ids": ids_arr, "seq_lengths": sl_arr})
    finally:
        lib.halo_pack_free(ctx)


def pack_bfd_arrow(
    table: pa.Table,
    seq_length: int,
    *,
    on_seq_length_overflow: str = "truncate",
    batch_size: int = 1000,
    num_threads: int = 1,
) -> pa.Table:
    """Pack an Arrow Table with the C11 O(1) bitset/wrapped kernel, bit-exact to TRL ``_pack_bfd``."""
    lib = load_fast_c_ops()
    if lib is None:
        raise RuntimeError("fast_c_ops C11 helper is unavailable for pack_bfd_arrow.")

    mode = _overflow_code(on_seq_length_overflow)
    combined = table.combine_chunks()
    num_cols = combined.num_columns
    num_rows = combined.num_rows
    seq_len_dtype = np.int32 if mode == 2 else np.int64
    seq_len_pa_type = pa.int32() if mode == 2 else pa.int64()

    if num_rows == 0:
        cols = {name: pa.array([], type=combined.schema.field(name).type) for name in combined.column_names}
        cols["seq_lengths"] = pa.array([], type=pa.list_(seq_len_pa_type))
        return pa.table(cols)

    col_arrays = [combined.column(c).chunk(0) for c in range(num_cols)]
    # Verify non-null child values, matching per-row lengths across columns, and collect buffer pointers.
    if num_cols > 1:
        ref_lens = np.diff(col_arrays[0].offsets.to_numpy(zero_copy_only=False))
        for c in range(1, num_cols):
            other_lens = np.diff(col_arrays[c].offsets.to_numpy(zero_copy_only=False))
            if not np.array_equal(ref_lens, other_lens):
                raise ValueError(
                    f"All columns must have the same length per row to pack "
                    f"(column {combined.column_names[c]!r} differs from {combined.column_names[0]!r})."
                )
    keepalive: list[Any] = []
    val_ptrs = (ctypes.c_void_p * num_cols)()
    off_ptrs = (ctypes.c_void_p * num_cols)()
    is_large = (ctypes.c_int32 * num_cols)()
    arr_offs = (ctypes.c_int64 * num_cols)()
    elem_bytes = (ctypes.c_int32 * num_cols)()
    col_value_types: list[pa.DataType] = []
    col_np_dtypes: list[np.dtype] = []

    for c, arr in enumerate(col_arrays):
        if arr.null_count != 0 or arr.values.null_count != 0:
            raise ValueError(f"Column {combined.column_names[c]!r} contains nulls; cannot fast-pack.")
        vtype = arr.type.value_type
        col_value_types.append(vtype)
        np_dt = np.dtype(vtype.to_pandas_dtype())
        col_np_dtypes.append(np_dt)
        elem_bytes[c] = np_dt.itemsize
        large = 1 if pa.types.is_large_list(arr.type) else 0
        is_large[c] = large
        arr_offs[c] = arr.offset
        off_buf = arr.buffers()[1]
        val_buf = arr.values.buffers()[1]
        keepalive.extend((arr, off_buf, val_buf))
        off_ptrs[c] = off_buf.address
        val_ptrs[c] = val_buf.address + arr.values.offset * np_dt.itemsize

    ctx = lib.halo_pack_create(
        num_cols, val_ptrs, off_ptrs, is_large, arr_offs, elem_bytes, num_rows, seq_length, mode, batch_size, 0, 0
    )
    if not ctx:
        raise RuntimeError("halo_pack_create failed.")
    try:
        n_batches = lib.halo_pack_num_batches(ctx)
        workers = max(1, min(num_threads, 16, int(n_batches)))
        ranges = [
            ((n_batches * t) // workers, (n_batches * (t + 1)) // workers)
            for t in range(workers)
            if (n_batches * t) // workers < (n_batches * (t + 1)) // workers
        ]
        if len(ranges) == 1:
            if lib.halo_pack_plan_range(ctx, ranges[0][0], ranges[0][1]) != 0:
                raise RuntimeError("halo_pack_plan_range failed.")
        else:
            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                rcs = list(pool.map(lambda r: lib.halo_pack_plan_range(ctx, r[0], r[1]), ranges))
            if any(rc != 0 for rc in rcs):
                raise RuntimeError("halo_pack_plan_range failed.")

        c_bins = ctypes.c_int64(0)
        c_elems = ctypes.c_int64(0)
        c_frags = ctypes.c_int64(0)
        if lib.halo_pack_finalize_plans(ctx, ctypes.byref(c_bins), ctypes.byref(c_elems), ctypes.byref(c_frags)) != 0:
            raise RuntimeError("halo_pack_finalize_plans failed.")

        num_bins = c_bins.value
        total_elems = c_elems.value
        total_frags = c_frags.value
        if num_bins == 0:
            cols = {name: pa.array([], type=combined.schema.field(name).type) for name in combined.column_names}
            cols["seq_lengths"] = pa.array([], type=pa.list_(seq_len_pa_type))
            return pa.table(cols)

        large_out = 1 if (total_elems > _INT32_MAX or any(is_large[c] for c in range(num_cols))) else 0
        out_col_off = np.empty(num_bins + 1, dtype=np.int64 if large_out else np.int32)
        out_sl_off = np.empty(num_bins + 1, dtype=np.int32)
        lib.halo_pack_write_offsets(ctx, out_col_off.ctypes.data, large_out, out_sl_off.ctypes.data)

        out_val_arrays = [np.empty(total_elems, dtype=col_np_dtypes[c]) for c in range(num_cols)]
        out_col_ptrs = (ctypes.c_void_p * num_cols)(*(a.ctypes.data for a in out_val_arrays))
        out_sl_vals = np.empty(total_frags, dtype=seq_len_dtype)
        sl_elem_bytes = 4 if mode == 2 else 8

        if len(ranges) == 1 or total_elems < 65536:
            lib.halo_pack_gather_range(ctx, 0, n_batches, out_col_ptrs, out_sl_vals.ctypes.data, sl_elem_bytes)
        else:
            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                list(
                    pool.map(
                        lambda r: lib.halo_pack_gather_range(
                            ctx, r[0], r[1], out_col_ptrs, out_sl_vals.ctypes.data, sl_elem_bytes
                        ),
                        ranges,
                    )
                )

        off_pa = pa.array(out_col_off)
        out_cols: dict[str, pa.Array] = {}
        for c, name in enumerate(combined.column_names):
            cls = pa.LargeListArray if large_out else pa.ListArray
            out_cols[name] = cls.from_arrays(off_pa, pa.array(out_val_arrays[c], type=col_value_types[c]))
        out_cols["seq_lengths"] = pa.ListArray.from_arrays(
            pa.array(out_sl_off), pa.array(out_sl_vals, type=seq_len_pa_type)
        )
        return pa.table(out_cols)
    finally:
        lib.halo_pack_free(ctx)
        keepalive.clear()
