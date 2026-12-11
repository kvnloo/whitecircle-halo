"""Unified launch-local compiler and loader for Halo's header-free C11 data-pipeline library.

Compiles the C11 Parquet reader, parallel BPE tokenizer, and O(1) bitset sequence packer into a single
launch-local shared library in ``TMPDIR`` across parallel translation units (linked once via ``ld -shared``
on Linux), with full subprocess lifecycle reaping on timeout or cancellation.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import logging
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from halo.env import env_flag
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_NATIVE_DATA_ENV = "HALO_NATIVE_DATA_LIB"
_DATA_DIR = Path(__file__).resolve().parent

# Source units paired with whether to enable -O2 and AVX2 vector instructions.
_C11_UNITS: tuple[tuple[str, bool], ...] = (
    ("native_bpe_tables.c", False),
    ("native_bpe_json.c", False),
    ("native_bpe_merge.c", True),
    ("native_bpe_bytelevel.c", True),
    ("native_bpe_unicode.c", False),
    ("native_bpe_spiece.c", True),
    ("native_bpe_driver.c", False),
    ("native_parquet_reader.c", False),
    ("fast_c_ops.c", False),
)
_HEADERS: tuple[str, ...] = ("native_bpe_internal.h",)

# Unicode category codes matching HALO_UC_* in native_bpe_internal.h.
_UC_OTHER = 0
_UC_LL = 1
_UC_UU = 2
_UC_LM_LO = 3
_UC_MARK = 4
_UC_NUM = 5
_UC_WS = 6
_UC_FALLBACK = 7
_UC_NFC_MAYBE = 0x10

_lock = threading.Lock()
_proc_lock = threading.Lock()
_lib: ctypes.CDLL | None = None
_compile_attempted = False
_compile_error: str | None = None
_compile_seconds = 0.0
_compile_path: str | None = None
_active_procs: list[subprocess.Popen[str]] = []
_active_tmp_dir: Path | None = None
_atexit_registered = False
_unicode_inited = False


class ArrowStringChunkStruct(ctypes.Structure):
    """Matches ``HaloArrowStringChunk`` in ``native_bpe_internal.h``."""

    _fields_ = [
        ("data_ptr", ctypes.c_void_p),
        ("offsets_ptr", ctypes.c_void_p),
        ("null_bitmap_ptr", ctypes.c_void_p),
        ("array_offset", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
    ]


def native_data_lib_enabled() -> bool:
    """Whether Halo's unified C11 data-pipeline library is enabled."""
    return env_flag(_NATIVE_DATA_ENV, default=True)


def _terminate_proc_group(proc: subprocess.Popen[str]) -> None:
    """Kill a subprocess's entire process group before reaping it."""
    if proc.poll() is None:
        if hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=5)
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            with contextlib.suppress(OSError):
                pipe.close()


def _reap_active() -> None:
    """Terminate and reap any active compiler subprocesses and clean their temp directory."""
    global _active_tmp_dir
    with _proc_lock:
        procs = list(_active_procs)
        _active_procs.clear()
        tmp_dir = _active_tmp_dir
        _active_tmp_dir = None
    for proc in procs:
        _terminate_proc_group(proc)
    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cancel_native_data_compile() -> None:
    """Cancel any in-flight native data library compilation and clean temporary build artifacts."""
    _reap_active()


def _detect_cc() -> str | None:
    candidates = ("clang", "gcc", "cc") if platform.system() == "Darwin" else ("gcc", "cc", "clang")
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    return None


def _host_supports_avx2() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    if platform.system() == "Linux":
        try:
            text = Path("/proc/cpuinfo").read_text(errors="ignore")
            return " avx2" in text or "\tavx2" in text
        except OSError:
            return False
    return False


def _cache_dir() -> Path:
    directory = Path(tempfile.gettempdir()) / "halo_native_data_cache"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    except OSError:
        return Path(tempfile.gettempdir())


def _source_digest() -> str | None:
    h = hashlib.sha256()
    for name in (*_HEADERS, *(u for u, _ in _C11_UNITS)):
        path = _DATA_DIR / name
        if not path.is_file():
            return None
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
    h.update(platform.machine().encode("utf-8"))
    h.update(b"|avx2=" + (b"1" if _host_supports_avx2() else b"0"))
    return h.hexdigest()[:20]


def _build_unicode_tables() -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    """Build the 64 KB BMP table and compact supplementary-plane range table for Python's UCD version."""
    cache = _cache_dir()
    ucd_ver = unicodedata.unidata_version
    bmp_path = cache / f"halo_ucd_bmp_v2_{ucd_ver}.bin"
    supp_path = cache / f"halo_ucd_supp_v2_{ucd_ver}.npz"
    if bmp_path.is_file() and supp_path.is_file():
        try:
            bmp_raw = bmp_path.read_bytes()
            if len(bmp_raw) == 65536:
                npz = np.load(supp_path)
                return (
                    bmp_raw,
                    np.ascontiguousarray(npz["starts"], dtype=np.uint32),
                    np.ascontiguousarray(npz["ends"], dtype=np.uint32),
                    np.ascontiguousarray(npz["vals"], dtype=np.uint8),
                )
        except Exception:
            pass

    cat_fn = unicodedata.category
    comb_fn = unicodedata.combining
    norm_fn = unicodedata.normalize

    def _classify(cp: int, check_nfc: bool) -> int:
        if 0xD800 <= cp <= 0xDFFF:
            return _UC_FALLBACK
        ch = chr(cp)
        cat = cat_fn(ch)
        if cat == "Cn":
            return _UC_FALLBACK
        if cat == "Ll":
            val = _UC_LL
        elif cat in ("Lu", "Lt"):
            val = _UC_UU
        elif cat in ("Lm", "Lo"):
            val = _UC_LM_LO
        elif cat in ("Mn", "Mc", "Me"):
            val = _UC_MARK
        elif cat in ("Nd", "Nl", "No"):
            val = _UC_NUM
        elif cat in ("Zs", "Zl", "Zp") or cp in (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85):
            val = _UC_WS
        else:
            val = _UC_OTHER
        if check_nfc and (
            val == _UC_MARK
            or (0x1100 <= cp <= 0x11FF)
            or (0xAC00 <= cp <= 0xD7A3)
            or comb_fn(ch) != 0
            or (cp >= 0x80 and norm_fn("NFC", ch) != ch)
        ):
            val |= _UC_NFC_MAYBE
        return val

    bmp = bytearray(65536)
    for cp in range(65536):
        bmp[cp] = _classify(cp, True)

    # Compact RLE ranges over supplementary planes (0x10000..0x10FFFF): only ~870 non-OTHER ranges.
    # For Unicode 15.x/16.x, planes 4..13 (0x40000..0xDFFFF) are 100% unassigned (Cn -> _UC_FALLBACK)
    # and planes 15..16 (0xF0000..0x10FFFF) are Private Use (Co -> _UC_OTHER) except 0x*FFFE..0x*FFFF (Cn).
    starts_list: list[int] = []
    ends_list: list[int] = []
    vals_list: list[int] = []

    def _emit_range(lo: int, hi: int, val: int) -> None:
        if val == _UC_OTHER or lo >= hi:
            return
        if vals_list and vals_list[-1] == val and ends_list[-1] == lo:
            ends_list[-1] = hi
        else:
            starts_list.append(lo)
            ends_list.append(hi)
            vals_list.append(val)

    def _scan_span(lo: int, hi: int) -> None:
        run_start = lo
        prev_val = _classify(lo, True)
        for cp in range(lo + 1, hi):
            v = _classify(cp, True)
            if v != prev_val:
                _emit_range(run_start, cp, prev_val)
                run_start = cp
                prev_val = v
        _emit_range(run_start, hi, prev_val)

    if ucd_ver.startswith(("15.", "16.")):
        _scan_span(0x10000, 0x33480)
        _emit_range(0x33480, 0xE0000, _UC_FALLBACK)
        _scan_span(0xE0000, 0xE0200)
        _emit_range(0xE0200, 0xF0000, _UC_FALLBACK)
        _emit_range(0xFFFFE, 0x100000, _UC_FALLBACK)
        _emit_range(0x10FFFE, 0x110000, _UC_FALLBACK)
    else:
        _scan_span(0x10000, 0x110000)

    bmp_raw = bytes(bmp)
    starts_arr = np.asarray(starts_list, dtype=np.uint32)
    ends_arr = np.asarray(ends_list, dtype=np.uint32)
    vals_arr = np.asarray(vals_list, dtype=np.uint8)

    with contextlib.suppress(OSError):
        tmp_bmp = cache / f".ucd_bmp_{os.getpid()}_{uuid.uuid4().hex[:6]}.bin"
        tmp_bmp.write_bytes(bmp_raw)
        os.replace(tmp_bmp, bmp_path)
        tmp_supp = cache / f".ucd_supp_{os.getpid()}_{uuid.uuid4().hex[:6]}.npz"
        np.savez(tmp_supp, starts=starts_arr, ends=ends_arr, vals=vals_arr)
        os.replace(tmp_supp, supp_path)

    return bmp_raw, starts_arr, ends_arr, vals_arr


def _bind_all_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_vpp = ctypes.POINTER(ctypes.c_void_p)
    c_cp = ctypes.c_char_p
    c_sz = ctypes.c_size_t
    c_i32 = ctypes.c_int32
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u32 = ctypes.c_uint32
    c_u32p = ctypes.POINTER(ctypes.c_uint32)
    c_i64 = ctypes.c_int64
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_u64 = ctypes.c_uint64
    c_int = ctypes.c_int

    # --- Native BPE symbols ---
    lib.halo_bpe_init_unicode_tables.argtypes = [c_vp, c_u32p, c_u32p, c_vp, c_u32]
    lib.halo_bpe_init_unicode_tables.restype = None

    lib.halo_bpe_load_json.argtypes = [c_vp, c_sz, c_int]
    lib.halo_bpe_load_json.restype = c_vp

    lib.halo_bpe_load_file.argtypes = [c_cp, c_int]
    lib.halo_bpe_load_file.restype = c_vp

    lib.halo_bpe_free.argtypes = [c_vp]
    lib.halo_bpe_free.restype = None

    lib.halo_bpe_get_mode.argtypes = [c_vp]
    lib.halo_bpe_get_mode.restype = c_i32

    lib.halo_bpe_get_vocab_size.argtypes = [c_vp]
    lib.halo_bpe_get_vocab_size.restype = c_i32

    lib.halo_bpe_has_complex_added.argtypes = [c_vp]
    lib.halo_bpe_has_complex_added.restype = c_i32

    lib.halo_bpe_lookup_token.argtypes = [c_vp, c_vp, c_sz]
    lib.halo_bpe_lookup_token.restype = c_i32

    lib.halo_bpe_encode_one.argtypes = [c_vp, c_vp, c_sz, c_i32, c_i32p, c_i64]
    lib.halo_bpe_encode_one.restype = c_i64

    lib.halo_bpe_tokenize_arrow_chunked.argtypes = [
        c_vp,
        ctypes.POINTER(ArrowStringChunkStruct),
        c_i32,
        c_i64p,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
    ]
    lib.halo_bpe_tokenize_arrow_chunked.restype = c_vp

    lib.halo_bpe_chunked_info.argtypes = [c_vp, c_i64p, c_i64p, c_i64p]
    lib.halo_bpe_chunked_info.restype = c_i32

    lib.halo_bpe_chunked_get_chunk.argtypes = [c_vp, c_i64, c_i64p, c_i64p, c_vpp, c_vpp, c_vpp]
    lib.halo_bpe_chunked_get_chunk.restype = None

    lib.halo_bpe_chunked_free.argtypes = [c_vp]
    lib.halo_bpe_chunked_free.restype = None

    lib.halo_bpe_tokenize_and_pack_bfd.argtypes = [
        c_vp,
        ctypes.POINTER(ArrowStringChunkStruct),
        c_i32,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
        c_i64,
        c_i32,
    ]
    lib.halo_bpe_tokenize_and_pack_bfd.restype = c_vp

    lib.halo_bpe_fused_pack_info.argtypes = [c_vp, c_i64p, c_i64p, c_i64p, c_i64p]
    lib.halo_bpe_fused_pack_info.restype = c_i32

    lib.halo_bpe_fused_pack_get_batch.argtypes = [c_vp, c_i64, c_i64p, c_i64p, c_i64p, c_vpp, c_vpp, c_vpp, c_vpp]
    lib.halo_bpe_fused_pack_get_batch.restype = None

    lib.halo_bpe_fused_pack_free.argtypes = [c_vp]
    lib.halo_bpe_fused_pack_free.restype = None

    # --- Native Parquet Reader symbols ---
    lib.halo_np_open_plan.argtypes = [c_cp, c_cp]
    lib.halo_np_open_plan.restype = c_vp
    lib.halo_np_num_dict_tasks.argtypes = [c_vp]
    lib.halo_np_num_dict_tasks.restype = c_i64
    lib.halo_np_num_page_tasks.argtypes = [c_vp]
    lib.halo_np_num_page_tasks.restype = c_i64
    lib.halo_np_run_dict_range.argtypes = [c_vp, c_i64, c_i64]
    lib.halo_np_run_dict_range.restype = c_i32
    lib.halo_np_run_page_range.argtypes = [c_vp, c_i64, c_i64]
    lib.halo_np_run_page_range.restype = c_i32
    lib.halo_np_alloc_output.argtypes = [c_vp]
    lib.halo_np_alloc_output.restype = c_i32
    lib.halo_np_run_fill_range.argtypes = [c_vp, c_i64, c_i64]
    lib.halo_np_run_fill_range.restype = None
    lib.halo_np_finalize.argtypes = [c_vp]
    lib.halo_np_finalize.restype = None
    lib.halo_np_free.argtypes = [c_vp]
    lib.halo_np_free.restype = None
    lib.halo_np_status.argtypes = [c_vp]
    lib.halo_np_status.restype = c_i32
    lib.halo_np_error.argtypes = [c_vp]
    lib.halo_np_error.restype = c_cp
    lib.halo_np_num_rows.argtypes = [c_vp]
    lib.halo_np_num_rows.restype = c_i64
    lib.halo_np_num_columns.argtypes = [c_vp]
    lib.halo_np_num_columns.restype = c_i64
    lib.halo_np_column_name.argtypes = [c_vp, c_i64]
    lib.halo_np_column_name.restype = c_cp
    lib.halo_np_column_utf8.argtypes = [c_vp, c_i64]
    lib.halo_np_column_utf8.restype = c_i32
    lib.halo_np_column_has_validity.argtypes = [c_vp, c_i64]
    lib.halo_np_column_has_validity.restype = c_i32
    lib.halo_np_column_large_offsets.argtypes = [c_vp, c_i64]
    lib.halo_np_column_large_offsets.restype = c_i32
    lib.halo_np_column_null_count.argtypes = [c_vp, c_i64]
    lib.halo_np_column_null_count.restype = c_i64
    lib.halo_np_column_values_ptr.argtypes = [c_vp, c_i64]
    lib.halo_np_column_values_ptr.restype = c_u64
    lib.halo_np_column_offsets_ptr.argtypes = [c_vp, c_i64]
    lib.halo_np_column_offsets_ptr.restype = c_u64
    lib.halo_np_column_validity_ptr.argtypes = [c_vp, c_i64]
    lib.halo_np_column_validity_ptr.restype = c_u64
    lib.halo_np_column_values_size.argtypes = [c_vp, c_i64]
    lib.halo_np_column_values_size.restype = c_i64
    lib.halo_np_column_offsets_size.argtypes = [c_vp, c_i64]
    lib.halo_np_column_offsets_size.restype = c_i64
    lib.halo_np_column_validity_size.argtypes = [c_vp, c_i64]
    lib.halo_np_column_validity_size.restype = c_i64

    # --- Fast C Ops symbols ---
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


def _ensure_unicode_initialized(lib: ctypes.CDLL) -> None:
    global _unicode_inited
    if _unicode_inited:
        return
    bmp_raw, starts_arr, ends_arr, vals_arr = _build_unicode_tables()
    bmp_np = np.frombuffer(bmp_raw, dtype=np.uint8)
    lib.halo_bpe_init_unicode_tables(
        bmp_np.ctypes.data,
        starts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(starts_arr) else None,
        ends_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(ends_arr) else None,
        vals_arr.ctypes.data if len(vals_arr) else None,
        len(starts_arr),
    )
    _unicode_inited = True


def _compile_unified_so(cc: str, cache: Path, digest: str, so_path: Path) -> str | None:
    global _active_tmp_dir, _atexit_registered
    build_dir = cache / f".build_{digest}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    build_dir.mkdir(parents=True, exist_ok=True)
    with _proc_lock:
        _active_tmp_dir = build_dir
        if not _atexit_registered:
            atexit.register(_reap_active)
            _atexit_registered = True

    use_avx2 = _host_supports_avx2()
    is_linux = platform.system() == "Linux"
    objs: list[Path] = []
    specs: list[tuple[Path, Path, list[str]]] = []
    for fname, is_hot in _C11_UNITS:
        src = _DATA_DIR / fname
        obj = build_dir / f"{Path(fname).stem}.o"
        objs.append(obj)
        flags = ["-O3" if is_hot else "-O1", "-pipe", "-std=c11", "-fPIC", "-I", str(_DATA_DIR)]
        if is_hot and use_avx2:
            flags.append("-mavx2")
        specs.append((src, obj, flags))

    def _run_tool(cmd: list[str], label: str) -> tuple[int, str]:
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
            )
            with _proc_lock:
                _active_procs.append(proc)
            _, stderr = proc.communicate(timeout=30)
            return int(proc.returncode or 0), (stderr or "").strip()
        except subprocess.TimeoutExpired:
            if proc is not None:
                _terminate_proc_group(proc)
            return -1, f"{label}: subprocess timed out"
        except OSError as exc:
            return -1, f"{label}: {exc}"
        finally:
            if proc is not None:
                with _proc_lock:
                    if proc in _active_procs:
                        _active_procs.remove(proc)

    def _compile_tu(spec: tuple[Path, Path, list[str]]) -> str | None:
        src, obj, flags = spec
        rc, stderr = _run_tool([cc, *flags, "-c", str(src), "-o", str(obj)], src.name)
        if rc != 0:
            return f"{src.name}: {stderr or f'rc={rc}'}"
        return None

    try:
        workers = max(1, min(len(specs), available_cpu_count()))
        if workers == 1:
            errs = [_compile_tu(s) for s in specs]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                errs = list(pool.map(_compile_tu, specs))
        failed = [e for e in errs if e is not None]
        if failed:
            return "; ".join(failed)

        tmp_so = build_dir / f"halo_native_data_{digest}.so"
        ld_bin = shutil.which("ld") if is_linux else None
        linked = False
        if ld_bin:
            rc, _ = _run_tool([ld_bin, "-shared", "-o", str(tmp_so), *(str(o) for o in objs)], "ld")
            linked = rc == 0 and tmp_so.is_file()
        if not linked:
            link_cmd = [cc, "-shared", "-o", str(tmp_so), *(str(o) for o in objs)]
            if is_linux:
                link_cmd.append("-pthread")
            rc, stderr = _run_tool(link_cmd, "link")
            if rc != 0 or not tmp_so.is_file():
                return stderr or f"link rc={rc}"

        os.replace(tmp_so, so_path)
        return None
    finally:
        with _proc_lock:
            if _active_tmp_dir == build_dir:
                _active_tmp_dir = None
        shutil.rmtree(build_dir, ignore_errors=True)


def load_native_data_lib(*, init_unicode: bool = False) -> ctypes.CDLL | None:
    """Compile (once per launch-local ``TMPDIR``) and load Halo's unified C11 data-pipeline library."""
    global _lib, _compile_attempted, _compile_error, _compile_seconds, _compile_path, _unicode_inited
    if not native_data_lib_enabled():
        return None
    if _lib is not None:
        if init_unicode and not _unicode_inited:
            with _lock:
                _ensure_unicode_initialized(_lib)
        return _lib

    with _lock:
        if _lib is not None:
            if init_unicode and not _unicode_inited:
                _ensure_unicode_initialized(_lib)
            return _lib
        if _compile_attempted:
            return None
        _compile_attempted = True

        t0 = time.perf_counter()
        cc = _detect_cc()
        digest = _source_digest()
        if cc is None or digest is None:
            _compile_error = "no C11 compiler or source files missing"
            return None

        cache = _cache_dir()
        so_path = cache / f"halo_native_data_{digest}.so"
        ucd_future = None
        ucd_pool: ThreadPoolExecutor | None = None
        if not _unicode_inited and not so_path.is_file():
            # Overlap Python UCD table construction (~12 ms) with gcc subprocesses so both
            # tokenization and data-processing pay 0 ms for UCD table init.
            ucd_pool = ThreadPoolExecutor(max_workers=1)
            ucd_future = ucd_pool.submit(_build_unicode_tables)
        try:
            if not so_path.is_file():
                err = _compile_unified_so(cc, cache, digest, so_path)
                if err is not None:
                    _compile_error = err
                    logger.debug("Unified C11 native data library compile failed: %s", err)
                    return None

            loaded = _bind_all_symbols(ctypes.CDLL(str(so_path)))
            if not _unicode_inited:
                if ucd_future is not None:
                    bmp_raw, starts_arr, ends_arr, vals_arr = ucd_future.result()
                    bmp_np = np.frombuffer(bmp_raw, dtype=np.uint8)
                    loaded.halo_bpe_init_unicode_tables(
                        bmp_np.ctypes.data,
                        starts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(starts_arr) else None,
                        ends_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(ends_arr) else None,
                        vals_arr.ctypes.data if len(vals_arr) else None,
                        len(starts_arr),
                    )
                    _unicode_inited = True
                elif init_unicode:
                    _ensure_unicode_initialized(loaded)
            _lib = loaded
            _compile_seconds = time.perf_counter() - t0
            _compile_path = str(so_path)
            return _lib
        except OSError as exc:
            _compile_error = f"dlopen failed: {exc}"
            logger.debug("Unified C11 native data library dlopen failed: %s", exc)
            return None
        finally:
            if ucd_pool is not None:
                ucd_pool.shutdown(wait=True)


def is_native_data_lib_loaded() -> bool:
    """True if the unified C11 library is already loaded in this process."""
    return _lib is not None


def native_data_lib_info() -> dict[str, Any]:
    """Build diagnostics for the unified C11 data-pipeline library."""
    lib = load_native_data_lib(init_unicode=True)
    return {
        "available": lib is not None,
        "avx2": _host_supports_avx2(),
        "compile_seconds": _compile_seconds,
        "cache_path": _compile_path,
        "error": _compile_error,
    }
