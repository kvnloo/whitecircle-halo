"""Clean-room C++20/SIMD BPE tokenization and O(1) hierarchical-bitset BFD packing engine."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import tokenizers
from huggingface_hub import try_to_load_from_cache

from halo.env import HALO_DATA_ROOT, env_flag
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_NATIVE_ENGINE_ENV = "HALO_NATIVE_TEXT_ENGINE"
_CPP_SOURCE_PATH = Path(__file__).with_suffix(".cpp")

# Low 4 bits match UniCat enum in native_cpu_engine.cpp; bit 4 flags NFC-mutable codepoints.
_UC_OTHER = 0
_UC_LL = 1
_UC_UU = 2
_UC_LM_LO = 3
_UC_MARK = 4
_UC_NUM = 5
_UC_WS = 6
_UC_FALLBACK = 7
_UC_NFC_MAYBE = 0x10
_MODE_NAMES: dict[int, str] = {
    0: "unsupported",
    1: "bytelevel_o200k",
    2: "bytelevel_tekken",
    3: "bytelevel_qwen2",
    4: "bytelevel_cl100k",
    5: "bytelevel_gpt2",
    6: "spiece_full",
    7: "spiece_ascii",
}

_PARITY_PROBES: tuple[str, ...] = (
    'Hello, world! It\'s 12345 — "quoted" text\n\n  indented   spaces  \t\r\n',
    "aAb Aab AaB aNb !A !!a 's 'RE 've 'LL 'd 'M 't foo///\nbar",
    "0 12 123 1234 1234567890 a123b a!@#b > </ tag <tag> [bracket]",
    "cafe\u0301 na\u00efve \u201csmart quotes\u201d \u65e5\u672c\u8a9e \U0001f680 and plain ASCII tail",
    "leading\n\n\n  \n  trailing   ",
    "a\u2581b literal spiece space",
)

# Lowercase mutable module state (compiled library, compiler metadata, and verified tokenizer engine cache).
_compile_lock = threading.Lock()
_compile_attempted = False
_native_lib: ctypes.CDLL | None = None
_compiler_info: dict[str, Any] = {}
_engine_cache_lock = threading.Lock()
_engine_cache: dict[tuple[Any, ...], NativeTokenizerEngine] = {}
_attached_engines: weakref.WeakKeyDictionary[Any, tuple[tuple[Any, ...], NativeTokenizerEngine]] = (
    weakref.WeakKeyDictionary()
)


def native_text_engine_enabled() -> bool:
    """Whether the native C++20/SIMD tokenization and sequence-packing engine is enabled."""
    return env_flag(_NATIVE_ENGINE_ENV, default=True)


def _resolve_cache_dir() -> Path:
    for directory in (
        Path(HALO_DATA_ROOT) / "native_cpu_cache",
        Path(tempfile.gettempdir()) / "halo_native_cpu_cache",
    ):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            return directory
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def _build_bmp_unicode_table(cache_dir: Path) -> bytes:
    """Build or read the 64 KB BMP Unicode general-category + NFC-quick-check table for Python's UCD version."""
    table_path = cache_dir / f"bmp_ucd_{unicodedata.unidata_version}.bin"
    if table_path.is_file():
        raw = table_path.read_bytes()
        if len(raw) == 65536:
            return raw

    cat_fn = unicodedata.category
    comb_fn = unicodedata.combining
    norm_fn = unicodedata.normalize
    table = bytearray(65536)

    for cp in range(65536):
        if 0xD800 <= cp <= 0xDFFF:
            table[cp] = _UC_FALLBACK
            continue
        ch = chr(cp)
        cat = cat_fn(ch)
        if cat == "Cn":
            table[cp] = _UC_FALLBACK
            continue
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

        if (
            val == _UC_MARK
            or (0x1100 <= cp <= 0x11FF)
            or (0xAC00 <= cp <= 0xD7A3)
            or comb_fn(ch) != 0
            or (cp >= 0x80 and norm_fn("NFC", ch) != ch)
        ):
            val |= _UC_NFC_MAYBE
        table[cp] = val

    raw = bytes(table)
    tmp = cache_dir / f"bmp_ucd_{unicodedata.unidata_version}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, table_path)
    except OSError:
        tmp.unlink(missing_ok=True)
    return raw


class _ArrowStringChunk(ctypes.Structure):
    """C ABI layout matching ``halo_native::ArrowStringChunk`` for zero-copy multi-chunk tokenization."""

    _fields_ = [
        ("data_ptr", ctypes.c_void_p),
        ("offsets_ptr", ctypes.c_void_p),
        ("null_bitmap_ptr", ctypes.c_void_p),
        ("array_offset", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
    ]


class _NativeResultOwner:
    """Keeps a C++ result allocation alive until every zero-copy PyArrow buffer referencing it is released."""

    __slots__ = ("_ptr", "_free_fn")

    def __init__(self, ptr: int, free_fn: Any) -> None:
        self._ptr = ptr
        self._free_fn = free_fn

    def __del__(self, _c_void_p: Any = ctypes.c_void_p, _suppress: Any = contextlib.suppress) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            with _suppress(Exception):
                self._free_fn(_c_void_p(ptr))


@dataclass(frozen=True)
class EngineBuildInfo:
    """Metadata describing the compiled C++20 native engine."""

    available: bool
    compiler: str | None
    simd_isa: str
    openmp_compiler_supported: bool
    compile_seconds: float
    cache_path: str | None
    error: str | None = None


def _detect_compiler() -> str | None:
    """Find a C++20 compiler on PATH (g++ preferred on Linux, clang++ on macOS)."""
    candidates = ("clang++", "g++", "c++") if platform.system() == "Darwin" else ("g++", "clang++", "c++")
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


def _probe_openmp_support(compiler: str) -> bool:
    """Check whether ``compiler`` supports ``-fopenmp`` on this host."""
    try:
        proc = subprocess.run(
            [compiler, "-x", "c++", "-fopenmp", "-fsyntax-only", "-"],
            input="#include <omp.h>\nint main(){return omp_get_max_threads();}\n",
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _configure_ctypes_signatures(lib: ctypes.CDLL) -> None:
    """Bind exact C ABI argtypes/restypes once at load time."""
    c_vp = ctypes.c_void_p
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.halo_init_unicode_table.argtypes = [c_vp]
    lib.halo_init_unicode_table.restype = None

    lib.halo_native_simd_isa.argtypes = []
    lib.halo_native_simd_isa.restype = ctypes.c_char_p

    lib.halo_native_has_openmp.argtypes = []
    lib.halo_native_has_openmp.restype = ctypes.c_int

    lib.halo_bpe_load_json_mt.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.halo_bpe_load_json_mt.restype = c_vp

    lib.halo_bpe_load_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.halo_bpe_load_json.restype = c_vp

    lib.halo_bpe_free.argtypes = [c_vp]
    lib.halo_bpe_free.restype = None

    lib.halo_bpe_tokenize_arrow_chunks.argtypes = [
        c_vp,
        ctypes.POINTER(_ArrowStringChunk),
        ctypes.c_int32,
        c_vp,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.halo_bpe_tokenize_arrow_chunks.restype = c_vp

    lib.halo_bpe_tokenize_arrow.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        ctypes.c_int64,
        c_vp,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.halo_bpe_tokenize_arrow.restype = c_vp

    lib.halo_tok_result_info.argtypes = [
        c_vp,
        ctypes.POINTER(c_i32_p),
        c_i64_p,
        ctypes.POINTER(c_i64_p),
        ctypes.POINTER(c_i32_p),
        c_i64_p,
        c_i64_p,
    ]
    lib.halo_tok_result_info.restype = None

    lib.halo_tok_result_copy_fallbacks.argtypes = [c_vp, c_u64_p, c_u32_p]
    lib.halo_tok_result_copy_fallbacks.restype = None

    lib.halo_tok_result_copy_fallbacks_ex.argtypes = [c_vp, c_i32_p, c_u64_p, c_u32_p]
    lib.halo_tok_result_copy_fallbacks_ex.restype = None

    lib.halo_tok_result_splice_fallbacks.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
    ]
    lib.halo_tok_result_splice_fallbacks.restype = None

    lib.halo_tok_result_build_mask.argtypes = [c_vp, ctypes.c_int]
    lib.halo_tok_result_build_mask.restype = c_u8_p

    lib.halo_tok_result_free.argtypes = [c_vp]
    lib.halo_tok_result_free.restype = None

    lib.halo_pack_bfd_arrow.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(c_vp),
        ctypes.POINTER(c_vp),
        ctypes.POINTER(ctypes.c_int),
        c_i64_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int,
    ]
    lib.halo_pack_bfd_arrow.restype = c_vp

    lib.halo_pack_result_info.argtypes = [
        c_vp,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.POINTER(c_i64_p),
        ctypes.POINTER(c_i32_p),
        ctypes.POINTER(c_i32_p),
        ctypes.POINTER(c_i64_p),
        ctypes.POINTER(c_i32_p),
    ]
    lib.halo_pack_result_info.restype = None

    lib.halo_pack_result_col_data.argtypes = [c_vp, ctypes.c_int, c_i64_p]
    lib.halo_pack_result_col_data.restype = c_u8_p

    lib.halo_pack_result_free.argtypes = [c_vp]
    lib.halo_pack_result_free.restype = None


_ENGINE_TU_SPECS: tuple[tuple[int, str], ...] = (
    (1, "-O1"),
    (2, "-O2"),
    (3, "-O2"),
    (4, "-O2"),
    (5, "-O2"),
    (6, "-O2"),
    (7, "-O1"),
)


def _compile_native_parallel(
    compiler: str,
    arch_flags: list[str],
    cache_dir: Path,
    digest_src: str,
    ext: str,
    so_path: Path,
    bmp_out: list[bytes],
) -> str | None:
    """Compile the 7 balanced translation units concurrently with ``Popen`` and link once."""
    build_tag = f"{digest_src}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    obj_paths: list[Path] = []
    procs: list[tuple[int, Path, subprocess.Popen[str]]] = []
    tmp_so = cache_dir / f"halo_native_cpu_{build_tag}{ext}"
    try:
        base = ["-pipe", "-std=c++20", "-c", "-fPIC", "-pthread", "-fno-exceptions", "-fno-rtti", *arch_flags]
        for tu_id, opt_flag in _ENGINE_TU_SPECS:
            obj = cache_dir / f"halo_native_tu{tu_id}_{build_tag}.o"
            obj_paths.append(obj)
            cmd = [compiler, opt_flag, *base, f"-DHALO_TU={tu_id}", str(_CPP_SOURCE_PATH), "-o", str(obj)]
            procs.append(
                (tu_id, obj, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            )

        # Overlap 64 KB BMP Unicode table build with the concurrent C++ compiler subprocesses.
        if not bmp_out:
            bmp_out.append(_build_bmp_unicode_table(cache_dir))

        first_err: str | None = None
        for _, obj, proc in procs:
            _, stderr = proc.communicate(timeout=45)
            if (proc.returncode != 0 or not obj.is_file()) and first_err is None:
                first_err = (stderr or "compiler failed").strip()[:500]
        if first_err is not None:
            return first_err

        link_cmd = [compiler, "-shared", "-pthread", *(str(p) for p in obj_paths), "-o", str(tmp_so)]
        link_proc = subprocess.run(link_cmd, capture_output=True, text=True, timeout=30, check=False)
        if link_proc.returncode != 0 or not tmp_so.is_file():
            return (link_proc.stderr or link_proc.stdout or "linker failed").strip()[:500]
        os.replace(tmp_so, so_path)
        return None
    except Exception as exc:
        for _, _, proc in procs:
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5)
        return str(exc)
    finally:
        for obj in obj_paths:
            obj.unlink(missing_ok=True)
        tmp_so.unlink(missing_ok=True)


def _load_or_compile_native_lib() -> ctypes.CDLL | None:
    """Compile and cache the C++20 shared library by source hash in a neutral cache dir; returns None on failure."""
    global _compile_attempted, _native_lib
    if not native_text_engine_enabled():
        return None
    if _compile_attempted:
        return _native_lib
    with _compile_lock:
        if _compile_attempted:
            return _native_lib
        _compile_attempted = True

        compiler = _detect_compiler()
        if compiler is None or not _CPP_SOURCE_PATH.is_file():
            _compiler_info.update(
                {
                    "available": False,
                    "compiler": compiler,
                    "simd_isa": "none",
                    "openmp_compiler_supported": False,
                    "compile_seconds": 0.0,
                    "cache_path": None,
                    "error": "No C++20 compiler or source file found",
                }
            )
            return None

        source_bytes = _CPP_SOURCE_PATH.read_bytes()
        arch = platform.machine().lower()
        sys_name = platform.system().lower()
        cache_dir = _resolve_cache_dir()

        # Key cache by compiler binary stat + arch + source SHA without spawning a version subprocess on warm loads.
        try:
            real_compiler = os.path.realpath(compiler)
            st = os.stat(real_compiler)
            compiler_sig = f"{real_compiler}:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            compiler_sig = compiler

        arch_flag = "-mcpu=native" if (sys_name == "darwin" and "arm" in arch) else "-march=native"
        arch_flag_sets: tuple[list[str], ...] = (
            ([arch_flag], ["-mavx2", "-mbmi2"], []) if arch in ("x86_64", "amd64") else ([arch_flag], [])
        )

        digest_src = hashlib.sha256(
            source_bytes + f"|v2|{compiler_sig}|{sys_name}|{arch}|{arch_flag}".encode()
        ).hexdigest()[:20]
        ext = ".dylib" if sys_name == "darwin" else ".so"
        so_path = cache_dir / f"halo_native_cpu_{digest_src}{ext}"

        compile_s = 0.0
        last_err = None
        bmp_out: list[bytes] = []
        if not so_path.is_file():
            t0 = time.perf_counter()
            compiled = False
            for arch_flags in arch_flag_sets:
                err = _compile_native_parallel(compiler, arch_flags, cache_dir, digest_src, ext, so_path, bmp_out)
                if err is None and so_path.is_file():
                    compiled = True
                    break
                last_err = err
            compile_s = time.perf_counter() - t0
            if not compiled:
                logger.warning("Native C++20 engine compilation failed; using Python/Rust fallback (%s)", last_err)
                _compiler_info.update(
                    {
                        "available": False,
                        "compiler": compiler,
                        "simd_isa": "none",
                        "openmp_compiler_supported": False,
                        "compile_seconds": compile_s,
                        "cache_path": None,
                        "error": last_err,
                    }
                )
                return None

        try:
            lib = ctypes.CDLL(str(so_path))
            _configure_ctypes_signatures(lib)
            bmp_table = bmp_out[0] if bmp_out else _build_bmp_unicode_table(cache_dir)
            bmp_buf = ctypes.create_string_buffer(bmp_table, len(bmp_table))
            lib.halo_init_unicode_table(ctypes.cast(bmp_buf, ctypes.c_void_p))
            simd_isa = lib.halo_native_simd_isa().decode("ascii")
            _native_lib = lib
            _compiler_info.update(
                {
                    "available": True,
                    "compiler": compiler,
                    "simd_isa": simd_isa,
                    "openmp_compiler_supported": None,
                    "compile_seconds": compile_s,
                    "cache_path": str(so_path),
                    "error": None,
                }
            )
            return lib
        except Exception as exc:
            logger.warning("Failed to load compiled native C++20 library; using fallback (%s)", exc)
            _compiler_info.update(
                {
                    "available": False,
                    "compiler": compiler,
                    "simd_isa": "none",
                    "openmp_compiler_supported": False,
                    "compile_seconds": compile_s,
                    "cache_path": str(so_path),
                    "error": str(exc),
                }
            )
            return None


def is_native_engine_available() -> bool:
    """Whether the C++20/SIMD native engine compiled and loaded cleanly."""
    return _load_or_compile_native_lib() is not None


def get_engine_build_info() -> EngineBuildInfo:
    """Compile if needed and return build/ISA/compiler metadata for the native engine."""
    _load_or_compile_native_lib()
    omp_ok = _compiler_info.get("openmp_compiler_supported")
    if omp_ok is None:
        compiler = _compiler_info.get("compiler")
        omp_ok = _probe_openmp_support(compiler) if compiler else False
        _compiler_info["openmp_compiler_supported"] = omp_ok
    return EngineBuildInfo(
        available=bool(_compiler_info.get("available", False)),
        compiler=_compiler_info.get("compiler"),
        simd_isa=str(_compiler_info.get("simd_isa", "none")),
        openmp_compiler_supported=bool(omp_ok),
        compile_seconds=float(_compiler_info.get("compile_seconds", 0.0)),
        cache_path=_compiler_info.get("cache_path"),
        error=_compiler_info.get("error"),
    )


def _extract_arrow_string_buffers(arr: pa.Array) -> tuple[int, int, int, int, int, int, bytes]:
    """Return ``(data_ptr, offsets_ptr, null_bitmap_ptr, array_offset, length, is_large, raw_data_view)`` for a
    single-chunk ``pa.StringArray`` or ``pa.LargeStringArray``."""
    is_large = 1 if pa.types.is_large_string(arr.type) else 0
    if not (pa.types.is_string(arr.type) or is_large):
        raise TypeError(f"Expected string or large_string Arrow array, got {arr.type}")
    null_buf, off_buf, data_buf = arr.buffers()
    null_ptr = null_buf.address if null_buf is not None else 0
    off_ptr = off_buf.address if off_buf is not None else 0
    data_ptr = data_buf.address if data_buf is not None else 0
    return data_ptr, off_ptr, null_ptr, arr.offset, len(arr), is_large, data_buf


def _wrap_tokenize_result(
    lib: ctypes.CDLL,
    res_ptr: int,
    *,
    emit_mask: bool,
    num_threads: int = 1,
) -> pa.Table:
    """Wrap a C++ ``TokenizeResult*`` zero-copy into an Arrow table via ``pa.foreign_buffer``."""
    tok_p = ctypes.POINTER(ctypes.c_int32)()
    num_toks = ctypes.c_int64(0)
    off64_p = ctypes.POINTER(ctypes.c_int64)()
    off32_p = ctypes.POINTER(ctypes.c_int32)()
    num_rows = ctypes.c_int64(0)
    num_fb = ctypes.c_int64(0)

    lib.halo_tok_result_info(
        ctypes.c_void_p(res_ptr),
        ctypes.byref(tok_p),
        ctypes.byref(num_toks),
        ctypes.byref(off64_p),
        ctypes.byref(off32_p),
        ctypes.byref(num_rows),
        ctypes.byref(num_fb),
    )

    n_tok = int(num_toks.value)
    n_row = int(num_rows.value)
    if n_row == 0:
        lib.halo_tok_result_free(ctypes.c_void_p(res_ptr))
        cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(cols)

    owner = _NativeResultOwner(res_ptr, lib.halo_tok_result_free)
    tok_addr = ctypes.cast(tok_p, ctypes.c_void_p).value or 0
    val_buf = pa.foreign_buffer(tok_addr, n_tok * 4, base=owner) if n_tok > 0 else pa.py_buffer(b"")
    id_vals = pa.Array.from_buffers(pa.int32(), n_tok, [None, val_buf])

    off32_addr = ctypes.cast(off32_p, ctypes.c_void_p).value
    if off32_addr:
        off_buf = pa.foreign_buffer(off32_addr, (n_row + 1) * 4, base=owner)
        off_arr = pa.Array.from_buffers(pa.int32(), n_row + 1, [None, off_buf])
        ids_col = pa.ListArray.from_arrays(off_arr, id_vals)
    else:
        off64_addr = ctypes.cast(off64_p, ctypes.c_void_p).value or 0
        off_buf = pa.foreign_buffer(off64_addr, (n_row + 1) * 8, base=owner)
        off_arr = pa.Array.from_buffers(pa.int64(), n_row + 1, [None, off_buf])
        ids_col = pa.LargeListArray.from_arrays(off_arr, id_vals)

    arrays: list[pa.Array] = [ids_col]
    names = ["input_ids"]
    if emit_mask:
        mask_buf = None
        if n_tok > 0:
            mask_p = lib.halo_tok_result_build_mask(ctypes.c_void_p(res_ptr), ctypes.c_int(max(1, num_threads)))
            mask_addr = ctypes.cast(mask_p, ctypes.c_void_p).value or 0
            if mask_addr:
                mask_buf = pa.foreign_buffer(mask_addr, n_tok, base=owner)
        if mask_buf is None:
            mask_buf = pa.py_buffer(np.ones(n_tok, dtype=np.int8)) if n_tok > 0 else pa.py_buffer(b"")
        mask_vals = pa.Array.from_buffers(pa.int8(), n_tok, [None, mask_buf])
        mask_col = (
            pa.ListArray.from_arrays(off_arr, mask_vals)
            if off32_addr
            else pa.LargeListArray.from_arrays(off_arr, mask_vals)
        )
        arrays.append(mask_col)
        names.append("attention_mask")
    return pa.Table.from_arrays(arrays, names=names)


def _rust_fallback_tokenize_arrow(
    backend: tokenizers.Tokenizer,
    arr: pa.Array,
    *,
    max_length: int | None,
    eos_token_id: int | None,
    truncate: bool,
    emit_mask: bool,
    split_special_tokens: bool,
    indices: np.ndarray | None,
) -> pa.Table:
    """Exact Rust ``tokenizers`` fallback preserving identical output schema, truncation, EOS, and empty-row drop."""
    raw_texts = arr.take(indices).to_pylist() if indices is not None else arr.to_pylist()
    valid = [t for t in raw_texts if isinstance(t, str) and t]
    if not valid:
        cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(cols)

    saved_padding = backend.padding
    saved_truncation = backend.truncation
    saved_encode_special = backend.encode_special_tokens
    try:
        backend.no_padding()
        backend.no_truncation()
        if backend.encode_special_tokens != split_special_tokens:
            backend.encode_special_tokens = split_special_tokens
        encs = backend.encode_batch_fast(valid, add_special_tokens=False)
    finally:
        if saved_padding is not None:
            backend.enable_padding(**saved_padding)
        if saved_truncation is not None:
            backend.enable_truncation(**saved_truncation)
        if backend.encode_special_tokens != saved_encode_special:
            backend.encode_special_tokens = saved_encode_special

    add_eos = eos_token_id is not None
    cap = (max_length - 1 if add_eos else max_length) if (truncate and max_length is not None) else None

    chunks: list[np.ndarray] = []
    offsets = [0]
    total = 0
    for enc in encs:
        ids = enc.ids
        if cap is not None and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids = [*ids, eos_token_id]
        if not ids:
            continue
        chunks.append(np.asarray(ids, dtype=np.int32))
        total += len(ids)
        offsets.append(total)

    if total == 0:
        cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(cols)

    flat = np.concatenate(chunks)
    off_dtype = np.int32 if total <= (1 << 31) - 1 else np.int64
    off_arr = pa.array(np.asarray(offsets, dtype=off_dtype))
    id_vals = pa.Array.from_buffers(pa.int32(), total, [None, pa.py_buffer(flat)])
    list_cls = pa.ListArray if off_dtype is np.int32 else pa.LargeListArray
    arrays: list[pa.Array] = [list_cls.from_arrays(off_arr, id_vals)]
    names = ["input_ids"]
    if emit_mask:
        mask_np = np.ones(total, dtype=np.int8)
        mask_vals = pa.Array.from_buffers(pa.int8(), total, [None, pa.py_buffer(mask_np)])
        arrays.append(list_cls.from_arrays(off_arr, mask_vals))
        names.append("attention_mask")
    return pa.Table.from_arrays(arrays, names=names)


class PrecompiledBpeHandle:
    """In-memory RAII handle for a C++20 BPE model compiled concurrently with HF tokenizer load."""

    __slots__ = ("_lib", "_ptr", "mode_id", "vocab_size", "merge_count", "json_added_count", "load_seconds")

    def __init__(
        self,
        lib: ctypes.CDLL,
        ptr: int,
        *,
        mode_id: int,
        vocab_size: int,
        merge_count: int,
        json_added_count: int,
        load_seconds: float,
    ) -> None:
        self._lib = lib
        self._ptr = ptr
        self.mode_id = mode_id
        self.vocab_size = vocab_size
        self.merge_count = merge_count
        self.json_added_count = json_added_count
        self.load_seconds = load_seconds

    def take(self) -> int:
        ptr = self._ptr
        self._ptr = 0
        return ptr

    def __del__(self, _c_void_p: Any = ctypes.c_void_p, _suppress: Any = contextlib.suppress) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            with _suppress(Exception):
                self._lib.halo_bpe_free(_c_void_p(ptr))


def compile_bpe_handle_from_bytes(raw_json: bytes, *, num_threads: int = 0) -> PrecompiledBpeHandle | None:
    """Compile a ``tokenizer.json`` payload into an in-memory native BPE handle using parallel parsing."""
    lib = _load_or_compile_native_lib()
    if lib is None or not raw_json:
        return None
    t0 = time.perf_counter()
    out_mode = ctypes.c_int(0)
    out_vocab = ctypes.c_size_t(0)
    out_merges = ctypes.c_size_t(0)
    out_added = ctypes.c_size_t(0)
    effective_threads = num_threads if num_threads > 0 else min(16, available_cpu_count())
    ptr = lib.halo_bpe_load_json_mt(
        raw_json,
        len(raw_json),
        ctypes.c_int(effective_threads),
        ctypes.byref(out_mode),
        ctypes.byref(out_vocab),
        ctypes.byref(out_merges),
        ctypes.byref(out_added),
    )
    load_s = time.perf_counter() - t0
    mode_id = int(out_mode.value)
    if not ptr or mode_id == 0:
        if ptr:
            lib.halo_bpe_free(ctypes.c_void_p(ptr))
        return None
    return PrecompiledBpeHandle(
        lib,
        int(ptr),
        mode_id=mode_id,
        vocab_size=int(out_vocab.value),
        merge_count=int(out_merges.value),
        json_added_count=int(out_added.value),
        load_seconds=load_s,
    )


def compile_bpe_handle_from_file(json_path: str | Path, *, num_threads: int = 0) -> PrecompiledBpeHandle | None:
    """Read and compile a local ``tokenizer.json`` file into an in-memory native BPE handle."""
    try:
        raw = Path(json_path).read_bytes()
    except OSError:
        return None
    return compile_bpe_handle_from_bytes(raw, num_threads=num_threads)


class NativeTokenizerEngine:
    """Dynamic universal BPE tokenizer engine with self-verifying parity gate and zero-copy Arrow I/O."""

    def __init__(
        self,
        backend_tokenizer: tokenizers.Tokenizer,
        *,
        tokenizer_json_bytes: bytes | None = None,
        precompiled_handle: PrecompiledBpeHandle | None = None,
        compile_threads: int = 0,
        verify_parity: bool = True,
    ) -> None:
        self._backend = backend_tokenizer
        self._lib = _load_or_compile_native_lib()
        self._model_ptr: int = 0
        self.mode: str = "rust_fallback"
        self.uses_native_bpe: bool = False
        self.vocab_size: int = 0
        self.merge_count: int = 0
        self.json_added_count: int = 0
        self.load_seconds: float = 0.0
        self.parity_probe_seconds: float = 0.0
        self.parity_passed: bool = False

        if self._lib is None:
            return

        if precompiled_handle is not None:
            ptr = precompiled_handle.take()
            mode_id = precompiled_handle.mode_id
            self.load_seconds = precompiled_handle.load_seconds
            self.vocab_size = precompiled_handle.vocab_size
            self.merge_count = precompiled_handle.merge_count
            self.json_added_count = precompiled_handle.json_added_count
        else:
            t0 = time.perf_counter()
            raw_json = (
                tokenizer_json_bytes if tokenizer_json_bytes is not None else backend_tokenizer.to_str().encode()
            )
            out_mode = ctypes.c_int(0)
            out_vocab = ctypes.c_size_t(0)
            out_merges = ctypes.c_size_t(0)
            out_added = ctypes.c_size_t(0)
            effective_threads = compile_threads if compile_threads > 0 else min(16, available_cpu_count())
            ptr = self._lib.halo_bpe_load_json_mt(
                raw_json,
                len(raw_json),
                ctypes.c_int(effective_threads),
                ctypes.byref(out_mode),
                ctypes.byref(out_vocab),
                ctypes.byref(out_merges),
                ctypes.byref(out_added),
            )
            self.load_seconds = time.perf_counter() - t0
            self.vocab_size = int(out_vocab.value)
            self.merge_count = int(out_merges.value)
            self.json_added_count = int(out_added.value)
            mode_id = int(out_mode.value)

        if not ptr or mode_id == 0:
            if ptr:
                self._lib.halo_bpe_free(ctypes.c_void_p(ptr))
            return

        self._model_ptr = int(ptr)
        self.mode = _MODE_NAMES.get(mode_id, "unsupported")
        self.uses_native_bpe = True

        if verify_parity:
            tp0 = time.perf_counter()
            ok = self._run_dynamic_parity_probe()
            self.parity_probe_seconds = time.perf_counter() - tp0
            self.parity_passed = ok
            if not ok:
                logger.warning(
                    "Native C++20 BPE parity probe diverged on mode=%s; falling back to Rust tokenizers.",
                    self.mode,
                )
                self._free_model()
                self.mode = "rust_fallback"
                self.uses_native_bpe = False
        else:
            self.parity_passed = True

    @classmethod
    def from_file(cls, tokenizer_json_path: str | Path, *, verify_parity: bool = True) -> NativeTokenizerEngine:
        """Load directly from a ``tokenizer.json`` file, overlapping raw byte read with HF tokenizer load."""
        path = Path(tokenizer_json_path)
        raw = path.read_bytes()
        backend = tokenizers.Tokenizer.from_str(raw.decode("utf-8"))
        return cls(backend, tokenizer_json_bytes=raw, verify_parity=verify_parity)

    def _free_model(self, _c_void_p: Any = ctypes.c_void_p) -> None:
        if self._model_ptr and self._lib is not None:
            ptr = self._model_ptr
            self._model_ptr = 0
            self._lib.halo_bpe_free(_c_void_p(ptr))

    def __del__(self, _suppress: Any = contextlib.suppress) -> None:
        with _suppress(Exception):
            self._free_model()

    def _run_dynamic_parity_probe(self) -> bool:
        """Verify 100% bit-exact token parity against the loaded HF tokenizer in <2 ms."""
        probes = list(_PARITY_PROBES)
        # Include up to 3 actual added_tokens from this tokenizer to verify trie/special matching dynamically.
        try:
            decoder = self._backend.get_added_tokens_decoder()
            added = [tok.content for tok in decoder.values() if getattr(tok, "content", "")]
            if added:
                sample_added = [added[0], added[len(added) // 2], added[-1]]
                probes.append("prefix " + " mid ".join(sample_added) + " suffix")
        except Exception:
            pass

        saved_padding = self._backend.padding
        saved_truncation = self._backend.truncation
        saved_encode_special = self._backend.encode_special_tokens
        try:
            self._backend.no_padding()
            self._backend.no_truncation()
            for split_special in (False, True):
                if self._backend.encode_special_tokens != split_special:
                    self._backend.encode_special_tokens = split_special
                expected = [enc.ids for enc in self._backend.encode_batch_fast(probes, add_special_tokens=False)]
                probe_arr = pa.array(probes, type=pa.string())
                actual_tbl = self._tokenize_single_array_native(
                    probe_arr,
                    max_length=None,
                    eos_token_id=None,
                    truncate=False,
                    emit_mask=False,
                    split_special_tokens=split_special,
                    indices=None,
                    num_threads=1,
                )
                actual = actual_tbl.column("input_ids").to_pylist()
                expected_non_empty = [ids for ids in expected if ids]
                if actual != expected_non_empty:
                    return False
        except Exception:
            return False
        finally:
            if saved_padding is not None:
                self._backend.enable_padding(**saved_padding)
            if saved_truncation is not None:
                self._backend.enable_truncation(**saved_truncation)
            if self._backend.encode_special_tokens != saved_encode_special:
                self._backend.encode_special_tokens = saved_encode_special
        return True

    def _tokenize_chunks_native(
        self,
        chunks: list[pa.Array],
        *,
        max_length: int | None,
        eos_token_id: int | None,
        truncate: bool,
        emit_mask: bool,
        split_special_tokens: bool,
        indices: np.ndarray | None,
        num_threads: int,
    ) -> pa.Table:
        assert self._lib is not None and self._model_ptr != 0
        non_empty = [c for c in chunks if len(c) > 0]
        if not non_empty or (indices is not None and len(indices) == 0):
            cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
            if emit_mask:
                cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
            return pa.table(cols)

        n_chunks = len(non_empty)
        c_chunks = (_ArrowStringChunk * n_chunks)()
        data_bufs: list[Any] = []
        total_chunk_rows = 0
        for ci, arr in enumerate(non_empty):
            data_ptr, off_ptr, null_ptr, arr_off, length, is_large, data_buf = _extract_arrow_string_buffers(arr)
            c_chunks[ci].data_ptr = data_ptr
            c_chunks[ci].offsets_ptr = off_ptr
            c_chunks[ci].null_bitmap_ptr = null_ptr
            c_chunks[ci].array_offset = arr_off
            c_chunks[ci].length = length
            c_chunks[ci].is_large = is_large
            data_bufs.append(data_buf)
            total_chunk_rows += length

        num_rows = len(indices) if indices is not None else total_chunk_rows
        idx_ptr = int(indices.ctypes.data) if indices is not None else 0
        eff_max_len = int(max_length) if (truncate and max_length is not None and max_length > 0) else 0
        eff_eos = int(eos_token_id) if eos_token_id is not None else -1

        res_ptr = self._lib.halo_bpe_tokenize_arrow_chunks(
            ctypes.c_void_p(self._model_ptr),
            c_chunks,
            ctypes.c_int32(n_chunks),
            ctypes.c_void_p(idx_ptr),
            ctypes.c_int64(num_rows),
            ctypes.c_int32(eff_max_len),
            ctypes.c_int32(eff_eos),
            ctypes.c_int(1 if split_special_tokens else 0),
            ctypes.c_int(max(1, num_threads)),
        )
        if not res_ptr:
            combined = non_empty[0] if n_chunks == 1 else pa.chunked_array(non_empty).combine_chunks()
            return _rust_fallback_tokenize_arrow(
                self._backend,
                combined,
                max_length=max_length,
                eos_token_id=eos_token_id,
                truncate=truncate,
                emit_mask=emit_mask,
                split_special_tokens=split_special_tokens,
                indices=indices,
            )

        tok_p = ctypes.POINTER(ctypes.c_int32)()
        num_toks = ctypes.c_int64(0)
        off64_p = ctypes.POINTER(ctypes.c_int64)()
        off32_p = ctypes.POINTER(ctypes.c_int32)()
        out_rows = ctypes.c_int64(0)
        num_fb = ctypes.c_int64(0)
        self._lib.halo_tok_result_info(
            ctypes.c_void_p(res_ptr),
            ctypes.byref(tok_p),
            ctypes.byref(num_toks),
            ctypes.byref(off64_p),
            ctypes.byref(off32_p),
            ctypes.byref(out_rows),
            ctypes.byref(num_fb),
        )

        n_fb = int(num_fb.value)
        if n_fb > 0:
            fb_chunks = np.empty(n_fb, dtype=np.int32)
            starts = np.empty(n_fb, dtype=np.uint64)
            lens = np.empty(n_fb, dtype=np.uint32)
            self._lib.halo_tok_result_copy_fallbacks_ex(
                ctypes.c_void_p(res_ptr),
                fb_chunks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                starts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
            mvs = [memoryview(db) for db in data_bufs]
            # Deduplicate identical fallback spans across all chunks before calling Rust tokenizers once.
            uniq_map: dict[bytes, int] = {}
            uniq_texts: list[str] = []
            fb_to_uniq: list[int] = []
            if n_chunks == 1:
                mv = mvs[0]
                for s, ln in zip(starts.tolist(), lens.tolist(), strict=True):
                    raw_slice = bytes(mv[s : s + ln])
                    uid = uniq_map.get(raw_slice)
                    if uid is None:
                        uid = len(uniq_texts)
                        uniq_map[raw_slice] = uid
                        uniq_texts.append(raw_slice.decode("utf-8"))
                    fb_to_uniq.append(uid)
            else:
                for ci, s, ln in zip(fb_chunks.tolist(), starts.tolist(), lens.tolist(), strict=True):
                    raw_slice = bytes(mvs[ci][s : s + ln])
                    uid = uniq_map.get(raw_slice)
                    if uid is None:
                        uid = len(uniq_texts)
                        uniq_map[raw_slice] = uid
                        uniq_texts.append(raw_slice.decode("utf-8"))
                    fb_to_uniq.append(uid)

            saved_padding = self._backend.padding
            saved_truncation = self._backend.truncation
            saved_encode_special = self._backend.encode_special_tokens
            try:
                self._backend.no_padding()
                self._backend.no_truncation()
                if self._backend.encode_special_tokens != split_special_tokens:
                    self._backend.encode_special_tokens = split_special_tokens
                uniq_encs = [enc.ids for enc in self._backend.encode_batch_fast(uniq_texts, add_special_tokens=False)]
            finally:
                if saved_padding is not None:
                    self._backend.enable_padding(**saved_padding)
                if saved_truncation is not None:
                    self._backend.enable_truncation(**saved_truncation)
                if self._backend.encode_special_tokens != saved_encode_special:
                    self._backend.encode_special_tokens = saved_encode_special

            fb_offsets = np.empty(n_fb + 1, dtype=np.int64)
            fb_offsets[0] = 0
            flat_list: list[int] = []
            acc = 0
            for idx, uid in enumerate(fb_to_uniq):
                ids = uniq_encs[uid]
                flat_list.extend(ids)
                acc += len(ids)
                fb_offsets[idx + 1] = acc
            fb_tokens = np.asarray(flat_list, dtype=np.int32)
            self._lib.halo_tok_result_splice_fallbacks(
                ctypes.c_void_p(res_ptr),
                ctypes.c_void_p(int(fb_tokens.ctypes.data) if fb_tokens.size else 0),
                ctypes.c_void_p(int(fb_offsets.ctypes.data)),
                ctypes.c_int64(n_fb),
                ctypes.c_int32(eff_max_len),
                ctypes.c_int32(eff_eos),
                ctypes.c_int(max(1, num_threads)),
            )

        return _wrap_tokenize_result(self._lib, res_ptr, emit_mask=emit_mask, num_threads=num_threads)

    def _tokenize_single_array_native(
        self,
        arr: pa.Array,
        *,
        max_length: int | None,
        eos_token_id: int | None,
        truncate: bool,
        emit_mask: bool,
        split_special_tokens: bool,
        indices: np.ndarray | None,
        num_threads: int,
    ) -> pa.Table:
        return self._tokenize_chunks_native(
            [arr],
            max_length=max_length,
            eos_token_id=eos_token_id,
            truncate=truncate,
            emit_mask=emit_mask,
            split_special_tokens=split_special_tokens,
            indices=indices,
            num_threads=num_threads,
        )

    def tokenize_arrow(
        self,
        column: pa.Array | pa.ChunkedArray,
        *,
        max_length: int | None = None,
        eos_token_id: int | None = None,
        truncate: bool = True,
        emit_mask: bool = True,
        split_special_tokens: bool = False,
        indices: pa.Array | pa.ChunkedArray | np.ndarray | None = None,
        num_threads: int = 1,
    ) -> pa.Table:
        """Tokenize an Arrow ``StringArray``/``LargeStringArray``/``ChunkedArray`` zero-copy into ``input_ids``
        (and optional ``attention_mask``), matching HF ``tokenizers`` bit for bit."""
        idx_np: np.ndarray | None = None
        if indices is not None:
            if isinstance(indices, np.ndarray):
                idx_np = np.ascontiguousarray(indices, dtype=np.int64)
            else:
                idx_np = np.ascontiguousarray(indices.to_numpy(zero_copy_only=False), dtype=np.int64)

        if self.uses_native_bpe and self._lib is not None and self._model_ptr != 0:
            chunks = list(column.chunks) if isinstance(column, pa.ChunkedArray) else [column]
            return self._tokenize_chunks_native(
                chunks,
                max_length=max_length,
                eos_token_id=eos_token_id,
                truncate=truncate,
                emit_mask=emit_mask,
                split_special_tokens=split_special_tokens,
                indices=idx_np,
                num_threads=num_threads,
            )

        if isinstance(column, pa.ChunkedArray):
            if idx_np is not None or column.num_chunks <= 1:
                arr = column.combine_chunks() if column.num_chunks > 0 else pa.array([], type=column.type)
                return _rust_fallback_tokenize_arrow(
                    self._backend,
                    arr,
                    max_length=max_length,
                    eos_token_id=eos_token_id,
                    truncate=truncate,
                    emit_mask=emit_mask,
                    split_special_tokens=split_special_tokens,
                    indices=idx_np,
                )
            tables = [
                _rust_fallback_tokenize_arrow(
                    self._backend,
                    chunk,
                    max_length=max_length,
                    eos_token_id=eos_token_id,
                    truncate=truncate,
                    emit_mask=emit_mask,
                    split_special_tokens=split_special_tokens,
                    indices=None,
                )
                for chunk in column.chunks
                if len(chunk) > 0
            ]
            if not tables:
                cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
                if emit_mask:
                    cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
                return pa.table(cols)
            return pa.concat_tables(tables) if len(tables) > 1 else tables[0]

        return _rust_fallback_tokenize_arrow(
            self._backend,
            column,
            max_length=max_length,
            eos_token_id=eos_token_id,
            truncate=truncate,
            emit_mask=emit_mask,
            split_special_tokens=split_special_tokens,
            indices=idx_np,
        )


def _backend_engine_key(tokenizer: Any, backend: tokenizers.Tokenizer) -> tuple[Any, ...]:
    """O(1) in-memory identity + live vocab/added-token signature (avoids 10 ms full-vocab HashMap clone)."""
    base_vocab = backend.get_vocab_size(with_added_tokens=False)
    added = backend.get_added_tokens_decoder()
    if len(added) <= 64:
        added_sig: Any = tuple(
            sorted(
                (k, v.content, v.normalized, v.special, v.lstrip, v.rstrip, v.single_word) for k, v in added.items()
            )
        )
    else:
        added_sig = (len(added), hash(tuple((k, v.content, v.normalized, v.special) for k, v in added.items())))
    return (id(backend), base_vocab, added_sig)


def _get_attached_engine(tokenizer: Any, key: tuple[Any, ...]) -> NativeTokenizerEngine | None:
    with _engine_cache_lock:
        try:
            entry = _attached_engines.get(tokenizer)
        except TypeError:
            entry = None
        if entry is not None and entry[0] == key:
            return entry[1]
        cached = _engine_cache.get(key)
        if cached is not None:
            with contextlib.suppress(TypeError):
                _attached_engines[tokenizer] = (key, cached)
            return cached
    return None


def _store_attached_engine(tokenizer: Any, key: tuple[Any, ...], eng: NativeTokenizerEngine) -> None:
    with _engine_cache_lock:
        _engine_cache[key] = eng
        with contextlib.suppress(TypeError):
            _attached_engines[tokenizer] = (key, eng)


def resolve_local_tokenizer_json_path(model_name_or_path: str | None) -> str | None:
    """Resolve an already-local ``tokenizer.json`` path (directory or HF cache) without network calls."""
    if not isinstance(model_name_or_path, str) or not model_name_or_path:
        return None
    direct = os.path.join(model_name_or_path, "tokenizer.json")
    if os.path.isfile(direct):
        return direct
    try:
        cached = try_to_load_from_cache(model_name_or_path, "tokenizer.json")
    except Exception:
        return None
    return cached if isinstance(cached, str) and os.path.isfile(cached) else None


def _read_local_tokenizer_json_bytes(tokenizer: Any, backend: tokenizers.Tokenizer) -> bytes | None:
    """Read local ``tokenizer.json`` directly when it has not been mutated in memory, avoiding ``backend.to_str()``."""
    json_path = resolve_local_tokenizer_json_path(getattr(tokenizer, "name_or_path", None))
    if json_path is None:
        return None
    try:
        raw = Path(json_path).read_bytes()
    except OSError:
        return None
    # Verify added_tokens count did not grow via in-memory tokenizer.add_tokens().
    init_added = getattr(tokenizer, "_added_tokens_decoder", None)
    if init_added is not None and len(init_added) != len(backend.get_added_tokens_decoder()):
        return None
    return raw


def attach_native_tokenizer_engine(
    tokenizer: Any,
    *,
    precompiled_handle: PrecompiledBpeHandle | None = None,
) -> NativeTokenizerEngine | None:
    """Verify and attach a compiled :class:`NativeTokenizerEngine` directly onto ``tokenizer`` in memory.

    Accepts an optional :class:`PrecompiledBpeHandle` built concurrently during ``AutoTokenizer.from_pretrained``;
    if the live tokenizer's base vocab or ``added_tokens`` differ from the precompiled JSON (for example after
    ``apply_tokenizer_overrides`` or ``add_tokens``), recompiles from the live ``backend_tokenizer`` automatically.
    """
    if not is_native_engine_available():
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if not isinstance(backend, tokenizers.Tokenizer):
        return None

    key = _backend_engine_key(tokenizer, backend)
    existing = _get_attached_engine(tokenizer, key)
    if existing is not None:
        return existing

    expected_base_vocab = backend.get_vocab_size(with_added_tokens=False)
    added_dec = getattr(tokenizer, "_added_tokens_decoder", None)
    expected_added = len(added_dec) if isinstance(added_dec, dict) else len(backend.get_added_tokens_decoder())
    if (
        precompiled_handle is not None
        and precompiled_handle.vocab_size == expected_base_vocab
        and precompiled_handle.json_added_count == expected_added
    ):
        eng = NativeTokenizerEngine(backend, precompiled_handle=precompiled_handle, verify_parity=True)
        if eng.uses_native_bpe and eng.parity_passed:
            _store_attached_engine(tokenizer, key, eng)
            return eng

    return resolve_native_tokenizer_engine(tokenizer, backend=backend)


def resolve_native_tokenizer_engine(
    tokenizer: Any, backend: tokenizers.Tokenizer | None = None
) -> NativeTokenizerEngine | None:
    """Return an attached or cached, parity-verified :class:`NativeTokenizerEngine` for ``tokenizer``."""
    if not is_native_engine_available():
        return None
    if backend is None:
        backend = getattr(tokenizer, "backend_tokenizer", None)
    if not isinstance(backend, tokenizers.Tokenizer):
        return None

    key = _backend_engine_key(tokenizer, backend)
    existing = _get_attached_engine(tokenizer, key)
    if existing is not None:
        return existing

    # Fast local tokenizer.json path when unmutated; falls back to backend.to_str() if parity fails or mutated.
    local_bytes = _read_local_tokenizer_json_bytes(tokenizer, backend)
    if local_bytes is not None:
        eng = NativeTokenizerEngine(backend, tokenizer_json_bytes=local_bytes, verify_parity=True)
        added_dec = getattr(tokenizer, "_added_tokens_decoder", None)
        expected_added = len(added_dec) if isinstance(added_dec, dict) else len(backend.get_added_tokens_decoder())
        if (
            eng.uses_native_bpe
            and eng.parity_passed
            and eng.vocab_size == backend.get_vocab_size(with_added_tokens=False)
            and eng.json_added_count == expected_added
        ):
            _store_attached_engine(tokenizer, key, eng)
            return eng

    eng = NativeTokenizerEngine(backend, verify_parity=True)
    _store_attached_engine(tokenizer, key, eng)
    return eng


def can_pack_arrow_table_native(table: pa.Table, strategy: str) -> bool:
    """Fast precheck for :func:`pack_bfd_arrow` across ``bfd``, ``bfd_split``, and ``wrapped``."""
    if strategy not in ("bfd", "bfd_split", "wrapped") or table.num_columns == 0:
        return False
    if not is_native_engine_available():
        return False
    first_is_large: bool | None = None
    for col in table.columns:
        ctype = col.type
        if not (pa.types.is_list(ctype) or pa.types.is_large_list(ctype)):
            return False
        is_large = pa.types.is_large_list(ctype)
        if first_is_large is None:
            first_is_large = is_large
        elif is_large != first_is_large:
            return False
        if _fixed_width_byte_size(ctype.value_type) is None:
            return False
        for chunk in col.chunks:
            if len(chunk) > 0 and (chunk.null_count > 0 or chunk.values.null_count > 0):
                return False
    return True


def _validate_packable_columns(columns: list[pa.Array]) -> None:
    """Match TRL's ``_check_if_columns_can_be_packed`` validation on Arrow list columns."""
    first_offsets = None
    for idx, col in enumerate(columns):
        if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)):
            raise TypeError("Packing requires all columns to be lists of lists.")
        if col.null_count:
            raise ValueError("Packing does not support null rows in list columns.")
        if idx == 0:
            first_offsets = col.offsets
        elif not first_offsets.equals(col.offsets):
            # Allow shifted offsets when per-row lengths are identical (e.g. independently sliced arrays).
            len0 = pc.list_value_length(columns[0])
            lenc = pc.list_value_length(col)
            if not len0.equals(lenc):
                raise ValueError("All columns must have values of the same length.")


def _fixed_width_byte_size(dtype: pa.DataType) -> int | None:
    """Element byte width for fixed-width primitive Arrow value types, else None."""
    if pa.types.is_int8(dtype) or pa.types.is_uint8(dtype):
        return 1
    if pa.types.is_int16(dtype) or pa.types.is_uint16(dtype) or pa.types.is_float16(dtype):
        return 2
    if pa.types.is_int32(dtype) or pa.types.is_uint32(dtype) or pa.types.is_float32(dtype):
        return 4
    if pa.types.is_int64(dtype) or pa.types.is_uint64(dtype) or pa.types.is_float64(dtype):
        return 8
    return None


def pack_bfd_arrow(
    examples: pa.Table,
    seq_length: int,
    *,
    on_seq_length_overflow: str = "truncate",
    batch_size: int | None = None,
    num_threads: int = 1,
) -> pa.Table:
    """Pack an Arrow table using the O(1) hierarchical-bitset BFD kernel, bit-identical to TRL ``_pack_bfd``."""
    if on_seq_length_overflow == "truncate":
        overflow_mode = 0
    elif on_seq_length_overflow == "split":
        overflow_mode = 1
    elif on_seq_length_overflow == "wrapped":
        overflow_mode = 2
    else:
        raise ValueError(
            f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate', 'split', or 'wrapped'."
        )

    if seq_length <= 0:
        raise ValueError(f"seq_length must be positive, got {seq_length}")

    combined = examples.combine_chunks()
    col_names = list(combined.column_names)
    if not col_names:
        raise ValueError("Cannot pack a table with zero columns.")
    columns = [col.chunks[0] if col.num_chunks > 0 else pa.array([], type=col.type) for col in combined.columns]
    _validate_packable_columns(columns)

    num_rows = combined.num_rows
    first_is_large = pa.types.is_large_list(columns[0].type)
    seq_len_val_type = pa.int64() if (first_is_large and overflow_mode != 2) else pa.int32()

    if num_rows == 0:
        empty_cols = [pa.array([], type=col.type) for col in columns]
        empty_cols.append(pa.array([], type=pa.list_(seq_len_val_type)))
        return pa.Table.from_arrays(empty_cols, names=[*col_names, "seq_lengths"])

    lib = _load_or_compile_native_lib()
    if lib is None:
        raise RuntimeError("Native C++20 engine is unavailable for pack_bfd_arrow.")

    num_cols = len(columns)
    elem_bytes_list: list[int] = []
    val_ptrs = (ctypes.c_void_p * num_cols)()
    off_ptrs = (ctypes.c_void_p * num_cols)()
    is_large_arr = (ctypes.c_int * num_cols)()
    arr_offs = (ctypes.c_int64 * num_cols)()
    elem_bytes_arr = (ctypes.c_int * num_cols)()

    # Keep references to flattened value buffers alive across the C call.
    pinned_refs: list[Any] = []
    for i, col in enumerate(columns):
        val_arr = col.values
        eb = _fixed_width_byte_size(val_arr.type)
        if eb is None or val_arr.null_count:
            raise TypeError(f"Unsupported value type {val_arr.type} for native BFD packing.")
        elem_bytes_list.append(eb)
        _, off_buf = col.buffers()[:2]
        val_buf = val_arr.buffers()[1]
        val_base_addr = (val_buf.address if val_buf is not None else 0) + val_arr.offset * eb
        val_ptrs[i] = ctypes.c_void_p(val_base_addr)
        off_ptrs[i] = ctypes.c_void_p(off_buf.address if off_buf is not None else 0)
        is_large_arr[i] = 1 if pa.types.is_large_list(col.type) else 0
        arr_offs[i] = col.offset
        elem_bytes_arr[i] = eb
        pinned_refs.extend((col, val_arr, off_buf, val_buf))

    eff_batch = int(batch_size) if (batch_size is not None and batch_size > 0) else 0
    res_ptr = lib.halo_pack_bfd_arrow(
        ctypes.c_int(num_cols),
        val_ptrs,
        off_ptrs,
        is_large_arr,
        arr_offs,
        elem_bytes_arr,
        ctypes.c_int64(num_rows),
        ctypes.c_int32(seq_length),
        ctypes.c_int(overflow_mode),
        ctypes.c_int64(eff_batch),
        ctypes.c_int(max(1, num_threads)),
    )
    if not res_ptr:
        raise RuntimeError("Native C++20 BFD packing failed.")

    num_bins = ctypes.c_int64(0)
    total_elems = ctypes.c_int64(0)
    total_frags = ctypes.c_int64(0)
    col_off64_p = ctypes.POINTER(ctypes.c_int64)()
    col_off32_p = ctypes.POINTER(ctypes.c_int32)()
    sl_off32_p = ctypes.POINTER(ctypes.c_int32)()
    sl_val64_p = ctypes.POINTER(ctypes.c_int64)()
    sl_val32_p = ctypes.POINTER(ctypes.c_int32)()

    lib.halo_pack_result_info(
        ctypes.c_void_p(res_ptr),
        ctypes.byref(num_bins),
        ctypes.byref(total_elems),
        ctypes.byref(total_frags),
        ctypes.byref(col_off64_p),
        ctypes.byref(col_off32_p),
        ctypes.byref(sl_off32_p),
        ctypes.byref(sl_val64_p),
        ctypes.byref(sl_val32_p),
    )

    n_bins = int(num_bins.value)
    n_elems = int(total_elems.value)
    n_frags = int(total_frags.value)
    if n_bins == 0:
        lib.halo_pack_result_free(ctypes.c_void_p(res_ptr))
        empty_cols = [pa.array([], type=col.type) for col in columns]
        empty_cols.append(pa.array([], type=pa.list_(seq_len_val_type)))
        return pa.Table.from_arrays(empty_cols, names=[*col_names, "seq_lengths"])

    owner = _NativeResultOwner(res_ptr, lib.halo_pack_result_free)
    off64_addr = ctypes.cast(col_off64_p, ctypes.c_void_p).value or 0
    off32_addr = ctypes.cast(col_off32_p, ctypes.c_void_p).value
    off64_arr = pa.Array.from_buffers(
        pa.int64(), n_bins + 1, [None, pa.foreign_buffer(off64_addr, (n_bins + 1) * 8, base=owner)]
    )
    off32_arr = (
        pa.Array.from_buffers(
            pa.int32(), n_bins + 1, [None, pa.foreign_buffer(off32_addr, (n_bins + 1) * 4, base=owner)]
        )
        if off32_addr
        else None
    )

    out_arrays: list[pa.Array] = []
    for i, col in enumerate(columns):
        byte_len = ctypes.c_int64(0)
        data_p = lib.halo_pack_result_col_data(ctypes.c_void_p(res_ptr), ctypes.c_int(i), ctypes.byref(byte_len))
        data_addr = ctypes.cast(data_p, ctypes.c_void_p).value or 0
        val_buf = (
            pa.foreign_buffer(data_addr, int(byte_len.value), base=owner) if byte_len.value > 0 else pa.py_buffer(b"")
        )
        val_arr = pa.Array.from_buffers(col.type.value_type, n_elems, [None, val_buf])
        if pa.types.is_large_list(col.type) or off32_arr is None:
            out_arrays.append(pa.LargeListArray.from_arrays(off64_arr, val_arr))
        else:
            out_arrays.append(pa.ListArray.from_arrays(off32_arr, val_arr))

    sl_off_addr = ctypes.cast(sl_off32_p, ctypes.c_void_p).value or 0
    sl_off_arr = pa.Array.from_buffers(
        pa.int32(), n_bins + 1, [None, pa.foreign_buffer(sl_off_addr, (n_bins + 1) * 4, base=owner)]
    )
    if first_is_large and overflow_mode != 2:
        sl_val_addr = ctypes.cast(sl_val64_p, ctypes.c_void_p).value or 0
        sl_val_buf = pa.foreign_buffer(sl_val_addr, n_frags * 8, base=owner) if n_frags > 0 else pa.py_buffer(b"")
        sl_val_arr = pa.Array.from_buffers(pa.int64(), n_frags, [None, sl_val_buf])
    else:
        sl_val_addr = ctypes.cast(sl_val32_p, ctypes.c_void_p).value or 0
        sl_val_buf = pa.foreign_buffer(sl_val_addr, n_frags * 4, base=owner) if n_frags > 0 else pa.py_buffer(b"")
        sl_val_arr = pa.Array.from_buffers(pa.int32(), n_frags, [None, sl_val_buf])

    out_arrays.append(pa.ListArray.from_arrays(sl_off_arr, sl_val_arr))
    return pa.Table.from_arrays(out_arrays, names=[*col_names, "seq_lengths"])


def tokenize_and_pack_bfd_arrow(
    engine: NativeTokenizerEngine,
    column: pa.Array | pa.ChunkedArray,
    *,
    seq_length: int,
    eos_token_id: int | None = None,
    on_seq_length_overflow: str = "truncate",
    pack_batch_size: int | None = 1000,
    split_special_tokens: bool = False,
    indices: pa.Array | pa.ChunkedArray | np.ndarray | None = None,
    num_threads: int = 1,
) -> pa.Table:
    """Fused zero-copy pipeline: SIMD BPE tokenize raw text then O(1)-bitset BFD pack in memory."""
    tokenized = engine.tokenize_arrow(
        column,
        max_length=None,
        eos_token_id=eos_token_id,
        truncate=False,
        emit_mask=False,
        split_special_tokens=split_special_tokens,
        indices=indices,
        num_threads=num_threads,
    )
    return pack_bfd_arrow(
        tokenized,
        seq_length,
        on_seq_length_overflow=on_seq_length_overflow,
        batch_size=pack_batch_size,
        num_threads=num_threads,
    )
