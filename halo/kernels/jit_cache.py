"""JIT kernel caches (TorchInductor, Triton, Quack, TVM-FFI, CuTe-DSL) anchored on a persistent volume, the CuTe-DSL
warning filter, AOT `.o` disk cache for custom CuTe-DSL kernels, and Liger implementation pins."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import functools
import hashlib
import logging
import os
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from halo.env import env_flag, env_str

logger = logging.getLogger(__name__)

# Liger's CuTe DSL RoPE, auto-selected at production shapes, caches one TMA handle per shape and swaps its data pointer
# per call; under CUTE_DSL_ENABLE_TVM_FFI the launch passes the tensor the handle was built from, so from the second
# same-shape launch at the latest, backward included, it rotates a stale buffer.
_PINNED_LIGER_IMPLS = {"rope": "nvidia-triton"}

_CUTE_EXPORT_FUNC_NAME = "func"
_CUTE_LOCK_TIMEOUT_S = 60.0
_VRAM_REFRESH_MARGIN_BYTES = 2 * (1024**3)
_VRAM_SNAPSHOT_TTL_S = 1.0
_vram_free_snapshots: dict[int, tuple[int, int, float]] = {}


def cached_free_vram_bytes(
    device: Any,
    needed_bytes: int = 0,
    min_free_bytes: int = 0,
    *,
    force_refresh: bool = False,
    max_age_s: float = _VRAM_SNAPSHOT_TTL_S,
) -> int:
    """Conservative CUDA free VRAM estimate avoiding repeated ``mem_get_info`` driver calls when headroom is ample.

    Snapshots expire after ``max_age_s`` and require safety headroom scaling with ``needed_bytes`` so external-process
    allocations are caught promptly, while never calling ``mem_get_info`` inside CUDA Graph stream capture.
    """
    import torch  # noqa: PLC0415

    if not isinstance(device, int) and getattr(device, "type", "cuda") != "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        return int(free_bytes)

    try:
        capturing = torch.cuda.is_current_stream_capturing()
    except RuntimeError:
        fallback_idx = device if isinstance(device, int) else device.index
        snap = _vram_free_snapshots.get(fallback_idx) if fallback_idx is not None else None
        return snap[0] if snap is not None else 0

    try:
        dev_idx = (
            device
            if isinstance(device, int)
            else (device.index if device.index is not None else torch.cuda.current_device())
        )
        cur_reserved = torch.cuda.memory_reserved(dev_idx)
    except RuntimeError:
        fallback_idx = device if isinstance(device, int) else device.index
        snap = _vram_free_snapshots.get(fallback_idx) if fallback_idx is not None else None
        return snap[0] if snap is not None else 0

    snap = _vram_free_snapshots.get(dev_idx)
    if capturing:
        if snap is None:
            return 0
        snap_free, snap_reserved, _ = snap
        return max(0, snap_free - max(0, cur_reserved - snap_reserved))

    now = time.monotonic()
    if not force_refresh and snap is not None:
        snap_free, snap_reserved, snap_time = snap
        if cur_reserved >= snap_reserved and (now - snap_time) < max_age_s:
            est_free = snap_free - (cur_reserved - snap_reserved)
            safety_margin = max(_VRAM_REFRESH_MARGIN_BYTES, needed_bytes)
            if est_free - needed_bytes >= min_free_bytes + safety_margin:
                return est_free
    free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
    _vram_free_snapshots[dev_idx] = (free_bytes, cur_reserved, now)
    return free_bytes


def invalidate_vram_free_cache(device: Any = None) -> None:
    """Drop cached ``mem_get_info`` snapshots (e.g. after CUDA Graph capture or ``empty_cache``)."""
    if device is None:
        _vram_free_snapshots.clear()
        return
    import torch  # noqa: PLC0415

    dev_idx = (
        device
        if isinstance(device, int)
        else (device.index if device.index is not None else torch.cuda.current_device())
    )
    _vram_free_snapshots.pop(dev_idx, None)


def silence_cute_dsl_deprecations() -> None:
    """Each FA4 compile re-emits the ``DeprecationWarning`` under a fresh warning registry."""
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"cutlass(\.|$)")


def _accepts_writes(path: str) -> bool:
    path = os.path.abspath(path)
    while not os.path.lexists(path):
        path = os.path.dirname(path)
    return os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK)


def anchor_jit_cache_dir(var: str, subdir: str) -> None:
    """Point ``var`` at ``HF_HOME/subdir`` (else the temp dir) unless set; defaults die with a ``--rm`` container."""
    if os.environ.get(var, "").strip():
        return
    # A blank value, as an ``--env-file`` line exports it, would otherwise read as the cwd.
    os.environ.pop(var, None)
    hf_home = os.environ.get("HF_HOME")
    anchor = os.path.join(hf_home, subdir) if hf_home else None
    if anchor is not None and _accepts_writes(anchor):
        os.environ[var] = anchor
        return
    try:
        fallback = os.path.join(tempfile.gettempdir(), subdir)
    except FileNotFoundError:  # no usable temp dir at all
        fallback = None
    if fallback is not None and _accepts_writes(fallback):
        if anchor is not None:
            logger.warning("%s is not writable, so %s falls back to %s.", anchor, var, fallback)
        os.environ[var] = fallback
        return
    tried = [anchor] if anchor is not None else []
    tried.append(fallback if fallback is not None else "no usable temp dir")
    logger.warning(
        "No writable location for %s (tried %s), so it is left to the library default.", var, ", ".join(tried)
    )


def ensure_persistent_jit_cache_env() -> None:
    """Anchor Inductor, Triton, Quack, TVM-FFI, CUDA compute, and CuTe-DSL caches on ``HF_HOME``. Idempotent."""
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    os.environ.setdefault("QUACK_CACHE_ENABLED", "1")
    anchor_jit_cache_dir("TORCHINDUCTOR_CACHE_DIR", "inductor_cache")
    anchor_jit_cache_dir("TRITON_CACHE_DIR", "triton_cache")
    anchor_jit_cache_dir("QUACK_CACHE_DIR", "quack_cache")
    anchor_jit_cache_dir("TVM_FFI_CACHE_DIR", "tvm_ffi_cache")
    anchor_jit_cache_dir("CUDA_CACHE_PATH", "cuda_compute_cache")
    anchor_jit_cache_dir("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", "flash_attn_cute_dsl_cache")
    anchor_jit_cache_dir("HALO_CUTE_DSL_CACHE_DIR", "halo_cute_dsl_cache")


def pin_liger_impls() -> None:
    """Through ``LIGER_KERNEL_IMPL_<OP>``, read ahead of every global setting. A value naming that implementation is
    kept; any other, in that variable or its legacy ``LIGER_KERNEL_BACKEND_<OP>`` spelling, raises."""
    for op, impl in _PINNED_LIGER_IMPLS.items():
        accepted = (impl, impl.split("-", 1)[1])
        pinned_var = f"LIGER_KERNEL_IMPL_{op.upper()}"
        for var in (pinned_var, f"LIGER_KERNEL_BACKEND_{op.upper()}"):
            chosen = os.environ.get(var)
            if chosen and chosen not in accepted:
                raise ValueError(
                    f"{var}={chosen} selects a Liger {op} implementation the toolkit does not run: it pins {op} "
                    f"to {impl}, since the CuTe DSL RoPE returns wrong results under CUTE_DSL_ENABLE_TVM_FFI. "
                    f"Unset {var}."
                )
        if not os.environ.get(pinned_var):
            os.environ[pinned_var] = impl


def ensure_fa4_kernel_cache_env() -> None:
    """Must run before the first ``import flash_attn.cute``, which reads the environment. Idempotent."""
    silence_cute_dsl_deprecations()
    os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
    os.environ.setdefault("CUTE_DSL_ENABLE_TVM_FFI", "1")
    pin_liger_impls()
    anchor_jit_cache_dir("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", "flash_attn_cute_dsl_cache")


@contextlib.contextmanager
def _flock_with_timeout(lock_path: Path, *, exclusive: bool, timeout_s: float = _CUTE_LOCK_TIMEOUT_S):
    flags = (os.O_WRONLY | os.O_CREAT) if exclusive else (os.O_RDONLY | os.O_CREAT)
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    fd = os.open(str(lock_path), flags)
    acquired = False
    try:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                    raise
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Timed out waiting for CuTe-DSL cache lock: {lock_path}") from None
                time.sleep(0.05)
        yield
    finally:
        if acquired:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


@functools.lru_cache(maxsize=32)
def _hash_source_paths(paths: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for src in sorted(path.rglob("*.py")):
                if src.is_file():
                    h.update(src.relative_to(path).as_posix().encode("utf-8"))
                    content = src.read_bytes()
                    h.update(len(content).to_bytes(8, "little"))
                    h.update(content)
        elif path.is_file():
            h.update(path.name.encode("utf-8"))
            content = path.read_bytes()
            h.update(len(content).to_bytes(8, "little"))
            h.update(content)
    return h.hexdigest()


@functools.lru_cache(maxsize=8)
def _cute_dsl_runtime_stamp(sm_arch: str | None) -> tuple[str, str, str, str, str]:
    import cutlass  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import tvm_ffi  # noqa: PLC0415

    if sm_arch is None:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            eff_arch = f"sm_{major}{minor}"
        else:
            eff_arch = f"cpu:{os.environ.get('CUTE_DSL_ARCH', 'sm_120')}"
    else:
        eff_arch = sm_arch
    cuda_ver = getattr(torch.version, "cuda", None) or "nocuda"
    cutlass_ver = getattr(cutlass, "__version__", "unknown")
    tvm_ffi_ver = getattr(tvm_ffi, "__version__", "unknown")
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (eff_arch, str(cuda_ver), str(cutlass_ver), str(tvm_ffi_ver), py_ver)


def _load_cute_dsl_object(o_path: Path) -> Any:
    import cutlass.cute as cute  # noqa: PLC0415

    module = cute.runtime.load_module(str(o_path), enable_tvm_ffi=True)
    return module[_CUTE_EXPORT_FUNC_NAME]


def load_or_compile_cute_dsl(
    kernel_name: str,
    key_parts: tuple[Any, ...],
    source_paths: Sequence[str | os.PathLike[str]],
    compile_fn: Callable[[], Any],
    *,
    sm_arch: str | None = None,
    enabled: bool = True,
) -> Any:
    """Return a cached TVM-FFI CuTe-DSL kernel from ``HALO_CUTE_DSL_CACHE_DIR``, or compile and export it atomically."""
    if (
        not enabled
        or not env_flag("HALO_CUTE_DSL_CACHE", True)
        or os.environ.get("CUTE_DSL_KEEP_CUBIN", "").strip().lower() in ("1", "true", "yes", "on")
        or bool(os.environ.get("CUTE_DSL_DUMP_DIR", "").strip())
    ):
        return compile_fn()

    silence_cute_dsl_deprecations()
    anchor_jit_cache_dir("HALO_CUTE_DSL_CACHE_DIR", "halo_cute_dsl_cache")
    cache_dir_str = env_str("HALO_CUTE_DSL_CACHE_DIR")
    if not cache_dir_str:
        return compile_fn()

    cache_dir = Path(cache_dir_str)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("Cannot create CuTe-DSL cache directory %s (%s); compiling without disk cache.", cache_dir, exc)
        return compile_fn()

    abs_paths = tuple(sorted(os.path.abspath(os.fspath(p)) for p in source_paths))
    stamp = _cute_dsl_runtime_stamp(sm_arch)
    src_hash = _hash_source_paths(abs_paths)
    digest = hashlib.sha256(repr((kernel_name, stamp, src_hash, repr(key_parts))).encode("utf-8")).hexdigest()[:32]
    o_path = cache_dir / f"{kernel_name}_{digest}.o"
    lock_path = cache_dir / f"{kernel_name}_{digest}.lock"

    try:
        has_cached = o_path.exists()
    except OSError as exc:
        logger.warning(
            "Cannot access CuTe-DSL cache path %s (%s: %s); compiling without disk cache.",
            o_path,
            type(exc).__name__,
            exc,
        )
        return compile_fn()

    if has_cached:
        try:
            with _flock_with_timeout(lock_path, exclusive=False):
                if o_path.exists():
                    try:
                        return _load_cute_dsl_object(o_path)
                    except Exception as exc:
                        logger.warning(
                            "Corrupt CuTe-DSL cache object %s (%s: %s); recompiling.",
                            o_path,
                            type(exc).__name__,
                            exc,
                        )
        except OSError:
            # Read-only cache directories (or filesystems without flock) cannot create lock files,
            # but atomic os.replace guarantees any existing .o file on disk is complete.
            try:
                return _load_cute_dsl_object(o_path)
            except Exception as exc:
                logger.warning(
                    "Corrupt CuTe-DSL cache object %s (%s: %s); recompiling.",
                    o_path,
                    type(exc).__name__,
                    exc,
                )
        except RuntimeError:
            pass

    try:
        lock_ctx = _flock_with_timeout(lock_path, exclusive=True)
        lock_ctx.__enter__()
    except (RuntimeError, OSError) as exc:
        logger.warning(
            "CuTe-DSL cache lock unavailable for %s (%s: %s); compiling without disk cache.",
            o_path.name,
            type(exc).__name__,
            exc,
        )
        return compile_fn()

    try:
        if o_path.exists():
            try:
                return _load_cute_dsl_object(o_path)
            except Exception as exc:
                logger.warning(
                    "Removing corrupt CuTe-DSL cache object %s (%s: %s).",
                    o_path,
                    type(exc).__name__,
                    exc,
                )
                with contextlib.suppress(OSError):
                    o_path.unlink()

        compiled = compile_fn()
        tmp_path = o_path.with_suffix(f".o.tmp.{os.getpid()}")
        try:
            compiled.export_to_c(object_file_path=str(tmp_path), function_name=_CUTE_EXPORT_FUNC_NAME)
            os.replace(tmp_path, o_path)
        except Exception as exc:
            logger.warning("CuTe-DSL cache export failed for %s (%s: %s).", o_path.name, type(exc).__name__, exc)
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        return compiled
    finally:
        lock_ctx.__exit__(None, None, None)
