"""CPU unit tests and offline sm_120 SASS audit for SM120 CuTe-DSL fused ring bwd_dq_from_ds + dR."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from halo.models.attention import sm120_cute_dq_dr as dqdr


def _make_tensors(
    *,
    B: int = 8,
    H: int = 24,
    H_KV: int = 8,
    S: int = 1024,
    D: int = 128,
    D_REL: int = 16,
    E: int = 1024,
    dtype: torch.dtype = torch.bfloat16,
    transposed_k: bool = True,
):
    ds = torch.empty((B, S, H, E), dtype=dtype).transpose(1, 2)
    k = (
        torch.empty((B, S, H_KV, D), dtype=dtype).transpose(1, 2)
        if transposed_k
        else torch.empty((B, H_KV, S, D), dtype=dtype)
    )
    proj = torch.empty((D_REL, E), dtype=dtype)
    dq = torch.empty((B, H, S, D), dtype=dtype)
    dr = torch.empty((B, S, H, D_REL), dtype=dtype)
    first_k = torch.zeros((B, S), dtype=torch.int32)
    return ds, k, proj, dq, dr, first_k


def test_cute_dq_dr_env_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING2_CUTE_DQ_DR", raising=False)
    assert dqdr.cute_dq_dr_mode() == "auto"
    for off_val in ("0", "false", "no", "none", "off"):
        monkeypatch.setenv("HALO_INKLING2_CUTE_DQ_DR", off_val)
        assert dqdr.cute_dq_dr_mode() == "off"
    for on_val in ("1", "true", "on", "yes"):
        monkeypatch.setenv("HALO_INKLING2_CUTE_DQ_DR", on_val)
        assert dqdr.cute_dq_dr_mode() == "on"


def test_cute_dq_dr_guards_token_threshold_transposed_k_and_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING2_CUTE_DQ_DR", raising=False)
    # CPU tensors rejected
    assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=1, S=8192, E=64)) is False

    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(dqdr, "is_sm120_gpu", return_value=True),
        mock.patch.object(dqdr, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        # Strictly gated to B*S >= 1024 in auto mode (skip < 1024!)
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=1, S=512, E=64)) is False
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=1, S=1024, E=64)) is True
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=1, S=2048, E=64)) is True
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=1, S=4096, E=64)) is True

        # Accepted at B*S >= 1024 with BOTH transposed and contiguous K
        t_trans = _make_tensors(B=8, S=1024, E=64, transposed_k=True)
        t_contig = _make_tensors(B=1, S=8192, E=64, transposed_k=False)
        assert dqdr.can_use_sm120_cute_dq_dr(*t_trans) is True
        assert dqdr.can_use_sm120_cute_dq_dr(*t_contig) is True

        # Forced on allows smaller B*S; forced off rejects all
        monkeypatch.setenv("HALO_INKLING2_CUTE_DQ_DR", "on")
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=1, S=512, E=64)) is True
        monkeypatch.setenv("HALO_INKLING2_CUTE_DQ_DR", "off")
        assert dqdr.can_use_sm120_cute_dq_dr(*t_trans) is False
        monkeypatch.delenv("HALO_INKLING2_CUTE_DQ_DR")

        # Invalid shapes/dtypes/compile rejected (including non-multiple-of-32 S to prevent OOB sK garbage)
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=8, S=1025, E=64)) is False
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=8, S=1024, E=96)) is False
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=8, S=1024, E=16)) is False
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=8, S=1024, D=64, E=64)) is False
        assert dqdr.can_use_sm120_cute_dq_dr(*_make_tensors(B=8, S=1024, D_REL=32, E=64)) is False
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert dqdr.can_use_sm120_cute_dq_dr(*t_trans) is False

        # Mid-CUDA-Graph-capture guard (128x64 WS path for S >= 128, 32x32 fallback for S < 128)
        ws_cache_key = (torch.bfloat16, 128, 16, 3)
        with (
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.dict(dqdr._ws_dq_dr_compile_cache, {}, clear=True),
        ):
            assert dqdr.can_use_sm120_cute_dq_dr(*t_trans) is False
            dqdr._ws_dq_dr_compile_cache[ws_cache_key] = object()
            assert dqdr.can_use_sm120_cute_dq_dr(*t_trans) is True

        cache_key = (torch.bfloat16, 128, 16, 24, 3)
        t_small_s = _make_tensors(B=16, S=64, E=64, transposed_k=True)
        with (
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.dict(dqdr._dq_dr_compile_cache, {}, clear=True),
        ):
            assert dqdr.can_use_sm120_cute_dq_dr(*t_small_s) is False
            dqdr._dq_dr_compile_cache[cache_key] = object()
            assert dqdr.can_use_sm120_cute_dq_dr(*t_small_s) is True


@pytest.mark.skipif(shutil.which("cuobjdump") is None, reason="cuobjdump not available")
def test_cute_dq_dr_offline_sm120_sass_zero_spill() -> None:
    if not dqdr._check_cute_deps():
        pytest.skip("CuTe-DSL / quack dependencies not installed")

    with tempfile.TemporaryDirectory() as tmpdir:
        for dt in (torch.bfloat16, torch.float16):
            dump_dir = Path(tmpdir) / str(dt).split(".")[-1]
            dump_dir.mkdir(parents=True, exist_ok=True)
            dqdr.compile_sm120_cute_dq_dr(
                dtype=dt,
                head_dim=128,
                d_rel=16,
                num_heads=24,
                gqa_groups=3,
                extra_options=f"--keep-cubin --gpu-arch sm_120 --dump-dir {dump_dir}",
            )
            cubins = sorted(glob.glob(f"{dump_dir}/*.cubin"))
            assert cubins, f"No cubin emitted for {dt}"
            cubin = cubins[-1]
            res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
            sass = subprocess.check_output(["cuobjdump", "-sass", cubin], text=True)
            reg_m = re.search(r"REG:(\d+)", res)
            assert reg_m is not None and int(reg_m.group(1)) <= 128, f"{dt} REG too high: {res}"
            assert "STACK:0" in res and "LOCAL:0" in res, f"{dt} spill: {res}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"{dt} emitted STL"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"{dt} emitted LDL"
            assert len(re.findall(r"LDG\.E\.U16", sass)) == 0, f"{dt} emitted scalar LDG.E.U16"
            assert "LDGSTS" in sass and "LDSM" in sass and "HMMA" in sass

        for dt in (torch.bfloat16, torch.float16):
            ws_dir = Path(tmpdir) / f"ws_{str(dt).split('.')[-1]}"
            ws_dir.mkdir(parents=True, exist_ok=True)
            dqdr.compile_sm120_ws_dq_dr(
                dtype=dt,
                head_dim=128,
                d_rel=16,
                gqa_groups=3,
                extra_options=f"--keep-cubin --gpu-arch sm_120a --dump-dir {ws_dir}",
            )
            ws_cubins = sorted(glob.glob(f"{ws_dir}/*.cubin"))
            assert ws_cubins, f"No cubin emitted for ws {dt}"
            ws_cubin = ws_cubins[-1]
            res = subprocess.check_output(["cuobjdump", "-res-usage", ws_cubin], text=True)
            sass = subprocess.check_output(["cuobjdump", "-sass", ws_cubin], text=True)
            reg_m = re.search(r"REG:(\d+)", res)
            assert reg_m is not None and int(reg_m.group(1)) <= 168, f"ws {dt} REG too high: {res}"
            assert "STACK:0" in res and "LOCAL:0" in res, f"ws {dt} spill: {res}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"ws {dt} emitted STL"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"ws {dt} emitted LDL"
            assert "UTMALDG" in sass and "HMMA" in sass, f"ws {dt} missing TMA/HMMA"


def _warpspec_dqdr_tensors(B: int, S: int):
    """The twelve tensor arguments of the warp-spec factored ``dQ + dR`` eligibility check and launch, on CPU."""
    H, H_KV, D, D_REL, E = 1, 1, 128, 16, 64
    dtype = torch.bfloat16
    q = torch.empty((B, H, S, D), dtype=dtype)
    k = torch.empty((B, H_KV, S, D), dtype=dtype)
    v = torch.empty((B, H_KV, S, D), dtype=dtype)
    rel = torch.empty((B, S, H, D_REL), dtype=dtype)
    proj = torch.empty((D_REL, E), dtype=dtype)
    do = torch.empty((B, S, H, D), dtype=dtype)
    lse = torch.empty((B, H, S), dtype=torch.float32)
    delta = torch.empty((B, H, S), dtype=torch.float32)
    dq = torch.empty((B, H, S, D), dtype=dtype)
    dr = torch.empty((B, S, H, D_REL), dtype=dtype)
    fk = torch.zeros((B, S), dtype=torch.int32)
    valid = torch.ones((B, S), dtype=torch.int8)
    return q, k, v, rel, proj, do, lse, delta, dq, dr, fk, valid


def test_warpspec_factored_dqdr_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_DQDR", raising=False)

    def _can_use(*, B=1, S, interior_fast=False, **kwargs):
        return dqdr.can_use_sm120_warpspec_factored_dq_dr(
            *_warpspec_dqdr_tensors(B, S), window_fits_extent=False, interior_fast=interior_fast, **kwargs
        )

    assert _can_use(S=8192) is False
    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(dqdr, "is_sm120_gpu", return_value=True),
        mock.patch.object(dqdr, "_check_warpspec_dqdr_deps", return_value=True),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        for raw in (None, "auto"):
            if raw is None:
                monkeypatch.delenv("HALO_INKLING2_WARPSPEC_DQDR", raising=False)
            else:
                monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DQDR", raw)
            assert _can_use(S=4096) is False
            assert _can_use(S=8191) is False
            assert _can_use(B=8, S=1024) is False
            assert _can_use(S=4096, auto_min_seq=2048) is True
            assert _can_use(S=2048, auto_min_seq=2048) is True
            assert _can_use(S=2047, auto_min_seq=2048) is False
            assert _can_use(S=8192) is True
            assert _can_use(S=16384) is True
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DQDR", "on")
        assert _can_use(S=1024) is True
        assert _can_use(S=1024, auto_min_seq=8192) is True

        # A capture admits only the warm variant the caller names, whatever the knob says.
        monkeypatch.setenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", "0")
        with (
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.dict(dqdr._warpspec_dqdr_compile_cache, {}, clear=True),
        ):
            assert _can_use(S=8192, interior_fast=True) is False
            dqdr._warpspec_dqdr_compile_cache[(torch.bfloat16, 128, 16, 1, False, True, True)] = object()
            assert _can_use(S=8192, interior_fast=True) is True
            assert _can_use(S=8192, interior_fast=False) is False
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DQDR", "off")
        assert _can_use(S=8192) is False
        assert _can_use(S=8192, auto_min_seq=1) is False


def test_warpspec_factored_dqdr_launch_takes_the_callers_interior_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """The launch compiles the variant the caller names, not the one ``HALO_INKLING_ATTN_DQ_INTERIOR_FAST`` names."""
    monkeypatch.setenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", "0")
    compiled = mock.Mock()
    with mock.patch.object(dqdr, "compile_sm120_warpspec_factored_dq_dr", compiled):
        dqdr.launch_sm120_warpspec_factored_dq_dr(
            *_warpspec_dqdr_tensors(B=1, S=8192), 1.0, window_fits_extent=False, interior_fast=True
        )
    assert compiled.call_args.kwargs == {
        "dtype": torch.bfloat16,
        "head_dim": 128,
        "d_rel": 16,
        "gqa_groups": 1,
        "window_fits_extent": False,
        "has_valid_mask": True,
        "interior_fast": True,
    }


def test_warpspec_factored_dqdr_warmup_covers_sliding_full_and_valid_mask_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_DQDR", raising=False)
    monkeypatch.delenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raising=False)
    compiled: list[tuple[bool, bool, bool]] = []

    def _fake_compile(**kwargs):
        compiled.append((kwargs["window_fits_extent"], kwargs["has_valid_mask"], kwargs["interior_fast"]))
        return object()

    def _expected(interior_fast):
        return [
            (window_fits_extent, has_valid_mask, interior_fast)
            for window_fits_extent in (True, False)
            for has_valid_mask in (False, True)
        ]

    with (
        mock.patch.object(dqdr, "is_sm120_gpu", return_value=True),
        mock.patch.object(dqdr, "_check_warpspec_dqdr_deps", return_value=True),
        mock.patch.object(dqdr, "compile_sm120_warpspec_factored_dq_dr", side_effect=_fake_compile),
    ):
        dqdr.warm_sm120_warpspec_factored_dq_dr(
            dtype=torch.bfloat16, head_dim=128, d_rel=16, gqa_groups=3, device=torch.device("cpu")
        )
        assert compiled == _expected(False) + _expected(True)
        for raw, interior_fast in (("on", True), ("off", False)):
            compiled.clear()
            monkeypatch.setenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raw)
            dqdr.warm_sm120_warpspec_factored_dq_dr(
                dtype=torch.bfloat16, head_dim=128, d_rel=16, gqa_groups=3, device=torch.device("cpu")
            )
            assert compiled == _expected(interior_fast)


def _factored_backward_context(
    seq_len: int, *, window_fits_extent: bool, ring_mode: str
) -> tuple[SimpleNamespace, torch.Tensor]:
    """A saved factored-attention backward on CPU whose every input needs a gradient: its context and ``grad_out``."""
    B, H, H_KV, S, D, D_REL, E = 1, 2, 1, seq_len, 128, 16, 1024
    dtype = torch.bfloat16
    query = torch.empty((B, H, S, D), dtype=dtype)
    key = torch.empty((B, H_KV, S, D), dtype=dtype)
    value = torch.empty((B, H_KV, S, D), dtype=dtype)
    rel_states = torch.empty((B, S, H, D_REL), dtype=dtype)
    proj = torch.empty((D_REL, E), dtype=dtype)
    sinks_3d = torch.empty((B, H, S), dtype=dtype)
    out = torch.empty((B, S, H, D), dtype=dtype)
    lse = torch.empty((B, H, S), dtype=torch.float32)
    first_k = torch.zeros((B, S), dtype=torch.int32)
    last_q = torch.full((B, S), S - 1, dtype=torch.int32)
    grad_out = torch.empty((B, S, H, D), dtype=dtype)
    ctx = SimpleNamespace(
        saved_tensors=(
            query,
            key,
            value,
            rel_states,
            proj,
            sinks_3d,
            out,
            lse,
            first_k,
            last_q,
            torch.empty(0, dtype=torch.int8),
            torch.empty(0, dtype=dtype),
        ),
        has_valid=False,
        has_saved_bias=False,
        used_nvfp4_warpspec=False,
        ring_mode=ring_mode,
        scaling=D**-0.5,
        window_fits_extent=window_fits_extent,
        needs_input_grad=(
            True,
            True,
            True,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
        ),
    )
    return ctx, grad_out


class _RecordingKernel:
    """A stand-in for a Triton kernel that records the keyword arguments of each launch and launches nothing."""

    def __init__(self, name: str, events: list[tuple[str, dict]]) -> None:
        self._name = name
        self._events = events

    def __getitem__(self, _grid):
        return lambda *args, **kwargs: self._events.append((self._name, kwargs))


@contextmanager
def _environ_writes_recorded() -> Iterator[list[str]]:
    """The names of the variables set in or deleted from ``os.environ`` inside the block."""
    writes: list[str] = []
    environ_type = type(os.environ)
    setitem, delitem = environ_type.__setitem__, environ_type.__delitem__

    def _setitem(environ, name, value):
        writes.append(name)
        setitem(environ, name, value)

    def _delitem(environ, name):
        writes.append(name)
        delitem(environ, name)

    with (
        mock.patch.object(environ_type, "__setitem__", _setitem),
        mock.patch.object(environ_type, "__delitem__", _delitem),
    ):
        yield writes


def test_resolve_warpspec_dqdr_min_seq_lowers_the_floor_for_full_attention_only(monkeypatch):
    pytest.importorskip("triton")

    from halo.models.attention import inkling2_relative_triton as irt  # noqa: PLC0415

    monkeypatch.delenv("HALO_ATTN_FULL_DQDR_MIN_SEQ", raising=False)
    assert irt.resolve_warpspec_dqdr_min_seq(window_fits_extent=False) == 2048
    assert irt.resolve_warpspec_dqdr_min_seq(window_fits_extent=True) == 8192
    for raw, expected in (("4096", 4096), ("8192", 8192), ("16384", 8192)):
        monkeypatch.setenv("HALO_ATTN_FULL_DQDR_MIN_SEQ", raw)
        assert irt.resolve_warpspec_dqdr_min_seq(window_fits_extent=False) == expected
        assert irt.resolve_warpspec_dqdr_min_seq(window_fits_extent=True) == 8192


@pytest.mark.parametrize(
    ("seq_len", "window_fits_extent", "ring_mode", "full_min_seq", "dq_interior_fast", "expected", "interior_fast"),
    [
        (2048, False, "slot", None, None, "warp", True),
        (4096, False, "slot", None, None, "warp", True),
        (2048, False, "slot", None, "0", "warp", False),
        (4096, False, "slot", None, "1", "warp", True),
        (8192, False, "slot", None, None, "warp", True),
        (2048, False, "slot", "8192", None, "triton", None),
        (4096, False, "slot", "8192", None, "triton", None),
        (2048, False, "slot", "16384", None, "triton", None),
        (2048, True, "slot", None, None, "ds_reuse", None),
        (1024, True, "off", None, None, "ds_reuse", None),
    ],
)
def test_full_attention_dqdr_floor_dispatch(
    monkeypatch, seq_len, window_fits_extent, ring_mode, full_min_seq, dq_interior_fast, expected, interior_fast
):
    """From its floor a full-attention row runs the warp-spec `dQ + dR` and skips `bias_prod`; a sliding row, a
    1024-token row and `HALO_ATTN_FULL_DQDR_MIN_SEQ=8192` keep the dispatch they had. The backward hands its eligibility
    check and its launch one `interior_fast`, and writes no environment variable."""
    pytest.importorskip("triton")
    from halo.models.attention import inkling2_relative_triton as irt  # noqa: PLC0415

    monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DQDR", "auto")
    monkeypatch.delenv("HALO_INKLING2_REUSE_DS", raising=False)
    monkeypatch.delenv("HALO_INKLING_CUTE_FULL_DQ", raising=False)
    monkeypatch.delenv("HALO_INKLING2_RING_BIAS", raising=False)
    monkeypatch.delenv("HALO_ATTN_FULL_DQDR_MIN_SEQ", raising=False)
    monkeypatch.delenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raising=False)
    if full_min_seq is not None:
        monkeypatch.setenv("HALO_ATTN_FULL_DQDR_MIN_SEQ", full_min_seq)
    if dq_interior_fast is not None:
        monkeypatch.setenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", dq_interior_fast)
    ctx, grad_out = _factored_backward_context(seq_len, window_fits_extent=window_fits_extent, ring_mode=ring_mode)
    events: list[tuple[str, dict]] = []
    interior_fast_seen: list[bool] = []
    auto_min_seen: list[int] = []

    def _dqdr_eligible(query, *args, **kwargs):
        interior_fast_seen.append(kwargs["interior_fast"])
        auto_min_seen.append(kwargs["auto_min_seq"])
        return query.shape[-2] >= kwargs["auto_min_seq"]

    def _record(name, seen=None):
        def _launch(query, *args, **kwargs):
            if seen is not None:
                seen.append(kwargs["interior_fast"])
            events.append((name, kwargs))

        return mock.MagicMock(side_effect=_launch)

    with (
        _environ_writes_recorded() as environ_writes,
        mock.patch.object(irt, "_inkling2_attn_bwd_preprocess_kernel", _RecordingKernel("preprocess", [])),
        mock.patch.object(irt, "_inkling2_attn_bwd_dq_kernel", _RecordingKernel("bwd_dq", events)),
        mock.patch.object(irt, "can_use_sm120_warpspec_factored_dq_dr", side_effect=_dqdr_eligible),
        mock.patch.object(irt, "can_use_sm120_warpspec_factored_dkdv", return_value=True),
        mock.patch.object(irt, "can_use_sm120_cute_dq_dr", return_value=True),
        mock.patch.object(irt, "launch_sm120_warpspec_factored_dkdv", _record("dkdv")),
        mock.patch.object(irt, "launch_sm120_warpspec_factored_dq_dr", _record("dqdr", interior_fast_seen)),
        mock.patch.object(irt, "launch_sm120_cute_dq_dr", _record("cute_dq_dr")),
        mock.patch.object(irt, "_launch_causal_panel_bias_prod", _record("bias_prod")),
        mock.patch.object(irt, "_launch_causal_panel_dr_contract", _record("dr_contract")),
    ):
        grads = irt._Inkling2RelativeTritonFactoredFn.backward(ctx, grad_out)
    assert environ_writes == [], f"the backward wrote environment variables: {environ_writes}"

    dkdv = ("dkdv", {"window_fits_extent": window_fits_extent, "write_ds": expected == "ds_reuse"})
    if expected == "ds_reuse":
        assert events == [dkdv, ("cute_dq_dr", {})]
        assert auto_min_seen == []
    elif expected == "warp":
        assert events == [dkdv, ("dqdr", {"window_fits_extent": False, "interior_fast": interior_fast})]
        assert auto_min_seen == [2048]
        assert interior_fast_seen == [interior_fast] * 2
    else:
        assert [name for name, _ in events] == ["bias_prod", "dkdv", "bwd_dq", "dr_contract"]
        assert events[1] == dkdv
        assert events[2][1]["INTERIOR_FAST"] is False
        assert auto_min_seen == [8192], "8192 and any larger floor keep the 8192 gate"
    assert grads[0] is not None and grads[1] is not None and grads[2] is not None and grads[3] is not None


@pytest.mark.parametrize(
    ("mode", "seq_len", "use_ds_reuse"),
    [("on", 1024, False), ("on", 4096, False), ("auto", 4096, True), ("auto", 8191, True), ("auto", 8192, False)],
)
def test_warpspec_dqdr_dispatch_respects_mode_and_sequence_threshold(monkeypatch, mode, seq_len, use_ds_reuse):
    pytest.importorskip("triton")
    from halo.models.attention import inkling2_relative_triton as irt  # noqa: PLC0415

    monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DQDR", mode)
    monkeypatch.delenv("HALO_INKLING2_REUSE_DS", raising=False)
    monkeypatch.delenv("HALO_INKLING_CUTE_FULL_DQ", raising=False)
    monkeypatch.delenv("HALO_INKLING2_RING_BIAS", raising=False)
    monkeypatch.delenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raising=False)

    ctx, grad_out = _factored_backward_context(seq_len, window_fits_extent=True, ring_mode="slot")

    events: list[tuple[str, dict]] = []

    class _NoOpKernel:
        def __getitem__(self, _grid):
            return lambda *args, **kwargs: None

    with (
        mock.patch.object(irt, "_inkling2_attn_bwd_preprocess_kernel", _NoOpKernel()),
        mock.patch.object(irt, "can_use_sm120_warpspec_factored_dq_dr", return_value=True),
        mock.patch.object(irt, "can_use_sm120_warpspec_factored_dkdv", return_value=True),
        mock.patch.object(irt, "can_use_sm120_cute_dq_dr", return_value=True),
        mock.patch.object(
            irt,
            "launch_sm120_warpspec_factored_dkdv",
            side_effect=lambda *args, **kwargs: events.append(("dkdv", kwargs)),
        ),
        mock.patch.object(
            irt,
            "launch_sm120_warpspec_factored_dq_dr",
            side_effect=lambda *args, **kwargs: events.append(("dqdr", kwargs)),
        ),
        mock.patch.object(
            irt,
            "launch_sm120_cute_dq_dr",
            side_effect=lambda *args, **kwargs: events.append(("cute_dq_dr", kwargs)),
        ),
        mock.patch.object(
            irt,
            "_launch_causal_panel_bias_prod",
            side_effect=AssertionError("bias_prod should be skipped when both factored dkdv and dqdr run"),
        ),
    ):
        grads = irt._Inkling2RelativeTritonFactoredFn.backward(ctx, grad_out)

    if use_ds_reuse:
        assert events == [
            ("dkdv", {"window_fits_extent": True, "write_ds": True}),
            ("cute_dq_dr", {}),
        ]
    else:
        assert events == [
            ("dkdv", {"window_fits_extent": True, "write_ds": False}),
            ("dqdr", {"window_fits_extent": True, "interior_fast": seq_len >= 8192}),
        ]
    assert grads[0] is not None and grads[1] is not None and grads[2] is not None and grads[3] is not None


def test_warpspec_factored_dqdr_offline_sm120a_sass_zero_spill() -> None:
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not found in PATH")
    if not dqdr._check_cute_deps():
        pytest.skip("CuTe-DSL / quack dependencies not installed")

    with tempfile.TemporaryDirectory() as tmpdir:
        for wfe in (False, True):
            dump_dir = Path(tmpdir) / f"wfe_{int(wfe)}"
            dump_dir.mkdir(parents=True, exist_ok=True)
            dqdr.compile_sm120_warpspec_factored_dq_dr(
                dtype=torch.bfloat16,
                head_dim=128,
                d_rel=16,
                gqa_groups=3,
                window_fits_extent=wfe,
                has_valid_mask=True,
                interior_fast=False,
                extra_options=f"--keep-cubin --gpu-arch sm_120a --dump-dir {dump_dir}",
            )
            cubins = sorted(glob.glob(f"{dump_dir}/*.cubin"))
            assert cubins, f"No cubin emitted for wfe={wfe}"
            cubin = cubins[-1]
            res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
            sass = subprocess.check_output(["cuobjdump", "-sass", cubin], text=True)
            reg_m = re.search(r"REG:(\d+)", res)
            assert reg_m is not None and int(reg_m.group(1)) <= 168, f"wfe={wfe} REG too high: {res}"
            assert "STACK:0" in res and "LOCAL:0" in res, f"wfe={wfe} spill: {res}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"wfe={wfe} emitted STL"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"wfe={wfe} emitted LDL"
            assert "UTMALDG" in sass and "HMMA" in sass and "SETMAXREG" in sass


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
