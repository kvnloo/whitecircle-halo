import importlib
import logging
import os

import pytest

import halo.env as env_mod
from halo.env import env_flag, env_float, env_int, env_non_negative_int, env_positive_float, env_positive_int, env_str
from tests.common.repo import probe_findings

_THREADS_MARKER = "TORCH_THREADS:"

_VARS = ("HALO_TEST_A", "HALO_TEST_B")


def _clear():
    for v in _VARS:
        os.environ.pop(v, None)


def setup_function(_):
    _clear()


def teardown_function(_):
    _clear()


def test_env_flag_truthiness():
    for truthy in ("1", "true", "TRUE", "Yes", "on"):
        os.environ["HALO_TEST_A"] = truthy
        assert env_flag("HALO_TEST_A") is True
    for falsy in ("0", "false", "FALSE", "No", "off", " off "):
        os.environ["HALO_TEST_A"] = falsy
        assert env_flag("HALO_TEST_A", default=True) is False


def test_env_flag_typo_keeps_the_default_and_warns_once_per_name(monkeypatch, caplog):
    """A typo must not flip a default-on knob off, and a flag read on every call must not warn on every call."""
    monkeypatch.setattr(env_mod, "_warned_flags", set())
    os.environ["HALO_TEST_A"] = "ture"
    os.environ["HALO_TEST_B"] = "banana"
    with caplog.at_level(logging.WARNING, logger=env_mod.__name__):
        assert env_flag("HALO_TEST_A", default=True) is True
        assert env_flag("HALO_TEST_A", default=True) is True
        assert env_flag("HALO_TEST_B", default=False) is False
    warned = [record.getMessage() for record in caplog.records]
    assert len(warned) == 2, warned
    assert "HALO_TEST_A='ture'" in warned[0] and "using True" in warned[0]
    assert "HALO_TEST_B='banana'" in warned[1] and "using False" in warned[1]


def test_env_flag_default_when_absent():
    assert env_flag("HALO_TEST_A") is False
    assert env_flag("HALO_TEST_A", default=True) is True


@pytest.mark.parametrize(
    ("variable", "reader", "default"),
    [
        ("HALO_INKLING_DKDV_LPT", env_mod.inkling_dkdv_lpt_enabled, True),
        ("HALO_INKLING_DKDV_INTERIOR_FAST", env_mod.inkling_dkdv_interior_fast_enabled, True),
        ("HALO_INKLING_ATTN_FWD_INTERIOR_FAST", env_mod.inkling_attn_fwd_interior_fast_enabled, True),
        ("HALO_SOFTCAP_CE_AMAX_OPT", env_mod.softcap_ce_amax_opt_enabled, True),
    ],
)
def test_inkling_exact_math_fast_path_defaults_and_overrides(monkeypatch, variable, reader, default):
    monkeypatch.delenv(variable, raising=False)
    assert reader() is default
    for raw, expected in (("1", True), ("0", False), ("off", False)):
        monkeypatch.setenv(variable, raw)
        assert reader() is expected


def test_host_prologue_overlap_default_and_overrides(monkeypatch):
    monkeypatch.delenv("HALO_HOST_PROLOGUE_OVERLAP", raising=False)
    assert env_mod.host_prologue_overlap_enabled() is True
    for raw, expected in (("1", True), ("0", False), ("off", False)):
        monkeypatch.setenv("HALO_HOST_PROLOGUE_OVERLAP", raw)
        assert env_mod.host_prologue_overlap_enabled() is expected


@pytest.mark.parametrize(("seq_len", "auto_expected"), [(4096, False), (8191, False), (8192, True), (16384, True)])
def test_inkling_dq_interior_fast_auto_threshold_and_overrides(monkeypatch, seq_len, auto_expected):
    for raw in (None, "auto"):
        if raw is None:
            monkeypatch.delenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raising=False)
        else:
            monkeypatch.setenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raw)
        assert env_mod.inkling_attn_dq_interior_fast_enabled(seq_len) is auto_expected
    for raw, expected in (("1", True), ("on", True), ("0", False), ("off", False)):
        monkeypatch.setenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raw)
        assert env_mod.inkling_attn_dq_interior_fast_enabled(seq_len) is expected


def test_inkling_attn_full_dqdr_floor_defaults_to_2048_and_reads_an_override(monkeypatch):
    """The full-attention floor is 2048 unset, reads another value, and falls back on `0`, a negative or a non-integer."""
    monkeypatch.delenv("HALO_ATTN_FULL_DQDR_MIN_SEQ", raising=False)
    assert env_mod.inkling_attn_full_dqdr_min_seq() == 2048
    monkeypatch.setenv("HALO_ATTN_FULL_DQDR_MIN_SEQ", "8192")
    assert env_mod.inkling_attn_full_dqdr_min_seq() == 8192
    for raw in ("0", "-1", "not-an-int"):
        monkeypatch.setenv("HALO_ATTN_FULL_DQDR_MIN_SEQ", raw)
        assert env_mod.inkling_attn_full_dqdr_min_seq() == 2048


@pytest.mark.parametrize(
    ("variable", "reader", "default"),
    [
        ("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", env_mod.moe_fused_glu_fwd_epilogue_enabled, True),
        ("HALO_MOE_FUSED_GLU_FWD_ALLOW_BF16", env_mod.moe_fused_glu_fwd_allow_bf16, False),
    ],
)
def test_moe_fused_glu_fwd_epilogue_defaults_and_overrides(monkeypatch, variable, reader, default):
    """The epilogue is on by default, the BF16-save opt-in stays off, and `0`/`off` turns either one off."""
    monkeypatch.delenv(variable, raising=False)
    assert reader() is default
    for raw, expected in (("1", True), ("on", True), ("0", False), ("off", False), ("false", False)):
        monkeypatch.setenv(variable, raw)
        assert reader() is expected


def test_fused_msg_gate_floor_defaults_to_1024_and_reads_an_override(monkeypatch):
    """The message-gate floor is 1024 unset, reads another value, and falls back on `0`, a negative or a non-integer."""
    monkeypatch.delenv("HALO_FUSED_MSG_GATE_MIN_TOKENS", raising=False)
    assert env_mod.fused_msg_gate_min_tokens() == 1024
    monkeypatch.setenv("HALO_FUSED_MSG_GATE_MIN_TOKENS", "2048")
    assert env_mod.fused_msg_gate_min_tokens() == 2048
    for raw in ("0", "-1", "not-an-int"):
        monkeypatch.setenv("HALO_FUSED_MSG_GATE_MIN_TOKENS", raw)
        assert env_mod.fused_msg_gate_min_tokens() == 1024


@pytest.mark.parametrize(
    ("variable", "reader"),
    [
        ("HALO_FUSED_QKV_POST_MIN_TOKENS", env_mod.fused_qkv_post_min_tokens),
        ("HALO_INKLING_SHORT_CONV_V2_MIN_TOKENS", env_mod.inkling_short_conv_v2_min_tokens),
    ],
)
def test_fused_qkv_post_and_short_conv_floors_default_to_1024_and_read_an_override(monkeypatch, variable, reader):
    """Each floor is 1024 unset, reads another value, and falls back on `0`, a negative or a non-integer."""
    monkeypatch.delenv(variable, raising=False)
    assert reader() == 1024
    monkeypatch.setenv(variable, "2048")
    assert reader() == 2048
    for raw in ("0", "-1", "not-an-int"):
        monkeypatch.setenv(variable, raw)
        assert reader() == 1024


def test_dense_mxfp8_floor_defaults_to_2048_and_reads_an_override(monkeypatch):
    """The MXFP8 dense floor is 2048 unset and reads another value."""
    monkeypatch.delenv("HALO_DENSE_MXFP8_MIN_TOKENS", raising=False)
    assert env_mod.dense_mxfp8_min_tokens() == 2048
    monkeypatch.setenv("HALO_DENSE_MXFP8_MIN_TOKENS", "4096")
    assert env_mod.dense_mxfp8_min_tokens() == 4096


def test_router_fwd_opt_default_on_and_overrides(monkeypatch):
    """The async-copy, packed-key router forward is on by default; `0` and `off` keep the scalar-load kernel."""
    monkeypatch.delenv("HALO_ROUTER_FWD_OPT", raising=False)
    assert env_mod.router_fwd_opt_enabled() is True
    for raw, expected in (("1", True), ("on", True), ("0", False), ("off", False), ("false", False)):
        monkeypatch.setenv("HALO_ROUTER_FWD_OPT", raw)
        assert env_mod.router_fwd_opt_enabled() is expected


def test_inkling_dense_fwd_nvfp4_env_helpers(monkeypatch):
    for var in (
        "HALO_INKLING_DENSE_FWD_NVFP4",
        "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE",
        "HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4_AMAX",
    ):
        monkeypatch.delenv(var, raising=False)
    assert env_mod.inkling_dense_fwd_nvfp4_mode() == "plain"
    assert env_mod.inkling_dense_fwd_nvfp4_scope() == "qkv_interior"
    assert env_mod.inkling_dense_fwd_nvfp4_min_tokens() == 4096
    assert env_mod.inkling_dense_fwd_nvfp4_amax_mode() == "exact"

    for raw, expected in (("plain", "plain"), ("rht16", "rht16"), ("rht", "rht16"), ("off", "off"), ("0", "off")):
        monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", raw)
        assert env_mod.inkling_dense_fwd_nvfp4_mode() == expected
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "invalid_mode")
    with pytest.raises(ValueError):
        env_mod.inkling_dense_fwd_nvfp4_mode()

    for raw, expected in (
        ("all", "all"),
        ("qkv", "qkv"),
        ("o", "o"),
        ("o_proj", "o"),
        ("interior", "interior"),
        ("qkv_interior", "qkv_interior"),
        ("core_all", "core_all"),
        ("core_qkv", "core_qkv"),
        ("qkv_skip4", "qkv_skip4"),
    ):
        monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", raw)
        assert env_mod.inkling_dense_fwd_nvfp4_scope() == expected
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "bad_scope")
    with pytest.raises(ValueError, match="qkv_skip4"):
        env_mod.inkling_dense_fwd_nvfp4_scope()

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS", "8192")
    assert env_mod.inkling_dense_fwd_nvfp4_min_tokens() == 8192
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_AMAX", "delayed")
    assert env_mod.inkling_dense_fwd_nvfp4_amax_mode() == "delayed"


def test_env_flag_empty_value_falls_back_to_default():
    """Compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name empty; reading that as False would
    disable every default-on knob."""
    for empty in ("", "   ", "\t"):
        os.environ["HALO_TEST_A"] = empty
        assert env_flag("HALO_TEST_A", default=True) is True
        assert env_flag("HALO_TEST_A", default=False) is False


def test_env_int_parse_and_fallback():
    os.environ["HALO_TEST_A"] = "42"
    assert env_int("HALO_TEST_A", 0) == 42
    assert env_int("HALO_TEST_B", 7) == 7
    os.environ["HALO_TEST_A"] = "not-an-int"
    assert env_int("HALO_TEST_A", 7) == 7


def test_env_float_parse_and_fallback():
    os.environ["HALO_TEST_A"] = "1.5"
    assert env_float("HALO_TEST_A", 0.0) == 1.5
    assert env_float("HALO_TEST_B", 2.5) == 2.5
    os.environ["HALO_TEST_A"] = "nope"
    assert env_float("HALO_TEST_A", 2.5) == 2.5


def test_env_positive_helpers_reject_non_positive_values():
    """A 0 or negative timeout would expire on entry, silently disarming the watchdog it configures."""
    for value in ("0", "-3"):
        os.environ["HALO_TEST_A"] = value
        assert env_positive_int("HALO_TEST_A", 7) == 7
        assert env_positive_float("HALO_TEST_A", 2.5) == 2.5
    os.environ["HALO_TEST_A"] = "-0.5"
    assert env_positive_float("HALO_TEST_A", 2.5) == 2.5


def test_env_positive_helpers_accept_positive_values():
    os.environ["HALO_TEST_A"] = "42"
    assert env_positive_int("HALO_TEST_A", 7) == 42
    os.environ["HALO_TEST_A"] = "1.5"
    assert env_positive_float("HALO_TEST_A", 2.5) == 1.5
    assert env_positive_int("HALO_TEST_B", 7) == 7
    assert env_positive_float("HALO_TEST_B", 2.5) == 2.5


def test_env_non_negative_int_keeps_zero_and_refuses_a_negative(caplog):
    """``0`` means auto or off; a negative is truthy, so a caller's ``if value:`` would act on it."""
    for value, expected in (("0", 0), ("3", 3)):
        os.environ["HALO_TEST_A"] = value
        assert env_non_negative_int("HALO_TEST_A", 7) == expected
    assert not caplog.records
    os.environ["HALO_TEST_A"] = "-1"
    with caplog.at_level(logging.WARNING, logger=env_mod.__name__):
        assert env_non_negative_int("HALO_TEST_A", 7) == 7
    assert "HALO_TEST_A=-1" in caplog.text and "using 7" in caplog.text


@pytest.mark.parametrize(("raw", "expected"), [("0", 1), ("3", 3)])
def test_the_package_import_applies_a_valid_thread_count_only(monkeypatch, raw, expected):
    """A non-positive count would raise from ``torch.set_num_threads`` at ``import halo``."""
    monkeypatch.setenv("HALO_TORCH_NUM_THREADS", raw)
    script = f"import halo, torch; print({_THREADS_MARKER!r} + str(torch.get_num_threads()))"
    assert probe_findings(script, _THREADS_MARKER) == [str(expected)]


def test_env_number_empty_value_falls_back_silently():
    """Reading an empty value as malformed would warn on every rank at import, for a variable nobody set."""
    for empty in ("", "   ", "\t"):
        os.environ["HALO_TEST_A"] = empty
        assert env_int("HALO_TEST_A", 7) == 7
        assert env_float("HALO_TEST_A", 2.5) == 2.5


def test_env_str_present_absent_and_empty():
    assert env_str("HALO_TEST_A") is None
    assert env_str("HALO_TEST_A", "fallback") == "fallback"
    # A set empty string is returned as-is (os.environ.get semantics); falling through to the default would make a
    # chain skip a real value.
    os.environ["HALO_TEST_A"] = ""
    assert env_str("HALO_TEST_A", "fallback") == ""
    os.environ["HALO_TEST_A"] = "value"
    assert env_str("HALO_TEST_A", "fallback") == "value"


def test_env_str_nested_fallback_chain():
    def resolve():
        return env_str("HALO_TEST_A", env_str("HALO_TEST_B", "home-default"))

    assert resolve() == "home-default"
    os.environ["HALO_TEST_B"] = "legacy"
    assert resolve() == "legacy"
    os.environ["HALO_TEST_A"] = "primary"
    assert resolve() == "primary"


def test_data_path_derives_from_scratch_root():
    os.environ.pop("HALO_DATA_ROOT", None)
    mod = importlib.reload(env_mod)
    try:
        assert os.path.join(os.path.expanduser("~"), ".cache", "halo") == mod.HALO_DATA_ROOT
        assert not mod.HALO_DATA_ROOT.startswith("/mnt")
        assert mod.data_path("s3_datasets") == os.path.join(mod.HALO_DATA_ROOT, "s3_datasets")
        assert mod.data_path("profiling", "torch") == os.path.join(mod.HALO_DATA_ROOT, "profiling", "torch")

        os.environ["HALO_DATA_ROOT"] = "/scratch/big"
        mod = importlib.reload(env_mod)
        assert mod.data_path("s3_datasets") == "/scratch/big/s3_datasets"
        assert mod.data_path("profiling", "memory") == "/scratch/big/profiling/memory"
    finally:
        os.environ.pop("HALO_DATA_ROOT", None)
        importlib.reload(env_mod)  # restore the module-level constant for other tests


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
