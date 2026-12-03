"""CPU gating and offline sm_120a CuTe-DSL SASS checks for Wave 5 MoE P4 direct BF16x2 scatter-add epilogue."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

import pytest
import torch

import halo.kernels.sm120_nvfp4_grouped_mm as gmm


def test_scatter_epilogue_env_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HALO_MOE_SCATTER_EPILOGUE modes (auto/both/bwd/off) and auto bwd M>=16384 / fwd M>=131072 thresholds."""
    monkeypatch.setattr(gmm, "_is_sm120_cuda_device", lambda _dev=None: True)

    monkeypatch.delenv("HALO_MOE_SCATTER_EPILOGUE", raising=False)
    assert gmm.moe_scatter_epilogue_mode() == "auto"
    assert not gmm.moe_scatter_epilogue_fwd_enabled(None, 8192)
    assert not gmm.moe_scatter_epilogue_fwd_enabled(None, 16384)
    assert not gmm.moe_scatter_epilogue_fwd_enabled(None, 81920)
    assert gmm.moe_scatter_epilogue_fwd_enabled(None, 131072)
    assert gmm.moe_scatter_epilogue_fwd_enabled(None, 262144)
    assert gmm.moe_scatter_epilogue_bwd_enabled(None)
    assert not gmm.moe_scatter_epilogue_bwd_enabled(None, 8192)
    assert gmm.moe_scatter_epilogue_bwd_enabled(None, 16384)

    monkeypatch.setenv("HALO_MOE_SCATTER_EPILOGUE", "bwd")
    assert gmm.moe_scatter_epilogue_mode() == "bwd"
    assert not gmm.moe_scatter_epilogue_fwd_enabled(None, 65536)
    assert gmm.moe_scatter_epilogue_bwd_enabled(None, 8192)

    monkeypatch.setenv("HALO_MOE_SCATTER_EPILOGUE", "both")
    assert gmm.moe_scatter_epilogue_mode() == "both"
    assert gmm.moe_scatter_epilogue_fwd_enabled(None, 8192)
    assert not gmm.moe_scatter_epilogue_fwd_enabled(None, 0)
    assert gmm.moe_scatter_epilogue_bwd_enabled(None, 8192)

    monkeypatch.setenv("HALO_MOE_SCATTER_EPILOGUE", "off")
    assert gmm.moe_scatter_epilogue_mode() == "off"
    assert not gmm.moe_scatter_epilogue_fwd_enabled(None, 65536)
    assert not gmm.moe_scatter_epilogue_bwd_enabled(None)

    monkeypatch.setattr(gmm, "_is_sm120_cuda_device", lambda _dev=None: False)
    monkeypatch.setenv("HALO_MOE_SCATTER_EPILOGUE", "both")
    assert not gmm.moe_scatter_epilogue_fwd_enabled(torch.device("cpu"), 65536)
    assert not gmm.moe_scatter_epilogue_bwd_enabled(torch.device("cpu"))


def test_scatter_bf16_sm120a_offline_compile_and_sass() -> None:
    """Offline sm_120a CuTe-DSL compile + SASS audit: REDG.E.ADD.BF16x2, 0 ATOMG, LOCAL:0, STACK<=16."""
    if not gmm._HAS_QUACK_SM120_EPI:
        pytest.skip("quack SM120 epilogue unavailable")
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump unavailable")

    script = r"""
import glob, os, subprocess, sys
import halo.kernels.sm120_nvfp4_grouped_mm as gmm

has_rw = bool(int(sys.argv[1]))
dump_dir = os.environ["CUTE_DSL_DUMP_DIR"]
cuobjdump = os.environ["CUOBJDUMP_BIN"]
compiled = gmm._get_or_compile_scatter_bf16_nvfp4_sm120(has_rw, True)
assert compiled is not None
cubins = glob.glob(os.path.join(dump_dir, "*.cubin"))
assert cubins, f"no cubin dumped in {dump_dir}"
res = subprocess.check_output([cuobjdump, "-res-usage", cubins[0]], text=True)
sass = subprocess.check_output([cuobjdump, "-sass", cubins[0]], text=True)
assert "LOCAL:0" in res, res
assert "REG:168" in res, res
redg = sum(1 for line in sass.splitlines() if "REDG.E.ADD.BF16x2" in line)
atomg = sum(1 for line in sass.splitlines() if "ATOMG" in line)
assert redg == 64, f"expected 64 REDG.E.ADD.BF16x2 (has_rw={has_rw}), got {redg}"
assert atomg == 0, f"expected 0 ATOMG (has_rw={has_rw}), got {atomg}"
print(f"SCATTER_BF16_SM120A_SASS_OK_{int(has_rw)}")
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
        tf.write(script)
        script_path = tf.name
    try:
        for has_rw in (True, False):
            with tempfile.TemporaryDirectory() as tmpdir:
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["CUTE_DSL_ARCH"] = "sm_120a"
                env["QUACK_ARCH"] = "sm_120a"
                env["CUTE_DSL_KEEP_CUBIN"] = "1"
                env["CUTE_DSL_DUMP_DIR"] = tmpdir
                env["CUOBJDUMP_BIN"] = cuobjdump
                res = subprocess.run(
                    [sys.executable, script_path, str(int(has_rw))],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            assert res.returncode == 0, f"has_rw={has_rw} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            assert f"SCATTER_BF16_SM120A_SASS_OK_{int(has_rw)}" in res.stdout
    finally:
        os.unlink(script_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
