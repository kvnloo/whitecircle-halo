#!/usr/bin/env python
"""The Muse Glimmer Triton kernels against eager modules under the CPU interpreter, in a fresh process. The separate
autograd tests pin exact equality; this probe allows the BF16 rounding spread of cross-library math implementations."""

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import muse_glimmer as fused
from tests.common.repo import probe_findings

_MARKER = "MUSE_GLIMMER_KERNEL_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.muse_glimmer_pointwise_probe import kernel_findings
print({_MARKER!r} + "|".join(kernel_findings()))
"""


def test_triton_kernels_match_eager_forward_and_backward_within_bf16_rounding():
    assert probe_findings(_PROBE, _MARKER) == []


def _compile_without_stack_spills(kernel, constexprs, fp32_ptrs=()):
    signature = {}
    for name in kernel.arg_names:
        if name in constexprs:
            signature[name] = "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = "*fp32" if name in fp32_ptrs else "*bf16"
        elif name in ("eps", "scale"):
            signature[name] = "fp32"
        else:
            signature[name] = "i32"
    compiled = triton.compile(
        ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=GPUTarget("cuda", 120, 32)
    )
    ptx = compiled.asm["ptx"]
    assert "ld.local" not in ptx and "st.local" not in ptx, kernel.__name__
    assert compiled.metadata.global_scratch_size == 0, kernel.__name__


def test_sm120_compilation_has_no_stack_spills():
    for kernel in (
        fused._centered_norm_fwd_kernel,
        fused._centered_norm_bwd_kernel,
        fused._centered_norm_weight_bwd_kernel,
    ):
        _compile_without_stack_spills(kernel, {"BLOCK": fused._NORM_COLUMNS}, {"rstd_ptr"})
    for kernel in (fused._qk_norm_rope_fwd_kernel, fused._qk_norm_rope_bwd_kernel):
        for has_rope, scale_query in ((False, False), (True, True)):
            _compile_without_stack_spills(
                kernel,
                {"HEAD_DIM": 128, "BLOCK": 128, "HAS_ROPE": has_rope, "SCALE_QUERY": scale_query},
                {"rstd_ptr"},
            )
    _compile_without_stack_spills(
        fused._qk_norm_rope_fwd_kernel,
        {"HEAD_DIM": 128, "BLOCK": 128, "HAS_ROPE": True, "SCALE_QUERY": True},
        {"rstd_ptr", "out_ptr", "cos_ptr", "sin_ptr"},
    )
    _compile_without_stack_spills(
        fused._qk_norm_rope_bwd_kernel,
        {"HEAD_DIM": 128, "BLOCK": 128, "HAS_ROPE": True, "SCALE_QUERY": True},
        {"rstd_ptr", "grad_ptr", "cos_ptr", "sin_ptr"},
    )
    for kernel in (
        fused._sigmoid_gate_fwd_kernel,
        fused._sigmoid_gate_bwd_kernel,
        fused._swiglu_fwd_kernel,
        fused._swiglu_bwd_kernel,
    ):
        _compile_without_stack_spills(kernel, {"BLOCK": fused._POINTWISE_BLOCK})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
