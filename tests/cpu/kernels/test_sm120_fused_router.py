"""CPU unit tests for fused SM120 MoE router+sort (``halo/kernels/sm120_fused_router.py``) and EPInkling2 dispatch."""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.families import inkling2 as ep_ink2
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.kernels import sm120_fused_router as fr

_REPO_ROOT = Path(__file__).resolve().parents[3]
# Shared memory one SM120 block can opt into: 99 KB.
_SM120_BLOCK_SHARED_BYTES = 99 * 1024


def _run_triton_interpret(snippet: str) -> None:
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{_REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    subprocess.run([sys.executable, "-c", snippet], check=True, env=env)


def test_fused_sm120_router_sort_interpret_exact_parity():
    """Verify TRITON_INTERPRET=1 exact forward/backward parity across aligned/unaligned N, E<=128, bias & W.requires_grad."""
    snippet = """
import torch
import torch.nn.functional as F
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.sm120_fused_router import fused_sm120_router_sort

torch.manual_seed(42)
cases = [
    # (N, E, K, bias_dtype, w_req_grad)
    (19, 128, 64, torch.bfloat16, False),
    (32, 128, 128, torch.float32, False),
    (37, 128, 64, None, False),
    (19, 48, 64, torch.bfloat16, False),
    (21, 16, 64, torch.float32, True),
    (24, 128, 64, torch.bfloat16, True),
]
scale = 2.5
for N, E, K, b_dtype, w_req_grad in cases:
    x0 = torch.randn((N, K), dtype=torch.bfloat16) * 0.25
    w0 = torch.randn((E, K), dtype=torch.bfloat16) * 0.25
    b0 = (torch.randn((E,), dtype=b_dtype) * 0.1) if b_dtype is not None else None

    # Exact FP32 reference
    x_ref = x0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(w_req_grad)
    logits = F.linear(x_ref.float(), w_ref.float())
    scores = torch.sigmoid(logits)
    sel = scores + b0.float() if b0 is not None else scores
    idx_ref = torch.topk(sel, 8, dim=-1, sorted=False).indices
    w_raw = scores.gather(1, idx_ref)
    w_norm = (w_raw / (w_raw.sum(dim=-1, keepdim=True) + 1e-20)) * scale
    st_ref, sw_ref, _, offs_ref, inv_ref = sort_routing_by_expert(idx_ref, w_norm, E, None)
    sw_ref_bf16 = sw_ref.to(torch.bfloat16)
    g_sw = torch.randn_like(sw_ref_bf16)
    ref_grads = torch.autograd.grad(sw_ref_bf16, (x_ref, w_ref) if w_req_grad else (x_ref,), grad_outputs=g_sw)

    # Test BOTH exact FP32 logits path (N < 2048, 0 top-8 flips) and fused BF16-MMA logits path (N >= 2048).
    for exact_logits in (True, False):
        x_f = x0.clone().requires_grad_(True)
        w_f = w0.clone().requires_grad_(w_req_grad)
        st_f, sw_f, offs_f, inv_f, top_idx_f = fused_sm120_router_sort(
            x_f, w_f, b0, scale, out_dtype=torch.bfloat16, exact_logits=exact_logits
        )
        f_grads = torch.autograd.grad(sw_f, (x_f, w_f) if w_req_grad else (x_f,), grad_outputs=g_sw)

        assert torch.equal(idx_ref.sort(dim=-1).values, top_idx_f.long().sort(dim=-1).values), (N, E, K, exact_logits)
        assert torch.equal(offs_ref, offs_f), (N, E, K, exact_logits)
        assert torch.equal(st_ref, st_f), (N, E, K, exact_logits)
        assert torch.equal(inv_ref, inv_f), (N, E, K, exact_logits)
        assert sw_f.dtype == torch.bfloat16
        assert (sw_ref_bf16.float() - sw_f.float()).abs().max().item() <= 1e-2, (N, E, K, exact_logits)

        dx_cos = F.cosine_similarity(f_grads[0].float().reshape(1, -1), ref_grads[0].float().reshape(1, -1)).item()
        assert dx_cos > 0.9995, f"dx_cos={dx_cos} for {(N, E, K, b_dtype, w_req_grad, exact_logits)}"
        if w_req_grad:
            dw_cos = F.cosine_similarity(f_grads[1].float().reshape(1, -1), ref_grads[1].float().reshape(1, -1)).item()
            assert dw_cos > 0.9995, f"dw_cos={dw_cos} for {(N, E, K, b_dtype, w_req_grad, exact_logits)}"
"""
    _run_triton_interpret(snippet)


def test_fused_sm120_router_kernels_sm120_sass_zero_spill():
    """Verify offline SM120 cubins for all 4 fused router kernels have STACK:0 LOCAL:0 STL:0 LDL:0."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump not available")

    specs = [
        (
            "_fused_router_logits_topk_hist_fwd_kernel",
            ASTSource(
                fn=fr._fused_router_logits_topk_hist_fwd_kernel,
                signature={
                    "logits_ptr": "*fp32",
                    "bias_ptr": "*bf16",
                    "top_idx_ptr": "*i32",
                    "top_w_ptr": "*fp32",
                    "s_topk_ptr": "*fp32",
                    "denom_ptr": "*fp32",
                    "hist_ptr": "*i32",
                    "N": "i32",
                    "stride_lm": "i32",
                    "scale": "fp32",
                },
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (2,): [["tt.divisibility", 16]],
                    (3,): [["tt.divisibility", 16]],
                    (4,): [["tt.divisibility", 16]],
                    (5,): [["tt.divisibility", 16]],
                    (6,): [["tt.divisibility", 16]],
                },
                constexprs={"E": 128, "HAS_BIAS": True, "EVEN_E": True, "BLOCK_M": 16, "BLOCK_N": 128},
            ),
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            "_fused_router_topk_hist_fwd_kernel",
            ASTSource(
                fn=fr._fused_router_topk_hist_fwd_kernel,
                signature={
                    "x_ptr": "*bf16",
                    "w_ptr": "*bf16",
                    "bias_ptr": "*bf16",
                    "top_idx_ptr": "*i32",
                    "top_w_ptr": "*fp32",
                    "s_topk_ptr": "*fp32",
                    "denom_ptr": "*fp32",
                    "hist_ptr": "*i32",
                    "N": "i32",
                    "stride_xm": "i32",
                    "stride_we": "i32",
                    "scale": "fp32",
                    "n_tiles": "i32",
                },
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (2,): [["tt.divisibility", 16]],
                    (3,): [["tt.divisibility", 16]],
                    (4,): [["tt.divisibility", 16]],
                    (5,): [["tt.divisibility", 16]],
                    (6,): [["tt.divisibility", 16]],
                    (7,): [["tt.divisibility", 16]],
                    (9,): [["tt.divisibility", 16]],
                    (10,): [["tt.divisibility", 16]],
                },
                constexprs={
                    "E": 128,
                    "K": 2304,
                    "HAS_BIAS": True,
                    "EVEN_E": True,
                    "EVEN_K": True,
                    "BLOCK_M": 32,
                    "BLOCK_N": 128,
                    "BLOCK_K": 64,
                    "PERSISTENT": False,
                    "INTERPRET_MODE": False,
                },
            ),
            {"num_warps": 8, "num_stages": 3},
        ),
        (
            "_fused_scan_kernel",
            ASTSource(
                fn=fr._fused_scan_kernel,
                signature={"hist_ptr": "*i32", "offs_ptr": "*i32", "shift_ptr": "*i32", "n_blocks": "i32"},
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (2,): [["tt.divisibility", 16]],
                },
                constexprs={"E": 128, "E_PAD": 128, "CHUNK": 32},
            ),
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            "_fused_place_bf16_kernel",
            ASTSource(
                fn=fr._fused_place_bf16_kernel,
                signature={
                    "experts_ptr": "*i32",
                    "weights_ptr": "*fp32",
                    "shift_ptr": "*i32",
                    "dest_ptr": "*i32",
                    "sorted_token_ptr": "*i64",
                    "sorted_weight_ptr": "*bf16",
                    "inv_map_ptr": "*i64",
                    "n_rows": "i32",
                },
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (2,): [["tt.divisibility", 16]],
                    (3,): [["tt.divisibility", 16]],
                    (4,): [["tt.divisibility", 16]],
                    (5,): [["tt.divisibility", 16]],
                    (6,): [["tt.divisibility", 16]],
                },
                constexprs={"TOP_K": 8, "K_PAD": 8, "ROWS": 32, "E_PAD": 128, "LANE_BITS": 8},
            ),
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            "_fused_router_sparse_bwd_dx_kernel",
            ASTSource(
                fn=fr._fused_router_sparse_bwd_dx_kernel,
                signature={
                    "d_sorted_w_ptr": "*bf16",
                    "dest_ptr": "*i32",
                    "top_idx_ptr": "*i32",
                    "s_topk_ptr": "*fp32",
                    "denom_ptr": "*fp32",
                    "w_ptr": "*bf16",
                    "dx_ptr": "*bf16",
                    "N": "i32",
                    "scale": "fp32",
                },
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (2,): [["tt.divisibility", 16]],
                    (3,): [["tt.divisibility", 16]],
                    (4,): [["tt.divisibility", 16]],
                    (5,): [["tt.divisibility", 16]],
                    (6,): [["tt.divisibility", 16]],
                },
                constexprs={"K": 2304, "BLOCK_K": 512, "PERSISTENT": False},
            ),
            {"num_warps": 4, "num_stages": 2},
        ),
    ]
    for name, src, opts in specs:
        compiled = triton.compile(src, target=GPUTarget("cuda", 120, 64), options=opts)
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(compiled.asm["cubin"])
            cubin_path = f.name
        try:
            res_out = subprocess.check_output([cuobjdump, "--dump-resource-usage", cubin_path], text=True)
            sass_out = subprocess.check_output([cuobjdump, "--dump-sass", cubin_path], text=True)
        finally:
            os.unlink(cubin_path)
        stack = int(m.group(1)) if (m := re.search(r"STACK:(\d+)", res_out)) else -1
        local = int(m.group(1)) if (m := re.search(r"LOCAL:(\d+)", res_out)) else -1
        assert stack == 0 and local == 0, f"{name}: {res_out}"
        assert len(re.findall(r"\bSTL\b", sass_out)) == 0, name
        assert len(re.findall(r"\bLDL\b", sass_out)) == 0, name


def _router_fwd_cubin(cuobjdump: str, fn, block_m: int, num_warps: int, num_stages: int) -> tuple[str, str, int]:
    """Offline SM120 cubin of a fused-logits forward kernel: its resource-usage report, SASS text and dynamic shared
    memory in bytes."""
    src = ASTSource(
        fn=fn,
        signature={
            "x_ptr": "*bf16",
            "w_ptr": "*bf16",
            "bias_ptr": "*bf16",
            "top_idx_ptr": "*i32",
            "top_w_ptr": "*fp32",
            "s_topk_ptr": "*fp32",
            "denom_ptr": "*fp32",
            "hist_ptr": "*i32",
            "N": "i32",
            "stride_xm": "i32",
            "stride_we": "i32",
            "scale": "fp32",
            "n_tiles": "i32",
        },
        attrs={(i,): [["tt.divisibility", 16]] for i in range(8)},
        constexprs={
            "E": 128,
            "K": 2304,
            "HAS_BIAS": True,
            "EVEN_E": True,
            "EVEN_K": True,
            "BLOCK_M": block_m,
            "BLOCK_N": 128,
            "BLOCK_K": 64,
            "PERSISTENT": False,
            "INTERPRET_MODE": False,
        },
    )
    compiled = triton.compile(
        src, target=GPUTarget("cuda", 120, 32), options={"num_warps": num_warps, "num_stages": num_stages}
    )
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(compiled.asm["cubin"])
        cubin_path = f.name
    try:
        res_out = subprocess.check_output([cuobjdump, "--dump-resource-usage", cubin_path], text=True)
        sass_out = subprocess.check_output([cuobjdump, "--dump-sass", cubin_path], text=True)
    finally:
        os.unlink(cubin_path)
    return res_out, sass_out, compiled.metadata.shared


def _sass_instruction_count(sass: str) -> int:
    return len(re.findall(r"^\s+/\*[0-9a-f]+\*/\s+(?!NOP\b)\S", sass, flags=re.MULTILINE))


def test_fused_router_fwd_async_kernel_interpret_bitwise_parity():
    """The async router forward equals the scalar-load kernel bit for bit on tied, saturated, adjacent and ragged
    inputs, picks experts in first-maximum order, and ``HALO_ROUTER_FWD_OPT`` selects the kernel."""
    snippet = """
import os

import torch
import triton

from halo.kernels import sm120_fused_router as fr

LEGACY = fr._fused_router_topk_hist_fwd_kernel
ASYNC = fr._fused_router_topk_hist_fwd_async_kernel


def run(kernel, x, w, bias, scale, block_m):
    n_rows = x.shape[0]
    e_pad = max(16, triton.next_power_of_2(w.shape[0]))
    outs = (
        torch.empty((n_rows, 8), dtype=torch.int32),
        torch.empty((n_rows, 8), dtype=torch.float32),
        torch.empty((n_rows, 8), dtype=torch.float32),
        torch.empty((n_rows,), dtype=torch.float32),
        torch.empty((triton.cdiv(n_rows, block_m), e_pad), dtype=torch.int32),
    )
    fr._launch_router_fwd_topk_hist(kernel, x, w, bias if bias is not None else x, bias is not None, *outs, scale, True, (block_m, 4, 3))
    return outs


def expected_picks(x, w, bias):
    # Integer-valued inputs keep every logit exact, so torch's first-maximum argmax is the reference order.
    biased = torch.sigmoid(x.float() @ w.float().t()) + (bias.float() if bias is not None else 0.0)
    picks = torch.empty((x.shape[0], 8), dtype=torch.long)
    for k in range(8):
        picks[:, k] = torch.argmax(biased, dim=1)
        biased.scatter_(1, picks[:, k : k + 1], float("-inf"))
    return picks


gen = torch.Generator().manual_seed(7)


def integers(rows, experts, width):
    x = torch.randint(-4, 5, (rows, width), generator=gen).to(torch.bfloat16)
    return x, torch.randint(-2, 3, (experts, width), generator=gen).to(torch.bfloat16)


def bias_of(experts, dtype):
    return (torch.rand(experts, generator=gen) - 0.5).mul(0.2).to(dtype)


cases = []
x, w = integers(40, 128, 2304)
cases.append(("random", x, w, bias_of(128, torch.bfloat16), 2.5, 32))
x, w = integers(40, 128, 2304)
x[1::5] = 0
x[2::7] = x[0]
cases.append(("tied rows", x, w, torch.zeros(128), 0.7, 32))
x, w = integers(40, 128, 2304)
cases.append(("saturated", (x * 8).to(torch.bfloat16), (w * 8).to(torch.bfloat16), None, 2.5, 32))
x, w = integers(9, 128, 64)
x.zero_()
adjacent = torch.arange(128, dtype=torch.float32).div(2).floor().mul(2.0**-24)
cases.append(("adjacent scores", x, w, adjacent, 1.0, 16))
x, w = integers(19, 48, 64)
cases.append(("padded experts", x, w, bias_of(48, torch.float32), 0.7, 16))
x, w = integers(70, 128, 2288)
cases.append(("ragged K", x, w, bias_of(128, torch.float32), 1.0, 32))
x, w = integers(64, 128, 2304)
cases.append(("64-row tiles", x, w, bias_of(128, torch.float32), 8.0, 64))

results = {}
for name, x, w, bias, scale, block_m in cases:
    legacy = run(LEGACY, x, w, bias, scale, block_m)
    fast = run(ASYNC, x, w, bias, scale, block_m)
    for label, a, b in zip(("top_idx", "top_w", "s_topk", "denom", "hist"), legacy, fast):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (name, label)
    picks, hist = fast[0].long(), fast[4]
    assert torch.equal(picks, expected_picks(x, w, bias)), name
    tiles = torch.arange(x.shape[0]) // block_m
    for tile in range(hist.shape[0]):
        counted = torch.bincount(picks[tiles == tile].flatten(), minlength=hist.shape[1])
        assert torch.equal(hist[tile].long(), counted), (name, tile)
    results[name] = picks

tied_rows = cases[1][1].abs().sum(dim=1) == 0
assert (results["tied rows"][tied_rows] == torch.arange(8)).all(), "a fully tied row must pick experts 0 to 7 in order"
assert torch.equal(
    results["adjacent scores"][0], torch.tensor([126, 127, 124, 125, 122, 123, 120, 121])
), "equal neighbours resolve to the lower expert first"


class Spy:
    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def call(*args, **kwargs):
            launched.append(self.kernel.fn.__name__)
            return launch(*args, **kwargs)

        return call


launched = []
fr._fused_router_topk_hist_fwd_kernel = Spy(LEGACY)
fr._fused_router_topk_hist_fwd_async_kernel = Spy(ASYNC)
name, x, w, bias, scale, block_m = cases[0]
public = []
for raw in ("0", "1"):
    os.environ["HALO_ROUTER_FWD_OPT"] = raw
    public.append(fr.fused_sm120_router_sort(x, w, bias, scale, out_dtype=torch.bfloat16, exact_logits=False))
assert launched == ["_fused_router_topk_hist_fwd_kernel", "_fused_router_topk_hist_fwd_async_kernel"], launched
for slow, fast in zip(*public):
    same = slow.view(torch.int16) if slow.dtype == torch.bfloat16 else slow
    other = fast.view(torch.int16) if fast.dtype == torch.bfloat16 else fast
    assert torch.equal(same, other)
"""
    _run_triton_interpret(snippet)


def test_fused_router_fwd_async_kernel_sm120_sass_vectorized_and_lean():
    """The async router forward copies its K-loop tiles with 128-bit LDGSTS rather than scalar loads into shared memory,
    stays inside the shared memory of one block, and runs fewer instructions and barriers than the scalar-load kernel
    on the tile each launches with from 2048 rows up."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump not available")

    for n_rows in (2048, 8192):
        legacy_tile = fr._router_fwd_tile(n_rows, False)
        async_tile = fr._router_fwd_tile(n_rows, True)
        _, legacy_sass, _ = _router_fwd_cubin(cuobjdump, fr._fused_router_topk_hist_fwd_kernel, *legacy_tile)
        async_res, async_sass, async_shared = _router_fwd_cubin(
            cuobjdump, fr._fused_router_topk_hist_fwd_async_kernel, *async_tile
        )
        assert "STACK:0" in async_res and "LOCAL:0" in async_res, (n_rows, async_res)
        assert async_shared <= _SM120_BLOCK_SHARED_BYTES, (n_rows, async_shared)
        assert len(re.findall(r"\bLDG\.E\.U16\b", legacy_sass)) > 32, (n_rows, "the scalar-load kernel changed")
        assert len(re.findall(r"\bLDGSTS\.E(?:\.[A-Z0-9]+)*\.128\b", async_sass)) > 0, n_rows
        leaner = _sass_instruction_count(async_sass) < 0.85 * _sass_instruction_count(legacy_sass)
        fewer_barriers = len(re.findall(r"\bBAR\.SYNC\b", async_sass)) <= 0.8 * len(
            re.findall(r"\bBAR\.SYNC\b", legacy_sass)
        )
        assert leaner and fewer_barriers, n_rows


def test_router_fwd_tile_gives_both_forward_kernels_the_same_block_rows():
    """The scan and place kernels tile by the forward's ``BLOCK_M``, so the kernel flag must not move it: the two
    forward kernels differ in stages only, and the async-copy kernel never buffers fewer."""
    for n_rows in (1, 16, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 10240, 30000):
        legacy = fr._router_fwd_tile(n_rows, False)
        fast = fr._router_fwd_tile(n_rows, True)
        assert legacy[:2] == fast[:2] and fast[2] >= legacy[2], n_rows


def test_ep_inkling2_fused_router_dispatch_and_fallbacks(monkeypatch):
    """Verify EPInkling2MoELayer takes the fused router path when eligible and falls back on every safety guard."""

    class _StubLayer(EPInkling2MoELayer):
        def __init__(self):
            nn.Module.__init__(self)
            self.ep_size = 1
            self.expert_tp_size = 1
            self.dispatcher = SimpleNamespace(_noop=True)
            self._use_grouped_mm = True
            self._shared_expert_attr = "shared_experts"
            self._capture_routing = False
            self._forced_topk_indices = None
            self.n_group = 1
            self.norm_topk_prob = True
            self.top_k = 8
            self.routed_scaling_factor = 2.5
            self.fp32_router = False
            self._ROUTER_ATTR = "gate"
            self.gate = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)
            self.gate.e_score_correction_bias = torch.zeros(16, dtype=torch.float32)
            self.warmed = 0
            self.computed_sorted = 0

        def _can_fuse_frozen_bank_gather(self, tokens, output_dtype):
            return True

        def _warm_expert_kernels(self, device, dtype, hidden, top_k):
            self.warmed += 1

        def _perf(self, _name):
            return contextlib.nullcontext()

        def _compute_frozen_bank_experts_sorted(
            self, tokens, sorted_token_idx, sorted_weights, offs, inv_map, output_dtype, *, counts, top_k
        ):
            self.computed_sorted += 1
            assert sorted_weights.dtype == output_dtype
            return tokens * 2.0

    calls = {"fused": 0}

    def fake_fused(x, w, bias, scale, out_dtype=torch.bfloat16):
        calls["fused"] += 1
        n = x.shape[0]
        return (
            torch.zeros(n * 8, dtype=torch.long),
            torch.ones(n * 8, dtype=out_dtype),
            torch.arange(1, 17, dtype=torch.int32),
            torch.zeros((n, 8), dtype=torch.long),
            torch.zeros((n, 8), dtype=torch.int32),
        )

    monkeypatch.setattr(ep_ink2, "can_use_sm120_fused_router_sort", lambda x, w, b, top_k: True)
    monkeypatch.setattr(ep_ink2, "fused_sm120_router_sort", fake_fused)

    layer = _StubLayer()
    x = torch.randn((2, 8, 64), dtype=torch.bfloat16)
    out = layer._try_fused_sm120_route_and_compute(x)
    assert out is not None and out.shape == x.shape
    assert calls["fused"] == 1 and layer.warmed == 1 and layer.computed_sorted == 1

    # Safety fallbacks: routing replay, capture_routing, ep_size>1, n_group>1, fp32 router
    layer._forced_topk_indices = torch.zeros((16, 8), dtype=torch.long)
    assert layer._try_fused_sm120_route_and_compute(x) is None
    layer._forced_topk_indices = None

    layer._capture_routing = True
    assert layer._try_fused_sm120_route_and_compute(x) is None
    layer._capture_routing = False

    layer.ep_size = 2
    assert layer._try_fused_sm120_route_and_compute(x) is None
    layer.ep_size = 1

    layer.n_group = 2
    assert layer._try_fused_sm120_route_and_compute(x) is None
    layer.n_group = 1

    layer.gate = nn.Linear(64, 16, bias=True, dtype=torch.bfloat16)
    assert layer._try_fused_sm120_route_and_compute(x) is None


def test_sm120_fused_router_min_tokens_default(monkeypatch):
    """Default min-token floor is 2048 (below it, FP32 logits keep exact top-8 tie order); the env var overrides it."""
    monkeypatch.delenv("HALO_SM120_FUSED_ROUTER_MIN_TOKENS", raising=False)
    assert fr.sm120_fused_router_min_tokens() == 2048
    monkeypatch.setenv("HALO_SM120_FUSED_ROUTER_MIN_TOKENS", "1024")
    assert fr.sm120_fused_router_min_tokens() == 1024


def test_sm120_fused_router_fp32_weight_cache_invalidation():
    """Verify frozen FP32 router weight cache reuses static tensor, invalidates on mutation, and skips grad weights."""
    w = torch.randn((16, 64), dtype=torch.bfloat16)
    wf1 = fr._get_cached_fp32_weight(w)
    wf2 = fr._get_cached_fp32_weight(w)
    assert wf1 is wf2 and wf1.dtype == torch.float32 and torch.equal(wf1, w.float())

    w.add_(0.25)
    wf3 = fr._get_cached_fp32_weight(w)
    assert wf3 is not wf1 and torch.equal(wf3, w.float())

    w_grad = w.clone().requires_grad_(True)
    wg1 = fr._get_cached_fp32_weight(w_grad)
    wg2 = fr._get_cached_fp32_weight(w_grad)
    assert wg1 is not wg2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
