"""Permanent CPU regression verifier enforcing zero backward skipping under default Halo settings.

Proves full adjoint coverage across every routed expert (``0..top_k-1``), every 3-pass loop pass
(``0..2``), every decoder layer's LoRA adapters, and the full vocabulary ``lm_head`` across multiple steps."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.distributed.expert_parallel.moe_layer.compute import (
    frozen_bank_sonicmoe_ffn,
    sort_routing_by_expert,
)
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.sm120_ht_vjp_moe import (
    ht_vjp_k_bwd,
    resolve_ht_vjp_config,
    should_use_moe_expert_replay,
)
from halo.models.families.inkling2 import apply_inkling2_patches

_NVFP4_DENOMINATOR = 448.0 * 6.0


def _make_nvfp4_bank(num_experts: int, out_dim: int, in_dim: int, *, seed: int) -> FrozenExpertBank:
    gen = torch.Generator().manual_seed(seed)
    data = torch.randint(0, 256, (num_experts, out_dim, in_dim // 2), dtype=torch.uint8, generator=gen)
    scales = (torch.rand((num_experts, out_dim, in_dim // 16), generator=gen) * 2.0 + 0.25).to(torch.float8_e4m3fn)
    amax = torch.rand((num_experts,), generator=gen) * 20.0 + 10.0
    return FrozenExpertBank("nvfp4", data, scales, amax / _NVFP4_DENOMINATOR)


def _exact_softcapped_moe_ref(
    tokens: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    offs: torch.Tensor,
    gate_up_bank: FrozenExpertBank,
    down_bank: FrozenExpertBank,
    *,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Exact full top-k PyTorch reference for SoftcappedSwiGLU frozen-bank MoE."""
    w13 = gate_up_bank.dequantize_linear().float()
    w2 = down_bank.dequantize_linear().float()
    out = torch.zeros_like(tokens, dtype=torch.float32)
    num_experts = int(offs.numel())
    start = 0
    for e in range(num_experts):
        end = int(offs[e].item())
        if end > start:
            tok_ids = sorted_token_idx[start:end].to(torch.long)
            w_e = sorted_weights[start:end].float().unsqueeze(-1)
            x_e = tokens.index_select(0, tok_ids).float()
            gu = F.linear(x_e, w13[e])
            gate, up = gu.chunk(2, dim=-1)
            gate = torch.tanh(gate / gate_cap) * gate_cap
            up = torch.tanh(up / up_cap) * up_cap
            mid = F.silu(gate) * up
            y_e = F.linear(mid, w2[e]) * w_e
            out.index_add_(0, tok_ids, y_e)
        start = end
    return out.to(tokens.dtype)


def _make_inkling2_lora_model(*, seed: int = 1234) -> Inkling2LoopForCausalLM:
    apply_inkling2_patches()
    torch.manual_seed(seed)
    text_cfg = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=4,
        n_shared_experts=0,
        local_layer_ids=[0, 1, 3, 4, 6, 7, 9, 10],
        n_layers_per_attn_res_block=3,
        loop_config={
            "core_start": 3,
            "core_end": 9,
            "num_passes": 3,
            "gate_rank": 8,
            "is_varloop": False,
        },
        sliding_window_size=8,
        max_position_embeddings=64,
        use_cache=False,
    )
    base_model = Inkling2LoopForCausalLM(text_cfg).to(dtype=torch.float32)
    with torch.no_grad():
        for layer in base_model.model.layers[3:9]:
            for name, param in layer.named_parameters():
                if "controllers" in name or "message" in name:
                    param.normal_(0.0, 0.25)

    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r".*\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    # Non-zero lora_B (realistic step >= 1 regime) so BOTH lora_A and lora_B carry live gradients.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    model.train()
    return model


def test_default_env_has_zero_backward_skipping(monkeypatch):
    """Default environment must keep exact full top_k backward (0 dropped experts) across all sequence lengths."""
    for key in (
        "HALO_MOE_HT_VJP_K_BWD",
        "HALO_MOE_HT_VJP_K_HEAD",
        "HALO_MOE_HT_VJP_MIN_TOKENS",
        "HALO_MOE_HT_VJP_SAMPLER",
        "HALO_MOE_EXPERT_REPLAY",
    ):
        monkeypatch.delenv(key, raising=False)

    for n_tokens in (64, 512, 1024, 2048, 4096, 8192, 10240, 16384, 32768):
        assert ht_vjp_k_bwd(n_tokens) == 0, f"Default ht_vjp_k_bwd({n_tokens}) must be 0 (exact full backward)"
        for top_k in (2, 4, 8, 16):
            assert resolve_ht_vjp_config(n_tokens, top_k) is None, (
                f"Default resolve_ht_vjp_config({n_tokens}, {top_k}) must be None"
            )

    # Phase 1B sub-layer MoE expert-only replay stays active at N >= 16384 (replays all 8/8 experts, 0 skipping).
    assert should_use_moe_expert_replay(8192) is False
    assert should_use_moe_expert_replay(16384) is True
    assert should_use_moe_expert_replay(32768) is True


def test_frozen_moe_all_8_routed_experts_contribute_exact_gradients_under_default_env(monkeypatch):
    """Under default env, all 8-of-8 routed experts in ``frozen_bank_sonicmoe_ffn`` match exact autograd
    and every individual routed slot ``0..7`` exhibits exact finite-difference reverse-cone sensitivity."""
    monkeypatch.delenv("HALO_MOE_HT_VJP_K_BWD", raising=False)
    monkeypatch.delenv("HALO_MOE_HT_VJP_MIN_TOKENS", raising=False)

    n_tokens, hidden, mid, num_experts, top_k = 12, 64, 32, 16, 8
    gate_up_bank = _make_nvfp4_bank(num_experts, 2 * mid, hidden, seed=101)
    down_bank = _make_nvfp4_bank(num_experts, hidden, mid, seed=202)

    # Check across 3 consecutive steps with distinct inputs & routing (catches stochastic or cyclic skipping!).
    for step in range(3):
        torch.manual_seed(500 + step)
        logits = torch.randn(n_tokens, num_experts, dtype=torch.float32)
        top_vals, experts = torch.topk(logits, top_k, dim=-1)
        weights = torch.softmax(top_vals, dim=-1)
        sorted_tok, sorted_w_base, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_experts, None)

        tokens_base = torch.randn(n_tokens, hidden, dtype=torch.float32) * 0.5
        grad_out = torch.randn(n_tokens, hidden, dtype=torch.float32) * 0.5

        x_ref = tokens_base.clone().requires_grad_(True)
        w_ref = sorted_w_base.clone().requires_grad_(True)
        y_ref = _exact_softcapped_moe_ref(x_ref, w_ref, sorted_tok, offs, gate_up_bank, down_bank)
        y_ref.backward(grad_out)

        x_act = tokens_base.clone().requires_grad_(True)
        w_act = sorted_w_base.clone().requires_grad_(True)
        y_act = frozen_bank_sonicmoe_ffn(
            x_act, w_act, sorted_tok, inv_map, offs, gate_up_bank, down_bank, gate_cap=4.0, up_cap=25.0
        )
        y_act.backward(grad_out)

        # Bit-exact parity with explicit HALO_MOE_HT_VJP_K_BWD="0", plus tight full-8/8 parity vs FP32 ref.
        monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "0")
        x_k0 = tokens_base.clone().requires_grad_(True)
        w_k0 = sorted_w_base.clone().requires_grad_(True)
        y_k0 = frozen_bank_sonicmoe_ffn(
            x_k0, w_k0, sorted_tok, inv_map, offs, gate_up_bank, down_bank, gate_cap=4.0, up_cap=25.0
        )
        y_k0.backward(grad_out)
        monkeypatch.delenv("HALO_MOE_HT_VJP_K_BWD", raising=False)
        assert torch.equal(x_act.grad, x_k0.grad), f"Step {step}: default env != explicit K_BWD=0!"
        assert torch.equal(w_act.grad, w_k0.grad), f"Step {step}: default d_weights != explicit K_BWD=0!"

        cos_dx = F.cosine_similarity(x_act.grad.reshape(1, -1), x_ref.grad.reshape(1, -1)).item()
        cos_dw = F.cosine_similarity(w_act.grad.reshape(1, -1), w_ref.grad.reshape(1, -1)).item()
        assert cos_dx > 0.998, f"Step {step}: d_tokens diverged from exact 8/8 autograd (cos={cos_dx:.6f})"
        assert cos_dw > 0.9999, f"Step {step}: d_weights diverged from exact 8/8 autograd (cos={cos_dw:.6f})"

        # Dynamic reverse-cone sensitivity for EACH individual routed slot r in 0..7!
        # Perturb ONLY slot r's routing weight (for all tokens) and verify exact linear sensitivity of d_tokens!
        eps = 0.25
        for slot in range(top_k):
            w_pert = weights.clone()
            w_pert[:, slot] += eps
            s_tok_p, s_w_p, _, offs_p, inv_p = sort_routing_by_expert(experts, w_pert, num_experts, None)
            xp = tokens_base.clone().requires_grad_(True)
            yp = frozen_bank_sonicmoe_ffn(
                xp,
                s_w_p.clone().requires_grad_(True),
                s_tok_p,
                inv_p,
                offs_p,
                gate_up_bank,
                down_bank,
                gate_cap=4.0,
                up_cap=25.0,
            )
            yp.backward(grad_out)

            xp_ref = tokens_base.clone().requires_grad_(True)
            yp_ref = _exact_softcapped_moe_ref(xp_ref, s_w_p, s_tok_p, offs_p, gate_up_bank, down_bank)
            yp_ref.backward(grad_out)

            delta_act = xp.grad - x_act.grad
            delta_ref = xp_ref.grad - x_ref.grad
            assert delta_ref.norm().item() > 1e-6, f"Slot {slot} had degenerate zero reference sensitivity"
            assert delta_act.norm().item() > 1e-6, f"Step {step} slot {slot} was skipped in backward!"
            slot_cos = F.cosine_similarity(delta_act.reshape(1, -1), delta_ref.reshape(1, -1)).item()
            slot_ratio = delta_act.norm().item() / delta_ref.norm().item()
            assert slot_cos > 0.995 and abs(slot_ratio - 1.0) < 0.05, (
                f"Step {step} slot {slot} sensitivity mismatch: cos={slot_cos:.6f}, ratio={slot_ratio:.4f}"
            )


def test_inkling2_loop_lora_reverse_cone_every_pass_every_expert_and_every_layer(monkeypatch):
    """On a 3-pass ``Inkling2Loop`` LoRA model under default settings, verify across 3 consecutive steps:
    1. Every physical layer (pre, loop, post) has strictly non-zero ``lora_A`` and ``lora_B`` gradients.
    2. Every individual loop pass ``p in {0, 1, 2}`` matches exact central finite-difference sensitivity.
    3. Every individual routed expert ``e in {0..E-1}`` and both hot & cold ``lm_head`` vocab rows contribute."""
    monkeypatch.delenv("HALO_MOE_HT_VJP_K_BWD", raising=False)
    model = _make_inkling2_lora_model(seed=42)
    text_model = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    # Step loop: 3 distinct batches to detect both deterministic and stochastic backward skipping.
    for step in range(3):
        torch.manual_seed(900 + step)
        input_ids = torch.randint(0, 64, (2, 8))
        labels = input_ids.clone()

        # 1. Every physical layer 0..11 receives strictly non-zero LoRA gradients (both lora_A and lora_B).
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        for lid in range(12):
            a_grads = [
                p.grad.norm().item()
                for n, p in model.named_parameters()
                if f".layers.{lid}." in n and "lora_A" in n and p.grad is not None
            ]
            b_grads = [
                p.grad.norm().item()
                for n, p in model.named_parameters()
                if f".layers.{lid}." in n and "lora_B" in n and p.grad is not None
            ]
            assert len(a_grads) == 4 and all(g > 1e-7 for g in a_grads), f"Step {step} layer {lid} missing lora_A grad"
            assert len(b_grads) == 4 and all(g > 1e-7 for g in b_grads), f"Step {step} layer {lid} missing lora_B grad"

        # 2. Reverse-cone sensitivity for EACH individual loop pass p in {0, 1, 2}!
        # Capture each pass's exact output gradient g_p via retain_grad(), then verify central finite difference
        # along the unit steepest-ascent direction g_p / ||g_p|| matches ||g_p|| (maximal FP32 SNR!).
        pass_outputs: list[torch.Tensor] = []

        def _retain_pass_hook(_mod, _inp, output):
            output.retain_grad()
            pass_outputs.append(output)

        model.zero_grad(set_to_none=True)
        h_ret = text_model.layers[3].register_forward_hook(_retain_pass_hook)
        try:
            loss = model(input_ids=input_ids, labels=labels).loss
            loss.backward()
        finally:
            h_ret.remove()

        assert len(pass_outputs) == 3, f"Expected 3 loop passes on layer 3, saw {len(pass_outputs)}"
        eps = 1e-3
        for target_pass in range(3):
            g_pass = pass_outputs[target_pass].grad
            assert g_pass is not None, f"Step {step} loop pass {target_pass} was detached (grad is None)!"
            auto_grad = float(g_pass.norm().item())
            assert auto_grad > 1e-3, f"Step {step} loop pass {target_pass} has near-zero grad ({auto_grad:.3e})!"
            delta_dir = (g_pass / auto_grad).detach()

            # Central finite difference check (proves exact unscaled 1.0 adjoint weight on every pass!)
            fd_losses = []
            for sign in (1.0, -1.0):
                pc_fd = [0]

                def _fd_probe(_mod, _inp, output, *, _tp=target_pass, _a=sign * eps, _d=delta_dir, _pc=pc_fd):
                    p_idx = _pc[0]
                    _pc[0] = p_idx + 1
                    return output + _a * _d if p_idx == _tp else output

                h_fd = text_model.layers[3].register_forward_hook(_fd_probe)
                try:
                    with torch.no_grad():
                        fd_losses.append(float(model(input_ids=input_ids, labels=labels).loss.item()))
                finally:
                    h_fd.remove()
            fd_grad = (fd_losses[0] - fd_losses[1]) / (2.0 * eps)
            rel_err = abs(auto_grad - fd_grad) / max(abs(fd_grad), 1e-8)
            assert rel_err < 1e-2, (
                f"Step {step} loop pass {target_pass}: autograd={auto_grad:.6e} != fd={fd_grad:.6e} (rel={rel_err:.3e})"
            )

    # 3. Every individual routed expert e in 0..3 inside looped layer 3 contributes exact gradient!
    torch.manual_seed(777)
    input_ids = torch.randint(0, 64, (2, 8))
    labels = input_ids.clone()
    down_proj = text_model.layers[3].mlp.experts.down_proj
    orig_req = down_proj.requires_grad
    down_proj.requires_grad_(True)
    try:
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        assert down_proj.grad is not None
        for expert_id in range(down_proj.shape[0]):
            g_e = down_proj.grad[expert_id]
            dot_auto = float((g_e * down_proj.detach()[expert_id]).sum().item())
            assert abs(dot_auto) > 1e-6, f"Routed expert {expert_id} received zero gradient!"

            eps = 1e-2
            fd_vals = []
            orig_slice = down_proj.detach()[expert_id].clone()
            for sign in (1.0, -1.0):
                with torch.no_grad():
                    down_proj[expert_id].copy_(orig_slice * (1.0 + sign * eps))
                    fd_vals.append(float(model(input_ids=input_ids, labels=labels).loss.item()))
            with torch.no_grad():
                down_proj[expert_id].copy_(orig_slice)
            dot_fd = (fd_vals[0] - fd_vals[1]) / (2.0 * eps)
            rel_e = abs(dot_auto - dot_fd) / max(abs(dot_fd), 1e-8)
            assert rel_e < 2e-2, f"Expert {expert_id} grad mismatch: auto={dot_auto:.6e}, fd={dot_fd:.6e}"
    finally:
        down_proj.requires_grad_(orig_req)
        down_proj.grad = None

    # 4. Full-vocabulary lm_head backward integrity (both hot target vocab IDs AND cold non-target tail IDs!).
    orig_lm_req = lm_head.weight.requires_grad
    lm_head.weight.requires_grad_(True)
    try:
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        assert lm_head.weight.grad is not None
        target_set = set(labels[..., 1:].reshape(-1).tolist())
        cold_ids = [v for v in range(64) if v not in target_set]
        assert cold_ids, "Expected at least one non-target cold vocab ID"
        # Check EVERY cold tail vocab row received a strictly non-zero exact gradient!
        cold_norms = lm_head.weight.grad[cold_ids].norm(dim=-1)
        assert bool((cold_norms > 1e-7).all()), "At least one cold tail vocab row received zero gradient!"
    finally:
        lm_head.weight.requires_grad_(orig_lm_req)
        lm_head.weight.grad = None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
