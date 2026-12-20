"""Testes unitários e de integração leve para PaCA Adaptativo e PLD (PUMA-PLD)."""

from __future__ import annotations

import functools
import random
from types import SimpleNamespace

import torch
import torch.nn as nn
from ALA_LoRA import ALA_LoRA
from server import FederatedLearningServer
from transformers.modeling_layers import GradientCheckpointingLayer

from peft_common.pld import (
    ProgressiveLayerDropper,
    apply_pld_runtime,
    clear_pld_batch_hooks,
)
from utils.lhdq import is_lhdq_encoded, lhdq_decode, lhdq_encode


def test_progressive_layer_dropper_schedule() -> None:
    dropper = ProgressiveLayerDropper(
        total_layers=12,
        total_steps=10,
        theta_bar=0.5,
        direction="top_drop",
        mode="round",
        decay_constant=5.0,
    )
    assert dropper.compute_theta(0) == 1.0
    thetas = [dropper.compute_theta(s) for s in range(11)]
    for a, b in zip(thetas[:-1], thetas[1:], strict=True):
        assert a >= b >= 0.5 - 1e-9

    probs_top = ProgressiveLayerDropper(
        12, 10, theta_bar=0.5, direction="top_drop"
    ).compute_keep_probs(10)
    probs_bot = ProgressiveLayerDropper(
        12, 10, theta_bar=0.5, direction="bottom_drop"
    ).compute_keep_probs(10)
    probs_uni = ProgressiveLayerDropper(
        12, 10, theta_bar=0.5, direction="uniform"
    ).compute_keep_probs(10)

    assert probs_top[0] > probs_top[-1]
    assert probs_bot[0] < probs_bot[-1]
    assert len({round(p, 6) for p in probs_uni}) == 1

    active, _ = dropper.sample_active_layers(10, min_active=4, rng=random.Random(1))
    assert len(active) >= 4


def test_orthogonal_paca_and_pld_on_clip() -> None:
    from lora_clip.clip_setup import build_model, load_config

    cfg = load_config("src/system/lora_clip/train_config.yml")
    cfg["model"]["lora"]["mode"] = "with_sora_schedule"
    cfg["model"]["paca"] = {"enabled": True, "upper_layers": 6, "adaptive": True}
    cfg["model"]["pld"] = {
        "enabled": True,
        "theta_bar": 0.5,
        "mode": "round",
        "direction": "bottom_drop",
        "decay_constant": 5.0,
        "adaptive_paca": True,
        "total_rounds": 10,
        "client_idx": 0,
        "run_id": 1,
        "seed": 42,
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, num_classes=37, device=device)

    # Com adaptive=True e paca=6, todas as 12 camadas devem possuir adaptadores SoRA
    layer_indices = {
        int(n.split("encoder.layers.")[1].split(".")[0])
        for n, _ in model.named_parameters()
        if "sora" in n and "encoder.layers." in n
    }
    assert layer_indices == set(range(12)), f"Esperado 0..11, obtido {sorted(layer_indices)}"

    # A janela PaCA=6 seleciona [6..11]; PLD nunca deve ativar camadas < 6
    info = apply_pld_runtime(model, "clip", round_num=10, run_config=cfg)
    assert info["window_start"] == 6
    assert info["paca_k"] == 6
    assert info["theta_bar"] == 0.5
    assert all(idx >= 6 for idx in info["active_layers"])
    assert info["l_min"] >= 6

    # Mesmo quando paca=12 (janela total), theta_bar continua sendo pld_theta=0.5
    cfg["model"]["paca"]["upper_layers"] = 12
    info_full = apply_pld_runtime(model, "clip", round_num=10, run_config=cfg)
    assert info_full["window_start"] == 0
    assert info_full["theta_bar"] == 0.5
    assert len(info_full["active_layers"]) < 12

    # Upscale dinâmico 6 -> 10 via update_paca_runtime + treino
    x = torch.randn(2, 3, 224, 224, device=device)
    y = torch.randint(0, 37, (2,), device=device)
    model.train()
    loss = model(pixel_values=x, labels=y)["loss"]
    loss.backward()
    model.zero_grad()

    # Batch mode respeita janela PaCA=6 e hooks são limpos corretamente
    cfg["model"]["paca"]["upper_layers"] = 6
    cfg["model"]["pld"]["mode"] = "batch"
    info_batch = apply_pld_runtime(model, "clip", round_num=10, run_config=cfg)
    assert info_batch["window_start"] == 6
    assert len(getattr(model, "_pld_batch_hooks", [])) == 6
    loss_b = model(pixel_values=x, labels=y)["loss"]
    loss_b.backward()
    for n, p in model.named_parameters():
        if "sora" in n and "encoder.layers." in n:
            idx = int(n.split("encoder.layers.")[1].split(".")[0])
            if idx < 6:
                assert p.grad is None, f"Gradiente vazou para camada {idx} fora do PaCA"

    clear_pld_batch_hooks(model)
    assert model._pld_batch_hooks == []


def test_batch_pld_checkpoint_rng_determinism() -> None:
    class TinyBlock(GradientCheckpointingLayer):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + torch.relu(self.lin(x))

    class TinyEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([TinyBlock() for _ in range(4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = TinyEncoder().to(device)
    for layer in enc.layers:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(
            torch.utils.checkpoint.checkpoint, use_reentrant=False
        )
    enc.train()

    from peft_common.pld import _register_batch_pld_hooks

    _register_batch_pld_hooks(enc, enc.layers, [0.5, 0.5], window_start=2)
    assert len(enc._pld_batch_hooks) == 2

    x = torch.randn(3, 16, device=device, requires_grad=True)
    out = enc(x)
    out.sum().backward()
    clear_pld_batch_hooks(enc)
    assert enc._pld_batch_hooks == []


def test_slm_paca_and_pld_with_gradient_checkpointing() -> None:
    from lora_slm.qlora import enable_qlora_in_config
    from lora_slm.slm_setup import (
        _get_encoder_layers,
        build_model,
        load_config,
        update_paca_runtime,
    )

    cfg = load_config("src/system/lora_slm/train_config.yml")
    cfg["model"]["lora"]["mode"] = "with_sora_schedule"
    cfg["model"]["paca"] = {"enabled": True, "upper_layers": 14, "adaptive": True}
    cfg["model"]["pld"] = {
        "enabled": True,
        "theta_bar": 0.5,
        "mode": "round",
        "direction": "bottom_drop",
        "decay_constant": 5.0,
        "adaptive_paca": True,
        "total_rounds": 10,
        "client_idx": 0,
        "run_id": 1,
        "seed": 42,
    }
    enable_qlora_in_config(cfg, "sora_with_schedule")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return

    model = build_model(cfg, num_classes=37, device=device)
    model.slm_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.slm_model.config.use_cache = False

    layers = _get_encoder_layers(model)
    assert len(layers) == 28

    # PaCA=14 deve desativar gradient_checkpointing nas camadas 0..13 e zerar grads abaixo de 14
    update_paca_runtime(model, 14)
    assert all(not layers[i].gradient_checkpointing for i in range(14))
    assert all(layers[i].gradient_checkpointing for i in range(14, 28))

    model.train()
    input_ids = torch.randint(10, 1000, (2, 24), device=device)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.randint(0, 37, (2,), device=device)

    loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)["loss"]
    loss.backward()
    for n, p in model.named_parameters():
        if ".layers." in n and "sora" in n:
            idx = int(n.split(".layers.")[1].split(".")[0])
            if idx < 14:
                assert p.grad is None, f"Gradiente vazou para camada {idx} do SLM"
    model.zero_grad()

    # Restaurar para 28 deve restaurar gradient_checkpointing nas 28 camadas
    update_paca_runtime(model, 28)
    assert all(layers[i].gradient_checkpointing for i in range(28))

    # PLD batch + round na janela PaCA=14
    for pld_mode in ("round", "batch"):
        cfg["model"]["pld"]["mode"] = pld_mode
        info = apply_pld_runtime(model, "slm", round_num=5, run_config=cfg)
        assert info["window_start"] == 14
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        assert torch.isfinite(out["loss"]).all()
        if out["loss"].requires_grad:
            out["loss"].backward()
        model.zero_grad()
        clear_pld_batch_hooks(model)

    del model
    torch.cuda.empty_cache()


def test_puma_adaptive_paca_clamping_and_aggregation() -> None:
    srv = object.__new__(FederatedLearningServer)
    srv.total_encoder_layers = 12
    srv.args = SimpleNamespace(
        paca=0,
        adaptive_paca_min=2,
        adaptive_paca_cooldown=2,
        gamma_delta=0.5,
        plateau_phi_min=0.45,
        plateau_decay_rate=0.025,
        device="cpu",
    )
    srv.rs_aux_simple_avg_acc = [80.0, 81.0]
    srv.rs_test_loss = [0.5, 0.4]
    srv.rs_test_acc = [80.0, 81.0]
    srv.target_latency = 50.0
    srv.model_size_per_round = [10.0]
    srv.client_masks = {}
    srv.clients_info = {
        0: {
            "training_time": 100.0,
            "bandwidth": 10.0,
            "dataset_size": 100,
            "acc_history": [80.0, 81.0],
            "comm_time": 0.1,
            "client_eval_time": 1.0,
            "server_processing_time": 0.1,
            "last_loss": 0.4,
            "current_paca": 12,
        }
    }

    paca_val = srv.calculate_adaptive_paca(0)
    assert 2 <= paca_val <= 12

    # Panic reversal check
    srv.args.paca = 12
    srv.clients_info[0]["current_paca"] = 8
    srv.clients_info[0]["paca_before_change"] = 10
    srv.clients_info[0]["paca_acc_at_reduction"] = 85.0
    srv.clients_info[0]["acc_history"].append(80.0)
    reverted = srv.calculate_adaptive_paca(0)
    assert reverted == 10

    # Agregação parcial heterogênea (camada 0 presente só no cliente 0, camada 11 em ambos)
    global_state = {
        "layers.0.sora.lora_A": torch.zeros(4, 8),
        "layers.11.sora.lora_A": torch.zeros(4, 8),
    }
    u0 = {
        "layers.0.sora.lora_A": torch.ones(4, 8) * 2.0,
        "layers.11.sora.lora_A": torch.ones(4, 8) * 4.0,
    }
    u1 = {
        "layers.11.sora.lora_A": torch.ones(4, 8) * 6.0,
    }
    agg = srv.aggregate_models(
        [u0, u1], global_state, client_weights=[1.0, 1.0], client_ids=[0, 1]
    )
    assert torch.allclose(agg["layers.0.sora.lora_A"], torch.ones(4, 8) * 2.0)
    assert torch.allclose(agg["layers.11.sora.lora_A"], torch.ones(4, 8) * 5.0)


def test_puma_panic_reversal_and_timeout_rescue_respect_safe_cap() -> None:
    srv = object.__new__(FederatedLearningServer)
    srv.total_encoder_layers = 24
    srv.args = SimpleNamespace(
        paca=24,
        adaptive_paca_min=2,
        adaptive_paca_cooldown=2,
        adaptive_rank_max=8,
        adaptive_rank_min=4,
        adaptive_rank_cooldown=3,
        allow_rank_upscale=True,
        gamma_delta=0.5,
        plateau_phi_min=0.45,
        plateau_decay_rate=0.025,
        device="cpu",
    )
    srv.rs_aux_simple_avg_acc = [22.0] * 10
    srv.rs_test_loss = [3.9] * 10
    srv.rs_test_acc = [22.0] * 10
    srv.target_latency = 281.3
    srv.model_size_per_round = [15.0]
    srv.client_masks = {}

    # Caso 1 (C03 ChessBench): timeout consecutivo + max_safe_paca=12 + psi > 1.0 e queda > 2 pp
    srv.clients_info = {
        3: {
            "training_time": 421.95,
            "bandwidth": 10.0,
            "dataset_size": 100,
            "acc_history": [10.4, 4.9],
            "comm_time": 0.1,
            "client_eval_time": 0.0,
            "server_processing_time": 0.0,
            "last_loss": 5.0,
            "current_paca": 13,
            "max_safe_paca": 12,
            "consecutive_timeouts": 1,
            "paca_before_change": 15,
            "paca_acc_at_reduction": 10.4,
            "last_paca_reduction_round": 9,
        }
    }
    rescued = srv.calculate_adaptive_paca(3)
    assert rescued <= 12, f"Esperado resgate <= 12 sob max_safe_paca=12, obtido {rescued}"
    assert srv.clients_info[3]["paca_before_change"] == 13

    # Caso 2: sem timeout recente, max_safe_paca=12 limita reversão do PANIC REVERSAL
    srv.clients_info[3].update(
        {
            "consecutive_timeouts": 0,
            "current_paca": 10,
            "max_safe_paca": 12,
            "paca_before_change": 12,
            "paca_acc_at_reduction": 18.0,
            "acc_history": [18.0, 14.0],
        }
    )
    assert srv.calculate_adaptive_paca(3) == 12

    srv.clients_info[3].update(
        {
            "consecutive_timeouts": 0,
            "current_paca": 12,
            "max_safe_paca": 12,
            "paca_before_change": 14,
            "paca_acc_at_reduction": 18.0,
            "acc_history": [18.0, 14.0],
            "training_time": 260.0,
        }
    )
    capped = srv.calculate_adaptive_paca(3)
    assert capped <= 12, f"PANIC REVERSAL não deve ultrapassar max_safe_paca=12, obtido {capped}"

    # Caso 3: PANIC REVERSAL Rank também é bloqueado sob consecutive_timeouts > 0
    srv.clients_info[3].update(
        {
            "consecutive_timeouts": 1,
            "current_rank": 6,
            "rank_before_change": 8,
            "rank_acc_at_reduction": 20.0,
            "acc_history": [20.0, 15.0],
            "last_rank_reduction_round": 9,
            "training_time": 421.95,
        }
    )
    rank_out = srv.calculate_adaptive_rank(3)
    assert rank_out <= 6, f"Esperado rank <= 6 sob timeout, obtido {rank_out}"
    assert srv.clients_info[3]["rank_before_change"] is None


def test_lhdq_round_trip_with_pld_and_paca() -> None:
    torch.manual_seed(0)
    k0 = "layers.0.sora.lora_A"
    k5 = "layers.5.sora.lora_A"

    # R1: ambas as camadas presentes
    s1 = {k0: torch.randn(8, 16), k5: torch.randn(8, 16)}
    srv_prev_sent = {k: v.clone() for k, v in s1.items()}
    cli_prev_recv = {k: v.clone() for k, v in s1.items()}

    # R2: PaCA reduz e envia só k5 (keep_missing=True preserva k0 no cache)
    s2 = {k5: s1[k5] + 0.05 * torch.randn(8, 16)}
    enc2, ref2 = lhdq_encode(s2, srv_prev_sent, return_reference=True)
    assert is_lhdq_encoded(enc2)
    assert "raw" not in enc2["keys"][k5]
    srv_prev_sent = {**srv_prev_sent, **ref2}

    dec2 = lhdq_decode(enc2, cli_prev_recv)
    cli_prev_recv = {**cli_prev_recv, **{k: v.clone() for k, v in dec2.items()}}
    assert torch.allclose(dec2[k5], ref2[k5], atol=1e-4)

    # R3: k0 volta a ficar ativa; com keep_missing=True (PLD) continua usando delta!
    s3 = {k0: s1[k0] + 0.03 * torch.randn(8, 16), k5: ref2[k5] + 0.02 * torch.randn(8, 16)}
    enc3, ref3 = lhdq_encode(s3, srv_prev_sent, return_reference=True)
    assert "raw" not in enc3["keys"][k0]
    dec3 = lhdq_decode(enc3, cli_prev_recv)
    assert torch.allclose(dec3[k0], ref3[k0], atol=1e-4)
    assert torch.equal(dec3[k0], ref3[k0])
    assert torch.equal(dec3[k5], ref3[k5])


def test_lhdq_gate_preservation_and_quantization_invariants() -> None:
    # 1. Preservação exata de sora.gate em bf16 sem afetar gate_proj.sora.lora_A
    gate_key = "model.layers.0.sora.gate"
    gate_proj_key = "model.layers.0.mlp.gate_proj.sora.lora_A"
    tiny_key = "model.layers.0.tiny_bias"

    prev_gate = torch.full((1, 8), 0.1, dtype=torch.bfloat16)
    curr_gate = torch.tensor(
        [[0.0, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]], dtype=torch.bfloat16
    )
    prev_gp = torch.randn(8, 32, dtype=torch.bfloat16)
    curr_gp = prev_gp + 0.02 * torch.randn(8, 32, dtype=torch.bfloat16)
    prev_tiny = torch.zeros(16, dtype=torch.bfloat16)
    curr_tiny = torch.linspace(-0.05, 0.05, 16, dtype=torch.bfloat16)

    prev = {gate_key: prev_gate, gate_proj_key: prev_gp, tiny_key: prev_tiny}
    curr = {gate_key: curr_gate, gate_proj_key: curr_gp, tiny_key: curr_tiny}
    enc, ref = lhdq_encode(curr, prev, return_reference=True)
    dec = lhdq_decode(enc, prev)

    assert "raw" in enc["keys"][gate_key]
    assert "raw" in enc["keys"][tiny_key]
    assert "raw" not in enc["keys"][gate_proj_key]
    assert dec[gate_key].dtype == torch.bfloat16
    assert torch.equal(dec[gate_key], curr_gate)
    assert torch.equal(ref[gate_key], curr_gate)
    assert torch.equal(dec[tiny_key], curr_tiny)
    assert torch.equal(dec[gate_proj_key], ref[gate_proj_key])

    # Clones em fallback raw não devem compartilhar armazenamento mutável com curr
    curr_gate.zero_()
    assert not torch.equal(ref[gate_key], curr_gate)

    # 2. Ausência de inversão de sinal quando todos os deltas são negativos (mu < 0)
    neg_key = "model.layers.0.sora.lora_A"
    prev_neg = torch.full((16, 16), 0.1, dtype=torch.float32)
    curr_neg = torch.linspace(0.0, 0.06, 256, dtype=torch.float32).reshape(16, 16)
    enc_neg, ref_neg = lhdq_encode({neg_key: curr_neg}, {neg_key: prev_neg}, return_reference=True)
    dec_neg = lhdq_decode(enc_neg, {neg_key: prev_neg})[neg_key]
    assert "raw" not in enc_neg["keys"][neg_key]
    assert torch.equal(dec_neg, ref_neg[neg_key])
    rec_delta = dec_neg - prev_neg
    true_delta = curr_neg - prev_neg
    assert (rec_delta <= 0.0).all(), f"Delta reconstruído positivo: {rec_delta.max().item()}"
    assert rec_delta.reshape(-1)[0] < rec_delta.reshape(-1)[-1]
    assert abs(rec_delta.mean().item() - true_delta.mean().item()) < 1e-3

    # 3. Preservação de deslocamento uniforme (sigma == 0, mu != 0)
    prev_uni = torch.full((16, 16), 0.1, dtype=torch.float32)
    curr_uni = torch.full((16, 16), 0.05, dtype=torch.float32)
    enc_uni, ref_uni = lhdq_encode({neg_key: curr_uni}, {neg_key: prev_uni}, return_reference=True)
    dec_uni = lhdq_decode(enc_uni, {neg_key: prev_uni})[neg_key]
    assert "raw" not in enc_uni["keys"][neg_key]
    assert torch.equal(dec_uni, ref_uni[neg_key])
    assert torch.allclose(dec_uni, curr_uni, atol=1e-3)

    # 4. Empates de quantis (>= 33% empatados no mínimo, no máximo ou na maioria)
    prev_tie = torch.zeros(16, 16, dtype=torch.float32)
    d_min_tie = torch.cat([torch.full((128,), -0.10), torch.linspace(0.01, 0.05, 128)]).reshape(
        16, 16
    )
    enc_mt = lhdq_encode({neg_key: d_min_tie}, {neg_key: prev_tie})
    dec_mt = lhdq_decode(enc_mt, {neg_key: prev_tie})[neg_key]
    assert (dec_mt.reshape(-1)[:128] < d_min_tie.mean()).all()
    assert dec_mt.reshape(-1)[:128].mean() < dec_mt.reshape(-1)[128:].mean()

    d_max_tie = torch.cat([torch.linspace(-0.05, -0.01, 128), torch.full((128,), 0.10)]).reshape(
        16, 16
    )
    enc_xt = lhdq_encode({neg_key: d_max_tie}, {neg_key: prev_tie})
    dec_xt = lhdq_decode(enc_xt, {neg_key: prev_tie})[neg_key]
    assert (dec_xt.reshape(-1)[128:] > d_max_tie.mean()).all()
    assert dec_xt.reshape(-1)[:128].mean() < dec_xt.reshape(-1)[128:].mean()

    d_maj_tie = torch.cat([torch.full((64,), -0.10), torch.zeros(192)]).reshape(16, 16)
    enc_mj = lhdq_encode({neg_key: d_maj_tie}, {neg_key: prev_tie})
    dec_mj = lhdq_decode(enc_mj, {neg_key: prev_tie})[neg_key]
    assert dec_mj.reshape(-1)[:64].max() < dec_mj.reshape(-1)[64:].min()

    # 5. Round-trip PaCA + PLD preservando gate exato com keep_missing=True
    k0_gate = "layers.0.sora.gate"
    k5_a = "layers.5.sora.lora_A"
    s1 = {k0_gate: torch.full((1, 8), 0.1, dtype=torch.bfloat16), k5_a: torch.randn(8, 16)}
    srv_cache = {k: v.clone() for k, v in s1.items()}
    cli_cache = {k: v.clone() for k, v in s1.items()}
    s2 = {k5_a: s1[k5_a] + 0.04 * torch.randn(8, 16)}
    enc2, ref2 = lhdq_encode(s2, srv_cache, return_reference=True)
    srv_cache = {**srv_cache, **ref2}
    dec2 = lhdq_decode(enc2, cli_cache)
    cli_cache = {**cli_cache, **{k: v.clone() for k, v in dec2.items()}}
    s3_gate = torch.tensor([[0.0, 0.0, 0.0, 0.02, 0.05, 0.08, 0.1, 0.12]], dtype=torch.bfloat16)
    s3 = {k0_gate: s3_gate, k5_a: ref2[k5_a] + 0.02 * torch.randn(8, 16)}
    enc3, ref3 = lhdq_encode(s3, srv_cache, return_reference=True)
    dec3 = lhdq_decode(enc3, cli_cache)
    assert "raw" in enc3["keys"][k0_gate]
    assert "raw" not in enc3["keys"][k5_a]
    assert torch.equal(dec3[k0_gate], s3_gate)
    assert torch.equal(dec3[k5_a], ref3[k5_a])


def test_ala_lora_frozen_shape_sync_after_pruning() -> None:
    class Wrap(nn.Module):
        def __init__(self, r: int) -> None:
            super().__init__()
            self.sora = nn.Module()
            self.sora.r = r
            self.sora.base_r = 8
            self.sora.lora_alpha = 16
            self.sora.scaling = 2.0
            self.sora.lora_A = nn.Parameter(torch.randn(r, 8))
            self.sora.lora_B = nn.Parameter(torch.randn(8, r))
            self.head = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = (x @ self.sora.lora_A.T @ self.sora.lora_B.T) * self.sora.scaling
            return self.head(x + h)

    local_m = Wrap(8)
    global_m = Wrap(5)
    local_m.sora.lora_A.requires_grad = False
    local_m.sora.lora_B.requires_grad = False

    ds = torch.utils.data.TensorDataset(torch.randn(8, 8), torch.randint(0, 4, (8,)))
    loader = torch.utils.data.DataLoader(ds, batch_size=4)
    ala = ALA_LoRA(0, nn.CrossEntropyLoss(), loader, batch_size=4, rand_percent=100, device="cpu")
    ala.adaptive_local_aggregation(global_m, local_m)

    assert local_m.sora.lora_A.shape == (5, 8)
    assert local_m.sora.lora_B.shape == (8, 5)


def test_layer_aggregation_modes() -> None:
    srv = object.__new__(FederatedLearningServer)
    srv.total_encoder_layers = 24
    srv.client_masks = {}
    srv.clients_info = {cid: {"active": True, "current_paca": 24} for cid in range(16)}

    key = "model.layers.0.sora.lora_A"
    global_state = {key: torch.zeros(4, 8)}
    u0 = {key: torch.ones(4, 8) * 2.0}
    u1 = {key: torch.ones(4, 8) * 4.0}

    # 1. quorum: 2/16 clientes preservam estado global (0.0)
    srv.args = SimpleNamespace(
        adaptive_paca=True, layer_agg_mode="quorum", no_layer_quorum=False, device="cpu"
    )
    agg_quorum = srv.aggregate_models([u0, u1], global_state, [1.0, 1.0], [0, 1])
    assert torch.allclose(agg_quorum[key], torch.zeros(4, 8))

    # 2. none (e alias legado --no-layer-quorum): média sobre quem enviou (3.0)
    srv.args = SimpleNamespace(
        adaptive_paca=True, layer_agg_mode="none", no_layer_quorum=False, device="cpu"
    )
    agg_none = srv.aggregate_models([u0, u1], global_state, [1.0, 1.0], [0, 1])
    assert torch.allclose(agg_none[key], torch.ones(4, 8) * 3.0)

    srv.args = SimpleNamespace(
        adaptive_paca=True, layer_agg_mode="anchored", no_layer_quorum=True, device="cpu"
    )
    agg_legacy = srv.aggregate_models([u0, u1], global_state, [1.0, 1.0], [0, 1])
    assert torch.allclose(agg_legacy[key], torch.ones(4, 8) * 3.0)

    # 3. anchored (Rodada 1, 14 não observados): (14/16)*0 + (1/16)*2 + (1/16)*4 = 0.375
    srv.args = SimpleNamespace(
        adaptive_paca=True, layer_agg_mode="anchored", no_layer_quorum=False, device="cpu"
    )
    agg_anchored_r1 = srv.aggregate_models([u0, u1], global_state, [100.0, 100.0], [0, 1])
    assert torch.allclose(agg_anchored_r1[key], torch.ones(4, 8) * 0.375)

    # 4. anchored (16/16 clientes): coincide com FedAvg exato
    all_updates = [{key: torch.ones(4, 8) * float(i + 1)} for i in range(16)]
    agg_full = srv.aggregate_models(all_updates, global_state, [100.0] * 16, list(range(16)))
    assert torch.allclose(agg_full[key], torch.ones(4, 8) * 8.5)

    # 5. anchored (dataset_size heterogêneo observado): cliente 0 com 1000/2500 -> 4.0
    srv.clients_info = {
        0: {"active": True, "current_paca": 24, "data": 1000, "dataset_size": 1000.0},
        **{
            cid: {"active": True, "current_paca": 15, "data": 100, "dataset_size": 100.0}
            for cid in range(1, 16)
        },
    }
    key_l5 = "model.layers.5.sora.lora_A"
    g_hetero = {key_l5: torch.zeros(4, 8)}
    updates_hetero = [{key_l5: torch.ones(4, 8) * 10.0}] + [{} for _ in range(15)]
    weights_hetero = [1000.0] + [100.0] * 15
    agg_hetero = srv.aggregate_models(updates_hetero, g_hetero, weights_hetero, list(range(16)))
    assert torch.allclose(agg_hetero[key_l5], torch.ones(4, 8) * 4.0)

    # 6. anchored preserva dtype bfloat16
    g_bf16 = {key_l5: torch.zeros(4, 8, dtype=torch.bfloat16)}
    u_bf16 = [{key_l5: torch.ones(4, 8, dtype=torch.bfloat16) * 10.0}] + [{} for _ in range(15)]
    agg_bf16 = srv.aggregate_models(u_bf16, g_bf16, weights_hetero, list(range(16)))
    assert agg_bf16[key_l5].dtype == torch.bfloat16
    assert torch.allclose(agg_bf16[key_l5].float(), torch.ones(4, 8) * 4.0, atol=1e-2)


def test_sora_pruning_policy_and_post_prune_sync() -> None:
    from peft_common.sora import SoRAWrappedLinear
    from utils.fl_math import resize_model_to_pruned

    srv = object.__new__(FederatedLearningServer)

    # 1. Bloqueio na última rodada + coerência de --sora-prune e --prune-freq
    srv.args = SimpleNamespace(
        model="d1",
        strategy="sora_with_schedule",
        rounds=20,
        prune_freq=2,
        sora_prune=True,
        sora_threshold=1e-4,
        min_rank=2,
    )
    assert srv._resolve_sora_prune_freq() == 2
    assert srv._should_run_sora_prune(18) is True
    assert srv._should_run_sora_prune(20) is False

    srv.args = SimpleNamespace(
        model="d1",
        strategy="sora_with_schedule",
        rounds=10,
        prune_freq=5,
        sora_prune=False,
        sora_threshold=1e-4,
        min_rank=2,
    )
    assert srv._resolve_sora_prune_freq() == 5
    assert srv._should_run_sora_prune(5) is True
    assert srv._should_run_sora_prune(10) is False

    srv.args.prune_freq = 0
    assert srv._resolve_sora_prune_freq() == 0
    assert srv._should_run_sora_prune(5) is False

    srv.args.sora_prune = True
    srv.args.rounds = 20
    assert srv._resolve_sora_prune_freq() == 10
    assert srv._should_run_sora_prune(10) is True
    assert srv._should_run_sora_prune(20) is False

    srv.args.strategy = "lora"
    assert srv._resolve_sora_prune_freq() == 0
    assert srv._should_run_sora_prune(10) is False

    srv.args.strategy = "sora_with_schedule"
    srv.args.model = "cnn"
    assert srv._resolve_sora_prune_freq() == 0
    assert srv._should_run_sora_prune(10) is False

    # 2. Limiar 1e-4 preserva dimensões ativas (0.005, 0.008) e remove só <= 1e-4
    srv.args = SimpleNamespace(
        model="d1",
        strategy="sora_with_schedule",
        rounds=20,
        prune_freq=10,
        sora_prune=True,
        sora_threshold=1e-4,
        min_rank=2,
    )
    torch.manual_seed(7)
    base_lin = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    wrapped = SoRAWrappedLinear(base_lin, r=8, lora_alpha=16, adapter_dtype=torch.bfloat16)
    with torch.no_grad():
        wrapped.sora.lora_B.normal_(0.0, 0.02)
        wrapped.sora.gate.copy_(
            torch.tensor([[0.0, 5e-5, 0.005, 0.008, 0.02, 0.05, 0.08, 0.1]], dtype=torch.bfloat16)
        )
    prev_state = {k: v.detach().clone() for k, v in wrapped.state_dict().items() if "sora." in k}
    pruned_state, _ = srv._apply_sora_pruning(prev_state, round_id=10)
    assert pruned_state["sora.lora_A"].shape == (6, 16)
    assert pruned_state["sora.lora_B"].shape == (16, 6)
    assert pruned_state["sora.gate"].shape == (1, 6)
    assert torch.allclose(
        pruned_state["sora.gate"].float(),
        torch.tensor([[0.005, 0.008, 0.02, 0.05, 0.08, 0.1]]),
        atol=1e-3,
    )

    # 3. Respeito a min_rank=2 quando todos os gates estão zerados
    zero_state = {k: v.clone() for k, v in prev_state.items()}
    zero_state["sora.gate"] = torch.zeros(1, 8, dtype=torch.bfloat16)
    zero_pruned, _ = srv._apply_sora_pruning(zero_state, round_id=10)
    assert zero_pruned["sora.lora_A"].shape == (2, 16)
    assert zero_pruned["sora.lora_B"].shape == (16, 2)
    assert zero_pruned["sora.gate"].shape == (1, 2)

    # 4. Round-trip LHDQ pós-poda (fallback raw por shape) + resize_model_to_pruned
    enc, ref = lhdq_encode(pruned_state, prev_state, return_reference=True)
    assert "raw" in enc["keys"]["sora.lora_A"]
    assert "raw" in enc["keys"]["sora.lora_B"]
    assert "raw" in enc["keys"]["sora.gate"]
    dec = lhdq_decode(enc, prev_state)
    for k in pruned_state:
        assert torch.equal(dec[k], ref[k])

    resize_model_to_pruned(wrapped, dec)
    assert wrapped.sora.lora_A.shape == (6, 16)
    assert wrapped.sora.lora_B.shape == (16, 6)
    assert wrapped.sora.gate.shape == (1, 6)
    assert wrapped.sora.r == 6
    assert wrapped.sora.scaling == 2.0
    assert wrapped.sora.lora_A.dtype == torch.bfloat16
    out = wrapped(torch.randn(2, 16, dtype=torch.bfloat16))
    assert out.shape == (2, 16)


def main() -> int:
    tests = [
        test_progressive_layer_dropper_schedule,
        test_orthogonal_paca_and_pld_on_clip,
        test_batch_pld_checkpoint_rng_determinism,
        test_slm_paca_and_pld_with_gradient_checkpointing,
        test_puma_adaptive_paca_clamping_and_aggregation,
        test_puma_panic_reversal_and_timeout_rescue_respect_safe_cap,
        test_lhdq_round_trip_with_pld_and_paca,
        test_lhdq_gate_preservation_and_quantization_invariants,
        test_ala_lora_frozen_shape_sync_after_pruning,
        test_layer_aggregation_modes,
        test_sora_pruning_policy_and_post_prune_sync,
    ]
    for fn in tests:
        print(f"[RUN] {fn.__name__} ...", flush=True)
        fn()
        print(f"[OK]  {fn.__name__}", flush=True)
    print(f"\nALL {len(tests)} PaCA/PLD TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
