"""Ponto de entrada unificado e modo centralizado do cliente Federated Learning."""

import argparse
import logging
import os
import random
import socket
import sys
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.append(str(parent_dir))

from ALA import ALA  # noqa: E402
from ALA_LoRA import ALA_LoRA  # noqa: E402
from client_data import (  # noqa: E402
    ClientHistory,
    build_client_dataloaders,
    load_data,
    save_results,
)
from client_training import (  # noqa: E402
    build_client_model,
    local_initialization,
    local_training,
    map_sequential_to_simplemodel,
    resolve_device,
    resolve_heterogeneous_paca,
)
from client_v2x import (  # noqa: E402
    P2PWeightStore,
    V2VReceiver,
    exchange_v2i_model,
    run_decentralized_client,
    send_p2p_model,
    send_v2v_results,
    wait_for_encounter,
    wait_for_round_signal,
    write_v2i_failure,
)
from lora_slm.qlora import set_qlora_state_dict  # noqa: E402
from round_protocol import (  # noqa: E402
    CONTROL_TIMEOUT,
    CheckedBatches,
    RoundCancelled,
    RoundControl,
    is_round_message,
    round_message,
)

from utils.fl_math import (  # noqa: E402
    dequantization,
    evaluate_model,
    quantization,
    resize_model_to_pruned,
)
from utils.lhdq import is_lhdq_encoded, lhdq_decode, lhdq_encode  # noqa: E402
from utils.network_utils import recv_data, send_data  # noqa: E402

logging.basicConfig(
    level=logging.DEBUG,
    format="%(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

__all__ = [
    "ClientHistory",
    "P2PWeightStore",
    "V2VReceiver",
    "build_client_dataloaders",
    "build_client_model",
    "exchange_v2i_model",
    "load_data",
    "local_initialization",
    "local_training",
    "main",
    "map_sequential_to_simplemodel",
    "parse_args",
    "resolve_device",
    "resolve_heterogeneous_paca",
    "run_centralized_client",
    "run_decentralized_client",
    "save_results",
    "send_p2p_model",
    "send_v2v_results",
    "wait_for_encounter",
    "wait_for_round_signal",
    "write_v2i_failure",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Federated Learning Client")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--dataset", type=str, default="Cifar100")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Diretório com config.json, train/ e test/; mantém o nome lógico do dataset",
    )
    parser.add_argument("--client-idx", type=int, default=0)
    parser.add_argument("--in-features", type=int, default=3)
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--dim", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--random-client", action="store_true")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda", "mps"])
    parser.add_argument("-did", "--device_id", type=str, default="0")
    parser.add_argument("--ala", type=int, default=0)
    parser.add_argument(
        "--model", type=str, default="cnn", choices=["cnn", "clip", "slm", "lfm", "d1"]
    )
    parser.add_argument("--config", type=str, default="lora_clip/train_config.yml")
    parser.add_argument("--experiments", type=int, default=1)
    parser.add_argument("--run-id", type=int, default=1)
    parser.add_argument("--execution-id", default="", help="ID da simulação V2V/V2I")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--encounters-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-name", type=str, default="default_exp", help="Nome da sessão")
    parser.add_argument(
        "--timestamp", type=str, default="", help="Timestamp para diferenciar rodadas de simulação"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="lora",
        choices=["lora", "adalora", "sora_with_schedule", "sora_no_schedule"],
    )
    parser.add_argument("--rank", type=int, default=8, help="Rank para o SoRA/LoRA")
    parser.add_argument(
        "--paca", type=int, default=12, help="Número de camadas para a estratégia PaCA"
    )

    # --- Parâmetros de Sparsidade (SoRA) ---
    parser.add_argument(
        "--sparse-lr",
        type=float,
        default=None,
        help="Taxa de aprendizado para a poda (Softshrink)",
    )
    parser.add_argument(
        "--max-lambda", type=float, default=None, help="Força máxima da penalidade L1 (max_lambda)"
    )

    # --- PaCA Heterogêneo ---
    parser.add_argument(
        "--random-paca",
        action="store_true",
        help="Sorteia um valor de PaCA aleatório para este cliente",
    )
    parser.add_argument(
        "--paca-min", type=int, default=1, help="Valor mínimo de PaCA no sorteio aleatório"
    )
    parser.add_argument(
        "--paca-max", type=int, default=12, help="Valor máximo de PaCA no sorteio aleatório"
    )
    parser.add_argument(
        "--paca-list",
        type=str,
        default=None,
        help='Lista de PaCAs pré-definidos por cliente (ex: "4,6,8,12"). '
        "O cliente usa o valor na posição client_idx %% len(lista)",
    )
    parser.add_argument(
        "--adaptive-paca",
        action="store_true",
        help="Informa ao cliente que o PaCA recebido vem do motor γ^c (acopla θ_bar do PLD)",
    )
    parser.add_argument(
        "--pld",
        action="store_true",
        help="Ativa Progressive Layer Dropping (Zhang & He, NeurIPS 2020)",
    )
    parser.add_argument(
        "--pld-theta",
        type=float,
        default=0.5,
        help="Taxa limite de retenção θ_bar ∈ (0, 1] no PLD (default: 0.5)",
    )
    parser.add_argument(
        "--pld-mode",
        type=str,
        default="round",
        choices=["round", "batch"],
        help="Granularidade do sorteio PLD: round (por rodada/cliente) ou batch (Alg. 1)",
    )
    parser.add_argument(
        "--pld-direction",
        type=str,
        default="top_drop",
        choices=["top_drop", "bottom_drop", "uniform"],
        help="Distribuição de drop por profundidade no PLD (default: top_drop)",
    )
    parser.add_argument(
        "--pld-decay",
        type=float,
        default=5.0,
        help="Constante de decaimento temporal γ_pld = decay / rounds (default: 5.0)",
    )
    parser.add_argument(
        "--prune",
        type=int,
        default=1,
        choices=[0, 1],
        help="Habilitar pruning estrutural (1=sim, 0=não, default: 1)",
    )
    parser.add_argument(
        "--mode", type=str, default="centralized", choices=["centralized", "decentralized"]
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=0,
        help="Limite de epocas no modo descentralizado (0 = infinito)",
    )
    parser.add_argument(
        "--delta-coding",
        action="store_true",
        help="Ativa LHDQ centralizado ou deltas OTA no uplink e LHDQ no downlink V2V",
    )

    # --- Otimização de Avaliação ---
    parser.add_argument(
        "--skip-post-eval",
        action="store_true",
        help="Pula todas as avaliações pós-treino no cliente (local_test_acc e train_acc) "
        "para máxima velocidade, mantendo apenas Global Model Test Acc",
    )
    parser.add_argument(
        "--skip-train-eval",
        action="store_true",
        help="Pula apenas a avaliação demorada no conjunto de treino pós-treino",
    )

    # --- QLoRA (backbone 4-bit NF4 + adaptadores LoRA 16 bits) ---
    parser.add_argument(
        "--qlora",
        action="store_true",
        help="Ativa QLoRA/QSoRA (slm/lfm/d1 com lora ou sora_*, modo centralizado)",
    )

    # --- Simulação de Straggler (Cliente Lento / Timeout) ---
    parser.add_argument(
        "--straggler-idx",
        type=int,
        default=-1,
        help="Índice do cliente para simulação de atraso artificial (straggler)",
    )
    parser.add_argument(
        "--straggler-delay",
        type=float,
        default=0.0,
        help="Tempo de atraso artificial em segundos para o cliente straggler",
    )
    parser.add_argument(
        "--straggler-round",
        type=int,
        default=2,
        help="Rodada (1-based) em que o atraso artificial será aplicado (default: 2)",
    )

    args = parser.parse_args()
    if args.mode == "decentralized":
        if args.model not in ("cnn", "clip"):
            parser.error("V2X requer CNN ou CLIP.")
        if args.model == "clip":
            from v2v_fl.clip_config import validate_clip

            validate_clip(
                args.dataset, args.strategy, args.rank, args.paca, args.batch_size, args.ala
            )
            if args.adaptive_paca or args.random_paca or args.paca_list or args.pld:
                parser.error("CLIP veicular requer PaCA fixo e homogêneo.")
            args.prune = 0
    return args


# =====================================================================
# MODO CENTRALIZADO (EXECUÇÃO POR RODADAS TCP)
# =====================================================================


def _decode_server_payload(
    global_state: dict,
    previous_recv_state: dict,
    delta_coding: bool,
    keep_missing: bool = False,
) -> tuple[dict, dict, float]:
    """Descomprime o payload recebido do servidor (LHDQ ou INT8) e atualiza a referência."""
    start = time.time()
    if is_lhdq_encoded(global_state):
        global_state = lhdq_decode(global_state, previous_recv_state)
        ref_update = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in global_state.items()
        }
        previous_recv_state = (
            {**previous_recv_state, **ref_update} if keep_missing else ref_update
        )
    else:
        if delta_coding:
            ref_update = {
                k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in global_state.items()
            }
            previous_recv_state = (
                {**previous_recv_state, **ref_update} if keep_missing else ref_update
            )
        else:
            global_state = dequantization(global_state)
    return global_state, previous_recv_state, time.time() - start


def _encode_client_payload(
    updated_state: dict,
    previous_sent_state: dict,
    round_num: int,
    delta_coding: bool,
    keep_missing: bool = False,
) -> tuple[dict, dict, float]:
    """Comprime os pesos locais (LHDQ ou INT8 padrão) para envio."""
    start = time.time()
    use_lhdq = delta_coding and round_num >= 1 and bool(previous_sent_state)
    if use_lhdq:
        updated_state, ref_update = lhdq_encode(
            updated_state, previous_sent_state, return_reference=True
        )
        previous_sent_state = (
            {**previous_sent_state, **ref_update} if keep_missing else ref_update
        )
    else:
        if delta_coding:
            ref_update = {
                k: v.clone() if isinstance(v, torch.Tensor) else v
                for k, v in updated_state.items()
            }
            previous_sent_state = (
                {**previous_sent_state, **ref_update} if keep_missing else ref_update
            )
        else:
            updated_state = quantization(updated_state)
    return updated_state, previous_sent_state, time.time() - start


def _load_server_model(model, global_state, model_type, qlora):
    if model_type == "d1":
        from lora_d1.d1_setup import set_d1_state_dict

        set_d1_state_dict(model, global_state)
    elif model_type == "lfm":
        from lora_lfm.lfm_setup import set_lfm_state_dict

        set_lfm_state_dict(model, global_state)
    elif qlora:
        set_qlora_state_dict(model, global_state)
    else:
        resize_model_to_pruned(model, global_state)


def _evaluate_client_model(
    model: nn.Module,
    data_loader: DataLoader,
    model_type: str,
    run_config: dict | None = None,
) -> tuple[float, float]:
    """Despacha avaliação usando a função e métrica de perda canônicas do modelo."""
    if model_type == "d1":
        from lora_d1.trainer import evaluate_d1

        brier_weight = float((run_config or {}).get("training", {}).get("brier_weight", 1.0))
        device = next(model.parameters()).device
        return evaluate_d1(model, data_loader, device, brier_weight=brier_weight)
    return evaluate_model(model, data_loader)


def _evaluate_global_before_training(
    model: nn.Module,
    global_state: dict,
    test_loader: DataLoader,
    round_num: int,
    model_type: str,
    qlora: bool,
    *,
    fixed_timeout: bool = False,
    local_weights: dict | None = None,
    run_config: dict | None = None,
    preserve_local: bool | None = None,
) -> tuple[float, float, float]:
    """Avalia o modelo global recebido antes do treino local, preservando pesos locais."""
    eval_start = time.time()
    if preserve_local is None:
        preserve_local = model_type not in ("slm", "lfm", "d1")
    if fixed_timeout or round_num + 1 >= 2:
        old_local_weights = local_weights
        if preserve_local and old_local_weights is None and model_type == "clip":
            old_local_weights = {
                n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad
            }
        _load_server_model(model, global_state, model_type, qlora)
        test_accuracy, test_loss = _evaluate_client_model(
            model, test_loader, model_type, run_config=run_config
        )
        if preserve_local and old_local_weights is not None:
            for n, p in model.named_parameters():
                if (
                    p.requires_grad
                    and n in old_local_weights
                    and p.data.shape == old_local_weights[n].shape
                ):
                    p.data.copy_(old_local_weights[n])
    else:
        test_accuracy, test_loss = _evaluate_client_model(
            model, test_loader, model_type, run_config=run_config
        )
    return test_accuracy, test_loss, time.time() - eval_start


def _evaluate_post_training(
    args: argparse.Namespace,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    fallback_test_acc: float,
    history: ClientHistory,
    run_config: dict | None = None,
) -> float:
    """Executa avaliação pós-treino local respeitando --skip-post-eval e --skip-train-eval."""
    post_eval_start = time.time()
    if not args.skip_post_eval:
        local_test_acc, _ = _evaluate_client_model(
            model, test_loader, args.model, run_config=run_config
        )
        history.local_acc.append(local_test_acc)
        if not args.skip_train_eval:
            train_accuracy, _ = _evaluate_client_model(
                model, train_loader, args.model, run_config=run_config
            )
            history.train_acc.append(train_accuracy)
        else:
            train_accuracy = 0.0
            history.train_acc.append(0.0)
        logger.info(
            f"Client {args.client_idx}: Post-Training Test Accuracy: {local_test_acc:.2f}% | "
            f"Training Accuracy: {train_accuracy:.2f}%"
        )
    else:
        history.local_acc.append(fallback_test_acc)
        history.train_acc.append(0.0)
    return time.time() - post_eval_start


def _connect_to_central_server(args: argparse.Namespace, sock: socket.socket) -> None:
    connected = False
    for attempt in range(10):
        try:
            sock.connect((args.host, args.port))
            connected = True
            break
        except OSError:
            logger.warning(
                f"Connection failed, retrying in 5 seconds... (Attempt {attempt + 1}/10)"
            )
            time.sleep(5)
    if not connected:
        logger.exception("Connection failed after multiple attempts")
        sys.exit(1)
    client_timeouts = {"cnn": 120, "clip": 300, "slm": 900, "lfm": 900, "d1": 900}
    sock.settimeout(client_timeouts.get(args.model, 300))
    send_data(sock, args.client_idx)
    logger.info(f"Connected to server {args.host}:{args.port}")


def run_centralized_client(
    args: argparse.Namespace,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    ala,
    run_config: dict | None,
    history: ClientHistory,
) -> None:
    """Executa o ciclo completo de treinamento federado centralizado via TCP."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s, ExitStack() as cleanup:
        _connect_to_central_server(args, s)
        previous_recv_state: dict = {}
        previous_sent_state: dict = {}

        control = None
        model_version = 0
        result_state = None
        fedala_weights = None
        preserve_fedala = args.model == "clip" and args.ala == 0
        last_global_snapshot: dict = {}
        history.test_samples = len(test_loader.dataset)
        final_model_loaded = False

        for round_num in range(args.rounds):
            round_id = round_num + 1
            logger.info("\n--- Round %s/%s ---", round_id, args.rounds)
            if control is None:
                message, _ = recv_data(s)
                if is_round_message(message, "start"):
                    wait = max(message["timeout"] + CONTROL_TIMEOUT, s.gettimeout())
                    s.settimeout(CONTROL_TIMEOUT)
                    control = RoundControl(s, wait)
                    cleanup.callback(control.close)
            else:
                message = control.expect("start", round_id)

            checkpoint = None
            if control is not None:
                if message["round"] != round_id or message["version"] != model_version:
                    raise ConnectionError(f"Modelo inesperado na rodada {round_id}.")
                round_deadline = time.monotonic() + message["timeout"]

                checkpoint = partial(control.checkpoint, round_id, round_deadline)

                global_state, prune = message["model"], message["prune"]
                server_paca, server_rank = message["paca"], message["rank"]
                logger.info("Round %s: client %s received start v%s t=%.6f",
                            round_id, args.client_idx, model_version, time.monotonic())
            else:
                if args.model != "cnn":
                    server_paca = message
                    if type(server_paca) is not int:
                        break
                    server_rank, _ = recv_data(s)
                    if type(server_rank) is not int:
                        break
                    message, _ = recv_data(s)
                global_state = message
                if not isinstance(global_state, dict):
                    break
                prune, _ = recv_data(s)
                if type(prune) is not int:
                    break
                if round_id >= 2 and prune == 1 and args.model == "cnn":
                    recv_data(s)  # Taxa de poda no protocolo legado.

            if args.model != "cnn":
                args.paca, args.rank = server_paca, server_rank
                model_config = (run_config or {}).get("model", {})
                if "paca" in model_config:
                    model_config["paca"]["upper_layers"] = args.paca
                if "lora" in model_config:
                    model_config["lora"]["r"] = args.rank

            client_dequant_time = 0.0
            if global_state is None:
                global_state = result_state
            else:
                global_state, previous_recv_state, client_dequant_time = _decode_server_payload(
                    global_state,
                    previous_recv_state,
                    args.delta_coding,
                    keep_missing=bool(getattr(args, "pld", False)),
                )
            if args.model in ("clip", "slm", "lfm", "d1") and isinstance(global_state, dict):
                for key, tensor in global_state.items():
                    last_global_snapshot[key] = (
                        tensor.detach().cpu().clone() if isinstance(tensor, torch.Tensor) else tensor
                    )
                global_state = {**last_global_snapshot, **global_state}
            evaluation_loader = (
                CheckedBatches(test_loader, checkpoint) if checkpoint else test_loader
            )
            candidate = None
            local_weights = None
            pre_eval_acc: float | None = None
            pre_eval_loss: float | None = None
            try:
                eval_state = global_state
                if control is not None and args.model == "cnn" and round_id >= 2 and prune == 1:
                    eval_state = map_sequential_to_simplemodel(global_state)
                pre_eval_loaded = (control is not None) or (round_num + 1 >= 2)
                test_accuracy, test_loss, client_pre_eval_time = _evaluate_global_before_training(
                    model, eval_state, evaluation_loader, round_num, args.model, args.qlora,
                    fixed_timeout=control is not None, local_weights=fedala_weights,
                    run_config=run_config,
                )
                pre_eval_acc = float(test_accuracy)
                pre_eval_loss = float(test_loss)
                logger.info(
                    f"Client {args.client_idx}: Global Model Test Accuracy: {test_accuracy:.2f}% | "
                    f"Test Loss: {test_loss:.4f}"
                )
                history.global_acc.append(test_accuracy)
                history.global_loss.append(test_loss)

                if checkpoint is not None:
                    checkpoint()
                train_start = time.time()
                logger.info("Round %s: client %s training start t=%.6f",
                            round_id, args.client_idx, time.monotonic())
                updated_state, personalized_acc = local_training(
                    model=model,
                    state_dict=global_state,
                    prune=prune,
                    train_loader=train_loader,
                    test_loader=test_loader,
                    learning_rate=args.learning_rate,
                    round_num=round_num + 1,
                    alaarg=args.ala,
                    ala=ala,
                    model_type=args.model,
                    run_config=run_config if args.model != "cnn" else None,
                    checkpoint=checkpoint,
                    state_loaded=(pre_eval_loaded and args.model == "d1"),
                )
                client_training_time = time.time() - train_start
                history.ala_acc.append(
                    personalized_acc if personalized_acc is not None else test_accuracy
                )
                logger.info(f"Local training completed in {client_training_time:.2f}s.")

                train_eval_loader = (
                    CheckedBatches(train_loader, checkpoint) if checkpoint else train_loader
                )
                client_post_eval_time = _evaluate_post_training(
                    args,
                    model,
                    train_eval_loader,
                    evaluation_loader,
                    test_accuracy,
                    history,
                    run_config=run_config,
                )
                if checkpoint is not None:
                    checkpoint()
                    updated_state = {
                        key: tensor.detach().cpu() for key, tensor in updated_state.items()
                    }
                    if preserve_fedala:
                        local_weights = updated_state
                updated_state, candidate, client_quant_time = _encode_client_payload(
                    updated_state,
                    previous_sent_state,
                    round_num,
                    args.delta_coding,
                    keep_missing=bool(getattr(args, "pld", False)),
                )

                client_eval_time = client_pre_eval_time + client_post_eval_time
                client_processing_overhead = client_eval_time + client_quant_time + client_dequant_time
                logger.info(
                    f"Client {args.client_idx}: Tempos - treino={client_training_time:.2f}s, "
                    f"eval={client_eval_time:.2f}s, quant={client_quant_time:.2f}s, "
                    f"dequant={client_dequant_time:.2f}s"
                )

                # Injeção de atraso para teste de straggler/timeout
                if (
                    args.straggler_idx >= 0
                    and args.client_idx == args.straggler_idx
                    and (round_num + 1) == args.straggler_round
                    and args.straggler_delay > 0
                ):
                    logger.warning(
                        f"⚠️ [STRAGGLER TEST] Cliente {args.client_idx} dormindo "
                        f"{args.straggler_delay:.1f}s na Rodada {round_num + 1}..."
                    )
                    time.sleep(args.straggler_delay)
                    logger.warning(
                        f"⚠️ [STRAGGLER TEST] Cliente {args.client_idx} acordou do atraso simulado."
                    )

                update = (updated_state, len(train_loader), args.ala, client_training_time,
                          test_accuracy, test_loss, client_processing_overhead)
                if control is not None:
                    checkpoint()
                    send_data(
                        s, round_message("update", round_id, version=model_version, update=update),
                    )
                    logger.info("Round %s: client %s update sent t=%.6f",
                                round_id, args.client_idx, time.monotonic())
                else:
                    for value in update:
                        send_data(s, value)
                    previous_sent_state = candidate
                    if args.model in ("slm", "lfm", "d1"):
                        round_ack, _ = recv_data(s)
                        if round_ack is None:
                            break
                    elif not s.recv(3):
                        break
            except RoundCancelled:
                logger.info("Round %s: client %s training cancelled t=%.6f",
                            round_id, args.client_idx, time.monotonic())
                for series in (history.global_acc, history.global_loss, history.ala_acc,
                               history.local_acc, history.train_acc):
                    if len(series) < round_id:
                        series.append(float("nan"))
            except OSError:
                if control is not None:
                    raise
                break

            if control is not None:
                result = control.expect("result", round_id)
                version = result["version"]
                if version != model_version + bool(result["accepted"]):
                    raise ConnectionError(f"Versão agregada inválida na rodada {round_id}.")
                if args.client_idx not in result["accepted"]:
                    if ala is not None:
                        ala.weights = None
                        ala.start_phase = True
                    fedala_weights = None
                else:
                    fedala_weights = local_weights
                    if args.delta_coding:
                        previous_sent_state = candidate
                raw_result_state = result["model"]
                if raw_result_state is not None:
                    result_state, previous_recv_state, _ = _decode_server_payload(
                        raw_result_state,
                        previous_recv_state,
                        args.delta_coding,
                        keep_missing=bool(getattr(args, "pld", False)),
                    )
                    _load_server_model(model, result_state, args.model, args.qlora)
                    if args.model in ("clip", "slm", "lfm", "d1") and isinstance(result_state, dict):
                        for key, tensor in result_state.items():
                            last_global_snapshot[key] = (
                                tensor.detach().cpu().clone()
                                if isinstance(tensor, torch.Tensor)
                                else tensor
                            )
                    if round_id == args.rounds:
                        final_model_loaded = True
                else:
                    result_state = None
                model_version = version
                logger.info("Round %s: client %s loaded v%s t=%.6f",
                            round_id, args.client_idx, model_version, time.monotonic())
                send_data(
                    s,
                    round_message(
                        "applied",
                        round_id,
                        version=model_version,
                        eval_acc=pre_eval_acc,
                        eval_loss=pre_eval_loss,
                        eval_samples=len(test_loader.dataset),
                    ),
                )

    if final_model_loaded and args.model in ("slm", "lfm", "d1"):
        final_acc, final_loss = _evaluate_client_model(
            model, test_loader, args.model, run_config=run_config
        )
        history.final_global_acc = float(final_acc)
        history.final_global_loss = float(final_loss)
        logger.info(
            "Client %s: Final Global Model (v%s) Test Accuracy: %.2f%% | Loss: %.4f",
            args.client_idx,
            model_version,
            final_acc,
            final_loss,
        )

    history.save(args)
    logger.info("\nTraining completed!")


# =====================================================================
# PONTO DE ENTRADA PRINCIPAL
# =====================================================================


def main():
    args = parse_args()
    if args.mode == "decentralized" and "FL_V2V_CPU_THREADS" in os.environ:
        torch.set_num_interop_threads(1)
        torch.set_num_threads(int(os.environ["FL_V2V_CPU_THREADS"]))
        logger.info(
            "Cliente V2V %d: threads PyTorch intra-op=%d, inter-op=%d",
            args.client_idx,
            torch.get_num_threads(),
            torch.get_num_interop_threads(),
        )
    args.training_seed = args.seed + args.client_idx
    random.seed(args.training_seed)
    np.random.seed(args.training_seed)
    torch.manual_seed(args.training_seed)
    args.encounter_metrics = []

    device = resolve_device(args)
    resolve_heterogeneous_paca(args)

    logger.info("=== Federated Learning Client ===")
    logger.info(f"Host: {args.host}:{args.port}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Client: {args.client_idx} | PaCA: {args.paca}")
    logger.info(f"Rounds: {args.rounds}")
    logger.info(f"Batch size: {args.batch_size} | LR: {args.learning_rate}")
    logger.info("=================================")

    loading_started = time.monotonic()
    model, run_config = build_client_model(args, device)
    args.model_loading_time = time.monotonic() - loading_started
    train_loader, test_loader, test_majority_baseline = build_client_dataloaders(
        args, device, run_config, tokenizer=getattr(model, "tokenizer", None)
    )

    loss = nn.CrossEntropyLoss()
    if args.model == "clip":
        ala = ALA_LoRA(args.client_idx, loss, train_loader, 32, 80, 1.0, device)
    elif args.model in ("slm", "lfm", "d1"):
        ala = None
    else:
        ala = ALA(args.client_idx, loss, train_loader, 32, 80, 2, 1.0, device)

    history = ClientHistory()
    time.sleep(10)

    if args.mode == "centralized":
        run_centralized_client(args, model, train_loader, test_loader, ala, run_config, history)
    elif args.mode == "decentralized":
        run_decentralized_client(
            args,
            model,
            train_loader,
            test_loader,
            ala,
            test_majority_baseline,
            history,
            run_config=run_config,
        )


if __name__ == "__main__":
    main()
