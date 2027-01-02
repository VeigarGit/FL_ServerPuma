"""Modo descentralizado V2V / V2I D-PSGD Over-the-Air para o cliente FL."""

import argparse
import json
import logging
import math
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.append(str(parent_dir))

from client_data import ClientHistory  # noqa: E402
from client_training import (  # noqa: E402
    extract_trainable_model_state,
    load_trainable_model_state,
    local_training,
)

from utils.fl_math import evaluate_model  # noqa: E402
from utils.model_utils import write_json_atomic  # noqa: E402
from utils.network_utils import (  # noqa: E402
    V2IProtocolError,
    prepare_frame,
    prepare_v2i_frame,
    record_elapsed,
    recv_data,
    recv_v2i_message,
    send_frame,
    validate_v2v_message,
)
from utils.v2v_delta import (  # noqa: E402
    ReferenceHistory,
    decode_model_message,
    decode_ota_delta,
    model_delta,
    prepare_model_frame,
)

logger = logging.getLogger(__name__)


class P2PWeightStore:
    """Armazena e sincroniza de forma thread-safe os pesos recebidos via TCP P2P (V2V)."""

    def __init__(self, client_idx: int, encounters_dir: Path, default_timeout: float = 600.0):
        self.client_idx = client_idx
        self.encounters_dir = encounters_dir
        self.timeout = default_timeout
        self.weights: dict[int, dict[int, dict]] = {}
        self.bytes_received: dict[int, dict[int, int]] = {}
        self.lock = threading.Lock()
        self._started = False

    def start_if_needed(self) -> None:
        if not self._started:
            threading.Thread(target=self._server_loop, daemon=True).start()
            self._started = True

    def _server_loop(self) -> None:
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind(("0.0.0.0", 9000))
        server_socket.listen(50)
        logger.info(f"Client {self.client_idx}: P2P Server listening on port 9000")
        while True:
            try:
                conn, _ = server_socket.accept()
                with conn:
                    data, _, received_bytes = recv_data(
                        conn,
                        return_bytes=True,
                        deadline=time.monotonic() + self.timeout,
                        cancelled=lambda: (self.encounters_dir / ".simulation_done").exists(),
                    )
                    if data is not None:
                        validate_v2v_message(data)
                        sender_id, enc_id = data["client_id"], data["encounter_id"]
                        with self.lock:
                            self.weights.setdefault(enc_id, {})[sender_id] = data
                            enc_bytes = self.bytes_received.setdefault(enc_id, {})
                            enc_bytes[sender_id] = enc_bytes.get(sender_id, 0) + received_bytes
                        logger.info(
                            f"Client {self.client_idx}: Recebeu pesos do Cliente {sender_id} "
                            f"para encontro {enc_id}"
                        )
            except Exception as exc:
                logger.error(f"Erro no P2P Server: {exc}")

    def total_bytes_for_encounter(self, enc_id: int) -> int:
        with self.lock:
            return sum(self.bytes_received.get(enc_id, {}).values())

    def clear_encounter(self, enc_id: int) -> None:
        with self.lock:
            self.weights.pop(enc_id, None)
            self.bytes_received.pop(enc_id, None)


# =====================================================================
# COMUNICAÇÃO P2P (V2V / V2I) E UTILITÁRIOS DE ESTADO DE MODELO
# =====================================================================


def send_p2p_model(
    host: str,
    payload: dict | bytes,
    *,
    deadline: float,
    cancelled=None,
    timings: dict | None = None,
    port: int = 9000,
) -> int:
    """Conecta com tentativas curtas e envia o modelo até o prazo do encontro.

    O limite de conexão não limita o envio de todos os pesos. O transporte
    compartilhado mantém o progresso no socket durante esperas/retransmissões.
    """
    if isinstance(payload, bytes):
        frame = payload
    else:
        started = time.monotonic()
        validate_v2v_message(payload)
        record_elapsed(timings, "validation_time", started)
        frame = prepare_frame(payload, timings=timings)
    while True:
        if cancelled is not None and cancelled():
            raise ConnectionAbortedError("Simulação encerrada durante o envio V2V.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Prazo de envio V2V para {host} esgotado.")
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
                connection.settimeout(min(2.0, remaining))
                started = time.monotonic()
                try:
                    connection.connect((host, port))
                finally:
                    record_elapsed(timings, "connection_time", started)
                return send_frame(
                    connection, frame, deadline=deadline, cancelled=cancelled, timings=timings
                )
        except ConnectionAbortedError:
            raise
        except OSError as exc:
            logger.warning("Envio V2V para %s: %s", host, exc)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Prazo de envio V2V para {host} esgotado: {exc}") from exc
            time.sleep(min(0.2, remaining))


class V2VReceiver:
    """Recebe somente os remetentes esperados de um encontro, em paralelo.

    As threads manipulam envelopes CPU; aplicação e OTA continuam na thread
    principal. close() encerra listener, sockets e workers antes de soltar pesos.
    """

    def __init__(
        self,
        encounter: dict,
        senders: list[int],
        message_type: str,
        *,
        deadline: float,
        cancelled=None,
        address=("0.0.0.0", 9000),
    ):
        self.context = {
            "run_id": encounter["run_id"],
            "encounter_id": encounter["encounter_id"],
            "type": message_type,
        }
        self.senders = sorted(senders)
        self.deadline = deadline
        self.cancelled = cancelled or (lambda: False)
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.messages = {}
        self.byte_counts = {}
        self.timings = {}
        self.connections = set()
        self.pool = ThreadPoolExecutor(max_workers=max(1, len(senders)))
        # Limitar também a fila: uma conexão incompleta não bloqueia accept().
        self.slots = threading.BoundedSemaphore(max(2, 2 * len(senders)))
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.thread = None
        try:
            self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.listener.bind(address)
            self.listener.listen(50)
            self.listener.settimeout(0.05)
            self.address = self.listener.getsockname()
            self.thread = threading.Thread(target=self._accept, daemon=True)
            self.thread.start()
        except BaseException:
            self.close()
            raise

    def _cancelled(self):
        return self.stopped.is_set() or self.cancelled()

    def _accept(self):
        while not self._cancelled() and time.monotonic() < self.deadline:
            try:
                connection, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            if not self.slots.acquire(blocking=False):
                connection.close()
                continue
            with self.condition:
                self.connections.add(connection)
            self.pool.submit(self._receive, connection)

    def _receive(self, connection):
        timings = {}
        try:
            with connection:
                message, _, count = recv_data(
                    connection,
                    return_bytes=True,
                    deadline=self.deadline,
                    cancelled=self._cancelled,
                    timings=timings,
                )
                started = time.monotonic()
                validate_v2v_message(message, **self.context)
                record_elapsed(timings, "validation_time", started)
                sender = message["client_id"]
                with self.condition:
                    if self._cancelled() or time.monotonic() >= self.deadline:
                        raise ConnectionAbortedError("Receptor V2V encerrado.")
                    if sender not in self.senders or sender in self.messages:
                        raise ValueError("Remetente V2V inesperado ou duplicado.")
                    self.messages[sender] = message
                    self.byte_counts[sender] = count
                    self.timings[str(sender)] = timings
                    self.condition.notify_all()
        except Exception as exc:
            # Rejeitados e frames parciais não contam; uma tentativa válida pode
            # chegar depois. Ausências continuam sujeitas ao prazo do encontro.
            logger.warning("Recepção V2V rejeitada: %s", exc)
        finally:
            with self.condition:
                self.connections.discard(connection)
                self.condition.notify_all()
            self.slots.release()

    def wait(self):
        with self.condition:
            while True:
                if self._cancelled():
                    raise ConnectionAbortedError("Simulação encerrada aguardando pesos V2V.")
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Pesos V2V incompletos ao final do prazo do encontro.")
                if len(self.messages) == len(self.senders):
                    return [self.messages[sender] for sender in self.senders]
                self.condition.wait(timeout=min(remaining, 0.1))

    def close(self):
        self.stopped.set()
        self.listener.close()
        if self.thread is not None:
            self.thread.join()
        with self.condition:
            for connection in self.connections:
                with suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)
            self.condition.notify_all()
        self.pool.shutdown(wait=True)
        self.messages.clear()


def send_v2v_results(frame, clients, *, deadline, cancelled, timings, completed):
    """Fan-out limitado; resultados e contadores são recolhidos na thread principal."""
    stopping = threading.Event()

    def send(client_id):
        transfer = timings.setdefault(str(client_id), {})
        return send_p2p_model(
            f"fl-client-v2v-{client_id}",
            frame,
            deadline=deadline,
            cancelled=lambda: stopping.is_set() or cancelled(),
            timings=transfer,
        )

    error = None
    with ThreadPoolExecutor(max_workers=len(clients)) as pool:
        futures = {pool.submit(send, client_id): client_id for client_id in clients}
        for future in as_completed(futures):
            try:
                completed(futures[future], future.result())
            except Exception as exc:
                error = error or exc
                stopping.set()
    if error is not None:
        raise error


def _snapshot(model, model_type):
    """Copia somente os parâmetros que participam da comunicação."""
    if model_type == "clip":
        return extract_trainable_model_state(model, model_type)
    return {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}


def exchange_v2i_model(
    model,
    encounter: dict,
    client_id: int,
    *,
    train_samples: int,
    model_type="cnn",
    cancelled=None,
    metrics=None,
) -> dict:
    """Troca parâmetros por TCP e confirma APPLIED somente após carregar o resultado.

    Em caso de falha, preserva os pesos locais anteriores ao encontro. O prazo
    abrange conexão, upload, espera, download, aplicação e confirmação.
    """
    host = encounter.get("rsu_host")
    port = encounter.get("rsu_port")
    timeout = encounter.get("exchange_timeout")
    if (
        not isinstance(host, str)
        or not host.strip()
        or type(port) is not int
        or not 1 <= port <= 65535
    ):
        raise V2IProtocolError("Endereço TCP da RSU inválido no sinal de encontro.")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise V2IProtocolError("exchange_timeout deve ser positivo e finito.")
    if client_id not in encounter.get("clients", []):
        raise V2IProtocolError("Cliente ausente dos participantes do encontro.")
    context = {key: encounter.get(key) for key in ("run_id", "rsu_id", "encounter_id")}
    context["client_id"] = client_id
    started = time.monotonic()
    metrics = metrics if metrics is not None else {}
    timings = metrics.setdefault("timings", {})
    deadline = started + timeout
    preparation_started = time.monotonic()
    snapshot = _snapshot(model, model_type)
    record_elapsed(timings, "snapshot_time", preparation_started)
    upload_timings = timings.setdefault("upload", {})
    upload = prepare_v2i_frame(
        "UPLOAD", **context, weights=snapshot, train_samples=train_samples, timings=upload_timings
    )
    load_started = False

    def remaining() -> float:
        if cancelled is not None and cancelled():
            raise ConnectionAbortedError("Simulação encerrada durante a troca V2I.")
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("Prazo da troca V2I esgotado.")
        return value

    try:
        connection_started = time.monotonic()
        try:
            connection = socket.create_connection((host, port), timeout=remaining())
        finally:
            record_elapsed(timings, "connection_time", connection_started)
        with connection:
            sent = send_frame(
                connection, upload, deadline=deadline, cancelled=cancelled, timings=upload_timings
            )
            metrics["upload_bytes"] = sent
            del upload
            response, _, received = recv_v2i_message(
                connection,
                **context,
                deadline=deadline,
                cancelled=cancelled,
                timings=timings.setdefault("result", {}),
            )
            if response["type"] == "ERROR":
                metrics["control_download_bytes"] = received
                raise V2IProtocolError(f"RSU recusou o encontro: {response['error']}")
            if response["type"] != "RESULT":
                raise V2IProtocolError("Esperado RESULT após UPLOAD.")
            metrics["download_bytes"] = received
            metrics["aggregation_time"] = response.get("aggregation_time", 0.0)
            state = response["weights"]
            if state.keys() != snapshot.keys() or any(
                state[key].shape != snapshot[key].shape or state[key].dtype != snapshot[key].dtype
                for key in snapshot
            ):
                raise V2IProtocolError("O resultado da RSU é incompatível com o modelo local.")
            remaining()
            load_started = True
            application_started = time.monotonic()
            try:
                load_trainable_model_state(model, state, model_type)
            finally:
                record_elapsed(timings, "application_time", application_started)
            remaining()
            control_timings = timings.setdefault("applied", {})
            control = send_frame(
                connection,
                prepare_v2i_frame("APPLIED", **context, timings=control_timings),
                deadline=deadline,
                cancelled=cancelled,
                timings=control_timings,
            )
        metrics.update(applied=True, control_upload_bytes=control)
        return {
            "upload_bytes": sent,
            "download_bytes": received,
            "control_bytes": control,
            "protocol_time": time.monotonic() - started,
        }
    except Exception:
        if load_started:
            # Copiar os tensores também desfaz uma aplicação interrompida por um hook.
            with torch.no_grad():
                local = model.state_dict()
                for key, tensor in snapshot.items():
                    local[key].copy_(tensor)
        raise
    finally:
        metrics["protocol_time"] = time.monotonic() - started


def write_v2i_failure(
    encounters_dir: Path, encounter: dict, client_id: int, error: str, metrics: dict | None = None
) -> None:
    """Publica a falha com os contadores já concluídos, sem emitir .done."""
    data = dict(metrics or {})
    data.update({key: encounter.get(key) for key in ("run_id", "rsu_id", "encounter_id")})
    data.update(client_id=client_id, status="failed", error=error)
    write_json_atomic(
        data, encounters_dir / f".failed_enc_{data['encounter_id']}_client_{client_id}.json"
    )


def wait_for_round_signal(encounters_dir: Path, round_num: int) -> bool:
    """Aguarda o sinal .start_round_<r> ou retorna False se .simulation_done surgir."""
    while True:
        if (encounters_dir / ".simulation_done").exists():
            return False
        if (encounters_dir / f".start_round_{round_num}").exists():
            return True
        time.sleep(1)


def wait_for_encounter(
    encounters_dir: Path,
    client_idx: int,
    last_processed: int,
    current_round: int,
    execution_id: str = "",
) -> dict | str | None:
    """Aguarda um arquivo encounter_<id>.json para este cliente, 'skip' ou fim da simulação."""
    while True:
        if (encounters_dir / ".simulation_done").exists():
            return None
        if (encounters_dir / f".start_round_{current_round}").exists():
            return "skip"
        encounter_files = list(encounters_dir.glob("encounter_*.json"))
        if encounter_files:
            encounter_files.sort(key=lambda x: int(x.stem.split("_")[-1]))
            for ef in encounter_files:
                try:
                    with open(ef) as f:
                        data = json.load(f)
                    if execution_id and data.get("run_id") != execution_id:
                        continue
                    enc_id = data.get("encounter_id", 0)
                    if enc_id <= last_processed:
                        continue
                    if client_idx in data.get("clients", []):
                        return data
                except Exception:
                    pass
        time.sleep(0.05)


def _build_encounter_metrics(
    args: argparse.Namespace,
    encounter_data: dict,
    encounter_type: str,
    enc_id: int,
    clients_in_encounter: list,
    epoch: int,
    encounter_started: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    test_majority_baseline: float | None,
    history: ClientHistory,
) -> dict:
    """Cria o dicionário padronizado de telemetria para um encontro V2V ou V2I."""
    return {
        "schema_version": 1,
        "run_id": encounter_data.get("run_id"),
        "rsu_id": encounter_data.get("rsu_id"),
        "mode": encounter_type,
        "encounter_id": enc_id,
        "client_id": args.client_idx,
        "participant_count": len(clients_in_encounter),
        "epoch": epoch,
        "status": "pending",
        "applied": False,
        "is_aggregator": False,
        "upload_bytes": 0,
        "download_bytes": 0,
        "control_upload_bytes": 0,
        "control_download_bytes": 0,
        "received_upload_bytes": 0,
        "sent_download_bytes": 0,
        "timings": {},
        "signal_detection_time": (
            max(0.0, encounter_started - encounter_data["published_monotonic"])
            if "published_monotonic" in encounter_data
            else None
        ),
        "protocol_time": 0.0,
        "aggregation_time": 0.0,
        "evaluation_time": 0.0,
        "accuracy_before": (
            history.local_acc[-1] if history.local_acc and not args.skip_post_eval else None
        ),
        "accuracy_after": None,
        "majority_class_baseline": test_majority_baseline,
        "test_samples": len(test_loader.dataset),
        "train_samples": len(train_loader.dataset),
        "evaluation_skipped": args.skip_post_eval,
        "error": None,
    }


def _handle_v2i_encounter(
    args: argparse.Namespace,
    model: nn.Module,
    encounter_data: dict,
    positions: dict[int, tuple[float, float]],
    enc_id: int,
    epoch: int,
    encounters_dir: Path,
    train_loader: DataLoader,
    test_loader: DataLoader,
    metrics: dict,
    history: ClientHistory,
) -> str | None:
    """Executa a troca de modelo V2I com a RSU, avalia e persiste métricas.

    Retorna None em caso de sucesso ou a mensagem de erro em caso de falha.
    """
    try:
        if args.delta_coding:
            raise ValueError("Delta Coding veicular requer um encontro V2V.")
        rsu_id = encounter_data["rsu_id"]
        rsu_position = encounter_data["rsu_position"]
        my_position = positions[args.client_idx]
        enc_mean_distance = math.hypot(
            my_position[0] - rsu_position[0],
            my_position[1] - rsu_position[1],
        )
        logger.info(
            "Client %d: [V2I] Encontro %d com %s via %s:%s.",
            args.client_idx,
            enc_id,
            rsu_id,
            encounter_data.get("rsu_host"),
            encounter_data.get("rsu_port"),
        )
        exchange = exchange_v2i_model(
            model,
            encounter_data,
            args.client_idx,
            train_samples=len(train_loader.dataset),
            model_type=args.model,
            cancelled=lambda: (encounters_dir / ".simulation_done").exists(),
            metrics=metrics,
        )
        logger.info("Client %d: Resultado da RSU aplicado; APPLIED enviado.", args.client_idx)
        history.p2p_data_sent_mb.append(exchange["upload_bytes"] / (1024 * 1024))
        history.p2p_data_sent_enc_ids.append(enc_id)

        metrics["mean_distance"] = enc_mean_distance
        metrics["status"] = "applied"
        write_json_atomic(
            metrics,
            encounters_dir / f".applied_enc_{enc_id}_client_{args.client_idx}.json",
        )
        # APPLIED é enviado antes da avaliação; .done exige métricas salvas.
        if not args.skip_post_eval:
            evaluation_started = time.monotonic()
            try:
                post_p2p_acc, _ = evaluate_model(model, test_loader)
            finally:
                metrics["evaluation_time"] = time.monotonic() - evaluation_started
            if not math.isfinite(post_p2p_acc):
                raise ValueError("A avaliação pós-V2I retornou uma acurácia inválida.")
            metrics["accuracy_after"] = float(post_p2p_acc)
            history.post_p2p_acc.append(post_p2p_acc)
            history.post_p2p_encounter_ids.append(enc_id)
            logger.info(
                "Client %d: Post-V2I Test Accuracy: %.2f%%",
                args.client_idx,
                post_p2p_acc,
            )
        metrics["status"] = "completed"
        history.ota_encounter_epochs.append(epoch)
        history.ota_mean_distances.append(enc_mean_distance)
        history.ota_is_aggregator.append(0)
        history.save(args)
        write_json_atomic(metrics, encounters_dir / f".done_enc_{enc_id}_client_{args.client_idx}")
        logger.info("Client %d: Encontro V2I concluído; métricas salvas.", args.client_idx)
        return None
    except Exception as exc:
        failure = str(exc) or type(exc).__name__
        logger.error(
            "Client %d: Falha no encontro V2I %d: %s",
            args.client_idx,
            enc_id,
            failure,
        )
        metrics.update(status="failed", error=failure)
        write_v2i_failure(encounters_dir, encounter_data, args.client_idx, failure, metrics)
        return failure


def _handle_v2v_encounter(
    args: argparse.Namespace,
    model: nn.Module,
    encounter_data: dict,
    positions: dict[int, tuple[float, float]],
    clients_in_encounter: list[int],
    etc_seconds,
    poll_timeout: int,
    encounter_started: float,
    enc_id: int,
    epoch: int,
    encounters_dir: Path,
    train_loader: DataLoader,
    test_loader: DataLoader,
    metrics: dict,
    history: ClientHistory,
    reference_history: ReferenceHistory | None,
) -> str | None:
    """Executa a troca P2P concorrente e agregação OTA de um encontro V2V.

    Retorna None em caso de sucesso ou a mensagem de erro em caso de falha.
    """
    from v2v_fl.over_the_air.ota_aggregation import ota_aggregate
    from v2v_fl.over_the_air.ota_channel import distances_from_positions, find_medoid
    from v2v_fl.over_the_air.power_control import PowerControl

    receiver = None
    try:
        p2p_timeout = encounter_data.get("exchange_timeout", poll_timeout)
        if (
            isinstance(p2p_timeout, bool)
            or not isinstance(p2p_timeout, (int, float))
            or not math.isfinite(p2p_timeout)
            or p2p_timeout <= 0
        ):
            raise ValueError("exchange_timeout V2V deve ser positivo e finito.")
        exchange_deadline = encounter_started + p2p_timeout
        cancelled = (encounters_dir / ".simulation_done").exists
        reference = None
        if args.delta_coding:
            base_id = encounter_data.get("delta_base_encounter_id")
            reference = reference_history.get(base_id)
            metrics["delta_base_encounter_id"] = base_id
        if args.delta_coding != ("delta_base_encounter_id" in encounter_data):
            raise ValueError("Configuração Delta Coding divergente no encontro V2V.")

        aggregator_id = find_medoid(positions)
        is_aggregator = args.client_idx == aggregator_id
        metrics["is_aggregator"] = is_aggregator
        metrics["cpu_threads_per_client"] = torch.get_num_threads()
        metrics["cpu_interop_threads"] = torch.get_num_interop_threads()

        logger.info(
            f"Client {args.client_idx}: [D-PSGD] Encontro {enc_id} detectado! ETC={etc_seconds}s."
        )
        logger.info(
            f"Client {args.client_idx}: Aggregator eleito: {aggregator_id}. "
            f"Sou aggregator? {is_aggregator}"
        )

        _, enc_distances = distances_from_positions(positions, aggregator_id)
        enc_mean_distance = float(np.mean(enc_distances)) if len(enc_distances) > 0 else 0.0

        timings = metrics["timings"]
        other_clients = sorted(c for c in clients_in_encounter if c != args.client_idx)
        receiver = V2VReceiver(
            encounter_data,
            other_clients if is_aggregator else [aggregator_id],
            "UPLOAD" if is_aggregator else "RESULT",
            deadline=exchange_deadline,
            cancelled=cancelled,
        )
        preparation_started = time.monotonic()
        snapshot = _snapshot(model, args.model)
        record_elapsed(timings, "snapshot_time", preparation_started)
        metrics["mean_distance"] = enc_mean_distance

        # 1. Transmissores enviam seus pesos para o Aggregator usando frame imutável
        if not is_aggregator:
            upload_timings = timings.setdefault("upload", {})
            upload_frame, _, metrics["upload_compression"] = prepare_model_frame(
                "UPLOAD", snapshot, reference,
                enabled=args.delta_coding,
                run_id=encounter_data["run_id"], client_id=args.client_idx,
                encounter_id=enc_id, train_samples=len(train_loader.dataset),
                timings=upload_timings,
            )
            snapshot_bytes = send_p2p_model(
                f"fl-client-v2v-{aggregator_id}",
                upload_frame,
                deadline=exchange_deadline, cancelled=cancelled, timings=upload_timings,
            )
            del upload_frame
            metrics["upload_bytes"] += snapshot_bytes
            history.p2p_data_sent_mb.append(snapshot_bytes / (1024 * 1024))
            history.p2p_data_sent_enc_ids.append(enc_id)

        # 2. Aguarda recepção concorrente (UPLOADs no Aggregator ou RESULT nos Transmissores)
        wait_started = time.monotonic()
        try:
            received_states = receiver.wait()
        finally:
            record_elapsed(timings, "model_wait_time", wait_started)
        metrics["received_upload_bytes" if is_aggregator else "download_bytes"] = sum(
            receiver.byte_counts.values()
        )
        timings["received_transfers"] = receiver.timings
        # Uplink híbrido: amplitudes dos deltas, sem somar a referência.
        # Downlink: reconstrução do modelo via LHDQ.
        decode = (
            decode_ota_delta if is_aggregator and args.delta_coding else decode_model_message
        )
        decoded_states = {
            message["client_id"]: decode(
                message, reference, receiver.timings[str(message["client_id"])]
            )
            for message in received_states
        }
        for state in decoded_states.values():
            if state.keys() != snapshot.keys() or any(
                value.shape != snapshot[key].shape or value.dtype != snapshot[key].dtype
                for key, value in state.items()
            ):
                raise ValueError("Estado recebido incompatível com o modelo V2V.")
        if cancelled() or time.monotonic() >= exchange_deadline:
            raise TimeoutError("Prazo V2V esgotado durante a reconstrução.")

        # 3. Consolidação OTA (No Aggregator) ou Atualização (Nos Transmissores)
        expected_received = (is_aggregator and len(received_states) == len(other_clients)) or (
            not is_aggregator and len(received_states) == 1
        )
        if not expected_received:
            raise TimeoutError(f"Pesos V2V incompletos: {len(received_states)} recebidos.")

        if is_aggregator:
            logger.info(
                f"Client {args.client_idx}: Todos os pesos recebidos! Iniciando agregação OTA..."
            )
            aggregation_started = time.monotonic()
            try:
                participant_states = decoded_states
                participant_states[args.client_idx] = (
                    model_delta(snapshot, reference) if args.delta_coding else snapshot
                )
                train_samples = {
                    upload["client_id"]: upload["train_samples"] for upload in received_states
                }
                train_samples[args.client_idx] = len(train_loader.dataset)
                diagnostics: dict = {}
                snapshot = ota_aggregate(
                    participant_states,
                    positions,
                    {
                        "x": positions[aggregator_id][0],
                        "y": positions[aggregator_id][1],
                        "n_antennas": encounter_data.get("rx_antennas", {}).get(
                            str(aggregator_id), 8
                        ),
                    },
                    train_samples=train_samples,
                    local_client_id=aggregator_id,
                    control=PowerControl.from_encounter(encounter_data),
                    diagnostics=diagnostics,
                )
                if args.delta_coding:
                    snapshot = {
                        key: reference.state[key] + delta
                        for key, delta in snapshot.items()
                    }
                    diagnostics["aggregation_domain"] = "delta"
                    diagnostics["delta_relative_l2_error"] = diagnostics[
                        "relative_l2_error"
                    ]
                    # A referência comum integra a média ideal do modelo,
                    # mas não sofre os ganhos imperfeitos do canal.
                    total_samples = sum(train_samples.values())
                    ideal_norm_squared = error_squared = 0.0
                    for key in reference.state:
                        ideal = reference.state[key].double().clone()
                        for client_id, state in participant_states.items():
                            ideal.add_(
                                state[key].double(),
                                alpha=train_samples[client_id] / total_samples,
                            )
                        ideal_norm_squared += ideal.square().sum().item()
                        error = snapshot[key].double() - ideal
                        error_squared += error.square().sum().item()
                    ideal_norm = math.sqrt(ideal_norm_squared)
                    error_norm = math.sqrt(error_squared)
                    diagnostics.update(
                        reference_l2_norm=ideal_norm,
                        error_l2_norm=error_norm,
                        relative_l2_error=error_norm / ideal_norm if ideal_norm else None,
                    )
                else:
                    diagnostics["aggregation_domain"] = "weights"
                metrics["ota_diagnostics"] = diagnostics
            finally:
                metrics["aggregation_time"] = time.monotonic() - aggregation_started

            preparation_timings = timings.setdefault("result_preparation", {})
            result_frame, snapshot, result_compression = prepare_model_frame(
                "RESULT", snapshot, reference,
                enabled=args.delta_coding,
                run_id=encounter_data["run_id"], client_id=args.client_idx,
                encounter_id=enc_id, timings=preparation_timings,
            )
            metrics["result_compression"] = result_compression
            if cancelled() or time.monotonic() >= exchange_deadline:
                raise TimeoutError("Prazo V2V esgotado durante a preparação do resultado.")
            application_started = time.monotonic()
            load_trainable_model_state(model, snapshot, args.model)
        else:
            logger.info(f"Client {args.client_idx}: Pesos consolidados recebidos do Aggregator!")
            aggregated_state = decoded_states[aggregator_id]
            application_started = time.monotonic()
            load_trainable_model_state(model, aggregated_state, args.model)

        record_elapsed(timings, "application_time", application_started)
        metrics["applied"] = True

        # 4. Aggregator envia o resultado de volta para os transmissores em fan-out concorrente
        if is_aggregator:
            def result_sent(client_id, count, metrics=metrics, enc_id=enc_id):
                metrics["sent_download_bytes"] += count
                history.p2p_data_sent_mb.append(count / (1024 * 1024))
                history.p2p_data_sent_enc_ids.append(enc_id)

            fanout_started = time.monotonic()
            try:
                send_v2v_results(
                    result_frame,
                    other_clients,
                    deadline=exchange_deadline,
                    cancelled=cancelled,
                    timings=timings.setdefault("sent_transfers", {}),
                    completed=result_sent,
                )
            finally:
                record_elapsed(timings, "result_fanout_time", fanout_started)
            del result_frame
        if args.delta_coding:
            # Liberar a base usada antes de uma possível remoção FIFO.
            reference = None
            metrics["result_sha256"] = reference_history.record(
                enc_id, extract_trainable_model_state(model, args.model)
            )
            metrics["delta_history_ids"] = reference_history.encounter_ids
            metrics["delta_history_bytes"] = reference_history.used_bytes
        if cancelled() or time.monotonic() >= exchange_deadline:
            raise TimeoutError("Prazo V2V esgotado durante a aplicação.")

        # Nenhuma thread pode manter pesos ou alterar métricas após a aplicação.
        receiver.close()
        received_states.clear()
        decoded_states.clear()
        if is_aggregator:
            participant_states.clear()
        else:
            aggregated_state.clear()
        snapshot.clear()

        metrics.update(
            applied=True,
            status="applied",
            protocol_time=time.monotonic() - encounter_started,
        )
        write_json_atomic(
            metrics,
            encounters_dir / f".applied_enc_{enc_id}_client_{args.client_idx}.json",
        )

        # 5. Avaliação Pós-Agregação
        if not args.skip_post_eval:
            evaluation_started = time.monotonic()
            try:
                post_p2p_acc, _ = evaluate_model(model, test_loader)
            finally:
                metrics["evaluation_time"] = time.monotonic() - evaluation_started
            if not math.isfinite(post_p2p_acc):
                raise ValueError("A avaliação pós-V2V retornou uma acurácia inválida.")
            metrics["accuracy_after"] = float(post_p2p_acc)
            logger.info(
                f"Client {args.client_idx}: Post-D-PSGD Test Accuracy: {post_p2p_acc:.2f}%"
            )
            history.post_p2p_acc.append(post_p2p_acc)
            history.post_p2p_encounter_ids.append(enc_id)

        metrics["status"] = "completed"
        history.ota_encounter_epochs.append(epoch)
        history.ota_mean_distances.append(enc_mean_distance)
        history.ota_is_aggregator.append(1 if is_aggregator else 0)
        history.save(args)

        write_json_atomic(metrics, encounters_dir / f".done_enc_{enc_id}_client_{args.client_idx}")
        logger.info(f"Client {args.client_idx}: Agregacao concluida. .done_enc enviado.")
        return None
    except Exception as exc:
        failure = str(exc) or type(exc).__name__
        if receiver is not None:
            receiver.close()
            byte_key = "received_upload_bytes" if metrics["is_aggregator"] else "download_bytes"
            metrics[byte_key] = sum(receiver.byte_counts.values())
            metrics["timings"]["received_transfers"] = receiver.timings
        if metrics["status"] == "pending":
            metrics["protocol_time"] = time.monotonic() - encounter_started
        metrics.update(status="failed", error=failure)
        write_v2i_failure(encounters_dir, encounter_data, args.client_idx, failure, metrics)
        logger.error("Falha no encontro V2V %d: %s", enc_id, failure)
        return failure
    finally:
        if receiver is not None:
            receiver.close()


@contextmanager
def _training_threads(limit: int | None):
    """Restaura os pools do cliente V2I antes de liberar o encontro."""
    if limit is None:
        yield
        return

    from threadpoolctl import threadpool_limits

    previous = torch.get_num_threads()
    with threadpool_limits(limits=limit):
        try:
            torch.set_num_threads(limit)
            yield
        finally:
            torch.set_num_threads(previous)


def run_decentralized_client(
    args: argparse.Namespace,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    ala,
    test_majority_baseline: float | None,
    history: ClientHistory,
    run_config: dict | None = None,
) -> None:
    """Executa o loop D-PSGD descentralizado (V2V e V2I) sincronizado com o SUMO."""
    logger.info(f"Client {args.client_idx}: Modo Descentralizado (D-PSGD) Ativado.")
    encounters_dir = (
        args.encounters_dir or Path(__file__).resolve().parents[1] / "results" / "encounters"
    )
    encounter_failure = None
    epoch = 1
    total = sum(p.numel() for p in model.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in trainable)
    args.model_metrics = {
        "model": args.model,
        "total_parameters": total,
        "trainable_parameters": count,
        "trainable_ratio": count / total,
        "trainable_bytes": sum(p.numel() * p.element_size() for p in trainable),
        "model_loading_time": args.model_loading_time,
        "batch_size": args.batch_size,
    }
    if args.model == "clip":
        args.model_metrics.update(rank=args.rank, paca=args.paca, num_classes=args.num_classes)
        write_json_atomic(
            {
                "client_id": args.client_idx,
                "initial_model_sha256": args.initial_model_sha256,
                **args.model_metrics,
            },
            encounters_dir / f"initial_clip_{args.client_idx}.json",
        )
    reference_history = (
        ReferenceHistory(extract_trainable_model_state(model, args.model))
        if args.delta_coding
        else None
    )
    last_processed_encounter = 0
    max_epochs = args.max_epochs if args.max_epochs > 0 else float("inf")

    training_threads = None
    if "FL_V2I_TRAIN_THREADS" in os.environ:
        training_threads = int(os.environ["FL_V2I_TRAIN_THREADS"])
        args.model_metrics["training_cpu_threads"] = training_threads
        args.model_metrics["exchange_cpu_threads"] = torch.get_num_threads()
        logger.info(
            "Cliente V2I %d: threads intra-op no treino=%d, na troca=%d",
            args.client_idx,
            training_threads,
            torch.get_num_threads(),
        )

    while epoch <= max_epochs:
        logger.info(f"Client {args.client_idx}: Aguardando inicio da Rodada {epoch - 1}...")
        if not wait_for_round_signal(encounters_dir, epoch - 1):
            logger.info(
                f"Client {args.client_idx}: Sinal de fim de simulacao (.simulation_done) recebido!"
            )
            break

        max_ep_str = f"/{args.max_epochs}" if args.max_epochs > 0 else ""
        logger.info(f"\n--- Iniciando Epoca {epoch}{max_ep_str} (Rodada {epoch - 1}) ---")

        with _training_threads(training_threads):
            local_training(
                model=model,
                state_dict=None if args.model == "clip" else model.state_dict(),
                state_loaded=args.model == "clip",
                run_config=run_config,
                prune=args.prune,
                train_loader=train_loader,
                test_loader=test_loader,
                learning_rate=args.learning_rate,
                round_num=epoch,
                alaarg=args.ala,
                ala=ala,
                model_type=args.model,
            )

            # ── FASE 3: Avaliação de Treino (Pré-Encontro) ─────────────────────
            if not args.skip_post_eval:
                local_test_acc, _ = evaluate_model(model, test_loader)
                history.local_acc.append(local_test_acc)
                if not args.skip_train_eval:
                    train_accuracy, _ = evaluate_model(model, train_loader)
                    history.train_acc.append(train_accuracy)
                else:
                    history.train_acc.append(0.0)
                logger.info(
                    f"Client {args.client_idx}: Epoca {epoch} Local Test Acc: {local_test_acc:.2f}%"
                )

        device = next(model.parameters()).device
        args.model_metrics["peak_gpu_memory_mb"] = (
            torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        )
        history.save(args)

        # ── FASE 4: Sinalizar conclusão da época ────────────────────────
        (encounters_dir / f".epoch_done_client_{args.client_idx}").touch()
        logger.info(f"Client {args.client_idx}: Epoca concluida. Aguardando encontro P2P...")

        # ── FASE 5: Aguardar e Processar Encontro ───────────────────────
        encounter_data = wait_for_encounter(
            encounters_dir,
            args.client_idx,
            last_processed_encounter,
            current_round=epoch,
            execution_id=args.execution_id,
        )

        if encounter_data is None:
            logger.info(
                f"Client {args.client_idx}: Sinal de fim de simulacao recebido. Encerrando."
            )
            break

        if encounter_data == "skip":
            logger.info(
                f"Client {args.client_idx}: Encontro nao ocorreu para mim nesta rodada. "
                "Avancando para prox epoca."
            )
            epoch += 1
            continue

        enc_id = encounter_data.get("encounter_id", 0)
        clients_in_encounter = encounter_data.get("clients", [])
        etc_seconds = encounter_data.get("etc_seconds", 60)
        encounter_type = encounter_data.get("type", "v2v")
        positions = {int(k): tuple(v) for k, v in encounter_data.get("positions", {}).items()}

        if isinstance(etc_seconds, str) and etc_seconds == "Carros Parados":
            poll_timeout = 115
        else:
            poll_timeout = max(5, int(etc_seconds - 5))

        encounter_started = time.monotonic()
        metrics = _build_encounter_metrics(
            args,
            encounter_data,
            encounter_type,
            enc_id,
            clients_in_encounter,
            epoch,
            encounter_started,
            train_loader,
            test_loader,
            test_majority_baseline,
            history,
        )
        metrics.update(args.model_metrics)
        args.encounter_metrics.append(metrics)

        if encounter_type == "v2i":
            encounter_failure = _handle_v2i_encounter(
                args,
                model,
                encounter_data,
                positions,
                enc_id,
                epoch,
                encounters_dir,
                train_loader,
                test_loader,
                metrics,
                history,
            )
        else:
            encounter_failure = _handle_v2v_encounter(
                args,
                model,
                encounter_data,
                positions,
                clients_in_encounter,
                etc_seconds,
                poll_timeout,
                encounter_started,
                enc_id,
                epoch,
                encounters_dir,
                train_loader,
                test_loader,
                metrics,
                history,
                reference_history,
            )

        if encounter_failure is not None:
            break

        last_processed_encounter = enc_id
        epoch += 1

    logger.info(f"Client {args.client_idx}: Loop descentralizado finalizado.")
    history.save(args)
    if encounter_failure is not None:
        raise RuntimeError(
            f"Falha na execução descentralizada do cliente {args.client_idx}: {encounter_failure}"
        )
    if args.execution_id and epoch > max_epochs:
        # O orquestrador ainda precisa executar tc no contêiner após o último encontro.
        logger.info("Cliente %d aguardando o encerramento da simulação.", args.client_idx)
        if wait_for_round_signal(encounters_dir, epoch - 1):
            raise RuntimeError("O orquestrador solicitou uma rodada além de --max-epochs.")
    logger.info("\nTraining completed!")
