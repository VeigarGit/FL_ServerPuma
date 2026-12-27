"""Transporte compartilhado e mensagens versionadas V2V/V2I.

O protocolo V2I usa dicionários com versão e tipo. UPLOAD, RESULT e APPLIED
identificam execução, RSU, encontro e cliente. UPLOAD e RESULT carregam pesos
em CPU; ERROR informa falhas e PING/PONG verificam a prontidão do serviço.
UPLOAD exige train_samples nos dois modos; V2I v2 rejeita envelopes v1 sem contagens.
prepare_v2v_frame/prepare_v2i_frame validam e serializam uma única vez; send_frame
reutiliza esses bytes imutáveis sem alterar o envelope. timings é opcional e
registra segundos monotônicos locais. Registros de sockets concorrentes se
sobrepõem e não devem ser somados como duração de uma fase ou de um encontro.
"""

import logging
import math
import pickle
import socket
import struct
import time
from contextlib import suppress

logger = logging.getLogger(__name__)

V2I_PROTOCOL_VERSION = 2
V2V_PROTOCOL_VERSION = 1
V2V_DELTA_PROTOCOL_VERSION = 2
V2V_OTA_DELTA_PROTOCOL_VERSION = 3
V2I_MESSAGE_TYPES = frozenset({"UPLOAD", "RESULT", "APPLIED", "ERROR", "PING", "PONG"})


class V2IProtocolError(ValueError):
    """Mensagem V2I inválida ou associada a outro encontro."""


def validate_train_samples(value: object) -> int:
    """Exige uma contagem explícita de amostras, sem aceitar bool, float ou zero."""
    if type(value) is not int or value <= 0:
        raise ValueError("train_samples deve ser um inteiro positivo.")
    return value


def make_v2v_message(message_type: str, **fields) -> dict:
    """Envelope V2V versionado; UPLOAD informa amostras, RESULT carrega a média."""
    if {"version", "type"}.intersection(fields):
        raise ValueError("type e version são definidos pelo construtor V2V.")
    version = V2V_PROTOCOL_VERSION
    if "ota_delta" in fields:
        version = V2V_OTA_DELTA_PROTOCOL_VERSION
    elif "delta" in fields:
        version = V2V_DELTA_PROTOCOL_VERSION
    return validate_v2v_message({"version": version, "type": message_type, **fields})


def validate_v2v_message(message: object, **expected) -> dict:
    """Rejeita uploads antigos e mensagens de outro encontro antes de usar seus pesos."""
    if not isinstance(message, dict):
        raise ValueError("Mensagem V2V deve ser um envelope versionado.")
    version = message.get("version")
    if type(version) is not int or version not in (
        V2V_PROTOCOL_VERSION, V2V_DELTA_PROTOCOL_VERSION, V2V_OTA_DELTA_PROTOCOL_VERSION
    ):
        raise ValueError("Versão V2V não suportada.")
    kind = message.get("type")
    if kind not in ("UPLOAD", "RESULT"):
        raise ValueError("Tipo V2V deve ser UPLOAD ou RESULT.")
    if not isinstance(message.get("run_id"), str) or not message["run_id"].strip():
        raise ValueError("run_id V2V deve ser uma string não vazia.")
    for field, minimum in (("client_id", 0), ("encounter_id", 1)):
        if type(message.get(field)) is not int or message[field] < minimum:
            raise ValueError(f"{field} V2V inválido.")
    allowed = {"version", "type", "run_id", "client_id", "encounter_id"}
    if version in (V2V_DELTA_PROTOCOL_VERSION, V2V_OTA_DELTA_PROTOCOL_VERSION):
        from utils.v2v_delta import validate_delta_payload, validate_ota_delta_payload

        payload_key = "ota_delta" if version == V2V_OTA_DELTA_PROTOCOL_VERSION else "delta"
        allowed.update({payload_key, "base_encounter_id", "base_sha256"})
        base_id = message.get("base_encounter_id")
        digest = message.get("base_sha256")
        if type(base_id) is not int or not 0 <= base_id < message["encounter_id"]:
            raise ValueError("Identificador de referência LHDQ inválido.")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("SHA-256 de referência LHDQ inválido.")
        if version == V2V_OTA_DELTA_PROTOCOL_VERSION:
            if kind != "UPLOAD":
                raise ValueError("Delta OTA só pode ser enviado no UPLOAD.")
            validate_ota_delta_payload(message.get("ota_delta"))
        else:
            validate_delta_payload(message.get("delta"))
    else:
        allowed.add("weights")
        _validate_model_weights(message.get("weights"))
    if kind == "UPLOAD":
        allowed.add("train_samples")
        validate_train_samples(message.get("train_samples"))
    if set(message) - allowed:
        raise ValueError("Campos V2V não suportados.")
    for field, value in expected.items():
        if message.get(field) != value:
            raise ValueError(f"{field} V2V não corresponde ao encontro esperado.")
    return message


def _check_deadline(deadline: float | None, cancelled) -> float:
    """Verifica prazo/cancelamento e limita cada espera no socket a 100 ms."""
    if cancelled is not None and cancelled():
        raise ConnectionAbortedError("Operação de rede cancelada.")
    if deadline is None:
        return 0.1
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Prazo da operação de rede esgotado.")
    return min(remaining, 0.1)


def record_elapsed(timings: dict | None, key: str, started: float) -> None:
    """Acumula apenas operações sequenciais no mesmo registro local."""
    if timings is not None:
        timings[key] = timings.get(key, 0.0) + time.monotonic() - started


def prepare_frame(data, *, timings: dict | None = None) -> bytes:
    """Cria um frame imutável, reutilizável em sockets diferentes."""
    started = time.monotonic()
    try:
        payload = pickle.dumps(data)
        return struct.pack("!I", len(payload)) + payload
    finally:
        record_elapsed(timings, "serialization_time", started)


def prepare_v2v_frame(message_type: str, *, timings: dict | None = None, **fields) -> bytes:
    started = time.monotonic()
    message = make_v2v_message(message_type, **fields)
    record_elapsed(timings, "validation_time", started)
    return prepare_frame(message, timings=timings)


def prepare_v2i_frame(message_type: str, *, timings: dict | None = None, **fields) -> bytes:
    started = time.monotonic()
    message = make_v2i_message(message_type, **fields)
    record_elapsed(timings, "validation_time", started)
    return prepare_frame(message, timings=timings)


def send_data(
    conn: socket.socket,
    data,
    *,
    deadline: float | None = None,
    cancelled=None,
    timings: dict | None = None,
) -> int:
    """Serializa e envia dados pelo socket com cabeçalho de tamanho.

    Retorna os bytes da mensagem completa (4 de cabeçalho + payload pickle).
    deadline é um prazo absoluto de time.monotonic(); cancelled é uma função
    sem argumentos que sinaliza cancelamento. Sem ambos, mantém o envio antigo.
    Envios parciais em caso de erro e retransmissões TCP não são contabilizados.
    """
    if deadline is not None or cancelled is not None:
        _check_deadline(deadline, cancelled)
    return send_frame(
        conn,
        prepare_frame(data, timings=timings),
        deadline=deadline,
        cancelled=cancelled,
        timings=timings,
    )


def send_frame(
    conn: socket.socket,
    frame: bytes,
    *,
    deadline: float | None = None,
    cancelled=None,
    timings: dict | None = None,
) -> int:
    """Envia um frame já preparado; só contabiliza mensagens completas.

    Cada chamada possui seu próprio memoryview e preserva o timeout do socket.
    A preparação/validação deve ocorrer antes de compartilhar o frame imutável.
    """
    started = time.monotonic()
    controlled = deadline is not None or cancelled is not None
    if not controlled:
        try:
            conn.sendall(frame)
            return len(frame)
        finally:
            record_elapsed(timings, "send_time", started)

    previous_timeout = conn.gettimeout()
    try:
        pending = memoryview(frame)
        while pending:
            conn.settimeout(_check_deadline(deadline, cancelled))
            try:
                sent = conn.send(pending)
            except TimeoutError:
                continue
            if sent == 0:
                raise ConnectionError("Conexão encerrada durante o envio.")
            pending = pending[sent:]
        _check_deadline(deadline, cancelled)
        return len(frame)
    finally:
        record_elapsed(timings, "send_time", started)
        with suppress(OSError):
            conn.settimeout(previous_timeout)


def recvall(
    conn: socket.socket, n: int, *, deadline: float | None = None, cancelled=None,
    retry_timeout: bool = False,
) -> bytes | None:
    """Recebe exatamente n bytes, inclusive quando chegam em fragmentos.

    Sem controle adicional, mantém None para timeout ou desconexão. Com controle,
    prazo esgotado gera TimeoutError, cancelamento gera ConnectionAbortedError e
    desconexão gera ConnectionError. O timeout anterior do socket é restaurado.
    """
    controlled = deadline is not None or cancelled is not None
    previous_timeout = conn.gettimeout() if controlled else None
    data = bytearray()
    try:
        while len(data) < n:
            if controlled:
                conn.settimeout(_check_deadline(deadline, cancelled))
            try:
                packet = conn.recv(n - len(data))
            except TimeoutError:
                if controlled or retry_timeout:
                    continue
                logger.warning("Socket timeout durante recebimento de dados.")
                return None
            if not packet:
                if controlled:
                    raise ConnectionError("Conexão encerrada antes da mensagem completa.")
                return None
            data.extend(packet)
        if controlled:
            _check_deadline(deadline, cancelled)
        return bytes(data)
    finally:
        if controlled:
            with suppress(OSError):
                conn.settimeout(previous_timeout)


def recv_payload(
    conn: socket.socket, *, deadline: float | None = None, cancelled=None,
    timings: dict | None = None, retry_timeout: bool = False,
) -> tuple[bytes | None, float, int]:
    """Recebe um frame completo para permitir a triagem antes da desserialização."""
    started = time.monotonic()
    try:
        raw_msglen = recvall(conn, 4, deadline=deadline, cancelled=cancelled, retry_timeout=retry_timeout)
        if not raw_msglen:
            return None, 0, 0
        msglen = struct.unpack("!I", raw_msglen)[0]
        data_bytes = recvall(conn, msglen, deadline=deadline, cancelled=cancelled, retry_timeout=retry_timeout)
    finally:
        record_elapsed(timings, "receive_time", started)
    elapsed = time.monotonic() - started

    if data_bytes is None:
        return None, 0, 0

    total_bytes = msglen + 4
    bit_rate = total_bytes * 8 / elapsed if elapsed > 0 else 0
    return data_bytes, bit_rate, total_bytes


def recv_data(
    conn: socket.socket,
    return_bytes: bool = False,
    *,
    deadline: float | None = None,
    cancelled=None,
    timings: dict | None = None,
):
    """Recebe dados via socket calculando a taxa de bits (bitrate).

    Se return_bytes=False (padrão): retorna (data, bit_rate).
    Se return_bytes=True: retorna (data, bit_rate, total_bytes) onde total_bytes = msglen + 4.
    O mesmo deadline e cancelled são usados para o cabeçalho e o conteúdo.
    Sem esses argumentos, preserva os retornos antigos em caso de falha.
    """
    data_bytes, bit_rate, total_bytes = recv_payload(
        conn, deadline=deadline, cancelled=cancelled, timings=timings,
    )
    controlled = deadline is not None or cancelled is not None
    if data_bytes is None or (not data_bytes and not controlled):
        return (None, 0, 0) if return_bytes else (None, 0)

    deserialize_started = time.monotonic()
    try:
        data = pickle.loads(data_bytes)
    finally:
        record_elapsed(timings, "deserialization_time", deserialize_started)
    if controlled:
        _check_deadline(deadline, cancelled)
    if return_bytes:
        return data, bit_rate, total_bytes
    return data, bit_rate


def _validate_v2i_context(message: dict) -> None:
    for field in ("run_id", "rsu_id"):
        value = message.get(field)
        if not isinstance(value, str) or not value.strip():
            raise V2IProtocolError(f"{field} deve ser uma string não vazia.")

    encounter_id = message.get("encounter_id")
    if type(encounter_id) is not int or encounter_id < 1:
        raise V2IProtocolError("encounter_id deve ser um inteiro positivo.")

    if "client_id" in message:
        client_id = message["client_id"]
        if type(client_id) is not int or client_id < 0:
            raise V2IProtocolError("client_id deve ser um inteiro não negativo.")


def _validate_model_weights(weights: object) -> None:
    # Manter o transporte genérico e o healthcheck independentes do PyTorch.
    import torch

    if not isinstance(weights, dict) or not weights:
        raise V2IProtocolError("weights deve ser um state_dict não vazio.")
    for name, tensor in weights.items():
        if not isinstance(name, str) or not name:
            raise V2IProtocolError("As chaves de weights devem ser strings não vazias.")
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise V2IProtocolError(f"O peso {name!r} deve ser um tensor em CPU.")
        if tensor.layout != torch.strided or tensor.is_quantized or tensor.is_complex():
            raise V2IProtocolError(f"O peso {name!r} deve ser um tensor real e denso.")
        if tensor.numel() == 0 or not torch.isfinite(tensor).all().item():
            raise V2IProtocolError(f"O peso {name!r} deve conter valores finitos e não vazios.")


def validate_v2i_message(message: object) -> dict:
    """Valida a estrutura sem alterar a mensagem ou os pesos recebidos.

    ERROR pode omitir o contexto para responder a uma mensagem ilegível. Se
    qualquer identificador for informado, o contexto completo é obrigatório;
    client_id é opcional apenas em ERROR. PING/PONG usam somente tipo e versão.
    Participação no encontro e compatibilidade entre modelos cabem ao servidor.
    """
    if not isinstance(message, dict):
        raise V2IProtocolError("A mensagem V2I deve ser um dicionário.")
    version = message.get("version")
    if type(version) is not int or version != V2I_PROTOCOL_VERSION:
        raise V2IProtocolError(f"Versão V2I não suportada: {version!r}.")
    message_type = message.get("type")
    if not isinstance(message_type, str) or message_type not in V2I_MESSAGE_TYPES:
        raise V2IProtocolError(f"Tipo V2I não suportado: {message_type!r}.")

    allowed = {"version", "type"}
    context = {"run_id", "rsu_id", "encounter_id", "client_id"}
    if message_type not in {"PING", "PONG"}:
        allowed |= context
        if message_type != "ERROR" or context.intersection(message):
            _validate_v2i_context(message)
        if message_type != "ERROR" and "client_id" not in message:
            raise V2IProtocolError("client_id é obrigatório nesta mensagem.")

    if message_type in {"UPLOAD", "RESULT"}:
        allowed.add("weights")
        _validate_model_weights(message.get("weights"))
    elif message_type == "ERROR":
        allowed.add("error")
        error = message.get("error")
        if not isinstance(error, str) or not error.strip():
            raise V2IProtocolError("ERROR deve informar uma descrição não vazia em error.")

    if message_type == "UPLOAD":
        allowed.add("train_samples")
        try:
            validate_train_samples(message.get("train_samples"))
        except ValueError as exc:
            raise V2IProtocolError(str(exc)) from exc

    if message_type == "RESULT":
        allowed.add("aggregation_time")
        duration = message.get("aggregation_time", 0.0)
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise V2IProtocolError("aggregation_time deve ser finito e não negativo.")

    unexpected = set(message) - allowed
    if unexpected:
        raise V2IProtocolError(f"Campos V2I não suportados: {list(unexpected)!r}.")
    return message


def make_v2i_message(message_type: str, **fields) -> dict:
    """Monta uma mensagem V2I validada com a versão atual.

    Exemplo: make_v2i_message("UPLOAD", run_id="run-1", rsu_id="rsu_0",
                             encounter_id=1, client_id=0, weights=state_dict, train_samples=100)
    """
    if {"version", "type"}.intersection(fields):
        raise V2IProtocolError("type e version são definidos pelo construtor V2I.")
    return validate_v2i_message({"version": V2I_PROTOCOL_VERSION, "type": message_type, **fields})


def send_v2i_message(
    conn: socket.socket,
    message: dict,
    *,
    deadline: float | None = None,
    cancelled=None,
    timings: dict | None = None,
) -> int:
    """Envia uma mensagem validada e retorna bytes de payload mais o cabeçalho.

    O contador é retornado somente após o envio completo. Retransmissões TCP e
    bytes parcialmente enviados em caso de erro não são medidos por este retorno.
    deadline é um prazo absoluto monotônico, comum a toda a troca. cancelled
    permite interromper a espera mesmo enquanto o socket recebe ou envia dados.
    Sem prazo ou cancelamento, preserva o timeout do socket.
    """
    started = time.monotonic()
    validate_v2i_message(message)
    record_elapsed(timings, "validation_time", started)
    return send_data(
        conn,
        message,
        deadline=deadline,
        cancelled=cancelled,
        timings=timings,
    )


def recv_v2i_message(
    conn: socket.socket,
    *,
    run_id: str | None = None,
    rsu_id: str | None = None,
    encounter_id: int | None = None,
    client_id: int | None = None,
    deadline: float | None = None,
    cancelled=None,
    timings: dict | None = None,
) -> tuple[dict, float, int]:
    """Recebe (mensagem, bitrate, bytes) e confere os identificadores esperados.

    Informe os identificadores ao aguardar RESULT/APPLIED para rejeitar respostas
    de outros encontros. Lança ConnectionError se a conexão encerrar antes da
    mensagem completa, TimeoutError se deadline expirar e V2IProtocolError para
    mensagens inválidas. Sem prazo/cancelamento, o timeout do socket vira ConnectionError.
    deadline e cancelled têm o mesmo significado de send_v2i_message.
    """
    try:
        message, bit_rate, total_bytes = recv_data(
            conn,
            return_bytes=True,
            deadline=deadline,
            cancelled=cancelled,
            timings=timings,
        )
    except (pickle.UnpicklingError, EOFError) as exc:
        raise V2IProtocolError("Payload V2I inválido.") from exc
    if message is None:
        raise ConnectionError("Conexão encerrada ou timeout antes da mensagem V2I completa.")
    started = time.monotonic()
    validate_v2i_message(message)
    record_elapsed(timings, "validation_time", started)
    expected = {
        "run_id": run_id,
        "rsu_id": rsu_id,
        "encounter_id": encounter_id,
        "client_id": client_id,
    }
    for field, value in expected.items():
        if value is not None and message.get(field) != value:
            raise V2IProtocolError(
                f"{field} inesperado: esperado {value!r}, recebido {message.get(field)!r}."
            )
    return message, bit_rate, total_bytes
