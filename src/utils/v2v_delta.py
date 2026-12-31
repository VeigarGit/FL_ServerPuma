"""Referências e compressão LHDQ para a troca de parâmetros entre veículos."""

import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass

import torch

from utils.lhdq import _compute_p_delta, _quantize_delta_3level, lhdq_decode, lhdq_encode


def state_sha256(state: dict) -> str:
    """Identifica os pesos CPU independentemente da ordem das chaves."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode("utf-8"))
        flat = tensor.detach().cpu().contiguous().reshape(-1)
        digest.update(flat.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class DeltaReference:
    encounter_id: int
    state: dict
    sha256: str

    @classmethod
    def capture(cls, encounter_id: int, state: dict):
        snapshot = {key: value.detach().cpu().clone() for key, value in state.items()}
        return cls(encounter_id, snapshot, state_sha256(snapshot))


class ReferenceHistory:
    """Histórico FIFO de estados de mesmo tamanho, com W0 reservado no orçamento."""

    def __init__(self, initial_state: dict, max_bytes: int = 150_000_000):
        self._size = sum(t.numel() * t.element_size() for t in initial_state.values())
        if not 0 < self._size <= max_bytes:
            raise ValueError("W0 vazio ou maior que o limite de memória das referências V2V.")
        self._capacity = max_bytes // self._size - 1
        self._initial = DeltaReference.capture(0, initial_state)
        self._results: OrderedDict[int, DeltaReference] = OrderedDict()

    @property
    def used_bytes(self) -> int:
        return (1 + len(self._results)) * self._size

    @property
    def encounter_ids(self) -> list[int]:
        return [0, *self._results]

    def get(self, encounter_id: int) -> DeltaReference:
        if encounter_id == 0:
            return self._initial
        if encounter_id not in self._results:
            raise ValueError(f"Referência V2V indisponível para o encontro {encounter_id}.")
        return self._results[encounter_id]

    def record(self, encounter_id: int, state: dict) -> str:
        """Guarda o resultado aplicado e retorna seu hash mesmo quando só cabe W0."""
        if encounter_id <= 0 or encounter_id in self._results:
            raise ValueError("Identificador de resultado V2V inválido ou repetido.")
        if not _compatible(state, self._initial.state):
            raise ValueError("Resultado V2V incompatível com W0.")
        if not self._capacity:
            return state_sha256(state)
        if len(self._results) == self._capacity:
            self._results.popitem(last=False)
        result = DeltaReference.capture(encounter_id, state)
        self._results[encounter_id] = result
        return result.sha256


def select_base_encounter(clients: list[int], histories: dict[int, set[int]]) -> int:
    """Escolhe o resultado mais recente ainda disponível em todo o grupo."""
    if not clients:
        return 0
    common = set.intersection(*(histories.get(client, {0}) for client in clients))
    return max(common, default=0)


def _compatible(state: dict, base: dict) -> bool:
    return state.keys() == base.keys() and all(
        state[key].shape == base[key].shape and state[key].dtype == base[key].dtype
        for key in state
    )


def _encode(state: dict, base: dict) -> dict:
    # O codec legado quantiza qualquer tensor com shape correspondente. Limitar
    # sua entrada a deltas FP32 representáveis evita perder contadores e offsets.
    eligible = {}
    for key, tensor in state.items():
        if tensor.dtype != torch.float32 or tensor.numel() < 2:
            continue
        delta = tensor - base[key]
        sigma, mu = torch.std_mean(delta)
        if not math.isfinite(mu.item()) or not math.isfinite(sigma.item()):
            continue
        if sigma.item() < 1e-10 and torch.count_nonzero(delta).item():
            continue
        eligible[key] = base[key]
    encoded = lhdq_encode(state, eligible)
    for key in eligible:
        entry = encoded["keys"][key]
        if "raw" in entry:
            continue
        mu, sigma = entry["mu"], entry["sigma"]
        amplitude = mu + 0.88 * sigma * math.sqrt(2)
        if (
            not math.isfinite(amplitude)
            or amplitude < 0
            or (amplitude == 0 and not torch.equal(state[key], base[key]))
        ):
            encoded["keys"][key] = {"raw": state[key]}
    return encoded


def model_delta(state: dict, reference: DeltaReference | None) -> dict:
    """Deltas FP32 dos parâmetros em relação à base comum do encontro."""
    if reference is None or not _compatible(state, reference.state):
        raise ValueError("Referência OTA V2V ausente ou incompatível.")
    if any(tensor.dtype != torch.float32 for tensor in state.values()):
        raise ValueError("OTA sobre deltas requer parâmetros FP32.")
    return {key: tensor - reference.state[key] for key, tensor in state.items()}


def encode_ota_delta(state: dict, reference: DeltaReference | None) -> dict:
    """Símbolos ternários alinhados, sem Huffman; escala por tensor."""
    entries = {}
    for key, delta in model_delta(state, reference).items():
        if delta.numel() < 2 or delta.std().item() < 1e-10:
            entries[key] = {"raw": delta}
            continue
        symbols, mu, sigma = _quantize_delta_3level(delta)
        scale = _compute_p_delta(mu, sigma)
        if not math.isfinite(scale) or scale <= 0:
            entries[key] = {"raw": delta}
            continue
        entries[key] = {
            "symbols": torch.from_numpy(symbols.astype("int8") - 1).reshape(delta.shape),
            "scale": scale,
        }
    return {"__ternary__": True, "keys": entries}


def validate_ota_delta_payload(payload: object) -> None:
    from utils.network_utils import _validate_model_weights

    if (
        not isinstance(payload, dict)
        or set(payload) != {"__ternary__", "keys"}
        or payload["__ternary__"] is not True
        or not isinstance(payload["keys"], dict)
        or not payload["keys"]
    ):
        raise ValueError("Payload delta OTA inválido.")
    for key, entry in payload["keys"].items():
        if not isinstance(entry, dict):
            raise ValueError("Entrada delta OTA inválida.")
        if set(entry) == {"raw"}:
            _validate_model_weights({key: entry["raw"]})
            if entry["raw"].dtype != torch.float32:
                raise ValueError("Delta integral deve ser FP32.")
        elif set(entry) == {"symbols", "scale"}:
            symbols, scale = entry["symbols"], entry["scale"]
            _validate_model_weights({key: symbols})
            if (
                symbols.dtype != torch.int8
                or not ((symbols >= -1) & (symbols <= 1)).all().item()
                or type(scale) is not float
                or not math.isfinite(scale)
                or not 0 < scale <= torch.finfo(torch.float32).max
            ):
                raise ValueError("Símbolos ou escala delta OTA inválidos.")
        else:
            raise ValueError("Campos delta OTA inválidos.")


def decode_ota_delta(
    message: dict, reference: DeltaReference | None, timings: dict
) -> dict:
    """Converte símbolos em amplitudes de delta para o canal simulado."""
    from utils.network_utils import record_elapsed

    started = time.monotonic()
    try:
        if (
            reference is None
            or "ota_delta" not in message
            or message["base_encounter_id"] != reference.encounter_id
            or message["base_sha256"] != reference.sha256
        ):
            raise ValueError("Referência delta OTA ausente ou divergente.")
        entries = message["ota_delta"]["keys"]
        if entries.keys() != reference.state.keys():
            raise ValueError("Chaves delta OTA incompatíveis.")
        result = {}
        for key, entry in entries.items():
            delta = entry["raw"] if "raw" in entry else entry["symbols"].float() * entry["scale"]
            base = reference.state[key]
            if (
                delta.shape != base.shape or delta.dtype != base.dtype
                or not torch.isfinite(delta).all().item()
            ):
                raise ValueError(f"Tensor delta OTA incompatível: {key}.")
            result[key] = delta
        return result
    finally:
        record_elapsed(timings, "delta_decode_time", started)


def decode_model_message(message: dict, reference: DeltaReference | None, timings: dict) -> dict:
    """Reconstrói os pesos usando somente a referência identificada no envelope."""
    from utils.network_utils import _validate_model_weights, record_elapsed

    if "ota_delta" in message:
        raise ValueError("UPLOAD delta OTA exige decode_ota_delta.")
    if "delta" not in message:
        return message["weights"]
    started = time.monotonic()
    try:
        if (
            reference is None
            or message["base_encounter_id"] != reference.encounter_id
            or message["base_sha256"] != reference.sha256
        ):
            raise ValueError("Referência LHDQ V2V ausente ou divergente.")
        encoded = message["delta"]
        entries = encoded["keys"]
        if entries.keys() != reference.state.keys():
            raise ValueError("Chaves LHDQ incompatíveis com a referência.")
        for key, entry in entries.items():
            base = reference.state[key]
            if "raw" in entry:
                _validate_model_weights({key: entry["raw"]})
                if entry["raw"].shape != base.shape or entry["raw"].dtype != base.dtype:
                    raise ValueError(f"Tensor LHDQ integral incompatível: {key}.")
            elif (
                base.dtype != torch.float32
                or entry["shape"] != tuple(base.shape)
                or entry["dtype"] != base.dtype
                or entry["n_elements"] != base.numel()
            ):
                raise ValueError(f"Tensor LHDQ comprimido incompatível: {key}.")
        state = lhdq_decode(encoded, reference.state)
        _validate_model_weights(state)
        return state
    finally:
        record_elapsed(timings, "delta_decode_time", started)


def validate_delta_payload(encoded: object) -> None:
    """Valida o envelope do codec antes de usar dimensões ou alocar símbolos."""
    if (
        not isinstance(encoded, dict)
        or set(encoded) != {"__lhdq__", "keys"}
        or encoded["__lhdq__"] is not True
        or not isinstance(encoded["keys"], dict)
        or not encoded["keys"]
    ):
        raise ValueError("Payload LHDQ V2V inválido.")
    for key, entry in encoded["keys"].items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            raise ValueError("Entrada LHDQ V2V inválida.")
        if set(entry) == {"raw"}:
            continue
        if set(entry) != {
            "packed", "total_bits", "n_elements", "shape", "mu", "sigma", "dtype", "device"
        }:
            raise ValueError("Campos LHDQ V2V inválidos.")
        packed, bits, count = entry["packed"], entry["total_bits"], entry["n_elements"]
        if (
            type(count) is not int
            or count < 1
            or type(bits) is not int
            or not count <= bits <= 2 * count
            or not isinstance(packed, bytes)
            or len(packed) != (bits + 7) // 8
            or not isinstance(entry["shape"], tuple)
            or any(type(dim) is not int or dim < 1 for dim in entry["shape"])
            or math.prod(entry["shape"]) != count
            or entry["dtype"] != torch.float32
            or entry["device"] != "cpu"
            or any(type(entry[k]) is not float or not math.isfinite(entry[k])
                   for k in ("mu", "sigma"))
            or abs(entry["mu"]) > 65504
            or entry["sigma"] > 65504
            or entry["sigma"] < 0
            or entry["mu"] + 0.88 * entry["sigma"] * math.sqrt(2) < 0
        ):
            raise ValueError(f"Metadados LHDQ V2V inválidos: {key}.")


def relative_l2_error(original: dict, reconstructed: dict) -> float | None:
    norm_squared = error_squared = 0.0
    for key, tensor in original.items():
        value = tensor.double()
        norm_squared += value.square().sum().item()
        error_squared += (value - reconstructed[key].double()).square().sum().item()
    return math.sqrt(error_squared / norm_squared) if norm_squared else None


def prepare_model_frame(
    message_type: str,
    state: dict,
    reference: DeltaReference | None,
    *,
    enabled: bool,
    timings: dict,
    **fields,
) -> tuple[bytes, dict, dict]:
    """Retorna frame, pesos que serão aplicados e métricas da escolha do formato."""
    from utils.network_utils import make_v2v_message, prepare_frame, record_elapsed

    started = time.monotonic()
    raw = make_v2v_message(message_type, weights=state, **fields)
    record_elapsed(timings, "validation_time", started)
    frame = prepare_frame(raw, timings=timings)
    metrics = {
        "encoding": "raw",
        "raw_bytes": len(frame),
        "frame_bytes": len(frame),
        "fallback_reason": "disabled",
    }
    if not enabled:
        return frame, state, metrics
    if message_type == "UPLOAD":
        started = time.monotonic()
        try:
            payload = encode_ota_delta(state, reference)
        finally:
            record_elapsed(timings, "delta_encode_time", started)
        started = time.monotonic()
        message = make_v2v_message(
            "UPLOAD", ota_delta=payload, base_encounter_id=reference.encounter_id,
            base_sha256=reference.sha256, **fields,
        )
        record_elapsed(timings, "validation_time", started)
        frame = prepare_frame(message, timings=timings)
        metrics.update(
            encoding="ternary_delta",
            frame_bytes=len(frame),
            fallback_reason=None,
            base_encounter_id=reference.encounter_id,
            quantized_parameters=sum(
                entry["symbols"].numel() for entry in payload["keys"].values()
                if "symbols" in entry
            ),
        )
        return frame, state, metrics
    if reference is None:
        metrics["fallback_reason"] = "missing_reference"
        return frame, state, metrics
    if not _compatible(state, reference.state):
        metrics["fallback_reason"] = "incompatible_reference"
        return frame, state, metrics
    started = time.monotonic()
    try:
        encoded = _encode(state, reference.state)
    finally:
        record_elapsed(timings, "delta_encode_time", started)
    started = time.monotonic()
    message = make_v2v_message(
        message_type,
        delta=encoded,
        base_encounter_id=reference.encounter_id,
        base_sha256=reference.sha256,
        **fields,
    )
    record_elapsed(timings, "validation_time", started)
    compressed = prepare_frame(message, timings=timings)
    if len(compressed) >= len(frame):
        metrics["fallback_reason"] = "no_savings"
        return frame, state, metrics
    if message_type == "RESULT":
        reconstructed = decode_model_message(message, reference, timings)
        metrics["relative_l2_error"] = relative_l2_error(state, reconstructed)
        state = reconstructed
    metrics.update(
        encoding="lhdq",
        frame_bytes=len(compressed),
        fallback_reason=None,
        base_encounter_id=reference.encounter_id,
    )
    return compressed, state, metrics
