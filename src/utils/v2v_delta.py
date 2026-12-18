"""Referências e compressão LHDQ para a troca de CNNs entre veículos."""

import hashlib
import json
import math
import time
from dataclasses import dataclass

import torch

from utils.lhdq import lhdq_decode, lhdq_encode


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


def select_base_encounter(clients: list[int], last_completed: dict[int, int]) -> int:
    """Usa o último resultado se todo o grupo o possui, ou a inicialização (0)."""
    bases = {last_completed.get(client, 0) for client in clients}
    return bases.pop() if len(bases) == 1 else 0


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
        mu, sigma = entry["mu"], entry["sigma"]
        amplitude = mu + 0.88 * sigma * math.sqrt(2)
        if (
            not math.isfinite(amplitude)
            or amplitude < 0
            or (amplitude == 0 and not torch.equal(state[key], base[key]))
        ):
            encoded["keys"][key] = {"raw": state[key]}
    return encoded


def decode_model_message(message: dict, reference: DeltaReference | None, timings: dict) -> dict:
    """Reconstrói os pesos usando somente a referência identificada no envelope."""
    from utils.network_utils import _validate_model_weights, record_elapsed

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
