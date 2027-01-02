"""Configuração das antenas de recepção para os encontros OTA."""

import argparse


def add_antenna_arguments(parser: argparse.ArgumentParser, receiver: str):
    default = 8 if receiver == "vehicle" else None
    parser.add_argument(
        f"--{receiver}-antennas",
        type=int,
        default=default,
        help="Antenas por receptor (padrão: 8 por carro ou valor do mapa por RSU).",
    )
    parser.add_argument(
        "--antennas-by-id",
        default="",
        help="Exceções por ID separadas por vírgulas, como 0=4,3=8 ou rsu_0=32.",
    )


def resolve_antennas(
    default: int | None, overrides: str, receivers: dict[str, int]
) -> dict[str, int]:
    """Prioriza o ID específico, depois o padrão informado e por último o mapa."""
    counts = dict.fromkeys(receivers, default) if default is not None else receivers.copy()
    if any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError("O número de antenas deve ser um inteiro positivo.")
    seen = set()
    for entry in overrides.split(",") if overrides else ():
        name, _, value = entry.strip().partition("=")
        if name not in counts or name in seen:
            raise ValueError(f"ID de receptor desconhecido ou repetido: {name!r}.")
        if not value.isdecimal() or int(value) < 1:
            raise ValueError(f"Número de antenas inválido para {name}: {value!r}.")
        counts[name] = int(value)
        seen.add(name)
    return counts
