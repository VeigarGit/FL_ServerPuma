"""Controle de potência OTA por confiabilidade do CSI após o beamforming."""

import argparse
import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PowerControl:
    method: str = "adaptive"
    low: float = 1.0
    high: float = 10.0
    tx_power_dbm: float = 23.0
    noise_figure_db: float = 7.0

    def __post_init__(self):
        if self.method not in ("legacy", "adaptive"):
            raise ValueError("Método OTA inválido.")
        for value in (self.low, self.high, self.tx_power_dbm, self.noise_figure_db):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Os parâmetros do controle OTA devem ser números finitos.")
        if not 0 < self.low < self.high:
            raise ValueError("Os limiares OTA devem satisfazer 0 < baixo < alto.")
        if not -100 <= self.tx_power_dbm <= 100 or not 0 <= self.noise_figure_db <= 100:
            raise ValueError(
                "Potência fora de [-100, 100] dBm ou figura de ruído fora de [0, 100] dB."
            )

    @classmethod
    def from_encounter(cls, data):
        # Sinais de versões anteriores não especificavam o controle de potência.
        return cls(**data.get("ota_control", {"method": "legacy"}))


def add_power_arguments(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("Controle de potência OTA")
    group.add_argument("--ota-method", choices=("legacy", "adaptive"), default=PowerControl.method)
    group.add_argument(
        "--ota-low", type=float, default=PowerControl.low, help="Limiar inferior linear"
    )
    group.add_argument(
        "--ota-high", type=float, default=PowerControl.high, help="Limiar superior linear"
    )
    group.add_argument(
        "--tx-power-dbm",
        type=float,
        default=PowerControl.tx_power_dbm,
        help="Potência média máxima por veículo em dBm",
    )
    group.add_argument(
        "--noise-figure-db",
        type=float,
        default=PowerControl.noise_figure_db,
        help="Figura de ruído do receptor em dB",
    )


def power_options(args):
    return asdict(
        PowerControl(
            method=args.ota_method,
            low=args.ota_low,
            high=args.ota_high,
            tx_power_dbm=args.tx_power_dbm,
            noise_figure_db=args.noise_figure_db,
        )
    )


def adaptive_precoding(control, gains, error_var, target):
    """Calcula os escalares físicos e o ganho comum de recepção sem consultar o canal real.

    Os símbolos são normalizados por RMS. A potência média de cada transmissor é
    |b|². O ganho comum é calculado antes da redução extra do regime baixo para
    não anular essa redução quando todos os transmissores têm CSI pouco confiável.
    """
    power = np.abs(gains) ** 2
    reliable = (power > 0) & (power >= control.high * error_var)
    weak = (power == 0) | (power < control.low * error_var)
    denominator = np.where(reliable, power, power + error_var)
    inverse = np.divide(
        gains.conj(), denominator, out=np.zeros_like(gains, dtype=complex), where=denominator > 0
    )
    base = target * inverse
    limit_w = 10 ** ((control.tx_power_dbm - 30) / 10)
    receiver_gain = float(np.max(np.abs(base))) / math.sqrt(limit_w)
    if not math.isfinite(receiver_gain) or receiver_gain <= 0:
        raise ValueError("Nenhum ganho estimado utilizável no encontro OTA.")

    # Abaixo do limiar inferior, reduzir a potência por R/low, sem corte abrupto.
    ratio = np.divide(power, error_var, out=np.full_like(power, np.inf), where=error_var > 0)
    ratio[power == 0] = 0
    taper = np.sqrt(np.minimum(1.0, ratio / control.low))
    tx = (base / receiver_gain) * taper
    modes = np.select([reliable, weak], ["high", "low"], default="medium")
    return tx, receiver_gain, ratio, modes
