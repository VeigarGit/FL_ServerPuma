"""Potência de transmissão OTA por encontro e por cliente, em mW."""

import math
import sys

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Personalização. Os limiares são frações do teto de cada encontro, em escala linear.
ENCOUNTER_FILENAME = "encounter_power.pdf"
CLIENT_FILENAME = "client_power.pdf"
FIGSIZE = (14, 5)  # Largura e altura mínima de cada painel.
FONT_SIZE = 15
X_LABEL = "Encounter"
Y_LABEL = "Mean TX power (mW)"
CLIENT_LABEL = "Client ID"
LABELS = {}  # Exemplo: {0: "V2V", 1: "V2I"}. Vazio usa o modo da execução.
HIGH_FROM = 0.50
NEAR_MAX_FROM = 0.90  # Início da faixa vermelha no gráfico por encontro.
MAX_FROM = 1.00  # Teto configurado em tx_power_dbm, com tolerância de arredondamento.
COLORS = ("#50ba82", "#f6cf49", "#ed6661")
NO_TX_COLOR = "#f0f2f5"
LINE_COLOR = "#172e47"
LINE_WIDTH = 2
MARKER_SIZE = 5
SHOW_GRID = True
LEGEND = {"loc": "upper right", "fontsize": 12}
SHOW_VALUES = True  # Valor por cliente em mW, arredondado para caber na célula.
VALUE_SIZE = 8


def add_arguments(parser):
    """Usa os mesmos argumentos de entrada e saída de plot_all."""


def power_data(run):
    """Separa transmissores reais. Um agregador V2V local não é uma amostra de 0 W."""
    events = run["events"]
    clients = sorted({c for e in events for c in e.get("clients", [])})
    rows = {client: i for i, client in enumerate(clients)}
    power = np.full((len(rows), len(events)), np.nan)
    levels = np.full_like(power, np.nan)
    limits = np.full(len(events), np.nan)
    for col, event in enumerate(events):
        if event.get("status") != "completed":
            continue
        diag = event.get("ota_diagnostics") or {}
        dbm = diag.get("ota_control", {}).get("tx_power_dbm")
        if dbm is None:
            continue
        limit = 10 ** (dbm / 10)  # dBm para mW
        limits[col] = limit
        for tx in diag.get("transmitters", []):
            watts = tx.get("tx_power_w")
            if not isinstance(watts, (float, int)) or not math.isfinite(watts) or watts < 0:
                continue
            row = rows[tx["client_id"]]
            power[row, col] = watts * 1000
            ratio = power[row, col] / limit
            if ratio >= MAX_FROM or math.isclose(ratio, MAX_FROM):
                levels[row, col] = 2
            else:
                levels[row, col] = int(ratio >= HIGH_FROM)
    return [e["encounter_id"] for e in events], clients, power, levels, limits


def draw_encounters(ax, ids, power, limits):
    """Preenche a área até a média, mudando a cor na altura de cada limiar."""
    counts = np.isfinite(power).sum(axis=0)
    mean = np.nansum(power, axis=0) / np.where(counts, counts, np.nan)
    # A interpolação recorta cada faixa no cruzamento exato da curva com o limiar.
    for fraction, color in zip((0, HIGH_FROM, NEAR_MAX_FROM), COLORS, strict=True):
        floor = fraction * limits
        ax.fill_between(
            ids, floor, mean, where=mean >= floor, interpolate=True, color=color, linewidth=0
        )
    ax.plot(ids, mean, "-o", color=LINE_COLOR, lw=LINE_WIDTH, ms=MARKER_SIZE)
    ax.set_ylabel(Y_LABEL, fontsize=FONT_SIZE)
    ax.set_ylim(0, max(1, np.nanmax(mean) * 1.32))
    ax.set_xlim(ids[0] - 0.5, ids[-1] + 0.5)
    if SHOW_GRID:
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.set_axisbelow(True)


def draw_clients(ax, ids, clients, power, levels):
    cmap = ListedColormap(COLORS).with_extremes(bad=NO_TX_COLOR)
    ax.imshow(levels, cmap=cmap, vmin=0, vmax=2, interpolation="nearest", aspect="auto")
    ax.set_yticks(range(len(clients)), clients)
    ax.set_ylabel(CLIENT_LABEL, fontsize=FONT_SIZE)
    ax.set_ylim(len(clients) - 0.5, -0.5 - max(1.5, len(clients) * 0.18))
    if SHOW_GRID:
        ax.set_xticks(np.arange(len(ids) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(clients) + 1) - 0.5, minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=1)
    if SHOW_VALUES:
        for row, col in zip(*np.where(np.isfinite(power)), strict=True):
            value = power[row, col]
            text = "<1" if 0 < value < 1 else f"{value:.0f}"
            ax.text(col, row, text, ha="center", va="center", fontsize=VALUE_SIZE)


def render_all(runs, args, save_pdf, *, standalone):
    """Gera um painel por execução, sem sobrepor as áreas de diferentes cenários."""
    import matplotlib.pyplot as plt

    if not 0 < HIGH_FROM < NEAR_MAX_FROM < MAX_FROM <= 1:
        raise ValueError("Use 0 < HIGH_FROM < NEAR_MAX_FROM < MAX_FROM <= 1.")
    panels = []
    for index, run in enumerate(runs):
        data = power_data(run)
        if not np.isfinite(data[2]).any():
            print(f"[INFO] {run['label']}: sem potência de transmissão registrada.")
            continue
        label = run["mode"].upper()
        if sum(r["mode"] == run["mode"] for r in runs) > 1:
            label += f" · {run['run_id']}"
        panels.append((run, LABELS.get(index, label), data))
    if not panels:
        if standalone:
            raise ValueError("Não há tx_power_w e teto de potência para gerar os gráficos.")
        return

    for by_client, filename in [(False, ENCOUNTER_FILENAME), (True, CLIENT_FILENAME)]:
        red_from = MAX_FROM if by_client else NEAR_MAX_FROM
        red_label = "Maximum" if by_client else "Near maximum"
        labels = [
            f"Normal",
            f"High",
            f"{red_label}",
        ]
        handles = [Patch(color=c, label=name) for c, name in zip(COLORS, labels, strict=True)]
        width = max(FIGSIZE[0], max(len(d[0]) for _, _, d in panels) * 0.34)
        height = FIGSIZE[1]
        if by_client:
            height = max(height, max(len(d[1]) for _, _, d in panels) * 0.38 + 1.5)
        fig, axes = plt.subplots(len(panels), figsize=(width, height * len(panels)), squeeze=False)
        try:
            for ax, (_, label, data) in zip(axes[:, 0], panels, strict=True):
                ids, clients, power, levels, limits = data
                if by_client:
                    draw_clients(ax, ids, clients, power, levels)
                    ax.set_xticks(range(len(ids)), ids)
                    label += " · TX power (mW)"
                else:
                    draw_encounters(ax, ids, power, limits)
                    ax.set_xticks(ids)
                ax.set_xlabel(X_LABEL, fontsize=FONT_SIZE)
                ax.text(0.015, 0.94, label, transform=ax.transAxes, va="top", fontsize=FONT_SIZE)
                if LEGEND:
                    extra = [Patch(color=NO_TX_COLOR, label="No TX data")] if by_client else []
                    ax.legend(handles=handles + extra, **{"ncol": len(handles + extra), **LEGEND})
            fig.tight_layout()
            metric = "client_tx_power_mw" if by_client else "mean_tx_power_mw"
            title = "TX power per client (mW)" if by_client else Y_LABEL
            save_pdf(fig, args, [p[0] for p in panels], filename, metric, title)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    if __package__:
        from .plot_all import main
    else:
        from plot_all import main

    main(sys.modules[__name__])
