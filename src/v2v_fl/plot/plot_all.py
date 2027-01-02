"""Gera os PDFs de encontros e potência para as execuções V2V e V2I indicadas."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def load_encounter_runs(run_dirs: list[Path]) -> list[dict]:
    """Lê somente as execuções explícitas, sem misturar eventos legados ou seeds."""
    project_root = Path(__file__).resolve().parents[3]
    runs = []
    for directory in run_dirs:
        directory = (project_root / directory).resolve()
        metadata = json.loads((directory / "run.json").read_text())
        mode, run_id = metadata["mode"], metadata["run_id"]
        if mode not in {"v2v", "v2i"}:
            raise ValueError(f"Modo não suportado em {directory}: {mode}")
        path = directory / f"{mode}_events.jsonl"
        contents = path.read_bytes()
        events = []
        seen = set()
        for line_number, line in enumerate(contents.splitlines(), 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("type") != "encounter_formed":
                continue
            encounter_id = event.get("encounter_id")
            if (
                event.get("run_id") != run_id
                or type(encounter_id) is not int
                or encounter_id < 1
                or encounter_id in seen
            ):
                raise ValueError(f"Contexto ou ID de encontro inválido: {path}:{line_number}")
            seen.add(encounter_id)
            events.append(event)
        if not events:
            raise ValueError(f"Nenhum encontro encontrado em {path}")
        seed = metadata["parameters"]["seed"]
        runs.append(
            {
                "mode": mode,
                "run_id": run_id,
                "seed": seed,
                "label": f"{mode.upper()}: {run_id} (seed {seed})",
                "events": sorted(events, key=lambda e: e["encounter_id"]),
                "events_sha256": hashlib.sha256(contents).hexdigest(),
            }
        )
        print(f"{mode.upper()} / {run_id}: {len(events)} encontros, seed {seed}")
    return runs


def render(chart, runs, args):
    """Aplica as opções do gráfico e grava as fontes no PDF."""
    metric, ylabel = chart.metric_and_label(args)
    fig, ax = plt.subplots(figsize=chart.FIGSIZE)
    try:
        ids_seen = set()
        for index, run in enumerate(runs):
            events = run["events"]
            ids = np.array([e["encounter_id"] for e in events])
            ids_seen.update(ids)
            values = []
            for event in events:
                value = chart.value(event, metric) if event.get("status") == "completed" else None
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
                values.append(value if valid else np.nan)
            if not np.isfinite(values).any():
                print(f"[INFO] {run['label']}: sem valores completos para {metric}.")
                continue
            unique_mode = sum(r["mode"] == run["mode"] for r in runs) == 1
            default_label = run["mode"].upper() if unique_mode else run["label"]
            label = chart.LABELS.get(index, default_label)
            chart.draw(ax, ids, values, events, index, len(runs), label)

        if not ax.has_data():
            raise ValueError(f"Nenhum encontro completo contém a métrica {metric}.")
        if chart.TITLE:
            ax.set_title(chart.TITLE, fontsize=chart.FONT_SIZE)
        ax.set_xlabel(chart.X_LABEL, fontsize=chart.FONT_SIZE)
        ax.set_ylabel(ylabel, fontsize=chart.FONT_SIZE)
        ax.set_ylim(*chart.Y_LIMITS)
        ax.tick_params(labelsize=chart.FONT_SIZE)
        if len(ids_seen) <= 25:
            ax.set_xticks(sorted(ids_seen))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if chart.LEGEND:
            ax.legend(**chart.LEGEND)
        if chart.SHOW_GRID:
            ax.grid(True, ls="--", alpha=0.4, axis="y")
        ax.set_axisbelow(True)
        fig.tight_layout()
        save_pdf(fig, args, runs, chart.FILENAME, metric, ylabel)
    finally:
        plt.close(fig)


def save_pdf(fig, args, runs, filename, metric, ylabel):
    """Salva o PDF com os identificadores e hashes das execuções utilizadas."""
    provenance = {
        "metric": metric,
        "definition": ylabel,
        "sources": [
            {k: run[k] for k in ("mode", "run_id", "seed", "events_sha256")} for run in runs
        ],
    }
    path = args.output_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
        metadata={
            "Title": ylabel,
            "Subject": json.dumps(provenance, ensure_ascii=True),
            "CreationDate": None,
            "ModDate": None,
        },
    )
    print(path)


def main(*charts):
    parser = argparse.ArgumentParser(description=__doc__ if len(charts) > 1 else charts[0].__doc__)
    parser.add_argument(
        "--run-dir",
        action="append",
        type=Path,
        required=True,
        help="Pasta com run.json e eventos JSONL. Repita para comparar execuções.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    for chart in charts:
        chart.add_arguments(parser)
    args = parser.parse_args()
    try:
        runs = load_encounter_runs(args.run_dir)
        for chart in charts:
            if hasattr(chart, "render_all"):
                chart.render_all(runs, args, save_pdf, standalone=len(charts) == 1)
            else:
                render(chart, runs, args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Erro ao gerar gráficos: {exc}\n")


if __name__ == "__main__":
    if __package__:
        from . import (
            plot_potencia,
            plot_v2x_accuracy,
            plot_v2x_data_transfer,
            plot_v2x_exchange_time,
        )
    else:
        import plot_potencia
        import plot_v2x_accuracy
        import plot_v2x_data_transfer
        import plot_v2x_exchange_time

    main(plot_v2x_accuracy, plot_v2x_data_transfer, plot_v2x_exchange_time, plot_potencia)
