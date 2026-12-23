"""Compara avaliações locais, cobertura dos clientes e erro OTA de execuções explícitas."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from v2v_fl.validate_mobility import contact_summary

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def weighted(records, field):
    valid = [r for r in records if isinstance(r.get(field), (int, float))
             and math.isfinite(r[field]) and r.get("test_samples", 0) > 0]
    samples = sum(r["test_samples"] for r in valid)
    return sum(r[field] * r["test_samples"] for r in valid) / samples if samples else None


def compression_summary(records, direction):
    """Conta cada frame no remetente, inclusive as cópias do fan-out."""
    raw_bytes = actual_bytes = frames = compressed_frames = smaller_frames = 0
    encodings = Counter()
    fallbacks = Counter()
    for record in records:
        info = record.get(f"{direction}_compression")
        if not info:
            continue
        sent = record["upload_bytes" if direction == "upload" else "sent_download_bytes"]
        count = sent // info["frame_bytes"]
        frames += count
        raw_bytes += count * info["raw_bytes"]
        actual_bytes += sent
        encodings[info["encoding"]] += count
        if info["frame_bytes"] < info["raw_bytes"]:
            smaller_frames += count
        if info["encoding"] == "lhdq":
            compressed_frames += count
        elif info["encoding"] == "raw":
            fallbacks[info["fallback_reason"]] += count
    return {
        "frames": frames,
        "lhdq_frames": compressed_frames,
        "ternary_delta_frames": encodings["ternary_delta"],
        "compressed_percent": 100 * smaller_frames / frames if frames else None,
        "encodings": dict(encodings),
        "raw_equivalent_bytes": raw_bytes,
        "actual_bytes": actual_bytes if frames else None,
        "saving_percent": (1 - actual_bytes / raw_bytes) * 100 if raw_bytes else None,
        "lhdq_percent": 100 * compressed_frames / frames if frames else None,
        "fallbacks": dict(fallbacks),
    }


def delta_times(record):
    timings = record.get("timings", {})
    local = [timings.get("upload", {}), timings.get("result_preparation", {})]
    received = list(timings.get("received_transfers", {}).values())
    return (
        sum(t.get("delta_encode_time", 0.0) for t in local),
        sum(t.get("delta_decode_time", 0.0) for t in local + received),
    )


def summarize_run(directory: Path) -> dict:
    metadata = json.loads((directory / "run.json").read_text())
    mode = metadata["mode"]
    total = metadata["parameters"]["total_clients"]
    path = directory / f"{mode}_events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    events = [e for e in events if e.get("type") == "encounter_formed"
              and e.get("status") == "completed"]
    info = metadata.get("dataset") or {}
    dataset_dir = PROJECT_ROOT / info.get(
        "directory", f"src/dataset/{metadata['parameters']['dataset']}"
    )
    baselines = {}
    for client in range(total):
        with np.load(dataset_dir / "test" / f"{client}.npz", allow_pickle=True) as archive:
            labels = archive["data"].item()["y"]
        classes, counts = np.unique(labels, return_counts=True)
        baselines[str(client)] = {
            "majority_class": int(classes[counts.argmax()]),
            "accuracy": float(100 * counts.max() / counts.sum()),
            "test_samples": len(labels),
        }
    records = []
    timeline = []
    for index, event in enumerate(events):
        current = []
        for record in event.get("client_metrics", []):
            if record.get("status") != "completed":
                continue
            record = dict(record)
            record["majority_class_baseline"] = baselines[str(record["client_id"])]["accuracy"]
            current.append(record)
        records.extend(current)
        coordinator = next((r for r in current if r.get("is_aggregator")), {})
        timings = [delta_times(r) for r in current]
        timeline.append({
            "encounter_id": event["encounter_id"], "sim_time": event["sim_time"],
            "clients": event["clients"],
            "accuracy_before_weighted": weighted(current, "accuracy_before"),
            "accuracy_after_weighted": weighted(current, "accuracy_after"),
            "majority_class_baseline_weighted": weighted(current, "majority_class_baseline"),
            "ota_relative_l2_error": (event.get("ota_diagnostics") or {}).get("relative_l2_error"),
            "ota_aggregation_domain": (event.get("ota_diagnostics") or {}).get(
                "aggregation_domain", "weights"
            ),
            "ota_delta_relative_l2_error": (event.get("ota_diagnostics") or {}).get(
                "delta_relative_l2_error"
            ),
            "upload_bytes": event.get("upload_bytes"),
            "download_bytes": event.get("download_bytes"),
            "protocol_time": event.get("protocol_time"),
            "delta_base_encounter_id": coordinator.get("delta_base_encounter_id"),
            "result_delta_relative_l2_error": (
                coordinator.get("result_compression") or {}
            ).get("relative_l2_error"),
            "max_client_delta_encode_time": max((t[0] for t in timings), default=0.0),
            "max_client_delta_decode_time": max((t[1] for t in timings), default=0.0),
            "cumulative_components": contact_summary(events[:index + 1], total)["components"],
        })
    errors = [e["ota_relative_l2_error"] for e in timeline
              if isinstance(e["ota_relative_l2_error"], (int, float))]
    delta_errors = [e["result_delta_relative_l2_error"] for e in timeline
                    if isinstance(e["result_delta_relative_l2_error"], (int, float))]
    # IDs e opções de inicialização do processo não alteram a configuração experimental.
    comparison_parameters = {
        key: value for key, value in metadata["parameters"].items()
        if key not in {"run_id", "build", "gui", "warmup", "delta_coding", "delta_scheme"}
    }
    return {
        "run_id": metadata["run_id"], "mode": mode,
        "alpha": info.get("config", {}).get("alpha"), "dataset_directory": str(dataset_dir),
        "expected_encounters": metadata["parameters"]["encounters"],
        "delta_coding": bool(metadata["parameters"].get("delta_coding", False)),
        "delta_scheme": metadata["parameters"].get("delta_scheme"),
        "comparison_parameters": comparison_parameters,
        "dataset_sha256": info.get("sha256"),
        **contact_summary(events, total),
        "accuracy_before_weighted_participations": weighted(records, "accuracy_before"),
        "accuracy_after_weighted_participations": weighted(records, "accuracy_after"),
        "majority_class_baseline_weighted_participations": weighted(records, "majority_class_baseline"),
        "client_baselines": baselines,
        "ota_relative_l2_error_median": statistics.median(errors) if errors else None,
        "ota_relative_l2_error_max": max(errors) if errors else None,
        "upload_compression": compression_summary(records, "upload"),
        "result_compression": compression_summary(records, "result"),
        "upload_bytes": sum(e["upload_bytes"] for e in timeline)
        if timeline and all(e["upload_bytes"] is not None for e in timeline) else None,
        "download_bytes": sum(e["download_bytes"] for e in timeline)
        if timeline and all(e["download_bytes"] is not None for e in timeline) else None,
        "protocol_time_total": sum(e["protocol_time"] for e in timeline)
        if timeline and all(e["protocol_time"] is not None for e in timeline) else None,
        "result_delta_relative_l2_error_median": (
            statistics.median(delta_errors) if delta_errors else None
        ),
        "timeline": timeline,
    }


def compare_v2v_runs(runs):
    comparisons = []
    for delta in runs:
        if delta["mode"] != "v2v" or not delta["delta_coding"]:
            continue
        for baseline in runs:
            if (
                baseline["mode"] != "v2v"
                or baseline["delta_coding"]
                or baseline["comparison_parameters"] != delta["comparison_parameters"]
                or baseline["dataset_sha256"] is None
                or baseline["dataset_sha256"] != delta["dataset_sha256"]
            ):
                continue
            def encounters(run):
                return [
                    (e["encounter_id"], e["sim_time"], sorted(e["clients"]))
                    for e in run["timeline"]
                ]

            matched = (
                encounters(baseline) == encounters(delta)
                and baseline["encounter_count"] == baseline["expected_encounters"]
                and delta["encounter_count"] == delta["expected_encounters"]
            )
            comparison = {
                "baseline": baseline["run_id"], "lhdq": delta["run_id"],
                "matched_encounters": matched,
            }
            if matched:
                for field in ("upload_bytes", "download_bytes", "protocol_time_total"):
                    before, after = baseline[field], delta[field]
                    comparison[f"{field}_saving_percent"] = (
                        100 * (1 - after / before) if before and after is not None else None
                    )
                totals = [
                    run["upload_bytes"] + run["download_bytes"]
                    if run["upload_bytes"] is not None and run["download_bytes"] is not None
                    else None
                    for run in (baseline, delta)
                ]
                comparison["total_bytes_saving_percent"] = (
                    100 * (1 - totals[1] / totals[0])
                    if totals[0] and totals[1] is not None else None
                )
                before = baseline["accuracy_after_weighted_participations"]
                after = delta["accuracy_after_weighted_participations"]
                comparison["accuracy_difference_pp"] = (
                    after - before if before is not None and after is not None else None
                )
            comparisons.append(comparison)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    runs = [summarize_run(p.resolve()) for p in args.run_dir]
    comparisons = compare_v2v_runs(runs)
    scope = ("Acurácias locais das participações concluídas, ponderadas por amostras de teste; "
             "clientes podem ser contados em vários encontros. Os perfis possuem partições de "
             "teste diferentes. Não representa avaliação em um teste global comum.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps({"accuracy_scope": scope, "runs": runs, "v2v_comparisons": comparisons},
                   indent=2) + "\n"
    )
    lines = ["# Comparação do recorte da Marambaia", "", scope, "",
             "| Execução | Modo | Alpha | Encontros | Antes (%) | Depois (%) | Majoritária (%) | Componentes |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    def fmt(value):
        return f"{value:.2f}" if value is not None else "—"
    for run in runs:
        lines.append(
            f"| {run['run_id']} | {run['mode'].upper()} | {run['alpha']} | "
            f"{run['encounter_count']}/{run['expected_encounters']} | "
            f"{fmt(run['accuracy_before_weighted_participations'])} | "
            f"{fmt(run['accuracy_after_weighted_participations'])} | "
            f"{fmt(run['majority_class_baseline_weighted_participations'])} | {run['components']} |"
        )
        print(f"{run['mode'].upper()} {run['run_id']}: {run['encounter_count']} encontros, "
              f"participação={run['participation']}")
    lines.extend([
        "", "## Comunicação V2V", "",
        "| Execução | Delta Coding | Upload (MiB) | Resultado (MiB) | Upload comprimido (%) | "
        "LHDQ resultado (%) | Erro L2 mediano do resultado | Tempo de protocolo (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for run in runs:
        if run["mode"] != "v2v":
            continue
        upload, download = run["upload_bytes"], run["download_bytes"]
        lines.append(
            f"| {run['run_id']} | {'sim' if run['delta_coding'] else 'não'} | "
            f"{fmt(upload / 2**20 if upload is not None else None)} | "
            f"{fmt(download / 2**20 if download is not None else None)} | "
            f"{fmt(run['upload_compression']['compressed_percent'])} | "
            f"{fmt(run['result_compression']['lhdq_percent'])} | "
            f"{fmt(run['result_delta_relative_l2_error_median'])} | "
            f"{fmt(run['protocol_time_total'])} |"
        )
    if comparisons:
        lines.extend([
            "", "## Comparações pareadas", "",
            "| Referência | LHDQ | Mesmos encontros | Economia upload (%) | "
            "Economia resultado (%) | Economia total (%) | Economia tempo (%) | Δ acurácia (pp) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for item in comparisons:
            lines.append(
                f"| {item['baseline']} | {item['lhdq']} | "
                f"{'sim' if item['matched_encounters'] else 'não'} | "
                f"{fmt(item.get('upload_bytes_saving_percent'))} | "
                f"{fmt(item.get('download_bytes_saving_percent'))} | "
                f"{fmt(item.get('total_bytes_saving_percent'))} | "
                f"{fmt(item.get('protocol_time_total_saving_percent'))} | "
                f"{fmt(item.get('accuracy_difference_pp'))} |"
            )
    (args.output_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    if args.require_complete and any(r["encounter_count"] != r["expected_encounters"] for r in runs):
        parser.exit(1, "Execução com quantidade incompleta de encontros.\n")


if __name__ == "__main__":
    main()
