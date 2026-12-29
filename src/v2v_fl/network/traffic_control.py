"""Controle da fila de saída dos serviços V2X, no namespace de cada contêiner."""

import argparse
import json
import logging
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from utils.model_utils import write_json_atomic


@dataclass(frozen=True)
class Profile:
    bandwidth_mbit: float
    delay_ms: float
    jitter_ms: float
    loss_percent: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Os parâmetros de rede devem ser finitos.")
        if self.bandwidth_mbit <= 0 or not 0 <= self.loss_percent <= 100:
            raise ValueError("A banda deve ser positiva e a perda deve estar entre 0 e 100%.")
        if min(self.delay_ms, self.jitter_ms) < 0 or (self.jitter_ms and not self.delay_ms):
            raise ValueError("Atraso e jitter devem ser ≥ 0. Jitter exige atraso positivo.")

    def options(self):
        options = ["rate", f"{self.bandwidth_mbit}mbit"]
        if self.delay_ms:
            options.extend(["delay", f"{self.delay_ms}ms"])
        if self.jitter_ms:
            options.extend([f"{self.jitter_ms}ms", "distribution", "normal"])
        if self.loss_percent:
            options.extend(["loss", f"{self.loss_percent}%"])
        return options

    def validate(self, queue):
        options = queue["options"]
        delay = options.get("delay", {})
        # O iproute2 informa taxa em bytes/s, tempos em segundos e perda como fração.
        actual = Profile(
            options["rate"]["rate"] * 8 / 1e6,
            delay.get("delay", 0) * 1000,
            delay.get("jitter", 0) * 1000,
            options.get("loss-random", {}).get("loss", 0) * 100,
        )
        for name, expected in asdict(self).items():
            if not math.isclose(getattr(actual, name), expected, abs_tol=1e-5):
                raise RuntimeError(f"NetEm divergente em {name}: {actual}, esperado {self}")


def add_network_arguments(parser: argparse.ArgumentParser, mode: str):
    group = parser.add_argument_group("TC/NetEm na saída dos contêineres")
    group.add_argument("--network-enabled", type=int, choices=(0, 1), default=0)
    profiles = {"": Profile(100, 5, 2, 3)}
    if mode == "v2i":
        profiles["rsu-"] = Profile(1000, 2, 1, 0.5)
    for prefix, profile in profiles.items():
        for name, default in asdict(profile).items():
            group.add_argument("--" + prefix + name.replace("_", "-"), type=float, default=default)


class TrafficControl:
    def __init__(self, args, mode: str):
        self.mode = mode
        self.enabled = bool(getattr(args, "network_enabled", False))
        self.profiles = {}
        if self.enabled:
            self.profiles["client"] = Profile(
                args.bandwidth_mbit, args.delay_ms, args.jitter_ms, args.loss_percent
            )
            if mode == "v2i":
                self.profiles["rsu"] = Profile(
                    args.rsu_bandwidth_mbit,
                    args.rsu_delay_ms,
                    args.rsu_jitter_ms,
                    args.rsu_loss_percent,
                )

    def _tc(self, service, *args):
        command = [
            "docker",
            "compose",
            "--project-directory",
            str(self.compose.parent.parent),
            "-f",
            str(self.compose),
            "exec",
            "-T",
            service,
            "tc",
            *args,
        ]
        try:
            return subprocess.run(
                command, check=True, capture_output=True, text=True, timeout=20
            ).stdout
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Falha no TC de {service}. Confira iproute2, NET_ADMIN e sch_netem. "
                f"{exc.stderr or exc.stdout}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Tempo esgotado ao consultar TC de {service}.") from exc

    def _read(self, service):
        queues = json.loads(self._tc(service, "-j", "-s", "qdisc", "show", "dev", "eth0"))
        for queue in queues:
            if queue.get("root") and queue["kind"] == "netem":
                profile = self.profiles["rsu" if service == "rsu-service" else "client"]
                profile.validate(queue)
                return {key: queue[key] for key in ("bytes", "packets", "drops")}
        raise RuntimeError(f"Fila NetEm ausente em {service}.")

    def _configure(self, service):
        profile = self.profiles["rsu" if service == "rsu-service" else "client"]
        self._tc(service, "qdisc", "replace", "dev", "eth0", "root", "netem", *profile.options())
        self._read(service)

    def _services(self, clients):
        services = [f"client-{self.mode}-{client}" for client in clients]
        if self.mode == "v2i":
            services.append("rsu-service")
        return services

    def setup(self, compose_file, run_dir, clients):
        self.compose = Path(compose_file)
        path = run_dir / "run.json"
        manifest = json.loads(path.read_text())
        self.config = {key: asdict(value) for key, value in self.profiles.items()}
        network = {"enabled": self.enabled, "profiles": self.config, "validated": False}
        if self.enabled:
            manifest["metric_definitions"].update(
                network_counters="Diferenças dos contadores de saída NetEm por serviço durante "
                "o encontro. Incluem tráfego de controle, retransmissões e descartes da fila.",
                effective_throughput_mbps="Soma dos bytes úteis de upload e download em megabits "
                "dividida por protocol_time, incluindo espera e processamento.",
                network_setup_time="Segundos para aplicar e validar os perfis antes do treino.",
            )
        manifest["network"] = network
        started = time.monotonic()
        try:
            if self.enabled:
                network.update(backend="tc/netem", interface="eth0", jitter_distribution="normal")
                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(self._configure, self._services(clients)))
                network["validated"] = True
                logging.info("NetEm validado em todos os serviços: %s", self.config)
        finally:
            network["network_setup_time"] = time.monotonic() - started
            write_json_atomic(manifest, path)

    def snapshot(self, clients):
        if not self.enabled:
            return {}
        services = self._services(clients)
        with ThreadPoolExecutor(max_workers=4) as pool:
            return dict(zip(services, pool.map(self._read, services), strict=True))

    def finish(self, details, before, clients):
        """Executar após fechar o cronômetro do encontro, inclusive para a RSU compartilhada."""
        if not before:
            return
        after = self.snapshot(clients)
        counters = {}
        for service, values in after.items():
            diff = {key: value - before[service][key] for key, value in values.items()}
            if min(diff.values()) < 0:
                raise RuntimeError(f"Contadores TC reiniciados durante o encontro em {service}.")
            counters[service] = diff
        details.update(
            network_profile=self.config,
            network_counters=counters,
            network_tx_bytes=sum(row["bytes"] for row in counters.values()),
            network_tx_packets=sum(row["packets"] for row in counters.values()),
            network_dropped_packets=sum(row["drops"] for row in counters.values()),
        )
        # Vazão útil agregada na janela do protocolo, incluindo espera e processamento.
        if details["byte_counts_complete"] and details["protocol_time"] > 0:
            payload = details["upload_bytes"] + details["download_bytes"]
            details["effective_throughput_mbps"] = payload * 8 / 1e6 / details["protocol_time"]
