"""Dimensionamento das threads de cálculo dos veículos V2V."""

import os
from contextlib import suppress
from pathlib import Path


def _cpu_quota(root: Path, membership: Path) -> float | None:
    """Considera a cota mais restritiva entre o cgroup atual e seus ancestrais."""
    limits = []
    with suppress(OSError):
        for line in membership.read_text().splitlines():
            _, controllers, location = line.split(":", 2)
            if controllers and "cpu" not in controllers.split(","):
                continue
            if ".." in Path(location).parts:
                continue
            roots = [root] if not controllers else [root / "cpu", root / "cpu,cpuacct"]
            for mount in roots:
                current = mount / location.lstrip("/")
                while current.is_relative_to(mount):
                    with suppress(OSError, ValueError):
                        if controllers:
                            quota = int((current / "cpu.cfs_quota_us").read_text())
                            period = int((current / "cpu.cfs_period_us").read_text())
                        else:
                            quota, period = map(int, (current / "cpu.max").read_text().split())
                        if quota > 0 and period > 0:
                            limits.append(quota / period)
                    current = current.parent
    return min(limits, default=None)


def available_cpus() -> int:
    """Conta CPUs lógicas utilizáveis pelo orquestrador, com mínimo de uma."""
    count = os.cpu_count() or 1
    with suppress(AttributeError, OSError):
        count = min(count, len(os.sched_getaffinity(0)))
    quota = _cpu_quota(Path("/sys/fs/cgroup"), Path("/proc/self/cgroup"))
    return max(1, min(count, int(quota))) if quota is not None else max(1, count)


def parse_threads(value: str) -> str | int:
    if value == "auto":
        return value
    if not value.isdecimal() or int(value) < 1:
        raise ValueError("Use auto ou um inteiro positivo para as threads V2V.")
    return int(value)


def threads_per_client(requested: str | int, clients: int, cpus: int | None = None) -> int:
    """Arredonda a divisão por cliente e limita apenas o modo automático a 4."""
    if clients < 1:
        raise ValueError("É necessário pelo menos um cliente V2V.")
    value = parse_threads(str(requested))
    if isinstance(value, int):
        return value
    if cpus is None:
        cpus = available_cpus()
    return max(1, min(4, (2 * cpus + clients) // (2 * clients)))
