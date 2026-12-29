"""Regressões do dimensionamento de CPU exclusivo dos clientes V2V."""

import json
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from v2v_fl.cpu_threads import _cpu_quota, available_cpus, threads_per_client


class V2VThreadsTest(unittest.TestCase):
    def test_auto_and_manual(self):
        for cpus, expected in [(1, 1), (8, 1), (16, 2), (32, 3), (128, 4)]:
            self.assertEqual(threads_per_client("auto", 10, cpus), expected)
        self.assertEqual(threads_per_client("auto", 20, 16), 1)
        self.assertEqual(threads_per_client("6", 10, 16), 6)
        for bad in [0, -1, "1.5", "xyz"]:
            with self.assertRaises(ValueError):
                threads_per_client(bad, 10, 16)

    def test_affinity_and_cpu_quota(self):
        with (
            patch("os.cpu_count", return_value=32),
            patch("os.sched_getaffinity", return_value=set(range(8)), create=True),
            patch("v2v_fl.cpu_threads._cpu_quota", return_value=None) as quota,
        ):
            self.assertEqual(available_cpus(), 8)
            quota.return_value = 3.5
            self.assertEqual(available_cpus(), 3)
            quota.return_value = 0.5
            self.assertEqual(available_cpus(), 1)

    def test_parent_quota_and_cgroup_v1(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            membership = root / "cgroup"
            membership.write_text("0::/parent/leaf\n")
            (root / "parent/leaf").mkdir(parents=True)
            (root / "parent/leaf/cpu.max").write_text("max 100000")
            (root / "parent/cpu.max").write_text("200000 100000")
            (root / "cpu.max").write_text("400000 100000")
            self.assertEqual(_cpu_quota(root, membership), 2)
            membership.write_text("3:cpu,cpuacct:/worker\n")
            cpu = root / "cpu/worker"
            cpu.mkdir(parents=True)
            (cpu / "cpu.cfs_quota_us").write_text("150000")
            (cpu / "cpu.cfs_period_us").write_text("100000")
            self.assertEqual(_cpu_quota(root, membership), 1.5)

    def test_only_v2v_clients_receive_limits(self):
        generator = Path(__file__).resolve().parents[1] / "docker/generate_v2x_compose.py"
        keys = {
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "FL_V2V_CPU_THREADS",
        }
        with (
            TemporaryDirectory() as directory,
            patch("v2v_fl.cpu_threads.available_cpus", return_value=16),
        ):
            module = run_path(str(generator))
            for mode, requested in [("v2v", "auto"), ("v2v", 3), ("v2i", "auto")]:
                module["COMPOSE_FILES"][mode] = str(Path(directory) / "compose.yml")
                path = module["generate"](
                    list(range(10)), "Cifar10", 2, 1, 1, "test", mode=mode, cpu_threads=requested
                )
                services = yaml.safe_load(Path(path).read_text())["services"]
                for service in services.values():
                    env = service["environment"]
                    if mode == "v2v":
                        self.assertEqual(
                            {env[k] for k in keys}, {"2" if requested == "auto" else "3"}
                        )
                    else:
                        self.assertFalse(keys.intersection(env))

    def test_manual_cli_records_settings_before_docker(self):
        from v2v_fl import v2v_docker_orchestrator as runner

        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = root / "test.sumocfg"
            cfg.touch()
            argv = ["v2v", "--sumo-cfg", str(cfg), "--cpu-threads", "3", "--run-id", "manual"]
            with (
                patch("sys.argv", argv),
                patch.object(runner, "PROJECT_ROOT", root),
                patch.object(runner, "available_cpus", return_value=16),
                patch.object(runner, "compose_generate", side_effect=StopIteration) as generate,
                self.assertRaises(StopIteration),
            ):
                runner.main()
            self.assertEqual(generate.call_args.kwargs["cpu_threads"], 3)
            manifest = root / "src/results/runs/v2v/manual/run.json"
            parameters = json.loads(manifest.read_text())["parameters"]
            self.assertEqual(parameters["cpu_available"], 16)
            self.assertEqual(parameters["cpu_threads"], 3)
            self.assertEqual(parameters["cpu_threads_per_client"], 3)
            self.assertEqual(parameters["cpu_interop_threads"], 1)
