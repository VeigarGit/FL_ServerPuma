import argparse
import json
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from v2v_fl.network.traffic_control import Profile, TrafficControl, add_network_arguments


class TrafficControlTests(unittest.TestCase):
    def network(self, mode, enabled=1):
        parser = argparse.ArgumentParser()
        add_network_arguments(parser, mode)
        return TrafficControl(parser.parse_args(["--network-enabled", str(enabled)]), mode)

    def test_compose_permissions(self):
        root = Path(__file__).resolve().parents[1]
        generator = run_path(str(root / "docker/generate_v2x_compose.py"))
        with TemporaryDirectory() as directory:
            for mode in ("v2v", "v2i"):
                generator["COMPOSE_FILES"][mode] = str(Path(directory) / "compose.yml")
                for enabled in (True, False):
                    path = generator["generate"](
                        [0, 1], "MNIST", 1, 0, 1, "test", mode=mode, network_enabled=enabled
                    )
                    document = yaml.safe_load(Path(path).read_text())
                    self.assertNotIn("docker-tc", str(document))
                    for service in document["services"].values():
                        self.assertEqual(
                            service.get("cap_add", []), ["NET_ADMIN"] if enabled else []
                        )

    def test_disabled_skips_tc(self):
        network = self.network("v2i", 0)
        with TemporaryDirectory() as directory, patch.object(network, "_tc") as tc:
            path = Path(directory)
            (path / "run.json").write_text("{}")
            network.setup("compose.yml", path, [0, 1])
            self.assertEqual(network.snapshot([0]), {})
            tc.assert_not_called()

    def test_invalid_profiles(self):
        for values in [
            (0, 0, 0, 0),
            (1, 0, 1, 0),
            (1, 1, -1, 0),
            (1, 0, 0, 101),
            (float("nan"), 0, 0, 0),
        ]:
            with self.assertRaises(ValueError):
                Profile(*values)

    def test_wrong_or_missing_queue_aborts(self):
        network = self.network("v2i")
        queue = {"root": True, "kind": "netem", "options": {"rate": {"rate": 12500000}}}
        for output in ("[]", json.dumps([queue])):
            with (
                patch.object(network, "_tc", return_value=output),
                self.assertRaises(RuntimeError),
            ):
                network.snapshot([0])

    def test_counter_deltas_per_service(self):
        network = self.network("v2i")
        with TemporaryDirectory() as directory, patch.object(network, "_configure"):
            path = Path(directory)
            (path / "run.json").write_text('{"metric_definitions": {}}')
            network.setup("compose.yml", path, [0, 1])
        before = {"rsu-service": dict(bytes=100, packets=5, drops=1)}
        after = {"rsu-service": dict(bytes=200, packets=9, drops=3)}
        details = dict(
            byte_counts_complete=True, protocol_time=2, upload_bytes=50, download_bytes=50
        )
        with patch.object(network, "snapshot", return_value=after):
            network.finish(details, before, [])
        self.assertEqual(details["network_dropped_packets"], 2)
        self.assertEqual(details["network_tx_bytes"], 100)
        self.assertEqual(details["network_tx_packets"], 4)
        self.assertEqual(details["effective_throughput_mbps"], 0.0004)
