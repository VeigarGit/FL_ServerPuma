"""Regressões da troca V2V com LHDQ, sem Docker e sem GPU."""

import pickle
import struct
import unittest

import numpy as np
import torch

from utils.network_utils import make_v2v_message, prepare_v2v_frame, validate_v2v_message
from utils.v2v_delta import (
    DeltaReference,
    decode_model_message,
    decode_ota_delta,
    model_delta,
    prepare_model_frame,
    select_base_encounter,
    state_sha256,
)
from v2v_fl.experiment_report import compare_v2v_runs, compression_summary
from v2v_fl.over_the_air.ota_aggregation import ota_aggregate


def unpack(frame):
    size = struct.unpack("!I", frame[:4])[0]
    if size != len(frame) - 4:
        raise ValueError("Tamanho inválido.")
    return validate_v2v_message(pickle.loads(frame[4:]))


class V2VDeltaTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.base = {"layer": torch.linspace(-1, 1, 4096)}
        self.reference = DeltaReference.capture(0, self.base)
        self.current = {"layer": self.base["layer"] + 0.01 * self.base["layer"].sin()}
        self.fields = {"run_id": "test", "encounter_id": 1, "client_id": 0}

    def prepare(self, kind, state=None, reference=None, enabled=True, **fields):
        return prepare_model_frame(
            kind, self.current if state is None else state,
            self.reference if reference is None else reference,
            enabled=enabled, timings={}, **{**self.fields, **fields},
        )

    def test_initial_reference_and_group_changes(self):
        self.assertEqual(select_base_encounter([0, 1, 2], {}), 0)
        self.assertEqual(select_base_encounter([0, 1, 2], {0: 4, 1: 4, 2: 4}), 4)
        self.assertEqual(select_base_encounter([0, 1, 3], {0: 4, 1: 4}), 0)
        self.assertEqual(select_base_encounter([0, 1], {0: 4, 1: 7}), 0)
        self.base["layer"].zero_()
        self.assertEqual(state_sha256(self.reference.state), self.reference.sha256)

    def test_upload_decodes_before_weighted_ota_and_result_matches_every_receiver(self):
        frame, _, info = self.prepare("UPLOAD", train_samples=20)
        upload = unpack(frame)
        self.assertEqual(upload["version"], 3)
        self.assertLess(len(frame), info["raw_bytes"])
        self.assertEqual(upload["train_samples"], 20)
        received = decode_ota_delta(upload, self.reference, {})
        local = model_delta(self.base, self.reference)
        np.random.seed(36)
        result = ota_aggregate(
            {0: received, 1: local}, {0: (10.0, 10.0), 1: (20.0, 20.0)},
            {"x": 20.0, "y": 20.0, "n_antennas": 8},
            train_samples={0: 20, 1: 10}, local_client_id=1,
        )
        result = {key: self.base[key] + delta for key, delta in result.items()}
        result_frame, applied, result_info = self.prepare("RESULT", state=result)
        self.assertEqual(result_info["encoding"], "lhdq")
        self.assertLess(len(result_frame), result_info["raw_bytes"])
        for _ in range(2):
            peer = decode_model_message(unpack(result_frame), self.reference, {})
            self.assertEqual(state_sha256(peer), state_sha256(applied))
        next_ref = DeltaReference.capture(1, applied)
        second_frame, second_state, info = self.prepare(
            "RESULT", state=applied, reference=next_ref, encounter_id=2
        )
        self.assertEqual(info["base_encounter_id"], 1)
        self.assertEqual(
            state_sha256(decode_model_message(unpack(second_frame), next_ref, {})),
            state_sha256(second_state),
        )

    def test_full_frame_compatibility_and_fallbacks(self):
        frame, _, info = self.prepare("RESULT", enabled=False)
        self.assertEqual(frame, prepare_v2v_frame("RESULT", weights=self.current, **self.fields))
        self.assertEqual(info["fallback_reason"], "disabled")
        frame, _, info = prepare_model_frame(
            "RESULT", self.current, None, enabled=True, timings={}, **self.fields
        )
        self.assertEqual(info["fallback_reason"], "missing_reference")
        self.assertEqual(unpack(frame)["version"], 1)
        tiny = {"layer": torch.ones(2, dtype=torch.int64)}
        frame, _, info = self.prepare("RESULT", tiny, DeltaReference.capture(0, tiny))
        self.assertEqual(info["fallback_reason"], "no_savings")
        self.assertEqual(unpack(frame)["version"], 1)

    def test_integer_and_constant_deltas_are_preserved(self):
        base = {**self.base, "counter": torch.tensor(2), "offset": torch.zeros(100)}
        state = {**self.current, "counter": torch.tensor(5), "offset": torch.ones(100)}
        ref = DeltaReference.capture(0, base)
        frame, applied, info = self.prepare("RESULT", state, ref)
        self.assertEqual(info["encoding"], "lhdq")
        self.assertTrue(torch.equal(applied["counter"], state["counter"]))
        self.assertTrue(torch.equal(applied["offset"], state["offset"]))
        self.assertTrue(torch.equal(decode_model_message(unpack(frame), ref, {})["offset"],
                                    state["offset"]))

    def test_invalid_reference_and_truncated_stream(self):
        frame, _, _ = self.prepare("UPLOAD", train_samples=20)
        message = unpack(frame)
        wrong = DeltaReference.capture(0, self.current)
        with self.assertRaisesRegex(ValueError, "Referência"):
            decode_ota_delta(message, wrong, {})
        frame, _, _ = self.prepare("RESULT")
        message = unpack(frame)
        with self.assertRaisesRegex(ValueError, "Referência"):
            decode_model_message(message, wrong, {})
        entry = message["delta"]["keys"]["layer"]
        entry["packed"] = entry["packed"][:-1]
        with self.assertRaisesRegex(ValueError, "Metadados"):
            validate_v2v_message(message)

        # Comprimento em bytes válido, mas os símbolos consomem menos bits.
        message = unpack(frame)
        entry = message["delta"]["keys"]["layer"]
        entry["packed"] = b"\xff" * len(entry["packed"])
        with self.assertRaisesRegex(ValueError, "símbolos Huffman"):
            decode_model_message(validate_v2v_message(message), self.reference, {})
        with self.assertRaises(ValueError):
            make_v2v_message("RESULT", weights=self.current, base_encounter_id=0, **self.fields)

    def test_report_counts_each_result_recipient_and_checks_encounter_identity(self):
        records = [{
            "sent_download_bytes": 20,
            "result_compression": {
                "encoding": "lhdq", "raw_bytes": 100, "frame_bytes": 10,
                "fallback_reason": None,
            },
        }]
        summary = compression_summary(records, "result")
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["raw_equivalent_bytes"], 200)
        self.assertEqual(summary["actual_bytes"], 20)
        self.assertEqual(summary["saving_percent"], 90)
        baseline = {
            "mode": "v2v", "run_id": "raw", "delta_coding": False,
            "comparison_parameters": {"seed": 36}, "dataset_sha256": {"config": "same"},
            "encounter_count": 1, "expected_encounters": 1,
            "timeline": [{"encounter_id": 1, "sim_time": 10.0, "clients": [0, 1]}],
            "upload_bytes": 100, "download_bytes": 200, "protocol_time_total": 1.0,
            "accuracy_after_weighted_participations": 80.0,
        }
        delta = {
            **baseline, "run_id": "delta", "delta_coding": True,
            "upload_bytes": 10, "download_bytes": 20,
            "accuracy_after_weighted_participations": 79.0,
        }
        (comparison,) = compare_v2v_runs([baseline, delta])
        self.assertTrue(comparison["matched_encounters"])
        self.assertEqual(comparison["total_bytes_saving_percent"], 90)
        self.assertEqual(comparison["accuracy_difference_pp"], -1)
        delta["timeline"] = [{"encounter_id": 1, "sim_time": 10.0, "clients": [0, 2]}]
        (comparison,) = compare_v2v_runs([baseline, delta])
        self.assertFalse(comparison["matched_encounters"])
        self.assertNotIn("total_bytes_saving_percent", comparison)


if __name__ == "__main__":
    unittest.main()
