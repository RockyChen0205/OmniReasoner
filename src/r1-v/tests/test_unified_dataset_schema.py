"""
Purpose: Verify the key schema/protocol contracts of unified dataset v1.

Main logic:
- Verify problem_type alias normalization
- Verify meta exclusion and required field validation
- Verify that labels.anomaly is flattened into trainer-compatible keys

Input:
- None (construct in-memory samples for unit testing)

Output:
- unittest assertion results
"""

from __future__ import annotations

import unittest

from open_r1.dataset_protocol import normalize_and_flatten, normalize_problem_type


class TestUnifiedDatasetSchema(unittest.TestCase):
    def test_problem_type_alias_normalization(self) -> None:
        self.assertEqual(normalize_problem_type("multiple choice"), "multiple_choice")
        self.assertEqual(normalize_problem_type("mcq"), "multiple_choice")
        self.assertEqual(normalize_problem_type("anomaly"), "anomaly_detection")
        self.assertEqual(normalize_problem_type("free-form"), "open_ended")

    def test_validate_rejects_meta(self) -> None:
        bad = {
            "schema_version": "v1",
            "path": "/tmp/a.mp4",
            "duration": 12.0,
            "problem": "Q",
            "problem_type": "multiple_choice",
            "solution": "<answer>A</answer>",
            "data_type": "composition",
            "labels": {
                "correct_answer": "A",
                "anomaly": None,
                "gt_intervals": [[1.0, 2.0]],
                "tgt": None,
            },
            "zoomin_intervals": [],
            "meta": {"x": 1},
        }
        with self.assertRaises(ValueError):
            normalize_and_flatten(bad)

    def test_flatten_anomaly_for_trainer(self) -> None:
        sample = {
            "schema_version": "v1",
            "path": "/tmp/a.mp4",
            "duration": 20.0,
            "problem": "Find anomaly",
            "problem_type": "anomaly detection",
            "solution": "<answer>type=audio_only; interval=[2.0, 6.0]</answer>",
            "data_type": "anomaly",
            "labels": {
                "correct_answer": None,
                "anomaly": {"type": "audio_only", "start": 2.0, "end": 6.0},
                "gt_intervals": [[2.0, 6.0]],
                "tgt": None,
            },
            "zoomin_intervals": [],
        }

        out = normalize_and_flatten(sample)
        self.assertEqual(out["problem_type"], "anomaly_detection")
        self.assertEqual(out["anomaly_type"], "audio_only")
        self.assertEqual(out["anomaly_start_time"], 2.0)
        self.assertEqual(out["anomaly_end_time"], 6.0)
        self.assertEqual(out["gt_intervals"], [[2.0, 6.0]])
        self.assertIsNone(out["tgt"])


if __name__ == "__main__":
    unittest.main()
