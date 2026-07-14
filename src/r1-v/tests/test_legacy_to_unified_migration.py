"""
Purpose: Verify the minimal closed loop of the legacy multi-task to unified v1 migration script.

Main logic:
- Construct minimal anomaly/composition legacy input
- Execute migration script functions and generate unified JSONL
- Validate problem type convergence, label simplification, meta exclusion, and key field completeness

Input:
- Legacy JSON files in a temporary directory

Output:
- unittest assertion results
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from open_r1.tools.migrate_legacy_multitask_to_unified import (
    migrate_legacy_multitask_to_unified,
)


class TestLegacyToUnifiedMigration(unittest.TestCase):
    def test_migrate_legacy_multitask_to_unified(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            anomaly_path = os.path.join(tmpdir, "anomaly_metadata.json")
            composition_path = os.path.join(tmpdir, "composition_mcq.json")
            output_path = os.path.join(tmpdir, "unified.jsonl")

            anomaly_payload = {
                "samples": [
                    {
                        "sample_id": 1,
                        "anomaly_type": "audio_only",
                        "anomaly_start_time": 3.0,
                        "anomaly_end_time": 8.0,
                        "duration": 20.0,
                        "output_video": "sample_000001_audio_only.mp4",
                    }
                ]
            }
            composition_payload = [
                {
                    "id": 9,
                    "merged_video_path": "long_video_0009.mp4",
                    "total_duration": 60.0,
                    "mcq_questions": [
                        {
                            "mcq_question": "What color is the car?",
                            "option_a": "red",
                            "option_b": "blue",
                            "option_c": "green",
                            "option_d": "black",
                            "correct_answer": "B",
                            "segment_start_time": 10.0,
                            "segment_end_time": 20.0,
                        }
                    ],
                }
            ]

            with open(anomaly_path, "w", encoding="utf-8") as f:
                json.dump(anomaly_payload, f)
            with open(composition_path, "w", encoding="utf-8") as f:
                json.dump(composition_payload, f)

            count = migrate_legacy_multitask_to_unified(
                anomaly_dataset_path=anomaly_path,
                composition_dataset_path=composition_path,
                output_path=output_path,
            )
            self.assertEqual(count, 2)

            with open(output_path, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]

            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["schema_version"], "v1")
                self.assertNotIn("meta", row)
                self.assertIn(
                    row["problem_type"],
                    {"multiple_choice", "open_ended", "anomaly_detection"},
                )
                self.assertEqual(
                    set(row["labels"].keys()),
                    {"correct_answer", "anomaly", "gt_intervals", "tgt"},
                )


if __name__ == "__main__":
    unittest.main()
