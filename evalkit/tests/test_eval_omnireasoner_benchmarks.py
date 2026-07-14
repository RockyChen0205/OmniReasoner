"""
Purpose: Verify the no-model contract of the OmniReasoner benchmark custom evaluation script.

Main logic:
- Construct minimal OmniVideoBench and Daily-Omni JSON
- Validate field flattening, video path resolution, answer extraction, and bucket reports
- Use fake inferencer to verify incremental predictions/checkpoint/report persistence

Input:
- Temporary benchmark JSON and fake inferencer output

Output:
- pytest/unittest assertion results
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evalkit.eval_omnireasoner_benchmarks import (
    BenchmarkItem,
    BENCHMARK_DEFAULTS,
    evaluate_items,
    extract_choice_letter,
    flatten_dailyomni,
    flatten_lvomnibench,
    flatten_omnivideobench,
    merge_shard_outputs,
    parse_args,
)
from omnireasoner_infer import TwoStageResult


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class FakeInferencer:
    def __init__(self, output: str = "<think>x</think><answer>B</answer>") -> None:
        self.output = output
        self.calls = []

    def generate_result(self, video_path: str, prompt: str, generation_kwargs=None):
        self.calls.append(
            {
                "video_path": video_path,
                "prompt": prompt,
                "generation_kwargs": generation_kwargs or {},
            }
        )
        return TwoStageResult(
            final_output=self.output,
            stage1_output=self.output,
            requested_zoom=False,
            metadata={"fake": True},
        )


class TestEvalOmniReasonerBenchmarks(unittest.TestCase):
    def test_flatten_omnivideobench_video_level_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = root / "data.json"
            video_dir = root / "videos"
            (video_dir / "video_1.mp4").parent.mkdir(parents=True, exist_ok=True)
            (video_dir / "video_1.mp4").write_bytes(b"fake")
            _write_json(
                input_file,
                [
                    {
                        "video": "video_1",
                        "video_type": "Vlog",
                        "duration": "03:28",
                        "questions": [
                            {
                                "question": "q?",
                                "options": ["A.no", "B.yes"],
                                "correct_option": "B",
                                "question_type": "causal reasoning",
                                "audio_type": "Speech",
                                "answer": "yes",
                            }
                        ],
                    }
                ],
            )

            items = flatten_omnivideobench(input_file, video_dir)

            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].sample_id, "omnivideobench:video_1:q0")
            self.assertEqual(items[0].correct_answer, "B")
            self.assertEqual(items[0].metadata["question_type"], "causal reasoning")
            self.assertEqual(items[0].video_path, str(video_dir / "video_1.mp4"))

    def test_flatten_omnivideobench_parquet_flat_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = root / "data.parquet"
            video_dir = root / "videos"
            (video_dir / "video_2.mp4").parent.mkdir(parents=True, exist_ok=True)
            (video_dir / "video_2.mp4").write_bytes(b"fake")
            fake_rows = [
                {
                    "video": "video_2",
                    "video_type": "Movie",
                    "duration": "00:30",
                    "question": "q?",
                    "options": ["A.no", "B.yes"],
                    "correct_option": "B",
                    "question_type": "reference reasoning",
                    "audio_type": "Sound",
                }
            ]

            with mock.patch(
                "evalkit.eval_omnireasoner_benchmarks._read_parquet_records",
                return_value=fake_rows,
            ):
                items = flatten_omnivideobench(input_file, video_dir)

            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].sample_id, "omnivideobench:video_2:q0")
            self.assertEqual(items[0].question, "q?")
            self.assertEqual(items[0].correct_answer, "B")
            self.assertEqual(items[0].metadata["audio_type"], "Sound")
            self.assertEqual(items[0].video_path, str(video_dir / "video_2.mp4"))

    def test_flatten_dailyomni_flat_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = root / "qa.json"
            video_dir = root / "Videos"
            video_path = video_dir / "abc" / "abc_video.mp4"
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video_path.write_bytes(b"fake")
            _write_json(
                input_file,
                [
                    {
                        "Question": "q?",
                        "Choice": ["A. no", "B. yes"],
                        "Answer": "B",
                        "video_id": "abc",
                        "Type": "Event Sequence",
                        "video_category": "Howto",
                        "video_duration": "30s",
                    }
                ],
            )

            items = flatten_dailyomni(input_file, video_dir)

            self.assertEqual(items[0].sample_id, "dailyomni:abc:q0")
            self.assertEqual(items[0].correct_answer, "B")
            self.assertEqual(items[0].metadata["video_duration"], "30s")
            self.assertEqual(items[0].video_path, str(video_path))

    def test_flatten_lvomnibench_official_flat_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = root / "data.json"
            video_dir = root / "videos"
            video_path = video_dir / "video_0.mp4"
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video_path.write_bytes(b"fake")
            _write_json(
                input_file,
                [
                    {
                        "video_id": "video_0",
                        "question": "What sound happens after the person enters?",
                        "options": ["A. music", "B. speech", "C. silence", "D. rain"],
                        "correct_option": "B",
                        "question_type": "Inference",
                        "audio_type": "Speech",
                        "difficulty": "High",
                        "video_category": "Vlog",
                    }
                ],
            )

            items = flatten_lvomnibench(input_file, video_dir)

            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].sample_id, "lvomnibench:video_0:q0")
            self.assertEqual(items[0].correct_answer, "B")
            self.assertEqual(items[0].metadata["difficulty"], "High")
            self.assertEqual(items[0].metadata["video_category"], "Vlog")
            self.assertEqual(items[0].video_path, str(video_path))

    def test_lvomnibench_is_registered_cli_benchmark(self) -> None:
        self.assertIn("lvomnibench", BENCHMARK_DEFAULTS)
        with mock.patch(
            "sys.argv",
            [
                "eval_omnireasoner_benchmarks.py",
                "--benchmark",
                "lvomnibench",
                "--model_path",
                "dummy",
                "--output_dir",
                "out",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.benchmark, "lvomnibench")

    def test_extract_choice_letter_prefers_answer_tag(self) -> None:
        output = "<think>I mention A as a distractor.</think><answer>B</answer>"

        self.assertEqual(extract_choice_letter(output, ["A. no", "B. yes"]), "B")

    def test_extract_choice_letter_rejects_think_only_output(self) -> None:
        output = "<think>A person walks through the scene but gives no final answer.</think>"

        self.assertEqual(extract_choice_letter(output, ["A. no", "B. yes"]), "")

    def test_extract_choice_letter_accepts_explicit_answer_without_tag(self) -> None:
        output = "The correct answer is B."

        self.assertEqual(extract_choice_letter(output, ["A. no", "B. yes"]), "B")

    def test_evaluate_items_writes_predictions_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "v.mp4"
            video_path.write_bytes(b"fake")
            item = BenchmarkItem(
                sample_id="dailyomni:v:q0",
                benchmark="dailyomni",
                item_index=0,
                video_key="v",
                video_path=str(video_path),
                question="q?",
                options=["A. no", "B. yes"],
                correct_answer="B",
                metadata={"question_type": "Event Sequence", "video_duration": "30s"},
            )
            output_path = root / "predictions.jsonl"
            report_path = root / "report.json"
            checkpoint_path = root / "checkpoint.json"

            report = evaluate_items(
                items=[item],
                inferencer=FakeInferencer(),
                output_path=output_path,
                report_path=report_path,
                checkpoint_path=checkpoint_path,
                overwrite=True,
            )

            rows = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(report["total"], 1)
            self.assertEqual(report["correct"], 1)
            self.assertEqual(report["valid_accuracy"], 1.0)
            self.assertEqual(rows[0]["pred_answer"], "B")
            self.assertEqual(rows[0]["stage1_output"], "<think>x</think><answer>B</answer>")
            self.assertTrue(report_path.exists())
            self.assertTrue(checkpoint_path.exists())

    def test_merge_shard_outputs_writes_top_level_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_1 = root / "shard_1"
            shard_0 = root / "shard_0"
            shard_1.mkdir()
            shard_0.mkdir()
            (shard_1 / "predictions.jsonl").write_text(
                json.dumps({"item_index": 1, "correct": False, "has_answer": True})
                + "\n",
                encoding="utf-8",
            )
            (shard_0 / "predictions.jsonl").write_text(
                json.dumps({"item_index": 0, "correct": True, "has_answer": True})
                + "\n",
                encoding="utf-8",
            )

            report = merge_shard_outputs(root)

            merged = [
                json.loads(line)
                for line in (root / "predictions.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([row["item_index"] for row in merged], [0, 1])
            self.assertEqual(report["shard_count"], 2)
            self.assertEqual(report["total"], 2)
            self.assertEqual(report["correct"], 1)
            self.assertTrue((root / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
