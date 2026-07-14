#!/usr/bin/env python3
"""
Purpose: Verify the metadata reading, join, and output contract of the text-only QA to MCQ converter.

Main logic:
- Build minimal FineVideo metadata and composition rows
- Check join keys, scene-only prompts, and legacy MCQ schema

Input:
- No command-line arguments

Output:
- unittest assertion results
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("qa_to_mcq_text_converter_async.py")
SPEC = importlib.util.spec_from_file_location("qa_to_mcq_text_converter_async", MODULE_PATH)
text_converter = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = text_converter
SPEC.loader.exec_module(text_converter)


class TestTextMCQConverter(unittest.TestCase):
    def _write_json(self, payload: object) -> str:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False)
        with tmp:
            json.dump(payload, tmp)
        return tmp.name

    def _metadata_record(self) -> dict:
        return {
            "_video_filename": "abc123.mp4",
            "original_video_filename": "fallback456.mp4",
            "original_json_filename": "json789.json",
            "content_metadata": {
                "title": "Crane assembly overview",
                "description": "Workers assemble a crane at an outdoor site.",
                "duration": 120.0,
                "qAndA": [
                    {
                        "question": "Which tool is used first?",
                        "answer": "A red lifting strap.",
                    }
                ],
                "scenes": [
                    {
                        "title": "Preparing the lifting area",
                        "activities": [
                            {
                                "description": "A worker lays a red lifting strap beside a crane base.",
                                "timestamp": {
                                    "start_timestamp": "00:00:10.000",
                                    "end_timestamp": "00:00:20.000",
                                },
                            }
                        ],
                        "narrativeProgression": [
                            {
                                "description": "The team prepares equipment before the crane lift.",
                                "timestamp": "00:00:12.000",
                            }
                        ],
                        "cast": ["worker"],
                        "props": [{"name": "red lifting strap"}],
                        "thematicElements": ["construction safety"],
                        "mood": {"description": "focused"},
                    }
                ],
            },
        }

    def test_iter_json_records_supports_list_and_single_record(self):
        list_path = self._write_json([self._metadata_record()])
        single_path = self._write_json(self._metadata_record())

        self.assertEqual(len(list(text_converter.iter_json_records(list_path))), 1)
        self.assertEqual(len(list(text_converter.iter_json_records(single_path))), 1)

    def test_metadata_index_matches_all_supported_filename_keys(self):
        metadata_path = self._write_json([self._metadata_record()])

        index = text_converter.build_metadata_index(
            metadata_path,
            {"abc123", "fallback456", "json789", "missing"},
        )

        self.assertIn("abc123", index)
        self.assertIn("fallback456", index)
        self.assertIn("json789", index)
        self.assertNotIn("missing", index)

    def test_scene_payload_excludes_neighboring_qa_by_default(self):
        record = self._metadata_record()
        evidence = text_converter.build_scene_evidence(record)
        prompt = text_converter.build_user_prompt(
            task=text_converter.TextConversionTask(
                task_key="sample_0",
                sample_id="sample",
                question_idx=0,
                question="Which tool is used first?",
                answer="A red lifting strap.",
                segment_start_time=0.0,
                segment_end_time=120.0,
                video_id="abc123",
                source_record=record,
            ),
            scene_evidence=evidence,
        )

        self.assertIn("Preparing the lifting area", prompt)
        self.assertIn("red lifting strap", prompt)
        self.assertNotIn("qAndA", prompt)
        self.assertNotIn("Which tool is used first?", evidence)

    def test_output_schema_is_legacy_mcq_compatible(self):
        task = text_converter.TextConversionTask(
            task_key="composition:1_0_0",
            sample_id="composition:1_0",
            question_idx=0,
            question="What appears near the crane base?",
            answer="A red lifting strap.",
            segment_start_time=10.0,
            segment_end_time=20.0,
            video_id="abc123",
            source_record=self._metadata_record(),
            merged_video_path="long_video_1.mp4",
            merged_video_full_path="/tmp/long_video_1.mp4",
            total_duration=120.0,
        )
        mcq = text_converter.MCQQuestion(
            original_question=task.question,
            original_answer=task.answer,
            mcq_question="What appears near the crane base?",
            option_a="A blue safety cone",
            option_b="A red lifting strap",
            option_c="A yellow tool case",
            option_d="A black cable reel",
            correct_answer="B",
            explanation="The scene description identifies the red lifting strap.",
        )

        output = text_converter.build_output_dataset(
            tasks=[task],
            results={task.task_key: mcq},
        )

        self.assertEqual(output[0]["id"], "composition:1_0")
        self.assertEqual(output[0]["merged_video_full_path"], "/tmp/long_video_1.mp4")
        self.assertEqual(output[0]["total_duration"], 120.0)
        self.assertEqual(output[0]["mcq_questions"][0]["correct_answer"], "B")
        self.assertEqual(output[0]["mcq_questions"][0]["segment_start_time"], 10.0)


if __name__ == "__main__":
    unittest.main()
