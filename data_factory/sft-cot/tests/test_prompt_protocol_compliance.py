"""
Purpose: Regression tests for the prompt-protocol compliance checker used by
audit/07_audit_prompt_protocol.py.

Main logic:
- Verify detect_reasons() returns the expected conflict categories for the
  documented violation patterns (both tags, missing think, non-numeric
  interval, free-form text outside tags, stage2 emitting interval).
- Verify compute_stats() aggregates sample-level and turn-level conflict
  rates correctly on a synthetic 3-turn / 5-turn dataset.

Input:
- None (uses built-in minimal samples)

Output:
- unittest assertion results; run via
    python -m unittest data_factory/sft-cot/tests/test_prompt_protocol_compliance.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "07_audit"
    / "07_audit_prompt_protocol.py"
)
SPEC = importlib.util.spec_from_file_location(
    "audit_prompt_protocol_conflicts", SCRIPT_PATH
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Failed to load module: {SCRIPT_PATH}")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _text_part(text: str) -> dict:
    return {"type": "text", "text": text}


class TestDetectReasons(unittest.TestCase):
    def test_clean_answer_only(self) -> None:
        text = "<think>reasoning</think><answer>A</answer>"
        self.assertEqual(MODULE.detect_reasons(text, turn_index=1), set())

    def test_clean_interval_only(self) -> None:
        text = "<think>zoom please</think><interval>[1.5, 3.0]</interval>"
        self.assertEqual(MODULE.detect_reasons(text, turn_index=1), set())

    def test_both_interval_and_answer(self) -> None:
        text = "<think>x</think><interval>[1,2]</interval><answer>A</answer>"
        self.assertIn("both_interval_and_answer", MODULE.detect_reasons(text, 1))

    def test_neither_interval_nor_answer(self) -> None:
        text = "<think>x</think>just free text with no tags"
        self.assertIn("neither_interval_nor_answer", MODULE.detect_reasons(text, 1))

    def test_missing_think_tag(self) -> None:
        text = "<answer>A</answer>"
        self.assertIn("missing_think_tag", MODULE.detect_reasons(text, 1))

    def test_interval_not_numeric_pair(self) -> None:
        text = "<think>x</think><interval>[start, end]</interval>"
        self.assertIn("interval_not_numeric_pair", MODULE.detect_reasons(text, 1))

    def test_stage2_contains_interval(self) -> None:
        text = "<think>x</think><interval>[1,2]</interval>"
        # turn 1 is fine; turn 2 (stage2) is a violation
        self.assertEqual(MODULE.detect_reasons(text, turn_index=1), set())
        self.assertIn("stage2_contains_interval", MODULE.detect_reasons(text, turn_index=2))


class TestComputeStats(unittest.TestCase):
    def _write_jsonl(self, records: list[dict]) -> Path:
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", encoding="utf-8", delete=False
        )
        for rec in records:
            tmp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.flush()
        tmp.close()
        return Path(tmp.name)

    def test_mixed_samples(self) -> None:
        records = [
            {
                "id": "clean_3turn",
                "messages": [
                    {"role": "system", "content": [_text_part("sys")]},
                    {"role": "user", "content": [_text_part("Q")]},
                    {
                        "role": "assistant",
                        "content": [_text_part("<think>r</think><answer>A</answer>")],
                    },
                ],
            },
            {
                "id": "dirty_5turn_stage2_interval",
                "messages": [
                    {"role": "system", "content": [_text_part("sys")]},
                    {"role": "user", "content": [_text_part("Q")]},
                    {
                        "role": "assistant",
                        "content": [_text_part("<think>r</think><interval>[1,2]</interval>")],
                    },
                    {"role": "user", "content": [_text_part("Zoom clip")]},
                    {
                        "role": "assistant",
                        "content": [_text_part("<think>r</think><interval>[3,4]</interval>")],
                    },
                ],
            },
        ]
        path = self._write_jsonl(records)
        try:
            stats = MODULE.compute_stats(path)
        finally:
            path.unlink(missing_ok=True)

        self.assertEqual(stats["sample_total"], 2)
        self.assertEqual(stats["sample_conflict"], 1)
        # clean sample contributes 1 clean turn; dirty contributes 2 conflict turns
        self.assertEqual(stats["assistant_turns"], 3)
        self.assertEqual(stats["assistant_turn_conflicts"], 1)
        self.assertGreater(stats["sample_conflict_rate"], 0.0)
        self.assertGreater(stats["reason_counts"]["stage2_contains_interval"], 0)


if __name__ == "__main__":
    unittest.main()
