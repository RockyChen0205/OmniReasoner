"""
Purpose: Regression tests for prompt-protocol-v2 rewriting applied by
export/09_export_sft_v1.py (the SFT v1 merge step).

Main logic:
- Verify that the system text is replaced with the protocol fixed text
- Verify that the stage1 user text is injected with a one-round action instruction
- Verify that the stage2 user text is injected with the final answer instruction
- Verify that repeated rewrites remain idempotent

Input:
- None (uses built-in minimal samples)

Output:
- unittest assertion results; run via
    python -m unittest data_factory/sft-cot/tests/test_prompt_protocol_v2.py
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "09_export"
    / "09_export_sft_v1.py"
)
SPEC = importlib.util.spec_from_file_location(
    "build_sft_v1_dataset", SCRIPT_PATH
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Failed to load module: {SCRIPT_PATH}")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _text_part(text: str) -> dict:
    return {"type": "text", "text": text}


class TestBuildSftV1PromptProtocol(unittest.TestCase):
    def test_rewrite_three_turn_sample(self) -> None:
        sample = {
            "id": "x",
            "dataset_type": "cgbench",
            "problem_type": "multiple_choice",
            "video_path": "v.mp4",
            "messages": [
                {"role": "system", "content": [_text_part("old")]},
                {"role": "user", "content": [_text_part("What is shown?")]},
                {
                    "role": "assistant",
                    "content": [_text_part("<think>...</think><answer>A</answer>")],
                },
            ],
        }

        out = MODULE.apply_prompt_protocol_v2(copy.deepcopy(sample))
        system_text = out["messages"][0]["content"][0]["text"]
        user1_text = out["messages"][1]["content"][0]["text"]

        self.assertEqual(system_text, MODULE.SYSTEM_CORE_PROMPT)
        self.assertEqual(system_text, MODULE.PROMPT_PROTOCOL_CORE)
        self.assertTrue(user1_text.startswith(MODULE.STAGE1_USER_INSTRUCTION))
        self.assertIn("What is shown?", user1_text)
        self.assertIn(MODULE.MCQ_TASK_POST_PROMPT, user1_text)

    def test_rewrite_five_turn_sample(self) -> None:
        sample = {
            "id": "y",
            "dataset_type": "cgbench",
            "problem_type": "multiple_choice",
            "video_path": "v.mp4",
            "messages": [
                {"role": "system", "content": [_text_part("old")]},
                {"role": "user", "content": [_text_part("Q")]},
                {
                    "role": "assistant",
                    "content": [
                        _text_part("<think>...</think><interval>[1,2]</interval>")
                    ],
                },
                {
                    "role": "user",
                    "content": [_text_part("Zoom-in video clip [1.0, 2.0] seconds:")],
                },
                {
                    "role": "assistant",
                    "content": [_text_part("<think>...</think><answer>A</answer>")],
                },
            ],
        }

        out = MODULE.apply_prompt_protocol_v2(copy.deepcopy(sample))
        user2_text = out["messages"][3]["content"][0]["text"]
        self.assertIn(MODULE.STAGE2_USER_INSTRUCTION, user2_text)
        self.assertNotIn(MODULE.MCQ_TASK_POST_PROMPT, user2_text)

    def test_open_ended_no_mcq_post_prompt(self) -> None:
        sample = {
            "id": "oe",
            "dataset_type": "avqa-r1",
            "problem_type": "open_ended",
            "video_path": "v.mp4",
            "messages": [
                {"role": "system", "content": [_text_part("old")]},
                {"role": "user", "content": [_text_part("Explain what happened.")]},
                {
                    "role": "assistant",
                    "content": [_text_part("<think>...</think><answer>...</answer>")],
                },
            ],
        }

        out = MODULE.apply_prompt_protocol_v2(copy.deepcopy(sample))
        user1_text = out["messages"][1]["content"][0]["text"]
        self.assertTrue(user1_text.startswith(MODULE.STAGE1_USER_INSTRUCTION))
        self.assertNotIn(MODULE.MCQ_TASK_POST_PROMPT, user1_text)

    def test_multiple_choice_alias_gets_mcq_post_prompt(self) -> None:
        sample = {
            "id": "mcq_alias",
            "dataset_type": "avqa-r1",
            "problem_type": "multiple choice",
            "video_path": "v.mp4",
            "messages": [
                {"role": "system", "content": [_text_part("old")]},
                {"role": "user", "content": [_text_part("Pick one option.")]},
                {
                    "role": "assistant",
                    "content": [_text_part("<think>...</think><answer>A</answer>")],
                },
            ],
        }

        out = MODULE.apply_prompt_protocol_v2(copy.deepcopy(sample))
        user1_text = out["messages"][1]["content"][0]["text"]
        self.assertIn(MODULE.MCQ_TASK_POST_PROMPT, user1_text)

    def test_rewrite_is_idempotent(self) -> None:
        sample = {
            "id": "z",
            "dataset_type": "cgbench",
            "problem_type": "multiple_choice",
            "video_path": "v.mp4",
            "messages": [
                {"role": "system", "content": [_text_part("old")]},
                {"role": "user", "content": [_text_part("Q")]},
                {
                    "role": "assistant",
                    "content": [
                        _text_part("<think>...</think><interval>[1,2]</interval>")
                    ],
                },
                {
                    "role": "user",
                    "content": [_text_part("Zoom-in video clip [1.0, 2.0] seconds:")],
                },
                {
                    "role": "assistant",
                    "content": [_text_part("<think>...</think><answer>A</answer>")],
                },
            ],
        }

        once = MODULE.apply_prompt_protocol_v2(copy.deepcopy(sample))
        twice = MODULE.apply_prompt_protocol_v2(copy.deepcopy(once))
        self.assertEqual(once, twice)


if __name__ == "__main__":
    unittest.main()
