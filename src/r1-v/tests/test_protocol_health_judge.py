"""
Purpose: Verify that the GRPO protocol health judge only processes trajectories whose format reward has passed.

Main logic:
- Do not call LLM judge when format reward has already failed
- Call LLM judge to detect output collapse when format reward has passed
- Major/fatal judge results trigger reward gating

Input:
- None (construct completion text and mock judge)

Output:
- unittest assertion results
"""

from __future__ import annotations

import unittest

from open_r1.trainer.protocol_health_judge import (
    ProtocolHealthResult,
    assess_protocol_health,
)


class MockProtocolJudge:
    def __init__(self, result: ProtocolHealthResult):
        self.result = result
        self.calls = []

    def judge(self, stage1_text: str, stage2_text=None, expect_stage2: bool = False):
        self.calls.append(
            {
                "stage1_text": stage1_text,
                "stage2_text": stage2_text,
                "expect_stage2": expect_stage2,
            }
        )
        self.result.judge_called = True
        self.result.source = "llm"
        return self.result


class TestProtocolHealthJudge(unittest.TestCase):
    def test_format_failed_stage1_skips_llm_judge(self) -> None:
        judge = MockProtocolJudge(
            ProtocolHealthResult(
                healthy=False,
                severity="fatal",
                collapse_type="other_format_valid_collapse",
            )
        )

        result = assess_protocol_health(
            stage1_text="<think>unfinished",
            expect_stage2=False,
            stage1_format_valid=False,
            llm_judge=judge,
        )

        self.assertEqual(judge.calls, [])
        self.assertTrue(result.skipped_by_format_reward)
        self.assertFalse(result.should_zero_rewards())

    def test_format_failed_stage2_skips_llm_judge(self) -> None:
        judge = MockProtocolJudge(
            ProtocolHealthResult(
                healthy=False,
                severity="fatal",
                collapse_type="other_format_valid_collapse",
            )
        )

        result = assess_protocol_health(
            stage1_text="<think>Need inspect.</think><interval>[0,60]</interval>",
            stage2_text="<think>answer missing</think>",
            expect_stage2=True,
            stage1_format_valid=True,
            stage2_format_valid=False,
            llm_judge=judge,
        )

        self.assertEqual(judge.calls, [])
        self.assertTrue(result.skipped_by_format_reward)
        self.assertFalse(result.should_zero_rewards())

    def test_format_valid_letter_spaced_goes_to_llm_judge(self) -> None:
        judge = MockProtocolJudge(
            ProtocolHealthResult(
                healthy=False,
                severity="fatal",
                collapse_type="letter_spaced",
                failure_modes=["letter_spaced"],
                stage1_issue=True,
                reason="letter spaced text",
            )
        )

        result = assess_protocol_health(
            stage1_text=(
                "<think>T h e m u s i c c o n t r i b u t e s.</think>"
                "<interval>[180.0, 360.0]</interval>"
            ),
            expect_stage2=False,
            stage1_format_valid=True,
            llm_judge=judge,
        )

        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(result.source, "llm")
        self.assertEqual(result.severity, "fatal")
        self.assertIn("letter_spaced", result.failure_modes)
        self.assertTrue(result.should_zero_rewards())

    def test_format_valid_template_zoom_shortcut_goes_to_llm_judge(self) -> None:
        judge = MockProtocolJudge(
            ProtocolHealthResult(
                healthy=False,
                severity="major",
                collapse_type="template_zoom_shortcut",
                failure_modes=["template_zoom_shortcut"],
                stage1_issue=True,
                reason="generic zoom shortcut",
            )
        )

        result = assess_protocol_health(
            stage1_text="<think>I need zoom in to inspect.</think><interval>[0.0, 60.0]</interval>",
            expect_stage2=False,
            stage1_format_valid=True,
            llm_judge=judge,
        )

        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(result.severity, "major")
        self.assertTrue(result.should_zero_rewards())

    def test_format_valid_healthy_llm_result_does_not_gate(self) -> None:
        judge = MockProtocolJudge(
            ProtocolHealthResult(
                healthy=True,
                severity="none",
                collapse_type="none",
            )
        )

        result = assess_protocol_health(
            stage1_text=(
                "<think>The scene changes in the middle, so the relevant evidence is there.</think>"
                "<interval>[120.0, 180.0]</interval>"
            ),
            stage2_text="<think>The zoomed clip shows upbeat music.</think><answer>A</answer>",
            expect_stage2=True,
            stage1_format_valid=True,
            stage2_format_valid=True,
            llm_judge=judge,
        )

        self.assertEqual(len(judge.calls), 1)
        self.assertFalse(result.should_zero_rewards())


if __name__ == "__main__":
    unittest.main()
