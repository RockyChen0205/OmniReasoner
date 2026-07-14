"""
Purpose: Verify that open-ended samples compute accuracy reward via LLM judge.

Main logic:
- Use mock judge to cover F/P/I tiered judgment and legacy bool compatibility
- Validate that empty predictions do not invoke the judge
- Validate that reward safely falls back to 0 on judge exceptions

Input:
- None (construct pure function inputs for unit testing)

Output:
- unittest assertion results
"""

from __future__ import annotations

import unittest

from open_r1.trainer.open_ended_judge import (
    compute_judge_result_reward,
    compute_open_ended_accuracy_reward,
)


class MockJudge:
    def __init__(self, result=None, should_raise=False):
        self.result = result if result is not None else {"verdict": "F"}
        self.should_raise = should_raise
        self.calls = []

    def is_equivalent(self, predicted_answer, correct_answer, context=None):
        self.calls.append(
            {
                "predicted_answer": predicted_answer,
                "correct_answer": correct_answer,
                "context": context,
            }
        )
        if self.should_raise:
            raise RuntimeError("judge failed")
        return {"judge_model": "mock", **self.result}


class TestOpenEndedJudgeReward(unittest.TestCase):
    def test_fully_consistent_answer_gets_accuracy_one(self) -> None:
        judge = MockJudge(result={"verdict": "F"})

        reward = compute_open_ended_accuracy_reward(
            predicted_answer="A maid cafe",
            correct_answer="A maid cafe.",
            problem="What type of establishment was it?",
            judge=judge,
        )

        self.assertEqual(reward, 1.0)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(
            judge.calls[0]["context"]["problem"],
            "What type of establishment was it?",
        )

    def test_partially_consistent_answer_gets_half_accuracy(self) -> None:
        judge = MockJudge(result={"verdict": "P"})

        reward = compute_open_ended_accuracy_reward(
            predicted_answer="A cafe",
            correct_answer="A maid cafe.",
            problem="What type of establishment was it?",
            judge=judge,
        )

        self.assertEqual(reward, 0.5)

    def test_inconsistent_answer_gets_accuracy_zero(self) -> None:
        judge = MockJudge(result={"verdict": "I"})

        reward = compute_open_ended_accuracy_reward(
            predicted_answer="A restaurant",
            correct_answer="A maid cafe.",
            problem="What type of establishment was it?",
            judge=judge,
        )

        self.assertEqual(reward, 0.0)

    def test_legacy_answer_equivalent_bool_remains_supported(self) -> None:
        judge = MockJudge(result={"answer_equivalent": True})

        reward = compute_open_ended_accuracy_reward(
            predicted_answer="A maid cafe",
            correct_answer="A maid cafe.",
            problem="What type of establishment was it?",
            judge=judge,
        )

        self.assertEqual(reward, 1.0)

    def test_legacy_answer_equivalent_false_remains_supported(self) -> None:
        judge = MockJudge(result={"answer_equivalent": False})

        reward = compute_open_ended_accuracy_reward(
            predicted_answer="A restaurant",
            correct_answer="A maid cafe.",
            problem="What type of establishment was it?",
            judge=judge,
        )

        self.assertEqual(reward, 0.0)

    def test_direct_result_reward_prefers_verdict_over_legacy_bool(self) -> None:
        self.assertEqual(
            compute_judge_result_reward(
                {"verdict": "P", "answer_equivalent": False}
            ),
            0.5,
        )

    def test_empty_prediction_does_not_call_judge(self) -> None:
        judge = MockJudge()

        reward = compute_open_ended_accuracy_reward(
            predicted_answer="",
            correct_answer="A maid cafe.",
            problem="What type of establishment was it?",
            judge=judge,
        )

        self.assertEqual(reward, 0.0)
        self.assertEqual(judge.calls, [])

    def test_judge_failure_gets_accuracy_zero(self) -> None:
        judge = MockJudge(should_raise=True)

        reward = compute_open_ended_accuracy_reward(
            predicted_answer="A maid cafe",
            correct_answer="A maid cafe.",
            problem="What type of establishment was it?",
            judge=judge,
        )

        self.assertEqual(reward, 0.0)


if __name__ == "__main__":
    unittest.main()
