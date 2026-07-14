"""
Purpose: Verify MCQ reward supports A-Z single-letter answers.

Main logic:
- Validate that extended options such as E/F/G/H can be judged correct
- Validate that multi-character and non-letter answers cannot be judged correct

Input:
- None (construct pure function inputs for unit testing)

Output:
- unittest assertion results
"""

from __future__ import annotations

import unittest

from open_r1.trainer.reward_utils import (
    compute_mcq_accuracy_reward,
    compute_time_iou_reward,
)


class TestMcqRewardUtils(unittest.TestCase):
    def test_uppercase_letter_beyond_d_is_accepted(self) -> None:
        self.assertEqual(compute_mcq_accuracy_reward("G", "G"), 1.0)
        self.assertEqual(compute_mcq_accuracy_reward("h", "H"), 1.0)

    def test_wrong_letter_gets_zero(self) -> None:
        self.assertEqual(compute_mcq_accuracy_reward("F", "G"), 0.0)

    def test_non_single_letter_gets_zero(self) -> None:
        self.assertEqual(compute_mcq_accuracy_reward("GG", "G"), 0.0)
        self.assertEqual(compute_mcq_accuracy_reward("7", "G"), 0.0)

    def test_time_iou_reward_exact_match(self) -> None:
        self.assertEqual(compute_time_iou_reward([10.0, 20.0], [[10.0, 20.0]]), 1.0)

    def test_time_iou_reward_uses_best_gt_interval(self) -> None:
        reward = compute_time_iou_reward(
            [10.0, 20.0],
            [[0.0, 5.0], [15.0, 25.0]],
        )
        self.assertAlmostEqual(reward, 5.0 / 15.0)

    def test_time_iou_reward_no_overlap_or_invalid_returns_zero(self) -> None:
        self.assertEqual(compute_time_iou_reward([10.0, 20.0], [[30.0, 40.0]]), 0.0)
        self.assertEqual(compute_time_iou_reward([20.0, 10.0], [[10.0, 20.0]]), 0.0)
        self.assertEqual(compute_time_iou_reward([10.0, 20.0], None), 0.0)


if __name__ == "__main__":
    unittest.main()
