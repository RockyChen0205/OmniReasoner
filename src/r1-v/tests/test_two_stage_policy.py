"""
Purpose: Verify the RL two-stage tool invocation policy and reward aggregation rules.

Main logic:
- Verify separation of real stage2 from sync shell
- Verify that stage2 is only trained when the model requests zoom
- Verify that format reward is averaged per actual stage along the two-stage path
- Verify that tool reward is only granted for valid tool invocations with positive final accuracy

Input:
- None (construct pure function inputs for unit testing)

Output:
- unittest assertion results
"""

from __future__ import annotations

import unittest

from open_r1.trainer.two_stage_policy import (
    decide_stage2_execution,
    split_two_stage_rewards,
)


class TestTwoStagePolicy(unittest.TestCase):
    def test_requests_zoom_runs_real_stage2_and_trains_it(self) -> None:
        decision = decide_stage2_execution(model_requested_zoom=True)
        self.assertTrue(decision.run_real_stage2)
        self.assertTrue(decision.run_sync_shell)
        self.assertTrue(decision.train_second_stage)

    def test_no_zoom_uses_sync_shell_without_training_stage2(self) -> None:
        decision = decide_stage2_execution(model_requested_zoom=False)
        self.assertFalse(decision.run_real_stage2)
        self.assertTrue(decision.run_sync_shell)
        self.assertFalse(decision.train_second_stage)

    def test_one_stage_rewards_stay_on_first_stage(self) -> None:
        split = split_two_stage_rewards(
            model_requested_zoom=False,
            first_accuracy_reward=1.0,
            first_format_reward=1.0,
            second_accuracy_reward=0.0,
            second_format_reward=0.0,
        )
        self.assertEqual(split.first_accuracy_reward, 1.0)
        self.assertEqual(split.second_accuracy_reward, 0.0)
        self.assertEqual(split.first_format_reward, 1.0)
        self.assertEqual(split.second_format_reward, 0.0)
        self.assertEqual(split.first_tool_reward, 0.0)
        self.assertEqual(split.second_tool_reward, 0.0)
        self.assertEqual(split.first_time_reward, 0.0)
        self.assertEqual(split.second_time_reward, 0.0)

    def test_two_stage_rewards_average_format_and_move_accuracy_to_final_turn(self) -> None:
        split = split_two_stage_rewards(
            model_requested_zoom=True,
            first_accuracy_reward=0.0,
            first_format_reward=1.0,
            second_accuracy_reward=1.0,
            second_format_reward=0.0,
            first_time_reward=0.25,
        )
        self.assertEqual(split.first_accuracy_reward, 0.0)
        self.assertEqual(split.second_accuracy_reward, 1.0)
        self.assertEqual(split.first_format_reward, 0.5)
        self.assertEqual(split.second_format_reward, 0.0)
        self.assertEqual(split.first_tool_reward, 0.0)
        self.assertEqual(split.second_tool_reward, 1.0)
        self.assertEqual(split.first_time_reward, 0.25)
        self.assertEqual(split.second_time_reward, 0.0)

    def test_two_stage_tool_reward_is_gated_by_positive_final_accuracy(self) -> None:
        split = split_two_stage_rewards(
            model_requested_zoom=True,
            first_accuracy_reward=0.0,
            first_format_reward=1.0,
            second_accuracy_reward=0.0,
            second_format_reward=1.0,
        )
        self.assertEqual(split.first_tool_reward, 0.0)
        self.assertEqual(split.second_tool_reward, 0.0)

    def test_time_reward_is_only_assigned_to_zoom_first_stage(self) -> None:
        split = split_two_stage_rewards(
            model_requested_zoom=True,
            first_accuracy_reward=0.0,
            first_format_reward=1.0,
            second_accuracy_reward=0.0,
            second_format_reward=1.0,
            first_time_reward=0.75,
        )
        self.assertEqual(split.first_time_reward, 0.75)
        self.assertEqual(split.second_time_reward, 0.0)

    def test_partial_positive_accuracy_still_unlocks_tool_reward(self) -> None:
        split = split_two_stage_rewards(
            model_requested_zoom=True,
            first_accuracy_reward=0.0,
            first_format_reward=1.0,
            second_accuracy_reward=0.5,
            second_format_reward=1.0,
        )
        self.assertEqual(split.first_tool_reward, 0.0)
        self.assertEqual(split.second_tool_reward, 1.0)


if __name__ == "__main__":
    unittest.main()
