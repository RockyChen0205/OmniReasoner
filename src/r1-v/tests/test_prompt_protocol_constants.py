"""
Purpose: Verify that open_r1 two-stage prompt protocol constants are defined per the protocol.

Main logic:
- Validate that stage1/stage2 system prompt constants exist and are unified as core
- Validate that stage1 supports interval/answer either-or choice
- Validate that stage2 only-answer constraint is migrated to user action constants

Input:
- None (directly import two_stage.constants)

Output:
- unittest assertion results
"""

from __future__ import annotations

import unittest

from open_r1.two_stage import constants


class TestPromptProtocolConstants(unittest.TestCase):
    def test_stage_prompts_exist_and_equal_core(self) -> None:
        self.assertTrue(hasattr(constants, "TURN1_SYSTEM_PROMPT"))
        self.assertTrue(hasattr(constants, "TURN2_SYSTEM_PROMPT"))
        self.assertTrue(hasattr(constants, "SYSTEM_CORE_PROMPT"))
        self.assertEqual(constants.TURN1_SYSTEM_PROMPT, constants.TURN2_SYSTEM_PROMPT)
        self.assertEqual(constants.TURN1_SYSTEM_PROMPT, constants.SYSTEM_CORE_PROMPT)

    def test_turn1_allows_interval_or_answer(self) -> None:
        turn1 = constants.TURN1_SYSTEM_PROMPT
        self.assertIn("<interval>", turn1)
        self.assertIn("<answer>", turn1)

    def test_turn2_only_answer_constraint_on_user_action(self) -> None:
        self.assertTrue(hasattr(constants, "SECOND_STAGE_PREFIX"))
        self.assertIn("Do not output <interval>", constants.SECOND_STAGE_PREFIX)
        self.assertIn("<answer>", constants.SECOND_STAGE_PREFIX)


if __name__ == "__main__":
    unittest.main()
