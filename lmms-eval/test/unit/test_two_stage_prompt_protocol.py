"""
用途: 验证 lmms-eval 两阶段 prompt protocol 常量与 open_r1 对齐。

主要逻辑:
- 校验 stage1/stage2 system prompt 常量存在且统一为 core
- 校验 stage2 only-answer 约束在 user action 常量中

输入:
- 无（直接导入 lmms_eval.two_stage.constants）

输出:
- unittest 断言结果
"""

from __future__ import annotations

import unittest

from lmms_eval.two_stage import constants


class TestTwoStagePromptProtocol(unittest.TestCase):
    def test_stage_prompts_exist_and_equal_core(self) -> None:
        self.assertTrue(hasattr(constants, "TURN1_SYSTEM_PROMPT"))
        self.assertTrue(hasattr(constants, "TURN2_SYSTEM_PROMPT"))
        self.assertTrue(hasattr(constants, "SYSTEM_CORE_PROMPT"))
        self.assertEqual(constants.TURN1_SYSTEM_PROMPT, constants.TURN2_SYSTEM_PROMPT)
        self.assertEqual(constants.TURN1_SYSTEM_PROMPT, constants.SYSTEM_CORE_PROMPT)

    def test_turn2_only_answer_constraint(self) -> None:
        self.assertTrue(hasattr(constants, "SECOND_STAGE_PREFIX"))
        self.assertIn("<answer>", constants.SECOND_STAGE_PREFIX)
        self.assertIn("Do not output <interval>", constants.SECOND_STAGE_PREFIX)


if __name__ == "__main__":
    unittest.main()
