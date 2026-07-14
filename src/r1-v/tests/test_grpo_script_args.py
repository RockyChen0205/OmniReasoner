"""
Purpose: Verify the GRPO training entrypoint only retains unified dataset parameters.

Main logic:
- Verify script arguments default reward funcs are accuracy + format + tool
- Verify legacy data entry parameters have been removed from the dataclass
- Verify unified_dataset_path is still retained

Input:
- None (directly inspect dataclass fields)

Output:
- unittest assertion results
"""

from __future__ import annotations

import unittest
from dataclasses import fields

from open_r1.grpo import GRPOScriptArguments, reward_funcs_registry


class TestGRPOScriptArguments(unittest.TestCase):
    def test_unified_dataset_is_the_only_dataset_entry(self) -> None:
        field_names = {field.name for field in fields(GRPOScriptArguments)}
        self.assertIn("unified_dataset_path", field_names)
        self.assertNotIn("dataset_name", field_names)
        self.assertNotIn("use_multi_task", field_names)
        self.assertNotIn("anomaly_dataset_path", field_names)
        self.assertNotIn("composition_dataset_path", field_names)

    def test_default_reward_funcs_drop_zoom_and_add_gated_tool(self) -> None:
        args = GRPOScriptArguments()
        self.assertEqual(args.reward_funcs, ["accuracy", "format", "tool"])

    def test_time_reward_is_registered(self) -> None:
        self.assertIn("time", reward_funcs_registry)
        self.assertEqual(reward_funcs_registry["time"].__name__, "time_reward")

    def test_protocol_health_judge_defaults_to_deepseek_v4_flash(self) -> None:
        args = GRPOScriptArguments()
        self.assertFalse(args.protocol_health_gate)
        self.assertFalse(args.protocol_health_use_llm)
        self.assertEqual(args.protocol_health_judge_model, "deepseek-v4-flash")


if __name__ == "__main__":
    unittest.main()
