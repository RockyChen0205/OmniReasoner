"""
Purpose: Verify critical contracts for RL rollout performance fixes.

Main logic:
- Verify the trainer disables remove_unused_columns to preserve fields needed by prefetch
- Verify num_iterations==1 skips old logps pre-computation
- Verify large stage1/stage2 text output is not printed by default
- Verify full trajectory is written to completion logging by default
- Verify the main training script explicitly passes dataloader_num_workers
- Verify the trainer maps tool_reward to gated tool reward split
- Verify beta>0 reference logps path does not retain autograd graph

Input:
- None (parse source code and script text)

Output:
- unittest assertion results
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
TRAINER_PATH = REPO_ROOT / "src" / "r1-v" / "src" / "open_r1" / "trainer" / "grpo_trainer.py"
GRPO_ENTRY_PATH = REPO_ROOT / "src" / "r1-v" / "src" / "open_r1" / "grpo.py"
PUBLIC_LAUNCHER_PATH = REPO_ROOT / "src" / "r1-v" / "scripts" / "run_grpo_unified_single_node.sh"
PUBLIC_MULTINODE_LAUNCHER_PATH = REPO_ROOT / "src" / "r1-v" / "scripts" / "run_grpo_unified_multinode.sh"


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class TestGRPORolloutPerfContracts(unittest.TestCase):
    def test_trainer_disables_remove_unused_columns_for_prefetch(self) -> None:
        tree = ast.parse(_read_text(TRAINER_PATH))
        found_assignment = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "remove_unused_columns"
                    and isinstance(node.value, ast.Constant)
                    and node.value.value is False
                ):
                    found_assignment = True
        self.assertTrue(
            found_assignment,
            "GRPOTrainer should explicitly disable remove_unused_columns to keep prefetch fields.",
        )

    def test_num_iterations_one_skips_old_logps_precompute(self) -> None:
        source = _read_text(TRAINER_PATH)
        self.assertIn("if self.num_iterations == 1:", source)
        self.assertIn("old_per_token_logps_full = None", source)

    def test_large_stage_outputs_are_not_unconditionally_printed(self) -> None:
        source = _read_text(TRAINER_PATH)
        self.assertNotIn("output of first stage", source)
        self.assertNotIn("output of second stage", source)

    def test_full_trajectory_is_logged_into_completion_text(self) -> None:
        source = _read_text(TRAINER_PATH)
        self.assertIn('self._textual_logs["completion"].extend', source)
        self.assertIn("<STAGE2>", source)

    def test_grpo_entry_enables_completion_logging_by_default(self) -> None:
        source = _read_text(GRPO_ENTRY_PATH)
        self.assertIn("class OmniGRPOConfig(GRPOConfig):", source)
        self.assertIn("log_completions: bool = field(", source)
        self.assertIn("default=True", source)

    def test_public_launcher_sets_dataloader_num_workers(self) -> None:
        self.assertIn("--dataloader_num_workers", _read_text(PUBLIC_LAUNCHER_PATH))

    def test_public_launchers_expose_core_reward_and_distributed_knobs(self) -> None:
        single_node = _read_text(PUBLIC_LAUNCHER_PATH)
        multi_node = _read_text(PUBLIC_MULTINODE_LAUNCHER_PATH)
        for launcher in (single_node, multi_node):
            self.assertIn("REWARD_FUNCS", launcher)
            self.assertIn("accuracy format tool time", launcher)
            self.assertIn("OPEN_ENDED_JUDGE_BASE_URL", launcher)
            self.assertIn("PROTOCOL_HEALTH_GATE", launcher)
            self.assertIn("--thinker_max_new_tokens", launcher)
        self.assertIn("--nnodes 1", single_node)
        self.assertIn("--nnodes \"${NNODES}\"", multi_node)

    def test_trainer_routes_tool_reward_from_two_stage_split(self) -> None:
        source = _read_text(TRAINER_PATH)
        self.assertIn('reward_func_name == "tool_reward"', source)
        self.assertIn("reward_split.first_tool_reward", source)
        self.assertIn("reward_split.second_tool_reward", source)

    def test_trainer_routes_time_reward_from_two_stage_split(self) -> None:
        source = _read_text(TRAINER_PATH)
        self.assertIn('reward_func_name == "time_reward"', source)
        self.assertIn("reward_split.first_time_reward", source)
        self.assertIn("reward_split.second_time_reward", source)

    def test_protocol_health_gate_zeroes_all_stage_rewards_before_split(self) -> None:
        source = _read_text(TRAINER_PATH)
        self.assertIn("assess_protocol_health(", source)
        self.assertIn("protocol_health_result.should_zero_rewards()", source)
        self.assertIn("first_time_reward = 0.0", source)
        self.assertIn("second_stage_format_reward = 0.0", source)

    def test_reference_logps_are_computed_without_gradients(self) -> None:
        source = _read_text(TRAINER_PATH)
        self.assertIn("elif self.ref_model is not None:", source)
        self.assertIn("with torch.no_grad():", source)
        self.assertIn("ref_per_token_logps_full = self._get_per_token_logps", source)
        self.assertIn("disable_adapter()", source)


if __name__ == "__main__":
    unittest.main()
