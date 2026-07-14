"""
Purpose: Define pure policy functions for RL two-stage tool invocation.

Main logic:
- Distinguish real stage2 from sync shell used only for ZeRO-3 alignment
- Split accuracy/format/time reward per defined rules along the two-stage path
- Gate active perception tool reward by accuracy
- Provide lightweight, testable decision logic for the trainer

Input:
- model_requested_zoom: Whether stage1 output a valid <interval>
- Per-stage accuracy/format reward scalars

Output:
- Stage2Execution: Second-stage execution decision
- RewardSplit: Per-stage reward split result
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage2Execution:
    run_real_stage2: bool
    run_sync_shell: bool
    train_second_stage: bool


@dataclass(frozen=True)
class RewardSplit:
    first_accuracy_reward: float
    second_accuracy_reward: float
    first_format_reward: float
    second_format_reward: float
    first_tool_reward: float
    second_tool_reward: float
    first_time_reward: float
    second_time_reward: float


def decide_stage2_execution(
    model_requested_zoom: bool, keep_sync_shell: bool = True
) -> Stage2Execution:
    if model_requested_zoom:
        return Stage2Execution(
            run_real_stage2=True,
            run_sync_shell=True,
            train_second_stage=True,
        )
    return Stage2Execution(
        run_real_stage2=False,
        run_sync_shell=bool(keep_sync_shell),
        train_second_stage=False,
    )


def split_two_stage_rewards(
    *,
    model_requested_zoom: bool,
    first_accuracy_reward: float,
    first_format_reward: float,
    second_accuracy_reward: float,
    second_format_reward: float,
    first_time_reward: float = 0.0,
) -> RewardSplit:
    if model_requested_zoom:
        return RewardSplit(
            first_accuracy_reward=0.0,
            second_accuracy_reward=float(second_accuracy_reward),
            first_format_reward=float(first_format_reward) / 2.0,
            second_format_reward=float(second_format_reward) / 2.0,
            first_tool_reward=0.0,
            second_tool_reward=1.0 if float(second_accuracy_reward) > 0.0 else 0.0,
            first_time_reward=float(first_time_reward),
            second_time_reward=0.0,
        )

    return RewardSplit(
        first_accuracy_reward=float(first_accuracy_reward),
        second_accuracy_reward=0.0,
        first_format_reward=float(first_format_reward),
        second_format_reward=0.0,
        first_tool_reward=0.0,
        second_tool_reward=0.0,
        first_time_reward=0.0,
        second_time_reward=0.0,
    )
