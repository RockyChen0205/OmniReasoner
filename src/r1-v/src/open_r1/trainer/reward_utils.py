"""
Purpose: Provide reusable pure-function task rewards for GRPO training.

Main logic:
- Compute MCQ single-letter exact accuracy reward
- Compute max IoU reward between predicted and ground truth time intervals
- Maintain A-Z option compatibility, avoiding hardcoding A-D in training rewards

Input:
- predicted_answer: Model <answer> content
- correct_answer: Ground truth answer
- predicted_interval: Model-predicted [start, end]
- gt_intervals: Ground truth time interval list

Output:
- accuracy reward: 1.0 or 0.0
- time reward: 0.0 to 1.0
"""

from __future__ import annotations

import re
from typing import Any


def normalize_single_uppercase_letter(value: Any) -> str:
    text = str(value or "").strip().upper()
    return text if re.fullmatch(r"[A-Z]", text) else ""


def compute_mcq_accuracy_reward(predicted_answer: Any, correct_answer: Any) -> float:
    pred = normalize_single_uppercase_letter(predicted_answer)
    gt = normalize_single_uppercase_letter(correct_answer)
    if not pred or not gt:
        return 0.0
    return 1.0 if pred == gt else 0.0


def _normalize_interval(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    start, end = value
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return None
    start_f = float(start)
    end_f = float(end)
    if end_f <= start_f:
        return None
    return [start_f, end_f]


def normalize_interval_candidates(value: Any) -> list[list[float]]:
    if value is None:
        return []
    if isinstance(value, dict):
        value = value.get("gt_intervals")
    if not isinstance(value, list):
        return []
    output: list[list[float]] = []
    for item in value:
        interval = _normalize_interval(item)
        if interval is not None:
            output.append(interval)
    return output


def compute_iou_1d(predicted_interval: list[float], gt_interval: list[float]) -> float:
    inter_start = max(predicted_interval[0], gt_interval[0])
    inter_end = min(predicted_interval[1], gt_interval[1])
    if inter_start >= inter_end:
        return 0.0
    inter = inter_end - inter_start
    union = (
        predicted_interval[1]
        - predicted_interval[0]
        + gt_interval[1]
        - gt_interval[0]
        - inter
    )
    return float(inter / union) if union > 0 else 0.0


def compute_time_iou_reward(predicted_interval: Any, gt_intervals: Any) -> float:
    pred = _normalize_interval(predicted_interval)
    gts = normalize_interval_candidates(gt_intervals)
    if pred is None or not gts:
        return 0.0
    return float(max(compute_iou_1d(pred, gt) for gt in gts))
