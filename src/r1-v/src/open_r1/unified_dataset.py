"""
Purpose: Load unified dataset v1 and output sample format compatible with GRPO training.

Main logic:
- Support JSON/JSONL reading of unified v1 data
- Perform type normalization, schema validation, and anomaly field flattening via protocol
- Generate prompts and return fields required by the trainer (including gt_intervals/tgt/anomaly_*)

Input:
- dataset_path: Unified dataset path (.json or .jsonl)

Output:
- UnifiedDataset: PyTorch Dataset ready to be fed directly to GRPOTrainer
"""

from __future__ import annotations

import json
import random
from typing import Any

from torch.utils.data import Dataset

try:
    from dataset_protocol import normalize_and_flatten
except Exception:  # pragma: no cover
    from open_r1.dataset_protocol import normalize_and_flatten


class UnifiedDataset(Dataset):
    TYPE_TEMPLATE = {
        "multiple_choice": (
            "\n\nAnswer format requirement (STRICT):\n"
            "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
            "- Use either: <think>...</think><answer>A</answer> OR <think>...</think><interval>[start, end]</interval>.\n"
            "- Final answer must be a single uppercase letter in <answer>.\n"
        ),
        "anomaly_detection": (
            "\n\nTask: Detect anomaly type and localize time range.\n"
            "Anomaly type MUST be one of: audio_only, video_only, both.\n"
            "Answer format (STRICT):\n"
            "- <think>...</think><answer>type=<audio_only|video_only|both>; interval=[<start>, <end>]</answer>\n"
            "- or <think>...</think><interval>[start, end]</interval> for zoom request.\n"
        ),
        "open_ended": (
            "\n\nAnswer format requirement (STRICT):\n"
            "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
            "- Use <think>...</think><answer>...</answer> for final answer.\n"
        ),
    }

    def __init__(self, dataset_path: str, random_seed: int = 42):
        self.dataset_path = dataset_path
        random.seed(random_seed)
        self.records = self._load_records(dataset_path)

    def _load_records(self, dataset_path: str) -> list[dict[str, Any]]:
        raw_records: list[dict[str, Any]] = []
        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
                raw_records = payload["samples"]
            elif isinstance(payload, list):
                raw_records = payload
            else:
                raise ValueError("Unsupported JSON structure for unified dataset")
        except json.JSONDecodeError:
            with open(dataset_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        raw_records.append(obj)

        normalized: list[dict[str, Any]] = []
        for idx, record in enumerate(raw_records):
            try:
                normalized.append(normalize_and_flatten(record))
            except Exception as exc:
                raise ValueError(
                    f"Invalid unified sample at index {idx}: {exc}"
                ) from exc
        return normalized

    def __len__(self) -> int:
        return len(self.records)

    def _make_prompt(self, problem: str, problem_type: str) -> str:
        suffix = self.TYPE_TEMPLATE.get(problem_type, "")
        return f"{problem}{suffix}"

    def __getitem__(self, index: int) -> dict[str, Any]:
        source = self.records[index]
        return {
            "path": source["path"],
            "problem": source["problem"],
            "prompt": self._make_prompt(source["problem"], source["problem_type"]),
            "solution": source["solution"],
            "problem_type": source["problem_type"],
            "data_type": source["data_type"],
            "dataset_type": "unified",
            "tgt": source.get("tgt", None),
            "zoomin_intervals": source.get("zoomin_intervals", []),
            "gt_intervals": source.get("gt_intervals", None),
            "duration": source.get("duration", 0.0),
            "correct_answer": source.get("correct_answer", None),
            "anomaly_type": source.get("anomaly_type", None),
            "anomaly_start_time": source.get("anomaly_start_time", None),
            "anomaly_end_time": source.get("anomaly_end_time", None),
        }
