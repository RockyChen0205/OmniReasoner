#!/usr/bin/env python3
"""
Purpose: Compute the conflict rate between historical assistant messages and the prompt protocol in the SFT dataset

Main logic:
- Read the SFT JSONL line by line, extract assistant text, and judge conflicts by rules
- Compute sample-level and assistant-turn-level conflict rates plus per-type counts
- Print statistics to the terminal and optionally write a JSON result file

Input:
- --input_jsonl: Path to the training data JSONL to audit
- --output_json: Optional, path to the statistics JSON output

Output:
- [stdout]: Conflict rate summary and per-type counts
- [*.json]: Statistics details (when --output_json is provided)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


NUM_PATTERN = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
INTERVAL_STRICT_RE = re.compile(
    rf"<interval>\s*\[\s*({NUM_PATTERN})\s*,\s*({NUM_PATTERN})\s*\]\s*</interval>",
    re.S,
)
STRICT_TOPOLOGY_RE = re.compile(
    rf"^\s*<think>[\s\S]*?</think>(?:<interval>\s*\[\s*{NUM_PATTERN}\s*,\s*{NUM_PATTERN}\s*\]\s*</interval>|<answer>[\s\S]*?</answer>)\s*$",
    re.S,
)
THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.S)
INTERVAL_ANY_RE = re.compile(r"<interval>[\s\S]*?</interval>", re.S)
ANSWER_ANY_RE = re.compile(r"<answer>[\s\S]*?</answer>", re.S)


REASON_KEYS = [
    "both_interval_and_answer",
    "neither_interval_nor_answer",
    "missing_think_tag",
    "interval_not_numeric_pair",
    "not_tags_only_or_wrong_topology",
    "stage2_contains_interval",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit prompt conflicts in SFT dataset"
    )
    parser.add_argument(
        "--input_jsonl",
        default="data_factory/sft-cot/gt004_sft_v1_7409.jsonl",
        help="Path to merged SFT jsonl",
    )
    parser.add_argument(
        "--output_json",
        default="",
        help="Optional output json path for stats",
    )
    return parser.parse_args()


def first_text_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") != "text":
            continue
        return str(part.get("text", ""))
    return ""


def detect_reasons(text: str, turn_index: int) -> set[str]:
    has_think = bool(THINK_RE.search(text))
    has_interval = bool(INTERVAL_ANY_RE.search(text))
    has_answer = bool(ANSWER_ANY_RE.search(text))

    reasons: set[str] = set()
    if has_interval and has_answer:
        reasons.add("both_interval_and_answer")
    if not has_interval and not has_answer:
        reasons.add("neither_interval_nor_answer")
    if not has_think:
        reasons.add("missing_think_tag")
    if has_interval and not INTERVAL_STRICT_RE.search(text):
        reasons.add("interval_not_numeric_pair")
    if not STRICT_TOPOLOGY_RE.fullmatch(text):
        reasons.add("not_tags_only_or_wrong_topology")
    if turn_index == 2 and has_interval:
        reasons.add("stage2_contains_interval")

    return reasons


def compute_stats(input_path: Path) -> dict[str, Any]:
    sample_total = 0
    sample_conflict = 0
    assistant_turns = 0
    assistant_turn_conflicts = 0

    reason_counts: Counter[str] = Counter({key: 0 for key in REASON_KEYS})

    with input_path.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            line = line.strip()
            if not line:
                continue

            sample_total += 1
            record = json.loads(line)
            messages = record.get("messages", [])
            if not isinstance(messages, list):
                continue

            sample_has_conflict = False
            assistant_index = 0

            for message in messages:
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    continue
                assistant_index += 1
                assistant_turns += 1

                text = first_text_content(message)
                reasons = detect_reasons(text, turn_index=assistant_index)
                if reasons:
                    assistant_turn_conflicts += 1
                    sample_has_conflict = True
                    for reason in reasons:
                        reason_counts[reason] += 1

            if sample_has_conflict:
                sample_conflict += 1

    sample_conflict_rate = (sample_conflict / sample_total) if sample_total else 0.0
    turn_conflict_rate = (
        (assistant_turn_conflicts / assistant_turns) if assistant_turns else 0.0
    )

    return {
        "schema": "gt004.prompt_conflict_stats.v1",
        "input": str(input_path),
        "sample_total": sample_total,
        "sample_conflict": sample_conflict,
        "sample_conflict_rate": sample_conflict_rate,
        "assistant_turns": assistant_turns,
        "assistant_turn_conflicts": assistant_turn_conflicts,
        "assistant_turn_conflict_rate": turn_conflict_rate,
        "reason_counts": {key: int(reason_counts[key]) for key in REASON_KEYS},
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl)
    if not input_path.exists():
        raise FileNotFoundError(f"input jsonl not found: {input_path}")

    stats = compute_stats(input_path)

    print("prompt conflict audit")
    print(f"sample_total={stats['sample_total']}")
    print(f"sample_conflict={stats['sample_conflict']}")
    print(f"sample_conflict_rate={stats['sample_conflict_rate']:.6%}")
    print(f"assistant_turns={stats['assistant_turns']}")
    print(f"assistant_turn_conflicts={stats['assistant_turn_conflicts']}")
    print(f"assistant_turn_conflict_rate={stats['assistant_turn_conflict_rate']:.6%}")
    for reason in REASON_KEYS:
        print(f"{reason}={stats['reason_counts'][reason]}")

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file_obj:
            json.dump(stats, file_obj, ensure_ascii=False, indent=2)
            file_obj.write("\n")
        print(f"output_json={output_path}")


if __name__ == "__main__":
    main()
