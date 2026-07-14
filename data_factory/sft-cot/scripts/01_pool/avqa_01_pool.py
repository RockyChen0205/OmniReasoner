#!/usr/bin/env python3
"""
Purpose: Randomly sample from the AVQA R1 dataset and split into MCQ and open-ended groups.

Main logic:
- Read omni_rl_format_train.json (JSON array, ~4491 image+audio MCQ entries)
- Reproducible random sampling (controlled by seed)
- First N entries are marked as MCQ (preserve options); the rest are marked as open-ended (option text as GT)
- Output avqa_pool.jsonl, each line with split / correct_answer_label / correct_answer_text

Input:
- --input: Path to omni_rl_format_train.json

Output:
- --output: avqa_pool.jsonl (JSONL, one sampled record per line)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List


def parse_solution_label(solution: str) -> str:
    """从 '<answer>B</answer>' 提取字母 label。"""
    m = re.search(r"<answer>\s*([A-Z])\s*</answer>", solution, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return solution.strip().upper()[:1]


def extract_option_text(options: List[str], label: str) -> str:
    """根据 label 从 options 中提取文本（去掉 'A. ' 前缀）。"""
    label_upper = label.upper()
    for opt in options:
        opt_stripped = opt.strip()
        if opt_stripped.upper().startswith(f"{label_upper}."):
            return opt_stripped[len(label_upper) + 1:].strip()
        if opt_stripped.upper().startswith(f"{label_upper} "):
            return opt_stripped[len(label_upper) + 1:].strip()
    idx = ord(label_upper) - ord("A")
    if 0 <= idx < len(options):
        text = options[idx].strip()
        if len(text) > 2 and text[1] in (".", " "):
            return text[2:].strip()
        return text
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample AVQA R1 for SFT pipeline")
    parser.add_argument("--input", required=True, help="Path to omni_rl_format_train.json")
    parser.add_argument("--output", required=True, help="Output avqa_pool.jsonl path")
    parser.add_argument("--total", type=int, default=3000, help="Total samples to draw")
    parser.add_argument("--mcq_count", type=int, default=750, help="Number of MCQ samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: input not found: {input_path}", file=sys.stderr)
        return 1

    with input_path.open("r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    print(f"Loaded {len(data)} records from {input_path}")

    if args.total > len(data):
        print(f"WARNING: requested {args.total} but only {len(data)} available, using all")
        args.total = len(data)
    if args.mcq_count > args.total:
        print(f"WARNING: mcq_count {args.mcq_count} > total {args.total}, clamping")
        args.mcq_count = args.total

    rng = random.Random(args.seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)
    selected = indices[: args.total]

    mcq_indices = set(selected[: args.mcq_count])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {"mcq": 0, "open": 0, "label_parse_fail": 0}

    with output_path.open("w", encoding="utf-8") as out:
        for idx in selected:
            row = data[idx]
            solution = str(row.get("solution", ""))
            options = row.get("options", [])
            label = parse_solution_label(solution)

            if not label:
                stats["label_parse_fail"] += 1
                continue

            answer_text = extract_option_text(options, label)
            if not answer_text:
                stats["label_parse_fail"] += 1
                continue

            is_mcq = idx in mcq_indices
            split = "mcq" if is_mcq else "open"

            record = {
                **row,
                "split": split,
                "correct_answer_label": label,
                "correct_answer_text": answer_text,
            }

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats[split] = stats.get(split, 0) + 1

    print(f"Written to {output_path}")
    print(f"  MCQ:  {stats['mcq']}")
    print(f"  Open: {stats['open']}")
    if stats["label_parse_fail"]:
        print(f"  Label parse failures (skipped): {stats['label_parse_fail']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
