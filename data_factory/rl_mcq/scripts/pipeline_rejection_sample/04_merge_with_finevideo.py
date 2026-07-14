#!/usr/bin/env python3
"""
Purpose: Merge the current MCQ RL mix with FineVideo open-ended candidates to produce the main RL mix.

Main logic:
- Read the current code-compatible MCQ base mix
- Read FineVideo pass@k-not-pass@1 open-ended samples
- Deduplicate by sample_id/source_sft_id and write the final RL mix with report

Input:
- --base_mix_path: Current MCQ RL mix JSONL
- --finevideo_path: FineVideo open-ended filtered JSONL
- --output_path: Merged main RL JSONL

Output:
- [output_path]: MCQ + FineVideo main RL mix
- [output_path].report.json: Merge statistics
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Tuple


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def sample_key(row: dict) -> str:
    return str(row.get("sample_id") or row.get("source_sample_id") or row.get("source_sft_id"))


def merge_rows(
    base_rows: Iterable[dict],
    finevideo_rows: Iterable[dict],
) -> Tuple[List[dict], dict]:
    merged: List[dict] = []
    duplicates: List[str] = []
    seen: set[str] = set()

    for row in base_rows:
        out = dict(row)
        out["mix_source"] = str(out.get("mix_source") or "base_mixed_rl")
        key = sample_key(out)
        if key in seen:
            duplicates.append(key)
            continue
        seen.add(key)
        merged.append(out)

    for row in finevideo_rows:
        out = dict(row)
        out["mix_source"] = "sft_finevideo_passk_not_pass1"
        key = sample_key(out)
        if key in seen:
            duplicates.append(key)
            continue
        seen.add(key)
        merged.append(out)

    source_counts = Counter(str(row.get("mix_source", "unknown")) for row in merged)
    problem_type_counts = Counter(str(row.get("problem_type", "unknown")) for row in merged)
    report = {
        "rows": len(merged),
        "duplicates_removed": len(duplicates),
        "duplicate_examples": duplicates[:20],
        "source_counts": dict(source_counts),
        "problem_type_counts": dict(problem_type_counts),
    }
    return merged, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge current MCQ RL mix with FineVideo open-ended candidates."
    )
    parser.add_argument(
        "--base_mix_path",
        type=Path,
        default=Path(
            "data_factory/rl_mcq/output/rl_mix_composition_plus_cgbench_passk_not_pass1.jsonl"
        ),
    )
    parser.add_argument(
        "--finevideo_path",
        type=Path,
        default=Path(
            "data_factory/rl_mcq/output/sft_finevideo_passk_not_pass1_filtered.jsonl"
        ),
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path(
            "data_factory/rl_mcq/output/rl_mix_composition_plus_cgbench_plus_finevideo.jsonl"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_path.exists() and not args.overwrite:
        raise RuntimeError(f"output exists: {args.output_path}")

    rows, report = merge_rows(
        base_rows=iter_jsonl(args.base_mix_path),
        finevideo_rows=iter_jsonl(args.finevideo_path),
    )
    report.update(
        {
            "base_mix_path": str(args.base_mix_path),
            "finevideo_path": str(args.finevideo_path),
            "output_path": str(args.output_path),
        }
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    args.output_path.with_suffix(args.output_path.suffix + ".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
