#!/usr/bin/env python3
"""
Purpose: Merge the composition open-ended difficulty-filtered set with CG-Bench pass@k-not-pass@1 candidates to produce the RL mix.

Main logic:
- Read the composition open-ended keep JSONL
- Read CG-Bench shard filtered.jsonl candidates
- Deduplicate by sample_id and write the final RL mix with report

Input:
- --composition_path: composition keep JSONL
- --cgbench_output_dir: CG-Bench pass@k filter output directory
- --output_path: Merged RL JSONL

Output:
- [output_path]: composition + CG-Bench RL mix
- [output_path].report.json: Merge statistics
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def collect_cgbench_filtered(root: Path) -> List[dict]:
    paths = sorted(root.glob("shard_*/filtered.jsonl"))
    if not paths and (root / "filtered.jsonl").exists():
        paths = [root / "filtered.jsonl"]
    rows: List[dict] = []
    for path in paths:
        for row in iter_jsonl(path):
            out = dict(row)
            out["filter_source_path"] = str(path)
            rows.append(out)
    rows.sort(key=lambda item: int(item.get("source_dataset_index", 10**12)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge composition keep samples with CG-Bench pass@k candidates.")
    parser.add_argument(
        "--composition_path",
        type=Path,
        default=Path("data_factory/rl_mcq/output/composition_open_ended_mcq_rl_unified_keep.jsonl"),
    )
    parser.add_argument(
        "--cgbench_output_dir",
        type=Path,
        default=Path("data_factory/rl_mcq/output/sft_cgbench_passk_not_pass1"),
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("data_factory/rl_mcq/output/rl_mix_composition_plus_cgbench_passk_not_pass1.jsonl"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_path.exists() and not args.overwrite:
        raise RuntimeError(f"output exists: {args.output_path}")

    rows: List[dict] = []
    for row in iter_jsonl(args.composition_path):
        out = dict(row)
        out["mix_source"] = "composition_open_ended_rs"
        rows.append(out)
    for row in collect_cgbench_filtered(args.cgbench_output_dir):
        out = dict(row)
        out["mix_source"] = "sft_cgbench_passk_not_pass1"
        rows.append(out)

    seen: Dict[str, dict] = {}
    duplicates = []
    for row in rows:
        sample_id = str(row.get("sample_id") or row.get("source_sample_id") or row.get("source_sft_id"))
        if sample_id in seen:
            duplicates.append(sample_id)
            continue
        seen[sample_id] = row

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as f:
        for row in seen.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    source_counts = Counter(str(row.get("mix_source", "unknown")) for row in seen.values())
    report = {
        "composition_path": str(args.composition_path),
        "cgbench_output_dir": str(args.cgbench_output_dir),
        "output_path": str(args.output_path),
        "rows": len(seen),
        "duplicates_removed": len(duplicates),
        "duplicate_examples": duplicates[:20],
        "source_counts": dict(source_counts),
    }
    args.output_path.with_suffix(args.output_path.suffix + ".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
