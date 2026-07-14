#!/usr/bin/env python3
"""
Purpose: Repair anomalous answer+5turn trajectories in the merged set using 3-turn samples from hard-pass.

Main logic:
- Load self_curated / CG-Bench hard_pass sample mappings (id -> sample)
- Stream-process the target merged set line by line; when stage1_mode=answer && len(messages)=5 is hit, replace with the hard_pass sample
- Output the repaired JSONL and statistics, ensuring the count is unchanged and anomalous topologies are eliminated

Input:
- --input_jsonl: Merged set to repair (default: sft_final set)
- --self_curated_hard_pass_jsonl: self_curated hard_pass path
- --cgbench_hard_pass_jsonl: CG-Bench hard_pass path
- --output_jsonl: Repaired output JSONL

Output:
- [output_jsonl]: Repaired training set (same count as input)
- [output_jsonl.stats.json]: Repair statistics (hits, replacements, missing mappings, residual anomalies)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Tuple


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                yield obj


def load_hard_pass(path: Path) -> Dict[str, Dict]:
    sample_map: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if not isinstance(obj, dict):
                continue
            sid = str(obj.get("id", "")).strip()
            sample = obj.get("sample")
            if sid and isinstance(sample, dict):
                sample_map[sid] = sample
    return sample_map


def is_bad_answer_5turn(rec: Dict) -> bool:
    stage1_mode = str(rec.get("stage1_mode", "")).strip().lower()
    messages = rec.get("messages")
    msg_len = len(messages) if isinstance(messages, list) else -1
    return stage1_mode == "answer" and msg_len == 5


def source_group(rec: Dict) -> str:
    dt = str(rec.get("dataset_type", "")).strip().lower()
    if dt == "cgbench":
        return "cgbench"
    if dt in {"composition", "anomaly"}:
        return "self_curated"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair answer-mode 5-turn trajectories with hard_pass samples."
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="data_factory/sft-cot/output/sft_final.jsonl",
    )
    parser.add_argument(
        "--self_curated_hard_pass_jsonl",
        type=str,
        default="data_factory/sft-cot/output/self_curated_hindsight/hard/hard_pass.ndjson",
    )
    parser.add_argument(
        "--cgbench_hard_pass_jsonl",
        type=str,
        default="data_factory/sft-cot/output/cgbench_hindsight/hard/hard_pass.ndjson",
    )
    parser.add_argument("--output_jsonl", type=str, required=True)
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    self_curated_hard_path = Path(args.self_curated_hard_pass_jsonl)
    cgbench_hard_path = Path(args.cgbench_hard_pass_jsonl)
    output_path = Path(args.output_jsonl)
    stats_path = output_path.with_suffix(output_path.suffix + ".stats.json")

    for p in [input_path, self_curated_hard_path, cgbench_hard_path]:
        if not p.exists():
            raise FileNotFoundError(f"required input not found: {p}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    self_curated_map = load_hard_pass(self_curated_hard_path)
    cgbench_map = load_hard_pass(cgbench_hard_path)

    stats = {
        "input_jsonl": str(input_path),
        "output_jsonl": str(output_path),
        "total_rows": 0,
        "bad_rows_detected": 0,
        "replaced_rows": 0,
        "missing_hard_pass_rows": 0,
        "residual_bad_rows": 0,
        "bad_by_source_group": {},
        "replaced_by_source_group": {},
        "missing_by_source_group": {},
    }
    bad_counter: Counter = Counter()
    replaced_counter: Counter = Counter()
    missing_counter: Counter = Counter()

    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if not isinstance(rec, dict):
                continue

            stats["total_rows"] += 1
            out_rec = rec
            if is_bad_answer_5turn(rec):
                grp = source_group(rec)
                bad_counter[grp] += 1
                stats["bad_rows_detected"] += 1
                sid = str(rec.get("id", "")).strip()
                replacement = None
                if grp == "self_curated":
                    replacement = self_curated_map.get(sid)
                elif grp == "cgbench":
                    replacement = cgbench_map.get(sid)

                if isinstance(replacement, dict):
                    out_rec = replacement
                    stats["replaced_rows"] += 1
                    replaced_counter[grp] += 1
                else:
                    stats["missing_hard_pass_rows"] += 1
                    missing_counter[grp] += 1

            if is_bad_answer_5turn(out_rec):
                stats["residual_bad_rows"] += 1

            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    stats["bad_by_source_group"] = dict(sorted(bad_counter.items()))
    stats["replaced_by_source_group"] = dict(sorted(replaced_counter.items()))
    stats["missing_by_source_group"] = dict(sorted(missing_counter.items()))

    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        json.dumps(
            {
                "status": "ok",
                "replaced_rows": stats["replaced_rows"],
                "residual_bad_rows": stats["residual_bad_rows"],
                "missing_hard_pass_rows": stats["missing_hard_pass_rows"],
                "output_jsonl": str(output_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
