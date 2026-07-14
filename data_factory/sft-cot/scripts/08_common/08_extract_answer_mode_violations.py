#!/usr/bin/env python3
"""
Purpose: Extract anomalous samples where stage1_mode=answer but the sample still has 5 turns, and output a regeneration allowlist.

Main logic:
- Stream-read the merged training set JSONL and locate anomalous samples where stage1_mode=answer && len(messages)=5
- Group by source (cgbench / self_curated / other) and output ID allowlists
- Produce a summary statistics JSON for reuse in regeneration and acceptance

Input:
- --input_jsonl: Merged training set JSONL (default: sft_final set)
- --output_dir: Output directory

Output:
- [violations_all.jsonl]: Minimal field listing of anomalous samples
- [id_allowlist_all.txt]: All anomalous sample ids
- [id_allowlist_cgbench.txt]: cgbench anomalous sample ids
- [id_allowlist_self_curated.txt]: self_curated (composition/anomaly) anomalous sample ids
- [stats.json]: Statistics summary
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                yield obj


def source_group(dataset_type: str) -> str:
    dt = dataset_type.strip().lower()
    if dt == "cgbench":
        return "cgbench"
    if dt in {"composition", "anomaly"}:
        return "self_curated"
    return "other"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_id_list(path: Path, ids: List[str]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        for sid in ids:
            f.write(f"{sid}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract stage1=answer but 5-turn violations from merged SFT dataset."
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="data_factory/sft-cot/output/sft_final.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    if not input_path.exists():
        raise FileNotFoundError(f"input_jsonl not found: {input_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    violations: List[Dict] = []
    stats = {
        "input_jsonl": str(input_path),
        "total_rows": 0,
        "violation_count": 0,
        "violation_rate": 0.0,
        "by_dataset_type": {},
        "by_source_group": {},
    }
    by_dt: Counter = Counter()
    by_group: Counter = Counter()

    for rec in iter_jsonl(input_path):
        stats["total_rows"] += 1
        stage1_mode = str(rec.get("stage1_mode", "")).strip().lower()
        messages = rec.get("messages")
        msg_len = len(messages) if isinstance(messages, list) else -1
        if stage1_mode != "answer" or msg_len != 5:
            continue

        sid = str(rec.get("id", "")).strip()
        dt = str(rec.get("dataset_type", "")).strip().lower()
        grp = source_group(dt)
        violation = {
            "id": sid,
            "dataset_type": dt,
            "source_group": grp,
            "stage1_mode": stage1_mode,
            "messages_len": msg_len,
        }
        violations.append(violation)
        by_dt[dt] += 1
        by_group[grp] += 1

    stats["violation_count"] = len(violations)
    if stats["total_rows"] > 0:
        stats["violation_rate"] = round(
            float(stats["violation_count"]) / float(stats["total_rows"]), 6
        )
    stats["by_dataset_type"] = dict(sorted(by_dt.items()))
    stats["by_source_group"] = dict(sorted(by_group.items()))

    all_path = out_dir / "violations_all.jsonl"
    with all_path.open("w", encoding="utf-8") as f:
        for row in violations:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_ids = [row["id"] for row in violations if row.get("id")]
    cgbench_ids = [row["id"] for row in violations if row.get("source_group") == "cgbench"]
    self_curated_ids = [row["id"] for row in violations if row.get("source_group") == "self_curated"]

    write_id_list(out_dir / "id_allowlist_all.txt", all_ids)
    write_id_list(out_dir / "id_allowlist_cgbench.txt", cgbench_ids)
    write_id_list(out_dir / "id_allowlist_self_curated.txt", self_curated_ids)

    stats_path = out_dir / "stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(out_dir),
                "violation_count": stats["violation_count"],
                "by_source_group": stats["by_source_group"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
