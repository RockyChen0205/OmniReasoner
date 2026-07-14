"""
Purpose: Export a standalone RL training set from MCQ tool-advantage filter results.

Main logic:
- Read shard*/classified.jsonl
- Select samples by tool_advantage_class
- Clean to unified v1 schema; place GT interval only in labels.gt_intervals
- Generate the JSONL training set and an independent report

Input:
- --input_dir: mcq_tool_advantage output directory
- --output_path: Exported unified JSONL path
- --classes: Classes to export (default: tool_necessary)

Output:
- output_path: unified v1 JSONL
- output_path.report.json: Source, classification, and GT interval statistics
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_CLASSES = ("tool_necessary",)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_interval_list(value: Any) -> list[list[float]]:
    if not isinstance(value, list):
        return []
    output: list[list[float]] = []
    for interval in value:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            continue
        start, end = interval
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        start_f = float(start)
        end_f = float(end)
        if end_f > start_f:
            output.append([start_f, end_f])
    return output


def extract_gt_intervals(row: dict[str, Any]) -> list[list[float]]:
    labels = row.get("labels") if isinstance(row.get("labels"), dict) else {}
    for value in (
        labels.get("gt_intervals"),
        row.get("gt_intervals"),
        row.get("zoomin_intervals"),
    ):
        intervals = normalize_interval_list(value)
        if intervals:
            return intervals
    return []


def clean_unified_record(row: dict[str, Any]) -> dict[str, Any]:
    correct_answer = str(row.get("correct_answer") or "").strip().upper()
    gt_intervals = extract_gt_intervals(row)
    labels = {
        "correct_answer": correct_answer,
        "anomaly": None,
        "gt_intervals": gt_intervals,
        "tgt": None,
    }
    sample_id = row.get("sample_id") or row.get("source_sample_id")
    record = {
        "schema_version": "v1",
        "path": row["path"],
        "duration": float(row.get("duration", 0.0)),
        "problem": row["problem"],
        "problem_type": "multiple_choice",
        "solution": f"<answer>{correct_answer}</answer>",
        "data_type": str(row.get("data_type") or "multiple_choice"),
        "labels": labels,
        # Do not seed rollout with oracle/history intervals. GT stays in labels only.
        "zoomin_intervals": [],
        "sample_id": sample_id,
        "source_sample_id": row.get("source_sample_id") or sample_id,
        "mix_source": row.get("mix_source"),
        "tool_advantage_class": row.get("tool_advantage_class"),
    }
    return record


def iter_classified(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(input_dir.glob("shard_*/classified.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def export_dataset(
    *,
    input_dir: Path,
    output_path: Path,
    classes: tuple[str, ...] = DEFAULT_CLASSES,
) -> dict[str, Any]:
    rows = iter_classified(input_dir)
    selected = [row for row in rows if row.get("tool_advantage_class") in classes]
    cleaned = [clean_unified_record(row) for row in selected]
    write_jsonl(output_path, cleaned)

    class_counts = Counter(str(row.get("tool_advantage_class")) for row in selected)
    source_counts = Counter(str(row.get("mix_source")) for row in selected)
    data_type_counts = Counter(str(row.get("data_type")) for row in selected)
    missing_gt = sum(1 for row in cleaned if not row["labels"]["gt_intervals"])
    nonempty_zoomin = sum(1 for row in cleaned if row["zoomin_intervals"])
    report = {
        "input_dir": str(input_dir),
        "output_path": str(output_path),
        "classes": list(classes),
        "total_input": len(rows),
        "total_output": len(cleaned),
        "class_counts": dict(class_counts),
        "source_counts": dict(source_counts),
        "data_type_counts": dict(data_type_counts),
        "missing_gt_intervals": int(missing_gt),
        "nonempty_zoomin_intervals": int(nonempty_zoomin),
    }
    write_json(output_path.with_suffix(output_path.suffix + ".report.json"), report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export tool-advantage classified MCQ samples as unified RL JSONL."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing shard_*/classified.jsonl.",
    )
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASSES),
        help="tool_advantage_class values to export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = export_dataset(
        input_dir=args.input_dir,
        output_path=args.output_path,
        classes=tuple(args.classes),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
