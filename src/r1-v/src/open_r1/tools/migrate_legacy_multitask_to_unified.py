"""
Purpose: Migrate legacy multi-task (anomaly + composition) data into the unified v1 schema.

Main logic:
- Read legacy anomaly metadata and composition MCQ data
- Unify problem types to multiple_choice/open_ended/anomaly_detection
- Generate simplified labels (correct_answer/anomaly/gt_intervals/tgt)
- Output JSONL unified v1 samples

Input:
- --anomaly_dataset_path: Legacy anomaly metadata path (nullable)
- --composition_dataset_path: Legacy composition MCQ path (nullable)
- --output_path: Output unified JSONL path

Output:
- unified_dataset.jsonl: One unified v1 sample per line
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from open_r1.dataset_protocol import normalize_and_flatten


def _load_json_or_jsonl(path: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        return records


def _format_mcq_question(mcq: dict[str, Any]) -> str:
    question = mcq.get("mcq_question", mcq.get("original_question", ""))
    option_a = mcq.get("option_a", "")
    option_b = mcq.get("option_b", "")
    option_c = mcq.get("option_c", "")
    option_d = mcq.get("option_d", "")
    return (
        f"{question}\n\n"
        f"Options:\n"
        f"A. {option_a}\n"
        f"B. {option_b}\n"
        f"C. {option_c}\n"
        f"D. {option_d}"
    )


def _load_legacy_anomaly_samples(
    anomaly_dataset_path: str | None,
) -> list[dict[str, Any]]:
    if not anomaly_dataset_path or not os.path.exists(anomaly_dataset_path):
        return []

    payload = _load_json_or_jsonl(anomaly_dataset_path)
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        raw_samples = payload["samples"]
    elif isinstance(payload, list):
        raw_samples = payload
    else:
        raw_samples = []

    base_dir = os.path.dirname(anomaly_dataset_path)
    output: list[dict[str, Any]] = []
    for sample in raw_samples:
        if not isinstance(sample, dict):
            continue
        anomaly_type = sample.get("anomaly_type")
        anomaly_start = sample.get("anomaly_start_time")
        anomaly_end = sample.get("anomaly_end_time")
        if not isinstance(anomaly_type, str):
            continue
        if not isinstance(anomaly_start, (int, float)) or not isinstance(
            anomaly_end, (int, float)
        ):
            continue

        video_path = sample.get("output_video", "")
        if not video_path:
            sid = int(sample.get("sample_id", 0))
            video_path = f"sample_{sid:06d}_{anomaly_type}.mp4"
        if not os.path.isabs(video_path):
            video_path = os.path.join(base_dir, video_path)

        output.append(
            {
                "schema_version": "v1",
                "path": video_path,
                "duration": float(sample.get("duration", 0.0)),
                "problem": "Identify the anomaly type and its time range in the video.",
                "problem_type": "anomaly_detection",
                "solution": (
                    f"<answer>type={anomaly_type}; interval=[{float(anomaly_start):.1f}, "
                    f"{float(anomaly_end):.1f}]</answer>"
                ),
                "data_type": "anomaly",
                "labels": {
                    "correct_answer": None,
                    "anomaly": {
                        "type": anomaly_type,
                        "start": float(anomaly_start),
                        "end": float(anomaly_end),
                    },
                    "gt_intervals": [[float(anomaly_start), float(anomaly_end)]],
                    "tgt": None,
                },
                "zoomin_intervals": [],
            }
        )
    return output


def _load_legacy_composition_samples(
    composition_dataset_path: str | None,
) -> list[dict[str, Any]]:
    if not composition_dataset_path or not os.path.exists(composition_dataset_path):
        return []

    payload = _load_json_or_jsonl(composition_dataset_path)
    if not isinstance(payload, list):
        return []

    videos_dir = os.path.join(os.path.dirname(composition_dataset_path), "videos")
    output: list[dict[str, Any]] = []

    for sample in payload:
        if not isinstance(sample, dict):
            continue
        mcq_questions = sample.get("mcq_questions", [])
        if not isinstance(mcq_questions, list):
            continue

        video_path = sample.get("merged_video_full_path", "")
        if not video_path:
            merged_video_path = sample.get("merged_video_path", "")
            if merged_video_path:
                video_path = os.path.join(videos_dir, merged_video_path)

        for mcq in mcq_questions:
            if not isinstance(mcq, dict):
                continue
            segment_start = float(mcq.get("segment_start_time", 0.0))
            segment_end = float(mcq.get("segment_end_time", 0.0))
            correct_answer = str(mcq.get("correct_answer", "")).strip().upper() or None

            output.append(
                {
                    "schema_version": "v1",
                    "path": video_path,
                    "duration": float(sample.get("total_duration", 0.0)),
                    "problem": _format_mcq_question(mcq),
                    "problem_type": "multiple_choice",
                    "solution": f"<answer>{correct_answer or ''}</answer>",
                    "data_type": "composition",
                    "labels": {
                        "correct_answer": correct_answer,
                        "anomaly": None,
                        "gt_intervals": [[segment_start, segment_end]],
                        "tgt": None,
                    },
                    "zoomin_intervals": [],
                }
            )

    return output


def migrate_legacy_multitask_to_unified(
    anomaly_dataset_path: str | None,
    composition_dataset_path: str | None,
    output_path: str,
) -> int:
    records: list[dict[str, Any]] = []
    records.extend(_load_legacy_anomaly_samples(anomaly_dataset_path))
    records.extend(_load_legacy_composition_samples(composition_dataset_path))

    normalized = [normalize_and_flatten(record) for record in records]

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for record in normalized:
            f.write(json.dumps(record) + "\n")
    return len(normalized)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate legacy multi-task data to unified v1"
    )
    parser.add_argument("--anomaly_dataset_path", type=str, default=None)
    parser.add_argument("--composition_dataset_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    count = migrate_legacy_multitask_to_unified(
        anomaly_dataset_path=args.anomaly_dataset_path,
        composition_dataset_path=args.composition_dataset_path,
        output_path=args.output_path,
    )
    print(f"Migrated {count} samples to {args.output_path}")


if __name__ == "__main__":
    main()
