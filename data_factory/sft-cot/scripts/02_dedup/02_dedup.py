#!/usr/bin/env python3
"""
Purpose: Deduplicate FineVideo and CG-Bench based on prior small/large artifacts, and filter out anomaly audio-only samples longer than 5 minutes.

Main logic:
- Read anomaly insertion 00_small/01_large, removing samples with audio_only and duration>300s
- Read multi-segment composition 01_small/00_large, extracting the set of already-used FineVideo video_ids
- Use the above indices to deduplicate the FineVideo step1 pool and CG-Bench, outputting deduped/duplicates and statistics report

Input:
- --anomaly_small: anomaly insertion small JSON
- --anomaly_large: anomaly insertion large JSON
- --multi_segment_small: multi-segment small JSON
- --multi_segment_large: multi-segment large JSON
- --finevideo_input_jsonl: Cleaned FineVideo input (default: step1 pass pool)
- --cgbench_input_json: CG-Bench base data (with video_uid)
- --output_dir: Output directory for dedup artifacts

Output:
- [anomaly_filtered/00_small.json]: Filtered anomaly small
- [anomaly_filtered/01_large.json]: Filtered anomaly large
- [anomaly_filtered/audio_only_gt5min_removed.jsonl]: Removed anomaly details
- [finevideo/finevideo_deduped.jsonl]: Deduplicated FineVideo
- [finevideo/finevideo_duplicates.jsonl]: FineVideo duplicate hits
- [cgbench/cgbench_deduped.json]: Deduplicated CG-Bench
- [cgbench/cgbench_duplicates.json]: CG-Bench duplicate hits
- [indices/anomaly_kept_main_video_ids.txt]: Index of CG-Bench video IDs touched by kept anomaly samples
- [indices/multi_segment_used_finevideo_ids.txt]: Index of FineVideo video IDs used by multi-segment
- [reports/dedup_report.json]: Reproducible statistics report
- [reports/dedup_report.md]: Human-readable report
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    ensure_parent(path)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
            count += 1
    return count


def parse_video_id_from_path(path_value: Any) -> str:
    if not isinstance(path_value, str):
        return ""
    base = path_value.strip().rsplit("/", 1)[-1]
    if base.endswith(".mp4"):
        return base[:-4]
    return base


def normalize_id(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = value.strip()
    if s.endswith(".mp4"):
        s = s[:-4]
    if s.endswith(".json"):
        s = s[:-5]
    return s


def load_samples_from_anomaly_file(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    obj = load_json(path)
    if not isinstance(obj, dict) or "samples" not in obj or not isinstance(obj["samples"], list):
        raise ValueError(f"Invalid anomaly json format: {path}")
    return obj, obj["samples"]


@dataclass
class AnomalyFilterResult:
    output_obj: Dict[str, Any]
    kept_samples: List[Dict[str, Any]]
    removed_samples: List[Dict[str, Any]]


def filter_anomaly_audio_only_gt5min(input_obj: Dict[str, Any], samples: List[Dict[str, Any]]) -> AnomalyFilterResult:
    kept: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    for row in samples:
        anomaly_type = row.get("anomaly_type")
        duration = row.get("duration")
        duration_value = float(duration) if isinstance(duration, (int, float)) else None
        if anomaly_type == "audio_only" and duration_value is not None and duration_value > 300.0:
            removed.append(row)
        else:
            kept.append(row)

    out = dict(input_obj)
    out["samples"] = kept
    return AnomalyFilterResult(output_obj=out, kept_samples=kept, removed_samples=removed)


def extract_multi_segment_used_finevideo_ids(paths: List[Path]) -> Set[str]:
    used_ids: Set[str] = set()
    for path in paths:
        rows = load_json(path)
        if not isinstance(rows, list):
            raise ValueError(f"Invalid multi-segment json format: {path}")
        for sample in rows:
            if not isinstance(sample, dict):
                continue
            segments = sample.get("segments", [])
            if not isinstance(segments, list):
                continue
            for seg in segments:
                if not isinstance(seg, dict):
                    continue
                video_id = normalize_id(seg.get("video_id"))
                if video_id:
                    used_ids.add(video_id)
                metadata = seg.get("metadata")
                if isinstance(metadata, dict):
                    original_json_filename = normalize_id(metadata.get("original_json_filename"))
                    if original_json_filename:
                        used_ids.add(original_json_filename)
    return used_ids


def extract_main_video_ids(samples: List[Dict[str, Any]]) -> Set[str]:
    ids: Set[str] = set()
    for row in samples:
        mv = parse_video_id_from_path(row.get("main_video"))
        if mv:
            ids.add(mv)
    return ids


def write_sorted_ids(path: Path, ids: Set[str]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        for vid in sorted(ids):
            f.write(vid)
            f.write("\n")


def dedup_finevideo_jsonl(input_path: Path, output_path: Path, dup_path: Path, used_video_ids: Set[str]) -> Dict[str, Any]:
    ensure_parent(output_path)
    ensure_parent(dup_path)

    input_count = 0
    kept_count = 0
    dup_count = 0
    kept_video_ids: Set[str] = set()
    dup_video_ids: Set[str] = set()

    with input_path.open("r", encoding="utf-8") as fin, \
            output_path.open("w", encoding="utf-8") as fkeep, \
            dup_path.open("w", encoding="utf-8") as fdup:
        for line_no, line in enumerate(fin, start=1):
            text = line.strip()
            if not text:
                continue
            input_count += 1
            row = json.loads(text)
            video_id = normalize_id(row.get("source_video_id") or row.get("video_id"))
            if video_id in used_video_ids:
                dup_count += 1
                dup_video_ids.add(video_id)
                record = {
                    "duplicate_reason": "used_in_composition",
                    "matched_video_id": video_id,
                    "line_no": line_no,
                    "record": row,
                }
                fdup.write(json.dumps(record, ensure_ascii=False))
                fdup.write("\n")
            else:
                kept_count += 1
                if video_id:
                    kept_video_ids.add(video_id)
                fkeep.write(json.dumps(row, ensure_ascii=False))
                fkeep.write("\n")

    return {
        "input_count": input_count,
        "kept_count": kept_count,
        "duplicate_count": dup_count,
        "kept_video_id_count": len(kept_video_ids),
        "duplicate_video_id_count": len(dup_video_ids),
    }


def dedup_cgbench_json(input_path: Path, output_path: Path, dup_path: Path, used_video_ids: Set[str]) -> Dict[str, Any]:
    rows = load_json(input_path)
    if not isinstance(rows, list):
        raise ValueError(f"Invalid CG-Bench json format: {input_path}")

    kept: List[Dict[str, Any]] = []
    dups: List[Dict[str, Any]] = []
    kept_video_ids: Set[str] = set()
    dup_video_ids: Set[str] = set()

    for row in rows:
        if not isinstance(row, dict):
            continue
        video_uid = normalize_id(row.get("video_uid"))
        if video_uid in used_video_ids:
            dup_video_ids.add(video_uid)
            dups.append(
                {
                    "duplicate_reason": "used_in_anomaly_insertion_filtered",
                    "matched_video_id": video_uid,
                    "record": row,
                }
            )
        else:
            kept.append(row)
            if video_uid:
                kept_video_ids.add(video_uid)

    write_json(output_path, kept)
    write_json(dup_path, dups)

    return {
        "input_count": len(rows),
        "kept_count": len(kept),
        "duplicate_count": len(dups),
        "kept_video_id_count": len(kept_video_ids),
        "duplicate_video_id_count": len(dup_video_ids),
    }


def render_report_md(report: Dict[str, Any]) -> str:
    anomaly = report["anomaly_filter"]
    finevideo = report["finevideo_dedup"]
    cgbench = report["cgbench_dedup"]
    ids = report["index_sizes"]
    return "\n".join(
        [
            "# Dedup Report",
            "",
            f"- generated_at: {report['generated_at_utc']}",
            "",
            "## Anomaly Filter (audio_only duration > 300s)",
            f"- input_samples: {anomaly['input_samples']}",
            f"- removed_samples: {anomaly['removed_samples']}",
            f"- kept_samples: {anomaly['kept_samples']}",
            f"- removed_ratio: {anomaly['removed_ratio']:.6f}",
            "",
            "## Index Sizes",
            f"- anomaly_kept_main_video_ids: {ids['anomaly_kept_main_video_ids']}",
            f"- multi_segment_used_finevideo_ids: {ids['multi_segment_used_finevideo_ids']}",
            "",
            "## FineVideo Dedup",
            f"- input_count: {finevideo['input_count']}",
            f"- duplicate_count: {finevideo['duplicate_count']}",
            f"- kept_count: {finevideo['kept_count']}",
            f"- duplicate_ratio: {finevideo['duplicate_ratio']:.6f}",
            "",
            "## CG-Bench Dedup",
            f"- input_count: {cgbench['input_count']}",
            f"- duplicate_count: {cgbench['duplicate_count']}",
            f"- kept_count: {cgbench['kept_count']}",
            f"- duplicate_ratio: {cgbench['duplicate_ratio']:.6f}",
            "",
        ]
    ).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dedup stage inputs for SFT CoT pipeline")
    parser.add_argument(
        "--anomaly_small",
        type=Path,
        default=Path("data_factory/video_construction/anomaly/output/dataset_merged/00_small.json"),
        help="Path to anomaly small json",
    )
    parser.add_argument(
        "--anomaly_large",
        type=Path,
        default=Path("data_factory/video_construction/anomaly/output/dataset_merged/01_large.json"),
        help="Path to anomaly large json",
    )
    parser.add_argument(
        "--multi_segment_small",
        type=Path,
        default=Path("data_factory/video_construction/composition/output/finevideo_long_video_dataset/01_small.json"),
        help="Path to multi-segment small json",
    )
    parser.add_argument(
        "--multi_segment_large",
        type=Path,
        default=Path("data_factory/video_construction/composition/output/finevideo_long_video_dataset/00_large.json"),
        help="Path to multi-segment large json",
    )
    parser.add_argument(
        "--finevideo_input_jsonl",
        type=Path,
        default=Path("data_factory/sft-cot/output/step1/pool_hard_filtered.jsonl"),
        help="Path to cleaned FineVideo jsonl input",
    )
    parser.add_argument(
        "--cgbench_input_json",
        type=Path,
        default=Path("data_factory/miscs/cg-bench_info/cgbench.json"),
        help="Path to CG-Bench input json",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data_factory/sft-cot/output/dedup_stage_inputs"),
        help="Output directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1) anomaly small/large filter (audio_only & duration>300)
    a_small_obj, a_small_samples = load_samples_from_anomaly_file(args.anomaly_small)
    a_large_obj, a_large_samples = load_samples_from_anomaly_file(args.anomaly_large)

    filtered_small = filter_anomaly_audio_only_gt5min(a_small_obj, a_small_samples)
    filtered_large = filter_anomaly_audio_only_gt5min(a_large_obj, a_large_samples)

    anomaly_filtered_small_path = out / "anomaly_filtered/00_small.json"
    anomaly_filtered_large_path = out / "anomaly_filtered/01_large.json"
    anomaly_removed_path = out / "anomaly_filtered/audio_only_gt5min_removed.jsonl"

    write_json(anomaly_filtered_small_path, filtered_small.output_obj)
    write_json(anomaly_filtered_large_path, filtered_large.output_obj)
    removed_rows = filtered_small.removed_samples + filtered_large.removed_samples
    write_jsonl(anomaly_removed_path, removed_rows)

    anomaly_kept_samples = filtered_small.kept_samples + filtered_large.kept_samples
    anomaly_kept_video_ids = extract_main_video_ids(anomaly_kept_samples)

    # 2) build multi-segment used finevideo video ids
    multi_used_finevideo_ids = extract_multi_segment_used_finevideo_ids(
        [args.multi_segment_small, args.multi_segment_large]
    )

    write_sorted_ids(out / "indices/anomaly_kept_main_video_ids.txt", anomaly_kept_video_ids)
    write_sorted_ids(out / "indices/multi_segment_used_finevideo_ids.txt", multi_used_finevideo_ids)

    # 3) dedup finevideo step1 pool by multi-segment used ids
    finevideo_stats = dedup_finevideo_jsonl(
        input_path=args.finevideo_input_jsonl,
        output_path=out / "finevideo/finevideo_deduped.jsonl",
        dup_path=out / "finevideo/finevideo_duplicates.jsonl",
        used_video_ids=multi_used_finevideo_ids,
    )

    # 4) dedup cgbench by anomaly (after filter) used ids
    cgbench_stats = dedup_cgbench_json(
        input_path=args.cgbench_input_json,
        output_path=out / "cgbench/cgbench_deduped.json",
        dup_path=out / "cgbench/cgbench_duplicates.json",
        used_video_ids=anomaly_kept_video_ids,
    )

    anomaly_input_count = len(a_small_samples) + len(a_large_samples)
    anomaly_removed_count = len(removed_rows)
    anomaly_kept_count = len(anomaly_kept_samples)

    report = {
        "generated_at_utc": utc_now_iso(),
        "input_paths": {
            "anomaly_small": str(args.anomaly_small),
            "anomaly_large": str(args.anomaly_large),
            "multi_segment_small": str(args.multi_segment_small),
            "multi_segment_large": str(args.multi_segment_large),
            "finevideo_input_jsonl": str(args.finevideo_input_jsonl),
            "cgbench_input_json": str(args.cgbench_input_json),
        },
        "output_dir": str(out),
        "rules": {
            "anomaly_filter": "drop anomaly_type=audio_only AND duration>300s",
            "finevideo_dedup_key": "source_video_id(video-level) against multi-segment used video ids",
            "cgbench_dedup_key": "video_uid(video-level) against anomaly kept main_video ids",
        },
        "index_sizes": {
            "anomaly_kept_main_video_ids": len(anomaly_kept_video_ids),
            "multi_segment_used_finevideo_ids": len(multi_used_finevideo_ids),
        },
        "anomaly_filter": {
            "input_samples": anomaly_input_count,
            "removed_samples": anomaly_removed_count,
            "kept_samples": anomaly_kept_count,
            "removed_ratio": (anomaly_removed_count / anomaly_input_count) if anomaly_input_count else 0.0,
        },
        "finevideo_dedup": {
            **finevideo_stats,
            "duplicate_ratio": (finevideo_stats["duplicate_count"] / finevideo_stats["input_count"])
            if finevideo_stats["input_count"]
            else 0.0,
        },
        "cgbench_dedup": {
            **cgbench_stats,
            "duplicate_ratio": (cgbench_stats["duplicate_count"] / cgbench_stats["input_count"])
            if cgbench_stats["input_count"]
            else 0.0,
        },
    }

    write_json(out / "reports/dedup_report.json", report)
    ensure_parent(out / "reports/dedup_report.md")
    with (out / "reports/dedup_report.md").open("w", encoding="utf-8") as f:
        f.write(render_report_md(report))

    print("[DONE] dedup completed")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
