#!/usr/bin/env python3
"""
Purpose: Build the full / sampled pool for self_curated from anomaly + composition upstream, for hindsight generation to consume.

Main logic:
- anomaly: Read 00_small.json + 01_large.json ({"config":{}, "samples":[...]})
  - target=0 -> include all; target>0 -> include all small + random-sample from large to fill the gap
- composition: Read long_video_dataset_mcq_filtered.json and expand to MCQ rows
  - Use the id set from 00_large.json / 01_small.json to map size_bucket
  - target=0 -> include all; target>0 -> stratified sampling (allocate quota by large/small MCQ count ratio)
- Output a unified pool JSONL + audit statistics (JSON + Markdown)

Input:
- --anomaly_small: anomaly 00_small.json
- --anomaly_large: anomaly 01_large.json
- --composition_mcq: composition long_video_dataset_mcq_filtered.json
- --composition_large_ids: composition 00_large.json (id set only)
- --composition_small_ids: composition 01_small.json (id set only)
- --anomaly_video_root: anomaly video root (output_video prefix)
- --composition_video_root: composition video root (merged_video_path prefix)
- --anomaly_target / --composition_target: Target count per side (default: 4500)
- --seed: Random seed
- --output_dir: Output directory

Output:
- [output_dir]/self_curated_pool.jsonl: Unified sampling pool
- [output_dir]/stats.json: Machine-readable statistics
- [output_dir]/stats.md: Human-readable report
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_anomaly_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "samples" in data:
        return data["samples"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unexpected anomaly JSON structure in {path}")


def load_composition_ids(path: str) -> Set[int]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ids: Set[int] = set()
    items = data if isinstance(data, list) else data.get("samples", data)
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and "id" in item:
                ids.add(int(item["id"]))
    return ids


def load_composition_mcq(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def segment_description(segments: List[Dict[str, Any]], seg_idx: int) -> str:
    if seg_idx < 0 or seg_idx >= len(segments):
        return ""
    seg = segments[seg_idx]
    meta = seg.get("metadata") or {}
    desc = (meta.get("description") or "").strip()
    if desc:
        return desc
    return (meta.get("title") or "").strip()


def passes_audio_window(
    sample: Dict[str, Any],
    audio_cap_sec: float,
    min_audio_window_sec: float,
    audio_sensitive_types: Set[str],
) -> bool:
    """Return True iff this anomaly sample's audible window fits the model.

    Drops audio-bearing anomaly types when:
    - anomaly_start_time >= audio_cap_sec: nothing audible fits the cap
    - effective audible window [start_time, min(end, audio_cap)] < min_audio_window_sec
    Non-audio types (video_only) always pass.
    """
    anom_type = str(sample.get("anomaly_type", "audio_only"))
    if anom_type not in audio_sensitive_types:
        return True
    start_t = float(sample.get("anomaly_start_time", 0.0))
    if start_t >= audio_cap_sec:
        return False
    end_t = float(sample.get("anomaly_end_time", 0.0))
    audible_end = min(end_t, audio_cap_sec) if end_t > 0 else audio_cap_sec
    window = audible_end - start_t
    return window >= min_audio_window_sec


def build_anomaly_pool_row(
    sample: Dict[str, Any],
    size_bucket: str,
    video_root: str,
) -> Dict[str, Any]:
    sample_id = int(sample["sample_id"])
    output_video = str(sample.get("output_video", ""))
    video_path = os.path.join(video_root, output_video) if video_root else output_video
    start_t = float(sample.get("anomaly_start_time", 0.0))
    end_t = float(sample.get("anomaly_end_time", 0.0))
    duration = float(sample.get("duration", 0.0))
    anomaly_type = str(sample.get("anomaly_type", "audio_only"))

    return {
        "id": f"anomaly:{sample_id}",
        "dataset_type": "anomaly",
        "problem_type": "anomaly_detection",
        "size_bucket": size_bucket,
        "video_path": video_path,
        "duration": duration,
        "gt_intervals": [[start_t, end_t]],
        "anomaly_type": anomaly_type,
        "anomaly_start_time": start_t,
        "anomaly_end_time": end_t,
        "main_video": str(sample.get("main_video", "")),
    }


def build_composition_pool_row(
    video_entry: Dict[str, Any],
    mcq: Dict[str, Any],
    mcq_idx: int,
    size_bucket: str,
    video_root: str,
) -> Dict[str, Any]:
    vid = int(video_entry["id"])
    merged_video = str(video_entry.get("merged_video_path", ""))
    video_path = os.path.join(video_root, merged_video) if video_root else merged_video
    duration = float(video_entry.get("total_duration", 0.0))

    seg_start = float(mcq.get("segment_start_time", 0.0))
    seg_end = float(mcq.get("segment_end_time", 0.0))

    choices = [
        str(mcq.get("option_a", "")),
        str(mcq.get("option_b", "")),
        str(mcq.get("option_c", "")),
        str(mcq.get("option_d", "")),
    ]
    correct = str(mcq.get("correct_answer", "A")).strip().upper()
    question = str(mcq.get("mcq_question", ""))

    seg_idx = int(mcq.get("segment_idx", 0))
    segments = video_entry.get("segments", [])
    seg_desc = segment_description(segments, seg_idx)

    return {
        "id": f"composition:{vid}_{mcq_idx}",
        "dataset_type": "composition",
        "problem_type": "multiple_choice",
        "size_bucket": size_bucket,
        "video_path": video_path,
        "duration": duration,
        "gt_intervals": [[seg_start, seg_end]],
        "question": question,
        "choices": choices,
        "correct_answer": correct,
        "segment_description": seg_desc,
        "segment_idx": seg_idx,
        "num_segments": int(video_entry.get("num_segments", 0)),
        "video_id_in_segment": str(mcq.get("video_id", "")),
    }


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> int:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
    return len(rows)


def write_json(path: Path, obj: Any) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_md(path: Path, text: str) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def main() -> None:
    p = argparse.ArgumentParser(description="self_curated 全量/抽样池构建（default=全量）")

    p.add_argument(
        "--anomaly_small",
        default="data_factory/video_construction/anomaly/output/dataset_merged/00_small.json",
    )
    p.add_argument(
        "--anomaly_large",
        default="data_factory/video_construction/anomaly/output/dataset_merged/01_large.json",
    )
    p.add_argument(
        "--composition_mcq",
        default="data_factory/video_construction/composition/output/finevideo_long_video_dataset/long_video_dataset_mcq_filtered.json",
    )
    p.add_argument(
        "--composition_large_ids",
        default="data_factory/video_construction/composition/output/finevideo_long_video_dataset/00_large.json",
    )
    p.add_argument(
        "--composition_small_ids",
        default="data_factory/video_construction/composition/output/finevideo_long_video_dataset/01_small.json",
    )
    p.add_argument(
        "--anomaly_video_root",
        default="",
        help="anomaly output_video 前缀目录；空则原样写入 output_video basename",
    )
    p.add_argument(
        "--composition_video_root",
        default="",
        help="composition merged_video_path 前缀目录；空则原样写入 basename",
    )
    p.add_argument("--anomaly_target", type=int, default=0, help="0=全量")
    p.add_argument("--composition_target", type=int, default=0, help="0=全量")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--audio_cap_sec",
        type=float,
        default=300.0,
        help=(
            "Audio upper bound in seconds. Anomaly samples whose audio start_time >= this "
            "value are dropped (model cannot process that much audio)."
        ),
    )
    p.add_argument(
        "--min_audio_window_sec",
        type=float,
        default=10.0,
        help=(
            "Minimum effective audio window in seconds. Anomaly samples whose [start_time, audio_cap] "
            "window is shorter than this value are dropped."
        ),
    )
    p.add_argument(
        "--audio_sensitive_types",
        default="audio_only,both,audio_visual",
        help="Comma-separated anomaly types subject to the audio constraint (default: all audio-bearing types).",
    )
    p.add_argument(
        "--output_dir",
        default="data_factory/sft-cot/output/self_curated_pool",
    )

    args = p.parse_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)

    # ── Anomaly ──────────────────────────────────────────────────────────
    print("[anomaly] loading small …")
    anom_small = load_anomaly_json(args.anomaly_small)
    print(f"[anomaly] small: {len(anom_small)}")

    print("[anomaly] loading large …")
    anom_large = load_anomaly_json(args.anomaly_large)
    print(f"[anomaly] large: {len(anom_large)}")

    anom_pool: List[Dict[str, Any]] = []
    anom_dropped_audio: List[Dict[str, Any]] = []
    audio_sensitive_types = {
        t.strip() for t in args.audio_sensitive_types.split(",") if t.strip()
    }
    for s in anom_small:
        if passes_audio_window(s, args.audio_cap_sec, args.min_audio_window_sec, audio_sensitive_types):
            anom_pool.append(build_anomaly_pool_row(s, "small", args.anomaly_video_root))
        else:
            anom_dropped_audio.append(s)

    anom_target = args.anomaly_target
    if anom_target <= 0:
        for s in anom_large:
            if passes_audio_window(s, args.audio_cap_sec, args.min_audio_window_sec, audio_sensitive_types):
                anom_pool.append(build_anomaly_pool_row(s, "large", args.anomaly_video_root))
            else:
                anom_dropped_audio.append(s)
    else:
        remaining = max(0, anom_target - len(anom_small))
        if remaining > 0 and len(anom_large) > 0:
            sampled_large = rng.sample(anom_large, min(remaining, len(anom_large)))
            for s in sampled_large:
                if passes_audio_window(s, args.audio_cap_sec, args.min_audio_window_sec, audio_sensitive_types):
                    anom_pool.append(build_anomaly_pool_row(s, "large", args.anomaly_video_root))
                else:
                    anom_dropped_audio.append(s)

    rng.shuffle(anom_pool)
    target_label = "ALL" if anom_target <= 0 else str(anom_target)
    print(
        f"[anomaly] pool: {len(anom_pool)} (target {target_label}, "
        f"audio_dropped: {len(anom_dropped_audio)}, "
        f"cap={args.audio_cap_sec}s, min_window={args.min_audio_window_sec}s)"
    )

    # ── Composition ──────────────────────────────────────────────────────
    print("[composition] loading mcq_filtered …")
    comp_entries = load_composition_mcq(args.composition_mcq)
    print(f"[composition] videos: {len(comp_entries)}")

    large_ids = load_composition_ids(args.composition_large_ids)
    small_ids = load_composition_ids(args.composition_small_ids)
    print(f"[composition] large_ids: {len(large_ids)}, small_ids: {len(small_ids)}")

    comp_large_rows: List[Dict[str, Any]] = []
    comp_small_rows: List[Dict[str, Any]] = []
    for entry in comp_entries:
        vid = int(entry["id"])
        bucket = "large" if vid in large_ids else ("small" if vid in small_ids else "unknown")
        mcqs = entry.get("mcq_questions", [])
        for qi, mcq in enumerate(mcqs):
            row = build_composition_pool_row(entry, mcq, qi, bucket, args.composition_video_root)
            if bucket == "large":
                comp_large_rows.append(row)
            else:
                comp_small_rows.append(row)

    total_comp = len(comp_large_rows) + len(comp_small_rows)
    print(f"[composition] MCQs: large={len(comp_large_rows)}, small={len(comp_small_rows)}, total={total_comp}")

    target = args.composition_target
    if target <= 0 or total_comp <= target:
        comp_pool = comp_large_rows + comp_small_rows
    else:
        ratio_small = len(comp_small_rows) / total_comp if total_comp > 0 else 0.0
        small_quota = max(1, int(round(target * ratio_small)))
        large_quota = target - small_quota

        if small_quota > len(comp_small_rows):
            small_quota = len(comp_small_rows)
            large_quota = target - small_quota
        if large_quota > len(comp_large_rows):
            large_quota = len(comp_large_rows)
            small_quota = target - large_quota

        sampled_small = rng.sample(comp_small_rows, min(small_quota, len(comp_small_rows)))
        sampled_large = rng.sample(comp_large_rows, min(large_quota, len(comp_large_rows)))
        comp_pool = sampled_small + sampled_large

    rng.shuffle(comp_pool)
    print(f"[composition] pool: {len(comp_pool)} (target {target})")

    # ── Merge & write ────────────────────────────────────────────────────
    full_pool = anom_pool + comp_pool
    rng.shuffle(full_pool)

    pool_path = out_dir / "self_curated_pool.jsonl"
    n = write_jsonl(pool_path, full_pool)
    print(f"[output] wrote {n} rows → {pool_path}")

    # ── Stats ────────────────────────────────────────────────────────────
    type_counter = Counter(r["dataset_type"] for r in full_pool)
    bucket_counter = Counter((r["dataset_type"], r["size_bucket"]) for r in full_pool)

    stats = {
        "seed": args.seed,
        "anomaly_target": args.anomaly_target,
        "composition_target": args.composition_target,
        "anomaly_universe": {"small": len(anom_small), "large": len(anom_large)},
        "composition_universe": {"large_mcq": len(comp_large_rows), "small_mcq": len(comp_small_rows)},
        "audio_constraint": {
            "cap_sec": args.audio_cap_sec,
            "min_window_sec": args.min_audio_window_sec,
            "sensitive_types": sorted(audio_sensitive_types),
            "dropped_count": len(anom_dropped_audio),
        },
        "pool_total": n,
        "pool_by_type": dict(type_counter),
        "pool_by_type_bucket": {f"{k[0]}_{k[1]}": v for k, v in sorted(bucket_counter.items())},
    }
    write_json(out_dir / "stats.json", stats)

    md_lines = [
        "# self_curated Pool Stats",
        "",
        f"- Seed: {args.seed}",
        f"- Total: **{n}**",
        "",
        "## By dataset_type",
        "",
        "| type | count |",
        "|------|-------|",
    ]
    for t in ["anomaly", "composition"]:
        md_lines.append(f"| {t} | {type_counter.get(t, 0)} |")
    md_lines += [
        "",
        "## By type + size_bucket",
        "",
        "| type | bucket | count |",
        "|------|--------|-------|",
    ]
    for (t, b), c in sorted(bucket_counter.items()):
        md_lines.append(f"| {t} | {b} | {c} |")
    md_lines += [
        "",
        "## Universe",
        "",
        f"- anomaly small: {len(anom_small)}, large: {len(anom_large)}",
        f"- composition large MCQ: {len(comp_large_rows)}, small MCQ: {len(comp_small_rows)}",
    ]

    write_md(out_dir / "stats.md", "\n".join(md_lines) + "\n")
    print(f"[output] stats → {out_dir / 'stats.json'}, {out_dir / 'stats.md'}")
    print("[done]")


if __name__ == "__main__":
    main()
