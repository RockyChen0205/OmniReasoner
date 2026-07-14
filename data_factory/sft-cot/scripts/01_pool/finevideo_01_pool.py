#!/usr/bin/env python3
"""
Purpose: Sample FineVideo training candidates from the FineVideo Step1 dedup pool and resolve the local video path for each QA.

Main logic:
- Read finevideo_deduped.jsonl (or equivalent QA-level JSONL)
- Reproducible random sampling (seed)
- For each record, write video_path = join(video_root, name_template)

Input:
- --input: finevideo_deduped.jsonl
- --output: finevideo_pool.jsonl
- --video_root: Video file root (required)

Output:
- finevideo_pool.jsonl: Each line adds video_path on top of the original fields
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List


def build_video_path(video_id: str, video_root: Path, name_template: str) -> str:
    """name_template 使用 {video_id} 占位，例如 '{video_id}.mp4'。"""
    name = name_template.format(video_id=video_id)
    root = video_root.resolve()
    resolved = (video_root / name).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"resolved path escapes video_root: {resolved}") from exc
    return str(resolved)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sample FineVideo QA rows for online CoT"
    )
    parser.add_argument("--input", required=True, help="finevideo_deduped.jsonl")
    parser.add_argument("--output", required=True, help="finevideo_pool.jsonl")
    parser.add_argument(
        "--total", type=int, default=3000, help="Number of QA rows to sample"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--video_root", required=True, help="Root directory containing video files"
    )
    parser.add_argument(
        "--video_name_template",
        default="{video_id}.mp4",
        help="Filename template relative to video_root, must include {video_id}",
    )
    args = parser.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        print(f"ERROR: input not found: {inp}", file=sys.stderr)
        return 1

    video_root = Path(args.video_root)
    rows: List[Dict[str, Any]] = []
    with inp.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)

    print(f"Loaded {len(rows)} rows from {inp}")
    if args.total > len(rows):
        print(
            f"WARNING: requested {args.total} but only {len(rows)} available; using all"
        )
        n = len(rows)
    else:
        n = args.total

    rng = random.Random(args.seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    picked = [rows[i] for i in indices[:n]]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped_missing_video_id = 0
    skipped_invalid_video_path = 0
    with out.open("w", encoding="utf-8") as fo:
        for row in picked:
            vid = str(row.get("video_id") or row.get("source_video_id") or "").strip()
            if not vid:
                skipped_missing_video_id += 1
                continue
            try:
                vp = build_video_path(vid, video_root, args.video_name_template)
            except ValueError as exc:
                skipped_invalid_video_path += 1
                print(f"WARNING: skip row due to invalid video path: {exc}")
                continue
            out_row = dict(row)
            out_row["video_path"] = vp
            fo.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {written} rows to {out}")
    if skipped_missing_video_id:
        print(f"Skipped {skipped_missing_video_id} rows: missing video_id")
    if skipped_invalid_video_path:
        print(f"Skipped {skipped_invalid_video_path} rows: invalid resolved video_path")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
