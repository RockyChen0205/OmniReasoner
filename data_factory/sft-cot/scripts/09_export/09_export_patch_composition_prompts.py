"""
Purpose: Inject segment description prefixes into the first user text of composition samples in sft_cot_sft_merged.jsonl.

Main logic:
- Build a merged_video_path -> segments index from 00_large.json / 01_small.json
- Match the segment by gt_intervals[0], then take and truncate metadata.description
- Non-composition rows are written back unchanged

Input:
- --jsonl_path: Target SFT JSONL (default: data_factory/sft-cot/sft_cot_sft_merged.jsonl)
- --src_json: Composition source JSON (repeatable)
- --repo_root: Repository root for resolving repo-relative paths (default: cwd)

Output:
- Overwrites the target JSONL in place
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

DEFAULT_JSONL = "data_factory/sft-cot/sft_cot_sft_merged.jsonl"
DEFAULT_SRC_JSONS = [
    "data_factory/video_construction/composition/output/finevideo_long_video_dataset/00_large.json",
    "data_factory/video_construction/composition/output/finevideo_long_video_dataset/01_small.json",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inject segment description prefixes into the first user text of composition samples."
    )
    p.add_argument(
        "--jsonl_path",
        default=DEFAULT_JSONL,
        help="Target SFT JSONL to patch in place (default: repo-relative path).",
    )
    p.add_argument(
        "--src_json",
        action="append",
        default=None,
        help=(
            "Composition source JSON containing the merged_video_path -> segments index. "
            "Pass once per file. Defaults to the two built-in finevideo datasets."
        ),
    )
    p.add_argument(
        "--repo_root",
        default=".",
        help="Repository root used to resolve repo-relative defaults (default: cwd).",
    )
    return p.parse_args()


def resolve_repo_relative(repo_root: str, path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(repo_root, path))


def load_video_index(src_paths: list[str]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for path in src_paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for row in data:
            key = row["merged_video_path"]
            if key in out:
                raise RuntimeError(f"duplicate merged_video_path in sources: {key}")
            out[key] = row["segments"]
    return out


def truncate_description(s: str, max_len: int = 200) -> str:
    s = s.strip()
    if len(s) <= max_len:
        return s
    chunk = s[:max_len]
    best = -1
    for i, c in enumerate(chunk):
        if c in ".,":  # 句号/逗号
            best = i
    if best >= 0:
        return chunk[: best + 1].rstrip()
    sp = chunk.rfind(" ")
    if sp > 40:
        return chunk[:sp].rstrip()
    return chunk.rstrip()


def _num_eq(a: Any, b: Any) -> bool:
    return float(a) == float(b)


def _segment_text_for_prompt(seg: dict[str, Any]) -> str:
    """Use metadata.description; if empty, fall back to title (source data may omit description)."""
    meta = seg.get("metadata") or {}
    d = (meta.get("description") or "").strip()
    if d:
        return d
    t = (meta.get("title") or "").strip()
    if t:
        return t
    return "Unknown segment."


def find_segment_description(
    segments: list[dict[str, Any]], gt_start: Any, gt_end: Any
) -> str | None:
    for seg in segments:
        if _num_eq(seg["start_time"], gt_start) and _num_eq(seg["end_time"], gt_end):
            return _segment_text_for_prompt(seg)
    return None


def extract_video_basename_from_first_user(messages: list[dict[str, Any]]) -> str | None:
    for m in messages:
        if m.get("role") != "user":
            continue
        for part in m.get("content") or []:
            if part.get("type") == "video" and part.get("video"):
                return os.path.basename(part["video"])
        break
    return None


PREFIX_TEMPLATE = """This video contains multiple unrelated segments. The following question is about a segment described as:
"{description}"

Watch the video and locate the relevant segment to get higher-resolution video frames and complete audio, then answer the question.

"""


def patch_first_user_text(text: str, description: str) -> str:
    desc = truncate_description(description)
    desc = desc.replace('"', "'")
    prefix = PREFIX_TEMPLATE.format(description=desc)
    return prefix + text


def patch_composition_record_fixed(
    obj: dict[str, Any], video_index: dict[str, list[dict[str, Any]]]
) -> tuple[dict[str, Any], str | None]:
    basename = extract_video_basename_from_first_user(obj["messages"])
    if not basename:
        return obj, "no video basename in first user message"

    segs = video_index.get(basename)
    if not segs:
        return obj, f"video not in source index: {basename}"

    gt = obj.get("gt_intervals") or []
    if not gt:
        return obj, "empty gt_intervals"
    gt_start, gt_end = gt[0][0], gt[0][1]

    desc = find_segment_description(segs, gt_start, gt_end)
    if not desc:
        return obj, f"no segment match for [{gt_start}, {gt_end}] in {basename}"

    messages = obj["messages"]
    out_msgs: list[dict[str, Any]] = []
    first_user_done = False
    for m in messages:
        if m.get("role") == "user" and not first_user_done:
            first_user_done = True
            new_parts: list[dict[str, Any]] = []
            text_patched = False
            for part in m.get("content") or []:
                if (
                    not text_patched
                    and part.get("type") == "text"
                    and "text" in part
                ):
                    new_parts.append(
                        {**part, "text": patch_first_user_text(part["text"], desc)}
                    )
                    text_patched = True
                else:
                    new_parts.append(part)
            out_msgs.append({**m, "content": new_parts})
        else:
            out_msgs.append(m)

    return {**obj, "messages": out_msgs}, None


def main() -> None:
    args = parse_args()
    src_paths = args.src_json if args.src_json else DEFAULT_SRC_JSONS
    src_paths = [resolve_repo_relative(args.repo_root, p) for p in src_paths]
    jsonl_path = resolve_repo_relative(args.repo_root, args.jsonl_path)

    video_index = load_video_index(src_paths)
    print(f"loaded {len(video_index)} merged videos from source JSONs")

    with open(jsonl_path, encoding="utf-8") as f:
        raw_lines = f.readlines()

    n_total = len(raw_lines)
    modified = 0
    errors: list[str] = []
    composition_texts_for_demo: dict[str, str] = {}  # key: 'first'|'500'|'last'
    composition_count = 0
    out_lines: list[str] = []
    # stash originals for spot check
    anomaly_line: str | None = None
    cgbench_line: str | None = None

    for i, line in enumerate(raw_lines):
        if not line.strip():
            out_lines.append(line)
            continue
        obj = json.loads(line)
        dt = obj.get("dataset_type")
        if dt == "anomaly" and anomaly_line is None:
            anomaly_line = line
        if dt == "cgbench" and cgbench_line is None:
            cgbench_line = line

        if dt != "composition":
            out_lines.append(line)
            continue

        composition_count += 1
        patched, err = patch_composition_record_fixed(obj, video_index)
        if err:
            errors.append(f"line {i+1} id={obj.get('id')}: {err}")
            out_lines.append(line)
            continue

        new_line = json.dumps(patched, ensure_ascii=False) + "\n"
        out_lines.append(new_line)
        modified += 1

    # demo: re-scan output for 1st / 500th / last composition
    cc = 0
    for line in out_lines:
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("dataset_type") != "composition":
            continue
        cc += 1
        if cc == 1:
            composition_texts_for_demo["first"] = _first_user_text_prefix(o, 500)
        if cc == 500:
            composition_texts_for_demo["500"] = _first_user_text_prefix(o, 500)
        composition_texts_for_demo["last"] = _first_user_text_prefix(o, 500)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        f.writelines(out_lines)

    print("---")
    print(f"total lines in file: {n_total}")
    print(f"composition rows (dataset_type): {composition_count}")
    print(f"modified (success): {modified}")
    if errors:
        print(f"ERRORS ({len(errors)}):")
        for e in errors[:20]:
            print(" ", e)
        if len(errors) > 20:
            print(f"  ... and {len(errors)-20} more")
        raise SystemExit(1)

    print("--- demo first 500 chars (1st / 500th / last composition) ---")
    for label in ("first", "500", "last"):
        t = composition_texts_for_demo.get(label, "")
        print(f"[{label}]\n{t}\n---")

    # verify line count
    with open(jsonl_path, encoding="utf-8") as f:
        n_after = len(f.readlines())
    print(f"lines after write: {n_after} (expect {n_total})")
    assert n_after == n_total, "line count mismatch"

    # spot check non-composition unchanged
    with open(jsonl_path, encoding="utf-8") as f:
        all_new = f.readlines()
    idx_anom = next(
        i
        for i, ln in enumerate(all_new)
        if ln.strip() and json.loads(ln).get("dataset_type") == "anomaly"
    )
    idx_cg = next(
        i
        for i, ln in enumerate(all_new)
        if ln.strip() and json.loads(ln).get("dataset_type") == "cgbench"
    )
    assert all_new[idx_anom] == anomaly_line, "anomaly line changed"
    assert all_new[idx_cg] == cgbench_line, "cgbench line changed"
    print("spot check: first anomaly line unchanged OK")
    print("spot check: first cgbench line unchanged OK")


def _first_user_text_prefix(obj: dict[str, Any], n: int) -> str:
    for m in obj["messages"]:
        if m.get("role") != "user":
            continue
        for part in m.get("content") or []:
            if part.get("type") == "text":
                return part["text"][:n]
        break
    return ""


if __name__ == "__main__":
    main()
