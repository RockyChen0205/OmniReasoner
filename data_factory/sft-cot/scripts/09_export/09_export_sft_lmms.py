#!/usr/bin/env python3
"""
Purpose: Convert pending CoT data into SFT and lmms-engine JSONL.

Main logic:
- Read CoT keep JSONL from multiple sources
- Optionally append the current base SFT data, deduplicating by id
- Produce two JSONL files: raw SFT format and lmms-engine format
- Output a statistics JSON recording source, dataset_type, problem_type, message turn count, and media type

Input:
- --base_jsonl: Optional, current base SFT data; when empty, export only the listed sources
- --output_raw: Output path for raw SFT JSONL
- --output_lmms: Output path for lmms-engine JSONL
- --stats_output: Output path for statistics JSON

Output:
- [output_raw]: SFT data preserving type=video/image/audio
- [output_lmms]: lmms-engine data converted to type=video_url/image_url/audio_url
- [stats_output]: Merge and conversion statistics
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# Import shared protocol constants from the sft-cot prompts module.
_prompts_dir = str(Path(__file__).resolve().parents[2] / "prompts")
if _prompts_dir not in sys.path:
    sys.path.insert(0, _prompts_dir)
from sft_protocol import (
    MCQ_TASK_POST_PROMPT,
    PROMPT_PROTOCOL_CORE,
    STAGE1_USER_INSTRUCTION,
    STAGE2_USER_INSTRUCTION,
)


SCHEMA_VERSION = "open_r1.sft.v2"


@dataclass(frozen=True)
class Source:
    name: str
    path: Path
    group: str
    tier: str


MERGED_SOURCES = [
    Source(
        "self_curated_missing_keep_high",
        Path("data_factory/sft-cot/output/self_curated_hindsight/fused/keep_high.jsonl"),
        "self_curated-missing",
        "keep_high",
    ),
    Source(
        "cgbench_keep_high",
        Path("data_factory/sft-cot/output/cgbench_hindsight/fused/keep_high.jsonl"),
        "cgbench",
        "keep_high",
    ),
    Source(
        "cgbench_keep_mid",
        Path("data_factory/sft-cot/output/cgbench_hindsight/fused/keep_mid.jsonl"),
        "cgbench",
        "keep_mid",
    ),
    Source(
        "finevideo_part0_keep_high",
        Path("data_factory/sft-cot/output/finevideo_part0/fused/keep_high.jsonl"),
        "finevideo-part0",
        "keep_high",
    ),
    Source(
        "finevideo_part0_keep_mid",
        Path("data_factory/sft-cot/output/finevideo_part0/fused/keep_mid.jsonl"),
        "finevideo-part0",
        "keep_mid",
    ),
    Source(
        "finevideo_part1_keep_high",
        Path("data_factory/sft-cot/output/finevideo_part1/fused/keep_high.jsonl"),
        "finevideo-part1",
        "keep_high",
    ),
    Source(
        "finevideo_part1_keep_mid",
        Path("data_factory/sft-cot/output/finevideo_part1/fused/keep_mid.jsonl"),
        "finevideo-part1",
        "keep_mid",
    ),
    Source(
        "finevideo_part2_keep_high",
        Path("data_factory/sft-cot/output/finevideo_part2/fused/keep_high.jsonl"),
        "finevideo-part2",
        "keep_high",
    ),
    Source(
        "finevideo_part2_keep_mid",
        Path("data_factory/sft-cot/output/finevideo_part2/fused/keep_mid.jsonl"),
        "finevideo-part2",
        "keep_mid",
    ),
    Source(
        "avqa_r1_keep_high",
        Path("data_factory/sft-cot/output/avqa_r1_hindsight/fused/keep_high.jsonl"),
        "avqa-r1",
        "keep_high",
    ),
    Source(
        "avqa_r1_keep_mid",
        Path("data_factory/sft-cot/output/avqa_r1_hindsight/fused/keep_mid.jsonl"),
        "avqa-r1",
        "keep_mid",
    ),
    Source(
        "reuse_keep",
        Path("data_factory/sft-cot/output/reuse/reuse.jsonl"),
        "reuse",
        "keep",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SFT and lmms-engine JSONL")
    parser.add_argument(
        "--base_jsonl",
        default="",
        help="Optional base SFT JSONL. Empty means merged-sources-only export.",
    )
    parser.add_argument("--output_raw", required=True)
    parser.add_argument("--output_lmms", required=True)
    parser.add_argument("--stats_output", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no_prompt_normalize",
        action="store_true",
        help="Do not normalize system/stage instructions before writing raw output.",
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file_obj:
        for line_no, line in enumerate(file_obj, start=1):
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            yield obj


def first_text_index(content: List[Dict[str, Any]]) -> Optional[int]:
    for idx, part in enumerate(content):
        if isinstance(part, dict) and part.get("type") == "text":
            return idx
    return None


def normalize_problem_type(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def ensure_stage1_instruction(text: str) -> str:
    if text.startswith(STAGE1_USER_INSTRUCTION):
        return text
    return f"{STAGE1_USER_INSTRUCTION}\n\n{text}"


def ensure_stage2_instruction(text: str) -> str:
    if STAGE2_USER_INSTRUCTION in text:
        return text
    return f"{text}\n{STAGE2_USER_INSTRUCTION}"


def ensure_mcq_instruction(text: str) -> str:
    if MCQ_TASK_POST_PROMPT in text:
        return text
    return f"{text}\n\n{MCQ_TASK_POST_PROMPT}"


def apply_prompt_protocol(record: Dict[str, Any]) -> Dict[str, Any]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return record

    first = messages[0]
    if isinstance(first, dict) and first.get("role") == "system":
        content = first.get("content")
        if isinstance(content, list):
            idx = first_text_index(content)
            if idx is not None:
                content[idx]["text"] = PROMPT_PROTOCOL_CORE

    is_mcq = normalize_problem_type(record.get("problem_type")) == "multiple_choice"
    user_seen = 0
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        user_seen += 1
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        idx = first_text_index(content)
        if idx is None:
            continue

        text = str(content[idx].get("text", ""))
        if user_seen == 1:
            text = ensure_stage1_instruction(text)
            if is_mcq:
                text = ensure_mcq_instruction(text)
        elif user_seen == 2:
            text = ensure_stage2_instruction(text)
        content[idx]["text"] = text

    return record


def normalize_answer_mode_topology(record: Dict[str, Any]) -> Dict[str, Any]:
    """Keep answer-mode samples as single-stage 3-turn trajectories."""
    if str(record.get("stage1_mode", "")).strip().lower() != "answer":
        return record
    messages = record.get("messages")
    if isinstance(messages, list) and len(messages) > 3:
        record["messages"] = messages[:3]
    return record


def add_file_prefix(path: str) -> str:
    text = str(path or "")
    if not text or text.startswith("file://"):
        return text
    return f"file://{text}"


def convert_content_to_lmms(content: Dict[str, Any]) -> Dict[str, Any]:
    ctype = content.get("type")
    if ctype == "video":
        out = {"type": "video_url", "video_url": {"url": add_file_prefix(content.get("video", ""))}}
        for key, value in content.items():
            if key not in {"type", "video"}:
                out[key] = value
        return out
    if ctype == "image":
        out = {"type": "image_url", "image_url": {"url": add_file_prefix(content.get("image", ""))}}
        for key, value in content.items():
            if key not in {"type", "image"}:
                out[key] = value
        return out
    if ctype == "audio":
        out = {"type": "audio_url", "audio_url": {"url": add_file_prefix(content.get("audio", ""))}}
        for key, value in content.items():
            if key not in {"type", "audio"}:
                out[key] = value
        return out
    return content


def convert_record_to_lmms(record: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(record)
    messages = out.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, list):
                msg["content"] = [
                    convert_content_to_lmms(part) if isinstance(part, dict) else part
                    for part in content
                ]

    if str(out.get("stage1_mode", "")).strip().lower() == "answer":
        messages = out.get("messages")
        if isinstance(messages, list) and len(messages) > 3:
            out["messages"] = messages[:3]

    return out


def collect_media_types(record: Dict[str, Any]) -> Counter:
    out: Counter = Counter()
    for msg in record.get("messages", []) or []:
        for part in msg.get("content", []) or []:
            if isinstance(part, dict):
                ctype = part.get("type")
                if ctype in {"video", "video_url", "image", "image_url", "audio", "audio_url"}:
                    out[str(ctype)] += 1
    return out


def validate_raw(record: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    for field in ["id", "dataset_type", "problem_type", "messages"]:
        if field not in record:
            issues.append(f"missing_{field}")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) not in {3, 5}:
        issues.append("messages_len_not_3_or_5")
    if not (record.get("video_path") or (record.get("image_path") and record.get("audio_path"))):
        issues.append("missing_media_path")
    return issues


def ensure_output_paths(paths: List[Path], overwrite: bool) -> None:
    for path in paths:
        if path.exists() and not overwrite:
            raise FileExistsError(f"output exists: {path}; rerun with --overwrite")
        path.parent.mkdir(parents=True, exist_ok=True)


def load_records(args: argparse.Namespace) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen: set[str] = set()
    stats: Dict[str, Any] = {
        "schema": "sft_lmms_build_stats.v1",
        "base_jsonl": args.base_jsonl,
        "sources": {source.name: str(source.path) for source in MERGED_SOURCES},
        "source_rows": {},
        "source_kept": {},
        "duplicate_dropped": {},
        "invalid_reasons": {},
    }
    invalid_reasons: Counter = Counter()
    source_rows: Counter = Counter()
    source_kept: Counter = Counter()
    duplicate_dropped: Counter = Counter()

    def append_from(source_name: str, path: Path, source_group: str, tier: str) -> None:
        for rec in iter_jsonl(path):
            source_rows[source_name] += 1
            rec = copy.deepcopy(rec)
            rec.setdefault("schema_version", SCHEMA_VERSION)
            rec["sft_source"] = source_name
            rec["sft_group"] = source_group
            rec["sft_tier"] = tier

            rec_id = str(rec.get("id", "")).strip()
            if not rec_id:
                invalid_reasons["missing_id"] += 1
                continue
            if rec_id in seen:
                duplicate_dropped[source_name] += 1
                continue
            issues = validate_raw(rec)
            if issues:
                for issue in issues:
                    invalid_reasons[issue] += 1
                continue

            if not args.no_prompt_normalize:
                rec = apply_prompt_protocol(rec)
            rec = normalize_answer_mode_topology(rec)
            seen.add(rec_id)
            source_kept[source_name] += 1
            records.append(rec)

    if args.base_jsonl:
        append_from("base", Path(args.base_jsonl), "base", "base")

    for source in MERGED_SOURCES:
        if not source.path.exists():
            raise FileNotFoundError(f"Merged source not found: {source.path}")
        append_from(source.name, source.path, source.group, source.tier)

    stats["source_rows"] = dict(source_rows)
    stats["source_kept"] = dict(source_kept)
    stats["duplicate_dropped"] = dict(duplicate_dropped)
    stats["invalid_reasons"] = dict(invalid_reasons)
    return records, stats


def summarize_records(records: List[Dict[str, Any]], lmms_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    dataset_type_counts = Counter()
    problem_type_counts = Counter()
    stage1_mode_counts = Counter()
    message_len_counts = Counter()
    raw_media_counts = Counter()
    lmms_media_counts = Counter()

    bad_answer_5turn = 0
    lmms_raw_media_left = 0
    for rec in records:
        dataset_type_counts[str(rec.get("dataset_type", "unknown"))] += 1
        problem_type_counts[str(rec.get("problem_type", "unknown"))] += 1
        stage1_mode_counts[str(rec.get("stage1_mode", "unknown"))] += 1
        messages = rec.get("messages", [])
        message_len_counts[str(len(messages) if isinstance(messages, list) else -1)] += 1
        raw_media_counts.update(collect_media_types(rec))
        if str(rec.get("stage1_mode", "")).strip().lower() == "answer" and len(messages) > 3:
            bad_answer_5turn += 1

    for rec in lmms_records:
        lmms_media_counts.update(collect_media_types(rec))
        for ctype in collect_media_types(rec):
            if ctype in {"video", "image", "audio"}:
                lmms_raw_media_left += 1

    return {
        "total_rows": len(records),
        "dataset_type_counts": dict(dataset_type_counts),
        "problem_type_counts": dict(problem_type_counts),
        "stage1_mode_counts": dict(stage1_mode_counts),
        "message_len_counts": dict(message_len_counts),
        "raw_media_counts": dict(raw_media_counts),
        "lmms_media_counts": dict(lmms_media_counts),
        "raw_stage1_answer_5turn_rows": bad_answer_5turn,
        "lmms_raw_media_type_left": lmms_raw_media_left,
    }


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file_obj:
        for rec in records:
            file_obj.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    output_raw = Path(args.output_raw)
    output_lmms = Path(args.output_lmms)
    stats_output = Path(args.stats_output) if args.stats_output else output_raw.with_suffix(output_raw.suffix + ".stats.json")
    ensure_output_paths([output_raw, output_lmms, stats_output], args.overwrite)

    records, stats = load_records(args)
    lmms_records = [convert_record_to_lmms(rec) for rec in records]

    write_jsonl(output_raw, records)
    write_jsonl(output_lmms, lmms_records)

    stats.update(
        {
            "output_raw": str(output_raw),
            "output_lmms": str(output_lmms),
            "prompt_normalized": not args.no_prompt_normalize,
            "summary": summarize_records(records, lmms_records),
        }
    )
    with stats_output.open("w", encoding="utf-8") as file_obj:
        json.dump(stats, file_obj, ensure_ascii=False, indent=2)
        file_obj.write("\n")

    print(
        json.dumps(
            {
                "status": "ok",
                "output_raw": str(output_raw),
                "output_lmms": str(output_lmms),
                "stats_output": str(stats_output),
                "rows": len(records),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
