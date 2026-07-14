#!/usr/bin/env python3
"""
Purpose: Merge coldstart SFT multi-source accepted data into a single training JSONL

Main logic:
- Read the six input files for CG-Bench, AVQA-R1, and FineVideo keep_high/keep_mid
- Optionally append the two self_curated keep_high/keep_mid input files
- Deduplicate by sample id and perform basic field validation
- Rewrite messages per prompt-protocol-v2 (system core + stage user action) before writing the merged output
- Stream the merged JSONL and statistics JSON for use in SFT training

Input:
- --cgbench_high: Path to CG-Bench keep_high.jsonl
- --cgbench_mid: Path to CG-Bench keep_mid.jsonl
- --avqa_high: Path to AVQA-R1 keep_high.jsonl
- --avqa_mid: Path to AVQA-R1 keep_mid.jsonl
- --finevideo_high: Path to FineVideo keep_high.jsonl
- --finevideo_mid: Path to FineVideo keep_mid.jsonl
- --self_curated_high: Optional, path to self_curated keep_high.jsonl
- --self_curated_mid: Optional, path to self_curated keep_mid.jsonl
- --output: Path to the merged output JSONL
- --stats_output: Path to the statistics output JSON (default: same dir/name as output)

Output:
- [coldstart_sft.jsonl]: coldstart merged training data (line-by-line JSON)
- [coldstart_sft.stats.json]: Input/output counts, dedup and field-validation statistics
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Import shared protocol constants from the sft-cot prompts module.
_prompts_dir = str(Path(__file__).resolve().parents[2] / "prompts")
if _prompts_dir not in sys.path:
    sys.path.insert(0, _prompts_dir)
from sft_protocol import (
    MCQ_TASK_POST_PROMPT,
    PROMPT_PROTOCOL_CORE,
    STAGE1_USER_INSTRUCTION,
    STAGE2_USER_INSTRUCTION,
    SYSTEM_CORE_PROMPT,
)


@dataclass(frozen=True)
class InputSource:
    name: str
    path: Path


REQUIRED_FIELDS = {"id", "dataset_type", "problem_type", "messages"}


def _first_text_index(content: list[dict]) -> Optional[int]:
    for idx, part in enumerate(content):
        if isinstance(part, dict) and part.get("type") == "text":
            return idx
    return None


def _inject_stage1_user_instruction(text: str) -> str:
    if text.startswith(STAGE1_USER_INSTRUCTION):
        return text
    return f"{STAGE1_USER_INSTRUCTION}\n\n{text}"


def _inject_stage2_user_instruction(text: str) -> str:
    if STAGE2_USER_INSTRUCTION in text:
        return text
    return f"{text}\n{STAGE2_USER_INSTRUCTION}"


def _inject_mcq_post_prompt(text: str) -> str:
    if MCQ_TASK_POST_PROMPT in text:
        return text
    return f"{text}\n\n{MCQ_TASK_POST_PROMPT}"


def _normalize_problem_type(problem_type: object) -> str:
    return str(problem_type).strip().lower().replace(" ", "_")


def apply_prompt_protocol_v2(record: dict) -> dict:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return record
    is_multiple_choice = (
        _normalize_problem_type(record.get("problem_type", "")) == "multiple_choice"
    )

    # system turn
    first_msg = messages[0]
    if first_msg.get("role") == "system":
        content = first_msg.get("content")
        if isinstance(content, list):
            idx = _first_text_index(content)
            if idx is not None:
                content[idx]["text"] = SYSTEM_CORE_PROMPT

    # stage1 user turn: first user message
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        idx = _first_text_index(content)
        if idx is None:
            continue
        text = str(content[idx].get("text", ""))
        new_text = _inject_stage1_user_instruction(text)
        if is_multiple_choice:
            new_text = _inject_mcq_post_prompt(new_text)
        content[idx]["text"] = new_text
        break

    # stage2 user turn: second user message if present
    user_seen = 0
    for msg in messages:
        if msg.get("role") != "user":
            continue
        user_seen += 1
        if user_seen != 2:
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            break
        idx = _first_text_index(content)
        if idx is None:
            break
        text = str(content[idx].get("text", ""))
        content[idx]["text"] = _inject_stage2_user_instruction(text)
        break

    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build coldstart SFT merged dataset")
    parser.add_argument(
        "--cgbench_high",
        default="data_factory/sft-cot/output/cgbench_hindsight/fused/keep_high.jsonl",
    )
    parser.add_argument(
        "--cgbench_mid",
        default="data_factory/sft-cot/output/cgbench_hindsight/fused/keep_mid.jsonl",
    )
    parser.add_argument(
        "--avqa_high",
        default="data_factory/sft-cot/output/avqa_r1/fused/keep_high.jsonl",
    )
    parser.add_argument(
        "--avqa_mid",
        default="data_factory/sft-cot/output/avqa_r1/fused/keep_mid.jsonl",
    )
    parser.add_argument(
        "--finevideo_high",
        default="data_factory/sft-cot/output/finevideo_hindsight/fused/keep_high.jsonl",
    )
    parser.add_argument(
        "--finevideo_mid",
        default="data_factory/sft-cot/output/finevideo_hindsight/fused/keep_mid.jsonl",
    )
    parser.add_argument(
        "--self_curated_high",
        default="",
        help="可选：self_curated keep_high.jsonl 路径；为空则不合入 self_curated",
    )
    parser.add_argument(
        "--self_curated_mid",
        default="",
        help="可选：self_curated keep_mid.jsonl 路径；为空则不合入 self_curated",
    )
    parser.add_argument(
        "--output",
        default="data_factory/sft-cot/coldstart_sft_v1.jsonl",
    )
    parser.add_argument(
        "--stats_output",
        default="",
        help="可选：统计 JSON 输出路径；默认自动推导为 <output>.stats.json",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已存在的输出文件",
    )
    parser.add_argument(
        "--dedup_by_id",
        action="store_true",
        help="按 id 去重（默认关闭，保留输入原始条数口径）",
    )
    return parser.parse_args()


def resolve_stats_path(output_path: Path, stats_arg: str) -> Path:
    if stats_arg:
        return Path(stats_arg)
    return output_path.with_suffix(output_path.suffix + ".stats.json")


def validate_record(record: dict) -> list[str]:
    issues: list[str] = []

    missing = REQUIRED_FIELDS - record.keys()
    if missing:
        issues.append(f"missing_fields={sorted(missing)}")

    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        issues.append("messages_not_nonempty_list")

    has_video = bool(record.get("video_path"))
    has_image_audio = bool(record.get("image_path")) and bool(record.get("audio_path"))
    if not has_video and not has_image_audio:
        issues.append("missing_media_path(video_path or image_path+audio_path)")

    return issues


def stream_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as file_obj:
        for line_no, line in enumerate(file_obj, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                yield line_no, json.loads(text), ""
            except json.JSONDecodeError as exc:
                yield line_no, None, str(exc)


def ensure_parent_exists(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_optional_source(
    sources: list[InputSource], name: str, path_str: str
) -> None:
    path_text = str(path_str).strip()
    if path_text:
        sources.append(InputSource(name, Path(path_text)))


def main() -> None:
    args = parse_args()

    sources = [
        InputSource("cgbench_keep_high", Path(args.cgbench_high)),
        InputSource("cgbench_keep_mid", Path(args.cgbench_mid)),
        InputSource("avqa_keep_high", Path(args.avqa_high)),
        InputSource("avqa_keep_mid", Path(args.avqa_mid)),
        InputSource("finevideo_keep_high", Path(args.finevideo_high)),
        InputSource("finevideo_keep_mid", Path(args.finevideo_mid)),
    ]
    append_optional_source(sources, "self_curated_keep_high", args.self_curated_high)
    append_optional_source(sources, "self_curated_keep_mid", args.self_curated_mid)

    output_path = Path(args.output)
    stats_path = resolve_stats_path(output_path, args.stats_output)

    for source in sources:
        if not source.path.exists():
            raise FileNotFoundError(f"input not found: {source.path}")

    if (output_path.exists() or stats_path.exists()) and not args.overwrite:
        raise FileExistsError(
            "output/stats already exist; rerun with --overwrite or choose new paths"
        )

    ensure_parent_exists(output_path)
    ensure_parent_exists(stats_path)

    seen_ids: set[str] = set()
    source_kept = Counter()
    source_invalid = Counter()
    source_duplicate_observed = Counter()
    source_duplicate_dropped = Counter()
    dataset_type_counts = Counter()
    problem_type_counts = Counter()

    json_decode_errors = 0
    invalid_reasons = Counter()
    total_read = 0
    total_kept = 0

    with output_path.open("w", encoding="utf-8") as out_file:
        for source in sources:
            print(f"[read] {source.name}: {source.path}")
            for line_no, record, error in stream_jsonl(source.path):
                total_read += 1
                if error:
                    json_decode_errors += 1
                    source_invalid[source.name] += 1
                    invalid_reasons["json_decode_error"] += 1
                    print(f"  - skip {source.name}:{line_no} json error: {error}")
                    continue

                record_id = str(record.get("id", "")).strip()
                if not record_id:
                    source_invalid[source.name] += 1
                    invalid_reasons["missing_or_empty_id"] += 1
                    print(f"  - skip {source.name}:{line_no} missing id")
                    continue

                if record_id in seen_ids:
                    source_duplicate_observed[source.name] += 1
                    if args.dedup_by_id:
                        source_duplicate_dropped[source.name] += 1
                        invalid_reasons["duplicate_id"] += 1
                        continue

                issues = validate_record(record)
                if issues:
                    source_invalid[source.name] += 1
                    for issue in issues:
                        invalid_reasons[issue] += 1
                    print(f"  - skip {source.name}:{line_no} invalid: {issues}")
                    continue

                seen_ids.add(record_id)
                source_kept[source.name] += 1
                dataset_type_counts[str(record.get("dataset_type", "unknown"))] += 1
                problem_type_counts[str(record.get("problem_type", "unknown"))] += 1

                record = apply_prompt_protocol_v2(record)

                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_kept += 1

    stats = {
        "schema": "coldstart_sft_v1.merge_stats.v1",
        "inputs": {source.name: str(source.path) for source in sources},
        "output": str(output_path),
        "total_read": total_read,
        "total_kept": total_kept,
        "json_decode_errors": json_decode_errors,
        "source_kept": dict(source_kept),
        "source_invalid": dict(source_invalid),
        "source_duplicate_observed": dict(source_duplicate_observed),
        "source_duplicate_dropped": dict(source_duplicate_dropped),
        "dedup_by_id": args.dedup_by_id,
        "dataset_type_counts": dict(dataset_type_counts),
        "problem_type_counts": dict(problem_type_counts),
        "invalid_reasons": dict(invalid_reasons),
        "prompt_protocol": "prompt-protocol-v2",
    }

    with stats_path.open("w", encoding="utf-8") as stats_file:
        json.dump(stats, stats_file, ensure_ascii=False, indent=2)
        stats_file.write("\n")

    print("\n[done]")
    print(f"  output: {output_path}")
    print(f"  stats:  {stats_path}")
    print(f"  kept:   {total_kept}")


if __name__ == "__main__":
    main()
