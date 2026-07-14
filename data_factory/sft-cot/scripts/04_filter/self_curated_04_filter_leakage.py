#!/usr/bin/env python3
"""
Purpose: Run deterministic leakage detection on self_curated hindsight outputs (whether GT info leaked into the student-side CoT).

Main logic:
- Read full.jsonl (hindsight output) and detect leak patterns in the assistant text per sample
- Rules:
  1) gt_interval_leak: CoT contains a number pair that almost exactly matches a GT interval endpoint
  2) teacher_keyword_leak: CoT contains words like "supervision" / "ground truth" / "reference" that should only be visible to the teacher
  3) correct_answer_verbatim_leak (composition): CoT contains "reference answer" / "correct answer is X"
  4) gt_type_leak (anomaly): CoT contains "reference type"-style phrasing
- Output leak_pass.ndjson + leak_reject.ndjson, with structure aligned to 41 hard filter
- Default policy:
  - `gt_interval_leak` is only a soft flag (kept in features, not directly rejected)
  - `teacher_keyword_leak` / `correct_answer_verbatim_leak` are still hard rejects

Input:
- --input_jsonl: full.jsonl (output of script 30)
- --output_dir: Output directory

Output:
- [output_dir]/leakage/leak_pass.ndjson
- [output_dir]/leakage/leak_reject.ndjson
- [output_dir]/leakage/leak_stats.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                yield line_no, obj


def get_assistant_texts(messages: List[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    for msg in messages:
        if str(msg.get("role", "")).strip().lower() != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and str(part.get("type", "")) == "text":
                    out.append(str(part.get("text", "")))
    return out


TEACHER_KEYWORDS = re.compile(
    r"\b(supervision|ground[- ]?truth|reference\s+answer|reference\s+interval|"
    r"reference\s+type|hidden\s+label|teacher[- ]?only|for\s+supervision)\b",
    re.IGNORECASE,
)

CORRECT_ANSWER_PATTERN = re.compile(
    r"\b(correct\s+answer\s+is|the\s+answer\s+is\s+known|"
    r"given\s+that\s+the\s+answer\s+is|we\s+know\s+the\s+answer)\b",
    re.IGNORECASE,
)


def _number_variants(val: float, tolerance: float = 0.3) -> Set[str]:
    variants: Set[str] = set()
    for v in [val, round(val, 1), round(val, 0), int(val)]:
        variants.add(f"{float(v):.1f}")
        variants.add(f"{float(v):.2f}")
        variants.add(str(int(v)) if float(v) == int(v) else "")
        variants.add(str(float(v)))
    variants.discard("")
    return variants


def check_gt_interval_leak(
    texts: List[str],
    gt_intervals: List[List[float]],
    tolerance: float = 0.5,
) -> Optional[str]:
    """Check if assistant CoT contains near-exact GT interval endpoints."""
    if not gt_intervals:
        return None

    all_text = " ".join(texts).lower()
    for iv in gt_intervals:
        if not isinstance(iv, (list, tuple)) or len(iv) < 2:
            continue
        start, end = float(iv[0]), float(iv[1])
        start_strs = _number_variants(start, tolerance)
        end_strs = _number_variants(end, tolerance)

        for s_str in start_strs:
            for e_str in end_strs:
                pattern = re.compile(
                    rf"\[?\s*{re.escape(s_str)}\s*[,\-–]\s*{re.escape(e_str)}\s*\]?"
                )
                if pattern.search(all_text):
                    # This is expected inside <interval> or <answer> tags — only flag if in <think>
                    think_blocks = re.findall(r"<think>(.*?)</think>", all_text, re.DOTALL)
                    for tb in think_blocks:
                        if pattern.search(tb):
                            return f"GT interval [{start}, {end}] found verbatim in <think>: matched [{s_str}, {e_str}]"
    return None


def check_teacher_keyword_leak(texts: List[str]) -> Optional[str]:
    """Check if assistant CoT contains teacher-only vocabulary."""
    for text in texts:
        think_blocks = re.findall(r"<think>(.*?)</think>", text, re.DOTALL)
        for tb in think_blocks:
            m = TEACHER_KEYWORDS.search(tb)
            if m:
                return f"Teacher keyword in <think>: '{m.group()}'"
    return None


def check_correct_answer_leak(texts: List[str]) -> Optional[str]:
    """Check if assistant CoT explicitly states 'correct answer is X' etc."""
    for text in texts:
        think_blocks = re.findall(r"<think>(.*?)</think>", text, re.DOTALL)
        for tb in think_blocks:
            m = CORRECT_ANSWER_PATTERN.search(tb)
            if m:
                return f"Correct answer assertion in <think>: '{m.group()}'"
    return None


def detect_leakage(sample: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    """Run all leakage checks. Returns (list of reject reasons, extra features dict)."""
    reasons: List[str] = []
    extra: Dict[str, Any] = {}

    messages = sample.get("messages")
    if not isinstance(messages, list):
        return reasons, extra

    asst_texts = get_assistant_texts(messages)
    if not asst_texts:
        return reasons, extra

    gt_intervals = sample.get("gt_intervals")
    if isinstance(gt_intervals, list):
        leak = check_gt_interval_leak(asst_texts, gt_intervals)
        if leak:
            reasons.append("gt_interval_leak")
            extra["gt_interval_leak_detail"] = leak

    kw_leak = check_teacher_keyword_leak(asst_texts)
    if kw_leak:
        reasons.append("teacher_keyword_leak")
        extra["teacher_keyword_leak_detail"] = kw_leak

    ca_leak = check_correct_answer_leak(asst_texts)
    if ca_leak:
        reasons.append("correct_answer_verbatim_leak")
        extra["correct_answer_verbatim_leak_detail"] = ca_leak

    return reasons, extra


def parse_csv_reasons(raw: str) -> Set[str]:
    out: Set[str] = set()
    for x in (raw or "").split(","):
        r = str(x).strip()
        if r:
            out.add(r)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="self_curated leakage 检测（确定性规则）")
    p.add_argument("--input_jsonl", type=str, required=True, help="hindsight full.jsonl")
    p.add_argument("--output_dir", type=str, default=None, help="默认为 input 同级目录")
    p.add_argument(
        "--soft_reasons",
        type=str,
        default="gt_interval_leak",
        help="命中后仅打标不拒绝（逗号分隔），默认: gt_interval_leak",
    )
    args = p.parse_args()

    input_path = Path(args.input_jsonl)
    if args.output_dir:
        out_dir = Path(args.output_dir) / "leakage"
    else:
        out_dir = input_path.parent / "leakage"
    out_dir.mkdir(parents=True, exist_ok=True)

    pass_path = out_dir / "leak_pass.ndjson"
    reject_path = out_dir / "leak_reject.ndjson"
    stats_path = out_dir / "leak_stats.json"

    soft_reasons = parse_csv_reasons(args.soft_reasons)
    stats = {
        "total": 0,
        "pass": 0,
        "reject": 0,
        "reject_reasons": {},
        "soft_flag_reasons": {},
    }

    with open(pass_path, "w", encoding="utf-8") as f_pass, \
         open(reject_path, "w", encoding="utf-8") as f_reject:

        for line_no, sample in iter_jsonl(input_path):
            sid = str(sample.get("id", "")).strip()
            stats["total"] += 1

            detected_reasons, extra = detect_leakage(sample)
            hard_reasons = [r for r in detected_reasons if r not in soft_reasons]
            soft_flags = [r for r in detected_reasons if r in soft_reasons]
            ok = len(hard_reasons) == 0

            payload = {
                "id": sid,
                "line_no": line_no,
                "leakage_filter": {
                    "status": "pass" if ok else "reject",
                    "reasons": hard_reasons,
                    "soft_flags": soft_flags,
                    "features": extra,
                    "checked_at": utc_now_iso(),
                },
                "sample": sample,
            }
            line = json.dumps(payload, ensure_ascii=False) + "\n"

            if ok:
                f_pass.write(line)
                stats["pass"] += 1
                for r in soft_flags:
                    stats["soft_flag_reasons"][r] = stats["soft_flag_reasons"].get(r, 0) + 1
            else:
                f_reject.write(line)
                stats["reject"] += 1
                for r in hard_reasons:
                    stats["reject_reasons"][r] = stats["reject_reasons"].get(r, 0) + 1

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"[leakage] total={stats['total']}  pass={stats['pass']}  reject={stats['reject']}")
    print(f"[leakage] reject_reasons={json.dumps(stats['reject_reasons'])}")
    print(f"[leakage] soft_flag_reasons={json.dumps(stats['soft_flag_reasons'])}")
    print(f"[leakage] output → {out_dir}")


if __name__ == "__main__":
    main()
