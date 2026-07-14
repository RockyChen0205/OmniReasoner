#!/usr/bin/env python3
"""
Purpose: Apply hard rule filtering to AVQA R1 image-audio CoT trajectories (3-turn single stage).

Main logic:
- Read full.jsonl line by line (from avqa_image_audio_sft.py)
- Check: 3-turn topology, think/answer tag structure, minimum think length, answer correctness
- Append-only output of hard_pass / hard_reject, with checkpoint resume

Input:
- --input_jsonl: AVQA full.jsonl to filter
- --output_dir: Output directory (writes to <output_dir>/hard/)

Output:
- [hard/hard_pass.ndjson]: Passed samples
- [hard/hard_reject.ndjson]: Rejected samples
- [hard/checkpoint.hard.json]: Checkpoint
- [hard/hard_stats.json]: Statistics summary
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROLE_TOPOLOGY_3TURN = ["system", "user", "assistant"]

THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL | re.IGNORECASE)
INTERVAL_RE = re.compile(r"<interval>", flags=re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-z0-9']+")

REJECT_MISSING_FIELDS = "missing_required_fields"
REJECT_TOPOLOGY = "invalid_topology"
REJECT_TAG_STRUCTURE = "invalid_tag_structure"
REJECT_EMPTY_THINK = "empty_think"
REJECT_SHORT_THINK = "short_think"
REJECT_HIGH_REPETITION = "high_think_repetition"
REJECT_ANSWER_MISMATCH = "answer_mismatch_correct"
REJECT_EMPTY_ANSWER = "empty_answer"


@dataclass
class HardConfig:
    input_jsonl: str
    output_dir: str
    min_think_chars: int
    max_think_repetition_ratio: float
    reject_on_high_repetition: bool
    forbid_empty_think: bool
    reject_on_missing_fields: bool
    checkpoint_interval: int
    max_samples: int
    resume: bool


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def parse_bool(v: Any, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"1", "true", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "no", "n", "off"}:
            return False
    return default


def get_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if str(item.get("type")) == "text":
                chunks.append(str(item.get("text", "")))
        return "\n".join(chunks)
    return ""


def extract_single_think(text: str) -> Optional[str]:
    m = THINK_RE.findall(text or "")
    if len(m) != 1:
        return None
    return m[0].strip()


def count_tags(text: str) -> Tuple[int, int, int]:
    """Returns (think_count, interval_count, answer_count)."""
    return (
        len(THINK_RE.findall(text or "")),
        len(INTERVAL_RE.findall(text or "")),
        len(ANSWER_RE.findall(text or "")),
    )


def repetition_ratio(text: str) -> float:
    words = WORD_RE.findall((text or "").lower())
    if not words:
        return 0.0
    uniq = len(set(words))
    return max(0.0, 1.0 - (float(uniq) / float(len(words))))


def validate_sample(
    sample: Dict[str, Any], cfg: HardConfig
) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    extra: Dict[str, Any] = {}

    sid = str(sample.get("id", "")).strip()
    problem_type = str(sample.get("problem_type", "")).strip()
    correct_answer = str(sample.get("correct_answer", "")).strip()
    messages = sample.get("messages")
    is_mcq = problem_type == "multiple_choice"

    missing: List[str] = []
    if not sid:
        missing.append("id")
    if not correct_answer:
        missing.append("correct_answer")
    if not isinstance(messages, list) or len(messages) < 3:
        missing.append("messages")

    if missing and cfg.reject_on_missing_fields:
        reasons.append(REJECT_MISSING_FIELDS)
        extra["missing_fields"] = missing
        return False, reasons, extra

    roles = [
        str(m.get("role", "")) if isinstance(m, dict) else ""
        for m in (messages or [])
    ]
    if roles[:3] != ROLE_TOPOLOGY_3TURN:
        reasons.append(REJECT_TOPOLOGY)

    assistant_text = ""
    if isinstance(messages, list) and len(messages) >= 3:
        msg = messages[2]
        if isinstance(msg, dict) and str(msg.get("role")) == "assistant":
            assistant_text = get_text_content(msg.get("content"))

    think_body = extract_single_think(assistant_text)
    t_count, i_count, a_count = count_tags(assistant_text)

    if not (t_count == 1 and a_count == 1 and i_count == 0):
        reasons.append(REJECT_TAG_STRUCTURE)

    if cfg.forbid_empty_think and not think_body:
        reasons.append(REJECT_EMPTY_THINK)

    if think_body is not None and len(think_body) < cfg.min_think_chars:
        reasons.append(REJECT_SHORT_THINK)

    rep = repetition_ratio(think_body or "")
    high_rep = rep > cfg.max_think_repetition_ratio
    if high_rep and cfg.reject_on_high_repetition:
        reasons.append(REJECT_HIGH_REPETITION)

    answers = ANSWER_RE.findall(assistant_text or "")
    pred_answer = answers[0].strip() if answers else ""

    if not pred_answer:
        reasons.append(REJECT_EMPTY_ANSWER)
    elif is_mcq:
        if pred_answer.upper() != correct_answer.upper():
            reasons.append(REJECT_ANSWER_MISMATCH)

    extra.update(
        {
            "problem_type": problem_type,
            "think_chars": len(think_body or ""),
            "think_repetition_ratio": round(rep, 4),
            "high_repetition_hit": high_rep,
            "pred_answer": pred_answer[:200],
            "correct_answer": correct_answer[:200],
            "is_mcq": is_mcq,
        }
    )
    return len(reasons) == 0, sorted(set(reasons)), extra


def iter_jsonl(path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                yield line_no, obj


def load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {
            "step_name": "filter_avqa_cot_hard_rules",
            "updated_at": utc_now_iso(),
            "last_line_no": 0,
            "stats": {
                "processed": 0,
                "passed": 0,
                "rejected": 0,
                "reasons": {},
            },
        }
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hard-rule CoT filter for AVQA R1 image-audio SFT outputs"
    )
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--min_think_chars", type=int, default=80)
    parser.add_argument("--max_think_repetition_ratio", type=float, default=0.38)
    parser.add_argument("--reject_on_high_repetition", default=None)
    parser.add_argument("--forbid_empty_think", default=None)
    parser.add_argument("--reject_on_missing_fields", default=None)
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = HardConfig(
        input_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        min_think_chars=int(args.min_think_chars),
        max_think_repetition_ratio=float(args.max_think_repetition_ratio),
        reject_on_high_repetition=parse_bool(args.reject_on_high_repetition, False),
        forbid_empty_think=parse_bool(args.forbid_empty_think, True),
        reject_on_missing_fields=parse_bool(args.reject_on_missing_fields, True),
        checkpoint_interval=max(1, int(args.checkpoint_interval)),
        max_samples=max(0, int(args.max_samples)),
        resume=bool(args.resume),
    )

    input_path = Path(cfg.input_jsonl)
    if not input_path.exists():
        raise FileNotFoundError(f"input_jsonl not found: {input_path}")

    base = Path(cfg.output_dir) / "hard"
    base.mkdir(parents=True, exist_ok=True)
    pass_path = base / "hard_pass.ndjson"
    reject_path = base / "hard_reject.ndjson"
    checkpoint_path = base / "checkpoint.hard.json"
    stats_path = base / "hard_stats.json"

    if not cfg.resume:
        for p in [pass_path, reject_path, checkpoint_path, stats_path]:
            if p.exists():
                raise RuntimeError(
                    f"output exists: {p}; rerun with --resume or clean outputs"
                )

    state = (
        load_checkpoint(checkpoint_path)
        if cfg.resume
        else load_checkpoint(Path("__none__"))
    )
    last_line = int(state.get("last_line_no", 0)) if cfg.resume else 0
    stats = (
        state.get("stats", {})
        if cfg.resume
        else {"processed": 0, "passed": 0, "rejected": 0, "reasons": {}}
    )
    reason_dist = (
        stats.get("reasons", {})
        if isinstance(stats.get("reasons"), dict)
        else {}
    )

    processed_this_run = 0
    with pass_path.open("a", encoding="utf-8") as f_pass, reject_path.open(
        "a", encoding="utf-8"
    ) as f_rej:
        for line_no, sample in iter_jsonl(input_path):
            if line_no <= last_line:
                continue
            ok, reasons, extra = validate_sample(sample, cfg)
            sid = str(sample.get("id", f"line:{line_no}"))

            payload = {
                "id": sid,
                "line_no": line_no,
                "hard_filter": {
                    "status": "pass" if ok else "reject",
                    "reasons": reasons,
                    "features": extra,
                    "checked_at": utc_now_iso(),
                },
                "sample": sample,
            }

            if ok:
                f_pass.write(json.dumps(payload, ensure_ascii=False) + "\n")
                stats["passed"] = int(stats.get("passed", 0)) + 1
            else:
                f_rej.write(json.dumps(payload, ensure_ascii=False) + "\n")
                stats["rejected"] = int(stats.get("rejected", 0)) + 1
                for r in reasons:
                    reason_dist[r] = int(reason_dist.get(r, 0)) + 1

            stats["processed"] = int(stats.get("processed", 0)) + 1
            processed_this_run += 1

            state = {
                "step_name": "filter_avqa_cot_hard_rules",
                "updated_at": utc_now_iso(),
                "last_line_no": line_no,
                "stats": {
                    "processed": int(stats.get("processed", 0)),
                    "passed": int(stats.get("passed", 0)),
                    "rejected": int(stats.get("rejected", 0)),
                    "reasons": reason_dist,
                },
                "config": {
                    "min_think_chars": cfg.min_think_chars,
                    "max_think_repetition_ratio": cfg.max_think_repetition_ratio,
                    "reject_on_high_repetition": cfg.reject_on_high_repetition,
                    "forbid_empty_think": cfg.forbid_empty_think,
                    "reject_on_missing_fields": cfg.reject_on_missing_fields,
                },
            }
            if processed_this_run % cfg.checkpoint_interval == 0:
                atomic_write_json(checkpoint_path, state)

            if cfg.max_samples > 0 and processed_this_run >= cfg.max_samples:
                break

    atomic_write_json(checkpoint_path, state)
    atomic_write_json(
        stats_path,
        {
            "step_name": "filter_avqa_cot_hard_rules",
            "updated_at": utc_now_iso(),
            "input_jsonl": str(input_path),
            "output_dir": str(base),
            "stats": state["stats"],
        },
    )

    print(
        json.dumps(
            {"status": "ok", "hard_output_dir": str(base), "stats": state["stats"]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
