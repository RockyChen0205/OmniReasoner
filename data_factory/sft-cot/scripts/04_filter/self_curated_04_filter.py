#!/usr/bin/env python3
"""
Purpose: Run CoT hard rule filtering on self_curated hindsight full.jsonl, covering composition (multiple_choice / open_ended) and anomaly (structured answer) samples.

Main logic:
- Validate common fields, message topology, exactly one pair of think tags per assistant turn, CoT length, and word-level repetition rate
- Branch by dataset_type to validate MCQ <answer> or anomaly structured <answer> and <interval>
- For stage1_mode=answer samples, truncate to 3-turn after passing; append-only output + checkpoint resume

Input:
- --input_jsonl: Full hindsight trajectory (one sample dict per line)
- --output_dir: Output root (writes to <output_dir>/hard/)
- Optional thresholds: --min_think_stage1_chars (default 40), --min_think_stage2_chars (default 60),
  --max_think_repetition_ratio, --interval_tolerance, --anomaly_interval_slack_s,
  --checkpoint_interval, --max_samples, --resume

Output:
- [output_dir]/hard/hard_pass.ndjson: Passed samples (wrapper + sample)
- [output_dir]/hard/hard_reject.ndjson: Rejected samples
- [output_dir]/hard/hard_stats.json: Aggregate statistics
- [output_dir]/hard/checkpoint.hard.json: Checkpoint (separated from training data)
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


THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
INTERVAL_RE = re.compile(
    r"<interval>\s*\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]\s*</interval>",
    re.IGNORECASE,
)
MCQ_ANSWER_RE = re.compile(r"<answer>\s*([A-Za-z])\s*</answer>", re.IGNORECASE)
OPEN_ENDED_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
ANOMALY_ANSWER_RE = re.compile(
    r"<answer>\s*(type\s*=\s*(?:audio_only|video_only|both)\s*;\s*interval\s*=\s*\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\])\s*</answer>",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[A-Za-z0-9']+")
ANOMALY_TYPE_RE = re.compile(r"type\s*=\s*(audio_only|video_only|both)", re.IGNORECASE)

REJECT_MISSING_FIELDS = "missing_required_fields"
REJECT_TOPOLOGY = "invalid_topology"
REJECT_STAGE1_TAG = "invalid_stage1_tags"
REJECT_STAGE2_TAG = "invalid_stage2_tags"
REJECT_EMPTY_THINK = "empty_think"
REJECT_SHORT_THINK = "short_think"
REJECT_HIGH_REPETITION = "high_think_repetition"
REJECT_ANSWER_MISMATCH = "answer_mismatch_correct"
REJECT_BAD_INTERVAL = "invalid_interval_bounds"
REJECT_INVALID_ANOMALY_TYPE = "invalid_anomaly_type"
REJECT_INVALID_ANOMALY_INTERVAL = "invalid_anomaly_interval"
REJECT_INVALID_OPEN_ANSWER = "invalid_open_answer"


@dataclass
class HardConfig:
    input_jsonl: str
    output_dir: str
    run_name: str
    min_think_stage1_chars: int
    min_think_stage2_chars: int
    max_think_repetition_ratio: float
    interval_tolerance: float
    reject_on_high_repetition: bool
    forbid_empty_think: bool
    reject_on_missing_fields: bool
    checkpoint_interval: int
    max_samples: int
    resume: bool
    anomaly_interval_slack_s: float = 10.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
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


def get_assistant_text(messages: Any, idx: int) -> str:
    if not isinstance(messages, list) or idx >= len(messages):
        return ""
    msg = messages[idx]
    if not isinstance(msg, dict):
        return ""
    if str(msg.get("role")) != "assistant":
        return ""
    return get_text_content(msg.get("content"))


def extract_single_think(text: str) -> Optional[str]:
    m = THINK_RE.findall(text or "")
    if len(m) != 1:
        return None
    return m[0].strip()


def count_think_tags(text: str) -> int:
    return len(THINK_RE.findall(text or ""))


def repetition_ratio(text: str) -> float:
    words = WORD_RE.findall((text or "").lower())
    if not words:
        return 0.0
    uniq = len(set(words))
    return max(0.0, 1.0 - (float(uniq) / float(len(words))))


def truncate_answer_mode_to_3turn(sample: Dict[str, Any]) -> Dict[str, Any]:
    """For stage1_mode=answer, drop stage2 turns → 3-turn single-round format."""
    out = dict(sample)
    msgs = out.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 3:
        out["messages"] = list(msgs[:3])
    return out


def get_expected_anomaly_type(sample: Dict[str, Any]) -> Optional[str]:
    raw = str(sample.get("anomaly_type", "")).strip().lower()
    if raw in {"audio_only", "video_only", "both"}:
        return raw
    ca = str(sample.get("correct_answer", ""))
    m = ANOMALY_TYPE_RE.search(ca)
    if m:
        return m.group(1).strip().lower()
    return None


def parse_anomaly_answer_match(m: re.Match[str]) -> Optional[Tuple[str, float, float]]:
    """From ANOMALY_ANSWER_RE match: (type, start, end). Group 1 is full inner; groups 2,3 are floats."""
    if not m:
        return None
    inner = m.group(1)
    tm = ANOMALY_TYPE_RE.search(inner)
    if not tm:
        return None
    try:
        s = float(m.group(2))
        e = float(m.group(3))
    except (TypeError, ValueError):
        return None
    return tm.group(1).strip().lower(), s, e


def get_composition_problem_type(sample: Dict[str, Any]) -> str:
    raw = str(sample.get("problem_type", "multiple_choice")).strip().lower()
    if raw in {"multiple_choice", "open_ended"}:
        return raw
    return "multiple_choice"


def extract_open_ended_answer(text: str) -> str:
    matches = OPEN_ENDED_ANSWER_RE.findall(text or "")
    if len(matches) != 1:
        return ""
    return str(matches[0]).strip()


def validate_sample(sample: Dict[str, Any], cfg: HardConfig) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    extra: Dict[str, Any] = {}

    sid = str(sample.get("id", "")).strip()
    duration = float(sample.get("duration") or 0.0)
    stage1_mode = str(sample.get("stage1_mode", "")).strip().lower()
    dataset_type = str(sample.get("dataset_type", "")).strip().lower()
    messages = sample.get("messages")
    is_answer_mode = stage1_mode == "answer"
    tol = float(cfg.interval_tolerance)
    anomaly_tol = max(float(cfg.anomaly_interval_slack_s), tol)
    problem_type = get_composition_problem_type(sample) if dataset_type == "composition" else ""

    correct_answer_raw = str(sample.get("correct_answer", "")).strip()
    correct_mcq = (
        correct_answer_raw.upper()[:1]
        if dataset_type == "composition" and problem_type == "multiple_choice"
        else ""
    )

    missing: List[str] = []
    if not sid:
        missing.append("id")
    if duration <= 0:
        missing.append("duration")
    if stage1_mode not in {"answer", "interval"}:
        missing.append("stage1_mode")
    if dataset_type not in {"composition", "anomaly"}:
        missing.append("dataset_type")
    if not isinstance(messages, list) or len(messages) < 3:
        missing.append("messages")
    elif not is_answer_mode and len(messages) != 5:
        missing.append("messages")

    if dataset_type == "composition" and not correct_answer_raw:
        missing.append("correct_answer")
    if dataset_type == "anomaly":
        if get_expected_anomaly_type(sample) is None:
            missing.append("anomaly_type_or_parseable_correct_answer")

    if missing and cfg.reject_on_missing_fields:
        reasons.append(REJECT_MISSING_FIELDS)
        extra["missing_fields"] = missing
        return False, reasons, extra

    roles = [str(m.get("role", "")) if isinstance(m, dict) else "" for m in (messages or [])]
    if is_answer_mode:
        if roles[:3] != ["system", "user", "assistant"]:
            reasons.append(REJECT_TOPOLOGY)
    else:
        if roles != ["system", "user", "assistant", "user", "assistant"]:
            reasons.append(REJECT_TOPOLOGY)

    stage1_text = get_assistant_text(messages, 2)
    stage1_think = extract_single_think(stage1_text)
    if count_think_tags(stage1_text) != 1:
        reasons.append(REJECT_STAGE1_TAG)

    t1 = len(THINK_RE.findall(stage1_text or ""))
    i1 = len(INTERVAL_RE.findall(stage1_text or ""))
    if dataset_type == "composition":
        a1_mcq = (
            len(MCQ_ANSWER_RE.findall(stage1_text or ""))
            if problem_type == "multiple_choice"
            else len(OPEN_ENDED_ANSWER_RE.findall(stage1_text or ""))
        )
        a1_anom = 0
    else:
        a1_mcq = 0
        a1_anom = len(ANOMALY_ANSWER_RE.findall(stage1_text or ""))

    if is_answer_mode:
        if not (t1 == 1 and i1 == 0 and (a1_mcq == 1 if dataset_type == "composition" else a1_anom == 1)):
            reasons.append(REJECT_STAGE1_TAG)
    else:
        if not (t1 == 1 and i1 == 1 and a1_mcq == 0 and a1_anom == 0):
            reasons.append(REJECT_STAGE1_TAG)

    stage2_text = ""
    stage2_think: Optional[str] = None
    if not is_answer_mode:
        stage2_text = get_assistant_text(messages, 4)
        stage2_think = extract_single_think(stage2_text)
        if count_think_tags(stage2_text) != 1:
            reasons.append(REJECT_STAGE2_TAG)
        t2 = len(THINK_RE.findall(stage2_text or ""))
        i2 = len(INTERVAL_RE.findall(stage2_text or ""))
        if dataset_type == "composition":
            a2_mcq = (
                len(MCQ_ANSWER_RE.findall(stage2_text or ""))
                if problem_type == "multiple_choice"
                else len(OPEN_ENDED_ANSWER_RE.findall(stage2_text or ""))
            )
            a2_anom = 0
        else:
            a2_mcq = 0
            a2_anom = len(ANOMALY_ANSWER_RE.findall(stage2_text or ""))
        if not (t2 == 1 and i2 == 0 and (a2_mcq == 1 if dataset_type == "composition" else a2_anom == 1)):
            reasons.append(REJECT_STAGE2_TAG)

    if cfg.forbid_empty_think:
        if not stage1_think:
            reasons.append(REJECT_EMPTY_THINK)
        if not is_answer_mode and not stage2_think:
            reasons.append(REJECT_EMPTY_THINK)

    if stage1_think is not None and len(stage1_think) < cfg.min_think_stage1_chars:
        reasons.append(REJECT_SHORT_THINK)
        extra.setdefault("short_think_stage", []).append("stage1")
    if not is_answer_mode and stage2_think is not None and len(stage2_think) < cfg.min_think_stage2_chars:
        reasons.append(REJECT_SHORT_THINK)
        extra.setdefault("short_think_stage", []).append("stage2")

    if is_answer_mode:
        rep_ratio = repetition_ratio(stage1_think or "")
    else:
        rep_ratio = max(repetition_ratio(stage1_think or ""), repetition_ratio(stage2_think or ""))
    high_rep_hit = rep_ratio > cfg.max_think_repetition_ratio
    if high_rep_hit and cfg.reject_on_high_repetition:
        reasons.append(REJECT_HIGH_REPETITION)

    if stage1_mode == "interval":
        ivs = INTERVAL_RE.findall(stage1_text or "")
        if ivs:
            s = float(ivs[0][0])
            e = float(ivs[0][1])
            bounds_tol = anomaly_tol if dataset_type == "anomaly" else tol
            if not (0.0 <= s < e <= duration + bounds_tol):
                reasons.append(REJECT_BAD_INTERVAL)
                extra["stage1_interval"] = [s, e]

    if dataset_type == "composition":
        ans_text = stage1_text if is_answer_mode else stage2_text
        if problem_type == "multiple_choice":
            letters = MCQ_ANSWER_RE.findall(ans_text or "")
            pred = str(letters[0]).strip().upper() if letters else ""
            if pred and correct_mcq and pred != correct_mcq:
                reasons.append(REJECT_ANSWER_MISMATCH)
            extra.update(
                {
                    "pred_answer": pred,
                    "correct_answer": correct_mcq,
                }
            )
        else:
            pred = extract_open_ended_answer(ans_text or "")
            if not pred:
                reasons.append(REJECT_INVALID_OPEN_ANSWER)
            extra.update(
                {
                    "pred_answer": pred,
                    "correct_answer": correct_answer_raw,
                }
            )
    else:
        for label, text in (
            ("stage1", stage1_text),
            ("stage2", stage2_text),
        ):
            if not text:
                continue
            if is_answer_mode and label == "stage2":
                continue
            if not is_answer_mode and label == "stage1" and stage1_mode == "interval":
                continue
            m_ans = ANOMALY_ANSWER_RE.search(text)
            if not m_ans:
                continue
            parsed = parse_anomaly_answer_match(m_ans)
            if not parsed:
                reasons.append(REJECT_INVALID_ANOMALY_INTERVAL)
                continue
            pred_type, ps, pe = parsed
            exp = get_expected_anomaly_type(sample)
            if exp and pred_type != exp:
                reasons.append(REJECT_INVALID_ANOMALY_TYPE)
                extra["pred_anomaly_type"] = pred_type
                extra["expected_anomaly_type"] = exp
            if not (pe > ps and 0.0 <= ps <= duration + anomaly_tol and 0.0 <= pe <= duration + anomaly_tol):
                reasons.append(REJECT_INVALID_ANOMALY_INTERVAL)
                extra.setdefault("anomaly_interval_checks", []).append({"stage": label, "start": ps, "end": pe})

    extra.update(
        {
            "dataset_type": dataset_type,
            "stage1_mode": stage1_mode,
            "truncated_to_single_turn": is_answer_mode,
            "stage1_think_chars": len(stage1_think or ""),
            "stage2_think_chars": len(stage2_think or "") if not is_answer_mode else 0,
            "max_think_repetition_ratio": round(rep_ratio, 4),
            "high_think_repetition_hit": high_rep_hit,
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
            "step_name": "filter_self_curated_cot_hard_rules",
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
    parser = argparse.ArgumentParser(description="Hard-rule CoT filter for self_curated hindsight full.jsonl.")
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--run_name", default="full")
    parser.add_argument("--min_think_stage1_chars", type=int, default=40)
    parser.add_argument("--min_think_stage2_chars", type=int, default=60)
    parser.add_argument("--max_think_repetition_ratio", type=float, default=0.9)
    parser.add_argument("--interval_tolerance", type=float, default=1e-5)
    parser.add_argument("--anomaly_interval_slack_s", type=float, default=10.0)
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
        run_name=args.run_name,
        min_think_stage1_chars=max(0, int(args.min_think_stage1_chars)),
        min_think_stage2_chars=max(0, int(args.min_think_stage2_chars)),
        max_think_repetition_ratio=float(args.max_think_repetition_ratio),
        interval_tolerance=float(args.interval_tolerance),
        reject_on_high_repetition=parse_bool(args.reject_on_high_repetition, True),
        forbid_empty_think=parse_bool(args.forbid_empty_think, True),
        reject_on_missing_fields=parse_bool(args.reject_on_missing_fields, True),
        checkpoint_interval=max(1, int(args.checkpoint_interval)),
        max_samples=max(0, int(args.max_samples)),
        resume=bool(args.resume),
        anomaly_interval_slack_s=float(args.anomaly_interval_slack_s),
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
                raise RuntimeError(f"output exists: {p}; rerun with --resume or clean outputs")

    state = load_checkpoint(checkpoint_path) if cfg.resume else load_checkpoint(Path("__none__"))
    last_line = int(state.get("last_line_no", 0)) if cfg.resume else 0
    stats = state.get("stats", {}) if cfg.resume else {
        "processed": 0,
        "passed": 0,
        "rejected": 0,
        "truncated_answer_mode": 0,
        "reasons": {},
    }
    reason_dist = stats.get("reasons", {}) if isinstance(stats.get("reasons"), dict) else {}

    processed_this_run = 0
    with pass_path.open("a", encoding="utf-8") as f_pass, reject_path.open("a", encoding="utf-8") as f_rej:
        for line_no, sample in iter_jsonl(input_path):
            if line_no <= last_line:
                continue
            ok, reasons, extra = validate_sample(sample, cfg)
            sid = str(sample.get("id", f"line:{line_no}"))

            output_sample = sample
            if ok and extra.get("truncated_to_single_turn"):
                output_sample = truncate_answer_mode_to_3turn(sample)

            payload = {
                "id": sid,
                "line_no": line_no,
                "hard_filter": {
                    "status": "pass" if ok else "reject",
                    "reasons": reasons,
                    "features": extra,
                    "checked_at": utc_now_iso(),
                },
                "sample": output_sample,
            }

            if ok:
                f_pass.write(json.dumps(payload, ensure_ascii=False) + "\n")
                stats["passed"] = int(stats.get("passed", 0)) + 1
                if extra.get("truncated_to_single_turn"):
                    stats["truncated_answer_mode"] = int(stats.get("truncated_answer_mode", 0)) + 1
            else:
                f_rej.write(json.dumps(payload, ensure_ascii=False) + "\n")
                stats["rejected"] = int(stats.get("rejected", 0)) + 1
                for r in reasons:
                    reason_dist[r] = int(reason_dist.get(r, 0)) + 1

            stats["processed"] = int(stats.get("processed", 0)) + 1
            processed_this_run += 1

            state = {
                "step_name": "filter_self_curated_cot_hard_rules",
                "updated_at": utc_now_iso(),
                "last_line_no": line_no,
                "stats": {
                    "processed": int(stats.get("processed", 0)),
                    "passed": int(stats.get("passed", 0)),
                    "rejected": int(stats.get("rejected", 0)),
                    "truncated_answer_mode": int(stats.get("truncated_answer_mode", 0)),
                    "reasons": reason_dist,
                },
                "config": {
                    "min_think_stage1_chars": cfg.min_think_stage1_chars,
                    "min_think_stage2_chars": cfg.min_think_stage2_chars,
                    "max_think_repetition_ratio": cfg.max_think_repetition_ratio,
                    "interval_tolerance": cfg.interval_tolerance,
                    "anomaly_interval_slack_s": cfg.anomaly_interval_slack_s,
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
            "step_name": "filter_self_curated_cot_hard_rules",
            "updated_at": utc_now_iso(),
            "input_jsonl": str(input_path),
            "output_dir": str(base),
            "stats": state["stats"],
        },
    )

    print(json.dumps({"status": "ok", "hard_output_dir": str(base), "stats": state["stats"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
