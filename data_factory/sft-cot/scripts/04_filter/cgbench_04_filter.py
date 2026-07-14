#!/usr/bin/env python3
"""
Purpose: Apply CoT hard rule filtering to the full set of CG-Bench hindsight trajectories, producing resumable pass/reject results.

Main logic:
- Read full.jsonl line by line, check schema fields, message topology, tag structure, and minimum CoT quality signals
- Stream-write hard_pass/hard_reject in append-only mode, recording reject_reason
- Use checkpoint.json to support resume; statistics are stored separately from training data

Input:
- --input_jsonl: Trajectory JSONL to filter (e.g. full.jsonl)
- --output_dir: Output directory (writes to <output_dir>/hard/)
- --config: Optional config file (yaml/json) to override default thresholds

Output:
- [hard/hard_pass.ndjson]: Hard-rule passed samples
- [hard/hard_reject.ndjson]: Hard-rule rejected samples with reasons
- [hard/checkpoint.hard.json]: Checkpoint and running statistics
- [hard/hard_stats.json]: Current-run statistics summary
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


ROLE_TOPOLOGY_5TURN = ["system", "user", "assistant", "user", "assistant"]
ROLE_TOPOLOGY_3TURN = ["system", "user", "assistant"]
THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
INTERVAL_RE = re.compile(r"<interval>\s*\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]\s*</interval>", flags=re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>\s*([A-Za-z][A-Za-z0-9_]*)\s*</answer>", flags=re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-z0-9']+")

REJECT_MISSING_FIELDS = "missing_required_fields"
REJECT_TOPOLOGY = "invalid_topology"
REJECT_STAGE1_TAG = "invalid_stage1_tags"
REJECT_STAGE2_TAG = "invalid_stage2_tags"
REJECT_EMPTY_THINK = "empty_think"
REJECT_SHORT_THINK_STAGE1 = "short_think_stage1"
REJECT_SHORT_THINK_STAGE2 = "short_think_stage2"
REJECT_HIGH_REPETITION = "high_think_repetition"
REJECT_ANSWER_MISMATCH = "answer_mismatch_correct"
REJECT_BAD_INTERVAL = "invalid_interval_bounds"


@dataclass
class HardConfig:
    input_jsonl: str
    output_dir: str
    run_name: str
    config: Optional[str]
    min_think_stage1_chars: int
    min_think_stage2_chars: int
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


def load_config_file(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {path}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}

    # Lightweight YAML-style parser: key: value
    out: Dict[str, Any] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        key = k.strip()
        raw = v.strip().strip("\"").strip("'")
        low = raw.lower()
        if low in {"true", "false"}:
            out[key] = low == "true"
            continue
        try:
            if "." in raw:
                out[key] = float(raw)
            else:
                out[key] = int(raw)
            continue
        except Exception:
            out[key] = raw
    return out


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


def count_tags(text: str) -> Tuple[int, int, int]:
    return (len(THINK_RE.findall(text or "")), len(INTERVAL_RE.findall(text or "")), len(ANSWER_RE.findall(text or "")))


def repetition_ratio(text: str) -> float:
    words = WORD_RE.findall((text or "").lower())
    if not words:
        return 0.0
    uniq = len(set(words))
    return max(0.0, 1.0 - (float(uniq) / float(len(words))))


def first_interval(intervals: Any, fallback_duration: float) -> Optional[Tuple[float, float]]:
    if isinstance(intervals, list):
        for it in intervals:
            if isinstance(it, (list, tuple)) and len(it) >= 2:
                try:
                    s = float(it[0])
                    e = float(it[1])
                    return s, e
                except Exception:
                    continue
    if fallback_duration > 0:
        return 0.0, min(5.0, fallback_duration)
    return None


def parse_options_from_question(question_text: str) -> List[str]:
    labels = re.findall(r"\n\s*([A-Z])\.\s", question_text)
    if labels:
        return labels
    return [chr(i) for i in range(ord("A"), ord("H"))]


def truncate_answer_mode_to_3turn(sample: Dict[str, Any]) -> Dict[str, Any]:
    """For stage1_mode=answer, drop stage2 turns → 3-turn single-round format."""
    out = dict(sample)
    msgs = out.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 3:
        out["messages"] = list(msgs[:3])
    return out


def validate_sample(sample: Dict[str, Any], cfg: HardConfig) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    extra: Dict[str, Any] = {}

    sid = str(sample.get("id", "")).strip()
    duration = float(sample.get("duration") or 0.0)
    stage1_mode = str(sample.get("stage1_mode", "")).strip().lower()
    correct_answer = str(sample.get("correct_answer", "")).strip().upper()
    messages = sample.get("messages")
    is_answer_mode = stage1_mode == "answer"

    missing: List[str] = []
    if not sid:
        missing.append("id")
    if duration <= 0:
        missing.append("duration")
    if stage1_mode not in {"answer", "interval"}:
        missing.append("stage1_mode")
    if not correct_answer:
        missing.append("correct_answer")
    if not isinstance(messages, list) or len(messages) < 3:
        missing.append("messages")
    elif not is_answer_mode and len(messages) != 5:
        missing.append("messages")

    if missing and cfg.reject_on_missing_fields:
        reasons.append(REJECT_MISSING_FIELDS)
        extra["missing_fields"] = missing
        return False, reasons, extra

    roles = [str(m.get("role", "")) if isinstance(m, dict) else "" for m in (messages or [])]
    expected_topology = ROLE_TOPOLOGY_3TURN if is_answer_mode else ROLE_TOPOLOGY_5TURN
    if is_answer_mode:
        if roles[:3] != ROLE_TOPOLOGY_3TURN:
            reasons.append(REJECT_TOPOLOGY)
    else:
        if roles != ROLE_TOPOLOGY_5TURN:
            reasons.append(REJECT_TOPOLOGY)

    stage1_text = get_assistant_text(messages, 2)
    stage1_think = extract_single_think(stage1_text)
    t1_count, i1_count, a1_count = count_tags(stage1_text)

    if is_answer_mode:
        if not (t1_count == 1 and a1_count == 1 and i1_count == 0):
            reasons.append(REJECT_STAGE1_TAG)
    else:
        if not (t1_count == 1 and i1_count == 1 and a1_count == 0):
            reasons.append(REJECT_STAGE1_TAG)

    if not is_answer_mode:
        stage2_text = get_assistant_text(messages, 4)
        stage2_think = extract_single_think(stage2_text)
        t2_count, i2_count, a2_count = count_tags(stage2_text)
        if not (t2_count == 1 and a2_count == 1 and i2_count == 0):
            reasons.append(REJECT_STAGE2_TAG)
    else:
        stage2_text = ""
        stage2_think = None

    if cfg.forbid_empty_think:
        if not stage1_think:
            reasons.append(REJECT_EMPTY_THINK)
        if not is_answer_mode and not stage2_think:
            reasons.append(REJECT_EMPTY_THINK)

    if stage1_think is not None and len(stage1_think) < cfg.min_think_stage1_chars:
        reasons.append(REJECT_SHORT_THINK_STAGE1)
    if not is_answer_mode and stage2_think is not None and len(stage2_think) < cfg.min_think_stage2_chars:
        reasons.append(REJECT_SHORT_THINK_STAGE2)

    if is_answer_mode:
        rep_ratio = repetition_ratio(stage1_think or "")
    else:
        rep_ratio = max(repetition_ratio(stage1_think or ""), repetition_ratio(stage2_think or ""))
    high_rep_hit = rep_ratio > cfg.max_think_repetition_ratio
    if high_rep_hit and cfg.reject_on_high_repetition:
        reasons.append(REJECT_HIGH_REPETITION)

    if is_answer_mode:
        answers = ANSWER_RE.findall(stage1_text or "")
    else:
        answers = ANSWER_RE.findall(stage2_text or "")
    pred_answer = str(answers[0]).strip().upper() if answers else ""
    if pred_answer and correct_answer and pred_answer != correct_answer:
        reasons.append(REJECT_ANSWER_MISMATCH)

    if stage1_mode == "interval":
        ivs = INTERVAL_RE.findall(stage1_text or "")
        if ivs:
            s = float(ivs[0][0])
            e = float(ivs[0][1])
            if not (0.0 <= s < e <= duration + 1e-6):
                reasons.append(REJECT_BAD_INTERVAL)
                extra["stage1_interval"] = [s, e]

    question_text = get_text_content(messages[1].get("content", [])) if isinstance(messages, list) and len(messages) > 1 and isinstance(messages[1], dict) else ""
    option_labels = parse_options_from_question(question_text)

    extra.update(
        {
            "stage1_mode": stage1_mode,
            "truncated_to_single_turn": is_answer_mode,
            "stage1_think_chars": len(stage1_think or ""),
            "stage2_think_chars": len(stage2_think or "") if not is_answer_mode else 0,
            "max_think_repetition_ratio": round(rep_ratio, 4),
            "high_think_repetition_hit": high_rep_hit,
            "pred_answer": pred_answer,
            "correct_answer": correct_answer,
            "option_labels": option_labels,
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
            "step_name": "filter_cgbench_cot_hard_rules",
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
    parser = argparse.ArgumentParser(description="Hard-rule CoT filter for CG-Bench hindsight full outputs.")
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--run_name", default="full")
    parser.add_argument("--config", default=None)
    parser.add_argument("--min_think_stage1_chars", type=int, default=None)
    parser.add_argument("--min_think_stage2_chars", type=int, default=None)
    parser.add_argument("--max_think_repetition_ratio", type=float, default=None)
    parser.add_argument("--reject_on_high_repetition", default=None)
    parser.add_argument("--forbid_empty_think", default=None)
    parser.add_argument("--reject_on_missing_fields", default=None)
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg_obj = load_config_file(args.config)

    cfg = HardConfig(
        input_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        run_name=args.run_name,
        config=args.config,
        min_think_stage1_chars=int(args.min_think_stage1_chars if args.min_think_stage1_chars is not None else cfg_obj.get("hard_min_think_stage1_chars", 120)),
        min_think_stage2_chars=int(args.min_think_stage2_chars if args.min_think_stage2_chars is not None else cfg_obj.get("hard_min_think_stage2_chars", 160)),
        max_think_repetition_ratio=float(args.max_think_repetition_ratio if args.max_think_repetition_ratio is not None else cfg_obj.get("hard_max_think_repetition_ratio", 0.38)),
        reject_on_high_repetition=parse_bool(args.reject_on_high_repetition, parse_bool(cfg_obj.get("hard_reject_on_high_repetition"), False)),
        forbid_empty_think=parse_bool(args.forbid_empty_think, parse_bool(cfg_obj.get("hard_forbid_empty_think"), True)),
        reject_on_missing_fields=parse_bool(args.reject_on_missing_fields, parse_bool(cfg_obj.get("hard_reject_on_missing_fields"), True)),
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
                "step_name": "filter_cgbench_cot_hard_rules",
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
            "step_name": "filter_cgbench_cot_hard_rules",
            "updated_at": utc_now_iso(),
            "input_jsonl": str(input_path),
            "output_dir": str(base),
            "stats": state["stats"],
        },
    )

    print(json.dumps({"status": "ok", "hard_output_dir": str(base), "stats": state["stats"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
