#!/usr/bin/env python3
"""
Purpose: Fuse hard rules and DeepSeek scoring results, exporting a three-tier CoT data pool: keep_high/keep_mid/reject.

Main logic:
- Read full.jsonl, hard_reject, judge_cache and aggregate filter signals by sample id
- Apply threshold decisions and soft-degrade rules (low IoU)
- Output the three tiers in append-only mode, and generate a fused statistics report

Input:
- --input_jsonl: Original full.jsonl
- --hard_reject_jsonl: Hard-rule reject pool
- --judge_cache_jsonl: DeepSeek scoring cache

Output:
- [fused/keep_high.jsonl]: High-quality training pool
- [fused/keep_mid.jsonl]: Medium-quality candidate pool
- [fused/reject_final.ndjson]: Final reject pool with reasons
- [fused/fuse_report.json]: Fused statistics report
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)


@dataclass
class FuseConfig:
    input_jsonl: str
    hard_reject_jsonl: str
    hard_pass_jsonl: str
    judge_cache_jsonl: str
    output_dir: str
    reject_threshold: float
    high_threshold: float
    low_iou_threshold: float
    downgrade_on_low_iou: bool
    limit_to_candidate_ids: bool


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
    tmp_path.replace(path)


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


def parse_answer_equivalent(judge: Dict[str, Any]) -> Optional[bool]:
    if not isinstance(judge, dict):
        return None
    if "answer_equivalent" not in judge:
        return None
    value = judge.get("answer_equivalent")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"1", "true", "yes", "y", "equivalent"}:
            return True
        if s in {"0", "false", "no", "n", "not_equivalent", "mismatch"}:
            return False
    return None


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

    out: Dict[str, Any] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        key = k.strip()
        raw = v.strip().strip('"').strip("'")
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


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                yield obj


def load_hard_pass_samples(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    for rec in iter_jsonl(path):
        sid = str(rec.get("id", "")).strip()
        sample = rec.get("sample")
        if sid and isinstance(sample, dict):
            out[sid] = sample
    return out


def get_assistant_thinks(sample: Dict[str, Any]) -> Tuple[str, str]:
    messages = sample.get("messages", [])
    if not isinstance(messages, list) or len(messages) < 5:
        return "", ""

    def msg_text(idx: int) -> str:
        if idx >= len(messages) or not isinstance(messages[idx], dict):
            return ""
        content = messages[idx].get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: List[str] = []
            for it in content:
                if isinstance(it, dict) and str(it.get("type")) == "text":
                    chunks.append(str(it.get("text", "")))
            return "\n".join(chunks)
        return ""

    def extract_think(text: str) -> str:
        m = THINK_RE.findall(text or "")
        if not m:
            return ""
        return str(m[0]).strip()

    return extract_think(msg_text(2)), extract_think(msg_text(4))


def first_gt_interval(sample: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    gts = sample.get("gt_intervals")
    if isinstance(gts, list):
        for it in gts:
            if isinstance(it, (list, tuple)) and len(it) >= 2:
                try:
                    s = float(it[0])
                    e = float(it[1])
                except Exception:
                    continue
                if e > s:
                    return s, e
    return None


def zoom_interval(sample: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    iv = sample.get("zoomin_interval")
    if isinstance(iv, (list, tuple)) and len(iv) >= 2:
        try:
            s = float(iv[0])
            e = float(iv[1])
            if e > s:
                return s, e
        except Exception:
            return None
    return None


def iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    l = max(a[0], b[0])
    r = min(a[1], b[1])
    inter = max(0.0, r - l)
    ua = max(0.0, a[1] - a[0])
    ub = max(0.0, b[1] - b[0])
    union = ua + ub - inter
    if union <= 0:
        return 0.0
    return inter / union


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fuse hard filter and DeepSeek judge outputs."
    )
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--hard_reject_jsonl", required=True)
    parser.add_argument("--hard_pass_jsonl", default="")
    parser.add_argument("--judge_cache_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--reject_threshold", type=float, default=None)
    parser.add_argument("--high_threshold", type=float, default=None)
    parser.add_argument("--low_iou_threshold", type=float, default=None)
    parser.add_argument("--downgrade_on_low_iou", default=None)
    # Deprecated and ignored. Kept for backward compatibility of existing scripts.
    parser.add_argument("--downgrade_on_risky_timestamp", default=None)
    parser.add_argument("--limit_to_candidate_ids", action="store_true")
    args = parser.parse_args()

    cfg_obj = load_config_file(args.config)

    cfg = FuseConfig(
        input_jsonl=args.input_jsonl,
        hard_reject_jsonl=args.hard_reject_jsonl,
        hard_pass_jsonl=args.hard_pass_jsonl,
        judge_cache_jsonl=args.judge_cache_jsonl,
        output_dir=args.output_dir,
        reject_threshold=float(
            args.reject_threshold
            if args.reject_threshold is not None
            else cfg_obj.get("fuse_reject_threshold", 0.45)
        ),
        high_threshold=float(
            args.high_threshold
            if args.high_threshold is not None
            else cfg_obj.get("fuse_high_threshold", 0.70)
        ),
        low_iou_threshold=float(
            args.low_iou_threshold
            if args.low_iou_threshold is not None
            else cfg_obj.get("fuse_low_iou_threshold", 0.10)
        ),
        downgrade_on_low_iou=parse_bool(
            args.downgrade_on_low_iou,
            parse_bool(cfg_obj.get("fuse_downgrade_on_low_iou"), True),
        ),
        limit_to_candidate_ids=bool(args.limit_to_candidate_ids),
    )

    input_path = Path(cfg.input_jsonl)
    hard_reject_path = Path(cfg.hard_reject_jsonl)
    hard_pass_path = (
        Path(cfg.hard_pass_jsonl)
        if str(cfg.hard_pass_jsonl).strip()
        else hard_reject_path.with_name("hard_pass.ndjson")
    )
    judge_cache_path = Path(cfg.judge_cache_jsonl)
    for p in [input_path, hard_reject_path, judge_cache_path]:
        if not p.exists():
            raise FileNotFoundError(f"input not found: {p}")

    out_dir = Path(cfg.output_dir) / "fused"
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_high_path = out_dir / "keep_high.jsonl"
    keep_mid_path = out_dir / "keep_mid.jsonl"
    reject_path = out_dir / "reject_final.ndjson"
    report_path = out_dir / "fuse_report.json"

    for p in [keep_high_path, keep_mid_path, reject_path, report_path]:
        if p.exists():
            raise RuntimeError(f"output exists: {p}")

    hard_reject_ids: Set[str] = set()
    hard_reason_map: Dict[str, List[str]] = {}
    for rec in iter_jsonl(hard_reject_path):
        sid = str(rec.get("id", "")).strip()
        if not sid:
            continue
        hard_reject_ids.add(sid)
        reasons = rec.get("hard_filter", {}).get("reasons", [])
        if not isinstance(reasons, list):
            reasons = ["hard_reject"]
        hard_reason_map[sid] = [str(r) for r in reasons]
    hard_pass_samples = load_hard_pass_samples(hard_pass_path)

    judge_map: Dict[str, Dict[str, Any]] = {}
    judge_failed_ids: Set[str] = set()
    judge_error_types: Dict[str, int] = {}
    for rec in iter_jsonl(judge_cache_path):
        sid = str(rec.get("id", "")).strip()
        if not sid:
            continue
        status = str(rec.get("status", "")).lower()
        if status == "ok":
            judge_map[sid] = rec
        else:
            judge_failed_ids.add(sid)
            et = str(rec.get("error_type", "runtime_error"))
            judge_error_types[et] = int(judge_error_types.get(et, 0)) + 1

    candidate_ids: Set[str] = (
        set(hard_reject_ids) | set(judge_map.keys()) | set(judge_failed_ids)
    )

    stats = {
        "input_total": 0,
        "skipped_non_candidate": 0,
        "hard_reject": 0,
        "judge_missing_or_failed": 0,
        "reject_by_score": 0,
        "soft_downgrade_low_iou": 0,
        "hard_pass_override": 0,
        "keep_high": 0,
        "keep_mid": 0,
        "reject_final": 0,
        "judge_error_types": judge_error_types,
        "decision_reasons": {},
    }

    with (
        keep_high_path.open("a", encoding="utf-8") as f_high,
        keep_mid_path.open("a", encoding="utf-8") as f_mid,
        reject_path.open("a", encoding="utf-8") as f_rej,
    ):
        for sample in iter_jsonl(input_path):
            sid = str(sample.get("id", "")).strip()
            if not sid:
                continue
            sample_for_use = hard_pass_samples.get(sid, sample)
            if sample_for_use is not sample:
                stats["hard_pass_override"] = int(stats["hard_pass_override"]) + 1
            if cfg.limit_to_candidate_ids and sid not in candidate_ids:
                stats["skipped_non_candidate"] = int(stats["skipped_non_candidate"]) + 1
                continue
            stats["input_total"] = int(stats["input_total"]) + 1

            decision = ""
            reasons: List[str] = []
            judge_score = None
            judge_decision = None
            risk_flags: Dict[str, Any] = {}

            if sid in hard_reject_ids:
                decision = "reject"
                reasons.extend(hard_reason_map.get(sid, ["hard_reject"]))
                stats["hard_reject"] = int(stats["hard_reject"]) + 1
            else:
                judge_rec = judge_map.get(sid)
                if not judge_rec:
                    decision = "reject"
                    reasons.append("missing_judge_result")
                    stats["judge_missing_or_failed"] = (
                        int(stats["judge_missing_or_failed"]) + 1
                    )
                else:
                    judge = (
                        judge_rec.get("judge", {})
                        if isinstance(judge_rec.get("judge"), dict)
                        else {}
                    )
                    judge_score = float(judge.get("overall_score", 0.0))
                    judge_decision = str(judge.get("decision", "")).lower().strip()
                    answer_equivalent = parse_answer_equivalent(judge)

                    if answer_equivalent is False:
                        decision = "reject"
                        reasons.append("judge_answer_not_equivalent")
                        stats["reject_by_score"] = int(stats["reject_by_score"]) + 1
                    elif judge_score < cfg.reject_threshold:
                        decision = "reject"
                        reasons.append("judge_score_below_reject_threshold")
                        stats["reject_by_score"] = int(stats["reject_by_score"]) + 1
                    elif judge_score >= cfg.high_threshold:
                        decision = "keep_high"
                    else:
                        decision = "keep_mid"

                    gt_iv = first_gt_interval(sample_for_use)
                    zoom_iv = zoom_interval(sample_for_use)
                    low_iou_flag = False
                    if gt_iv and zoom_iv:
                        iv_iou = iou(gt_iv, zoom_iv)
                        risk_flags["interval_iou"] = round(iv_iou, 6)
                        low_iou_flag = iv_iou < cfg.low_iou_threshold
                    risk_flags["low_iou"] = low_iou_flag

                    if decision == "keep_high":
                        if cfg.downgrade_on_low_iou and low_iou_flag:
                            decision = "keep_mid"
                            reasons.append("downgraded_due_to_low_iou")
                            stats["soft_downgrade_low_iou"] = (
                                int(stats["soft_downgrade_low_iou"]) + 1
                            )

            reason_key = ",".join(sorted(set(reasons))) if reasons else "none"
            dr = stats.get("decision_reasons", {})
            if not isinstance(dr, dict):
                dr = {}
            dr[reason_key] = int(dr.get(reason_key, 0)) + 1
            stats["decision_reasons"] = dr

            if decision == "keep_high":
                f_high.write(json.dumps(sample_for_use, ensure_ascii=False) + "\n")
                stats["keep_high"] = int(stats["keep_high"]) + 1
            elif decision == "keep_mid":
                f_mid.write(json.dumps(sample_for_use, ensure_ascii=False) + "\n")
                stats["keep_mid"] = int(stats["keep_mid"]) + 1
            else:
                reject_payload = {
                    "id": sid,
                    "decision": "reject",
                    "reasons": sorted(set(reasons)) or ["reject_unknown"],
                    "judge_score": judge_score,
                    "judge_decision": judge_decision,
                    "risk_flags": risk_flags,
                }
                f_rej.write(json.dumps(reject_payload, ensure_ascii=False) + "\n")
                stats["reject_final"] = int(stats["reject_final"]) + 1

    total = max(1, int(stats["input_total"]))
    report = {
        "step_name": "fuse_cgbench_cot_filter_results",
        "updated_at": utc_now_iso(),
        "input_jsonl": str(input_path),
        "hard_reject_jsonl": str(hard_reject_path),
        "hard_pass_jsonl": str(hard_pass_path),
        "judge_cache_jsonl": str(judge_cache_path),
        "output_dir": str(out_dir),
        "thresholds": {
            "reject_threshold": cfg.reject_threshold,
            "high_threshold": cfg.high_threshold,
            "low_iou_threshold": cfg.low_iou_threshold,
            "downgrade_on_low_iou": cfg.downgrade_on_low_iou,
            "risky_timestamp_rule_removed": True,
            "limit_to_candidate_ids": cfg.limit_to_candidate_ids,
        },
        "stats": stats,
        "rates": {
            "keep_high_rate": round(float(stats["keep_high"]) / total, 6),
            "keep_mid_rate": round(float(stats["keep_mid"]) / total, 6),
            "reject_rate": round(float(stats["reject_final"]) / total, 6),
        },
    }
    atomic_write_json(report_path, report)
    print(
        json.dumps(
            {"status": "ok", "fused_output_dir": str(out_dir), "stats": stats},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
