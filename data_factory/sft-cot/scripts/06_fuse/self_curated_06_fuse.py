#!/usr/bin/env python3
"""
Purpose: self_curated-specific fuse — merge full.jsonl + hard reject + judge cache, outputting keep_high / keep_mid / reject.

Main logic:
- Use full.jsonl as the base and associate hard reject and judge scores by id
- Composition: answer_correctness hard gate + judge overall_score stratification
- Anomaly: judge overall_score + IoU gate + type accuracy
- Configurable degrade: low_iou / risky_timestamp -> downgrade keep_high to keep_mid

Input:
- --input_jsonl: full.jsonl
- --hard_reject_jsonl: hard_reject.ndjson (reject output of script 41)
- --judge_cache_jsonl: judge_cache.ndjson (output of script 42)
- --output_dir: Output directory

Output:
- [output_dir]/fused/keep_high.jsonl
- [output_dir]/fused/keep_mid.jsonl
- [output_dir]/fused/reject_final.ndjson
- [output_dir]/fused/fuse_report.json
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield obj


def load_hard_pass_samples(path: Path) -> Dict[str, Dict[str, Any]]:
    sample_map: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return sample_map
    for rec in iter_jsonl(path):
        sid = str(rec.get("id", "")).strip()
        sample = rec.get("sample")
        if sid and isinstance(sample, dict):
            sample_map[sid] = sample
    return sample_map


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
ANOMALY_ANSWER_RE = re.compile(
    r"<answer>\s*(type\s*=\s*(?:audio_only|video_only|both)\s*;\s*interval\s*=\s*\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\])\s*</answer>",
    re.IGNORECASE,
)
TIMESTAMP_RISK_RE = re.compile(
    r"(?:\b\d{1,2}:\d{2}(?::\d{2})?\b|\b(?:at|around|approximately)\s+\d{1,2}:\d{2}\b)",
    re.IGNORECASE,
)


def iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    inter = max(0.0, hi - lo)
    union = max(0.0, a[1] - a[0]) + max(0.0, b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def first_gt_interval(sample: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    ivs = sample.get("gt_intervals")
    if isinstance(ivs, list):
        for iv in ivs:
            if isinstance(iv, (list, tuple)) and len(iv) >= 2:
                return (float(iv[0]), float(iv[1]))
    return None


def zoom_interval(sample: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    iv = sample.get("zoomin_interval")
    if isinstance(iv, (list, tuple)) and len(iv) >= 2:
        return (float(iv[0]), float(iv[1]))
    return None


def extract_assistant_text(messages: list, idx: int) -> str:
    if not isinstance(messages, list) or idx >= len(messages):
        return ""
    msg = messages[idx]
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def get_thinks(sample: Dict[str, Any]) -> Tuple[str, str]:
    messages = sample.get("messages", [])
    s1 = ""
    s2 = ""
    s1_text = extract_assistant_text(messages, 2)
    m1 = THINK_RE.findall(s1_text)
    if m1:
        s1 = m1[0].strip()
    s2_text = extract_assistant_text(messages, 4)
    m2 = THINK_RE.findall(s2_text)
    if m2:
        s2 = m2[0].strip()
    return s1, s2


def detect_risky_timestamp(s1_think: str, s2_think: str) -> bool:
    combined = (s1_think or "") + " " + (s2_think or "")
    return bool(TIMESTAMP_RISK_RE.search(combined))


def parse_anomaly_pred(sample: Dict[str, Any]) -> Tuple[Optional[str], Optional[Tuple[float, float]]]:
    messages = sample.get("messages", [])
    final_text = extract_assistant_text(messages, 4) or extract_assistant_text(messages, 2)
    m = ANOMALY_ANSWER_RE.search(final_text or "")
    if not m:
        return None, None
    full = m.group(1).lower()
    atype = "audio_only"
    if "video_only" in full:
        atype = "video_only"
    elif "both" in full:
        atype = "both"
    try:
        return atype, (float(m.group(2)), float(m.group(3)))
    except Exception:
        return atype, None


def main() -> None:
    p = argparse.ArgumentParser(description="self_curated fuse filter results")
    p.add_argument("--input_jsonl", type=str, required=True)
    p.add_argument("--hard_reject_jsonl", type=str, required=True)
    p.add_argument("--hard_pass_jsonl", type=str, default="")
    p.add_argument("--judge_cache_jsonl", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--reject_threshold", type=float, default=4.0)
    p.add_argument("--high_threshold", type=float, default=7.0)
    p.add_argument("--composition_answer_correctness_threshold", type=float, default=10.0)
    p.add_argument("--low_iou_threshold", type=float, default=0.1)
    p.add_argument("--downgrade_on_low_iou", type=str, default="true")
    p.add_argument("--downgrade_on_risky_timestamp", type=str, default="true")
    args = p.parse_args()

    downgrade_iou = str(args.downgrade_on_low_iou).strip().lower() in ("true", "1", "yes")
    downgrade_ts = str(args.downgrade_on_risky_timestamp).strip().lower() in ("true", "1", "yes")

    fused_dir = Path(args.output_dir) / "fused"
    fused_dir.mkdir(parents=True, exist_ok=True)
    high_path = fused_dir / "keep_high.jsonl"
    mid_path = fused_dir / "keep_mid.jsonl"
    reject_path = fused_dir / "reject_final.ndjson"
    report_path = fused_dir / "fuse_report.json"

    for fp in [high_path, mid_path, reject_path, report_path]:
        if fp.exists():
            raise RuntimeError(f"output exists: {fp} — delete or use a new output_dir")

    # Load hard rejects
    hard_reject_ids: Dict[str, List[str]] = {}
    for rec in iter_jsonl(Path(args.hard_reject_jsonl)):
        sid = str(rec.get("id", "")).strip()
        hf = rec.get("hard_filter", {})
        reasons = hf.get("reasons", ["hard_reject"]) if isinstance(hf, dict) else ["hard_reject"]
        if sid:
            hard_reject_ids[sid] = reasons

    hard_pass_path = (
        Path(args.hard_pass_jsonl)
        if str(args.hard_pass_jsonl).strip()
        else Path(args.hard_reject_jsonl).with_name("hard_pass.ndjson")
    )
    hard_pass_samples = load_hard_pass_samples(hard_pass_path)

    # Load judge cache
    judge_map: Dict[str, Dict[str, Any]] = {}
    for rec in iter_jsonl(Path(args.judge_cache_jsonl)):
        sid = str(rec.get("id", "")).strip()
        if sid and str(rec.get("status", "")).strip().lower() == "ok":
            judge_map[sid] = rec

    stats = {
        "total": 0, "hard_reject": 0, "judge_missing": 0,
        "judge_reject": 0, "keep_high": 0, "keep_mid": 0,
        "downgraded_low_iou": 0, "downgraded_risky_ts": 0,
        "hard_pass_override": 0,
        "by_type": {},
    }

    with high_path.open("w", encoding="utf-8") as f_high, \
         mid_path.open("w", encoding="utf-8") as f_mid, \
         reject_path.open("w", encoding="utf-8") as f_rej:

        for sample in iter_jsonl(Path(args.input_jsonl)):
            sid = str(sample.get("id", "")).strip()
            if not sid:
                continue
            sample_for_use = hard_pass_samples.get(sid, sample)
            if sample_for_use is not sample:
                stats["hard_pass_override"] += 1
            stats["total"] += 1
            dt = str(sample_for_use.get("dataset_type", "")).strip().lower()
            stats["by_type"].setdefault(dt, {"total": 0, "keep_high": 0, "keep_mid": 0, "reject": 0})
            stats["by_type"][dt]["total"] += 1

            decision = ""
            reasons: List[str] = []
            judge_score = 0.0
            judge_decision = ""
            risk_flags: Dict[str, Any] = {}

            if sid in hard_reject_ids:
                decision = "reject"
                reasons.extend(hard_reject_ids[sid])
                stats["hard_reject"] += 1
            else:
                jrec = judge_map.get(sid)
                if not jrec:
                    decision = "reject"
                    reasons.append("missing_judge_result")
                    stats["judge_missing"] += 1
                else:
                    judge = jrec.get("judge", {}) if isinstance(jrec.get("judge"), dict) else {}
                    judge_score = float(judge.get("overall_score", 0.0))
                    answer_correctness = float(judge.get("answer_correctness", 0.0) or 0.0)
                    judge_decision = str(judge.get("decision", "")).strip().lower()
                    risk_flags["answer_correctness"] = answer_correctness

                    if (
                        dt == "composition"
                        and answer_correctness < args.composition_answer_correctness_threshold
                    ):
                        decision = "reject"
                        reasons.append("composition_answer_incorrect")
                        stats["judge_reject"] += 1
                    elif judge_score < args.reject_threshold:
                        decision = "reject"
                        reasons.append("judge_score_below_threshold")
                        stats["judge_reject"] += 1
                    elif judge_score >= args.high_threshold:
                        decision = "keep_high"
                    else:
                        decision = "keep_mid"

                    # IoU check
                    gt_iv = first_gt_interval(sample_for_use)
                    zm_iv = zoom_interval(sample_for_use)
                    low_iou_flag = False
                    if gt_iv and zm_iv:
                        iv_iou = iou(gt_iv, zm_iv)
                        risk_flags["interval_iou"] = round(iv_iou, 6)
                        low_iou_flag = iv_iou < args.low_iou_threshold
                    risk_flags["low_iou"] = low_iou_flag

                    # Anomaly-specific: type accuracy and predicted interval IoU
                    if dt == "anomaly":
                        pred_type, pred_iv = parse_anomaly_pred(sample_for_use)
                        gt_type = str(sample_for_use.get("anomaly_type", "")).strip().lower()
                        risk_flags["anomaly_type_match"] = (pred_type == gt_type) if pred_type else False
                        if pred_iv and gt_iv:
                            risk_flags["anomaly_pred_iou"] = round(iou(gt_iv, pred_iv), 6)

                    # Risky timestamp
                    s1_think, s2_think = get_thinks(sample_for_use)
                    risky_ts = detect_risky_timestamp(s1_think, s2_think)
                    risk_flags["risky_precise_timestamp"] = risky_ts

                    # Downgrades
                    if decision == "keep_high":
                        if downgrade_iou and low_iou_flag:
                            decision = "keep_mid"
                            reasons.append("downgraded_low_iou")
                            stats["downgraded_low_iou"] += 1
                        if downgrade_ts and risky_ts:
                            decision = "keep_mid"
                            reasons.append("downgraded_risky_timestamp")
                            stats["downgraded_risky_ts"] += 1

            if decision == "keep_high":
                f_high.write(json.dumps(sample_for_use, ensure_ascii=False) + "\n")
                stats["keep_high"] += 1
                stats["by_type"][dt]["keep_high"] += 1
            elif decision == "keep_mid":
                f_mid.write(json.dumps(sample_for_use, ensure_ascii=False) + "\n")
                stats["keep_mid"] += 1
                stats["by_type"][dt]["keep_mid"] += 1
            else:
                payload = {
                    "id": sid, "dataset_type": dt, "decision": "reject",
                    "reasons": sorted(set(reasons)) or ["reject_unknown"],
                    "judge_score": judge_score, "judge_decision": judge_decision,
                    "risk_flags": risk_flags,
                }
                f_rej.write(json.dumps(payload, ensure_ascii=False) + "\n")
                stats["by_type"][dt]["reject"] += 1

    report = {
        "step_name": "self_curated_fuse",
        "updated_at": utc_now_iso(),
        "thresholds": {
            "reject_threshold": args.reject_threshold,
            "high_threshold": args.high_threshold,
            "composition_answer_correctness_threshold": args.composition_answer_correctness_threshold,
            "low_iou_threshold": args.low_iou_threshold,
            "downgrade_on_low_iou": downgrade_iou,
            "downgrade_on_risky_timestamp": downgrade_ts,
        },
        "stats": stats,
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"[fuse] total={stats['total']}  keep_high={stats['keep_high']}  "
          f"keep_mid={stats['keep_mid']}  reject={stats['total'] - stats['keep_high'] - stats['keep_mid']}")
    print(f"[fuse] by_type={json.dumps(stats['by_type'])}")
    print(f"[fuse] output → {fused_dir}")


if __name__ == "__main__":
    main()
