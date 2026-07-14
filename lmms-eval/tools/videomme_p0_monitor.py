#!/usr/bin/env python3
"""
用途: 监控 VideoMME 抽取口径一致性并输出关键告警指标。

主要逻辑:
- 读取 lmms-eval 结果 JSON 中的 VideoMME 样本日志
- 统计 mismatch_rate/empty_pred/non_abcd/stage_sep_rate
- 按阈值输出告警并可选择告警即失败退出

输入:
- --input: lmms-eval 的 `*_samples_*.jsonl` 或包含 samples 的 JSON 文件
- --task: JSON 输入时的样本任务名（默认 videomme）
- --max-mismatch-rate: mismatch_rate 阈值上限
- --max-empty-pred-rate: empty_pred 阈值上限
- --max-non-abcd-rate: non_abcd 阈值上限
- --min-stage-sep-rate: stage_sep_rate 阈值下限
- --fail-on-alert: 触发告警时返回非 0 退出码

输出:
- stdout: JSON 格式统计与告警列表
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


VALID_CHOICES = {"A", "B", "C", "D"}
ANSWER_RE = re.compile(r"<answer>\s*([ABCD])\s*</answer>", re.IGNORECASE)


def _load_samples(input_path: Path, task: str) -> list[dict]:
    if input_path.suffix.lower() == ".jsonl":
        samples: list[dict] = []
        with input_path.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                samples.append(json.loads(line))
        return samples

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    samples = payload.get("samples", {}).get(task, [])
    if not isinstance(samples, list):
        return []
    return samples


def _safe_rate(count: int, total: int) -> float:
    if total == 0:
        return 0.0
    return count / total


def compute_stats(samples: list[dict]) -> dict:
    total = len(samples)
    mismatch = 0
    empty_pred = 0
    non_abcd = 0
    stage_sep = 0

    for sample in samples:
        metric = sample.get("videomme_perception_score", {})
        if not isinstance(metric, dict):
            continue

        pred_answer = str(metric.get("pred_answer", "")).strip().upper()
        pred_source = str(metric.get("pred_source", "")).strip().lower()
        pred_conflict = bool(metric.get("pred_conflict", False))
        tag_pred = str(metric.get("pred_choice_from_answer_tag", "")).strip().upper()

        response_list = sample.get("filtered_resps") or sample.get("resps") or []
        response_text = ""
        if isinstance(response_list, list) and response_list:
            response_text = str(response_list[0])
        elif response_list:
            response_text = str(response_list)

        if not tag_pred and response_text:
            tag_matches = ANSWER_RE.findall(response_text)
            if tag_matches:
                tag_pred = tag_matches[-1].upper()

        if not pred_conflict and tag_pred and pred_answer and tag_pred != pred_answer:
            pred_conflict = True

        if pred_conflict:
            mismatch += 1
        if pred_source == "empty" or pred_answer == "":
            empty_pred += 1
        if pred_answer and pred_answer not in VALID_CHOICES:
            non_abcd += 1
        if "<|stage_sep|>" in response_text:
            stage_sep += 1

    return {
        "total": total,
        "mismatch_count": mismatch,
        "empty_pred_count": empty_pred,
        "non_abcd_count": non_abcd,
        "stage_sep_count": stage_sep,
        "mismatch_rate": _safe_rate(mismatch, total),
        "empty_pred_rate": _safe_rate(empty_pred, total),
        "non_abcd_rate": _safe_rate(non_abcd, total),
        "stage_sep_rate": _safe_rate(stage_sep, total),
    }


def check_alerts(stats: dict, args: argparse.Namespace) -> list[str]:
    alerts: list[str] = []
    if stats["mismatch_rate"] > args.max_mismatch_rate:
        alerts.append(
            f"mismatch_rate={stats['mismatch_rate']:.4f} > {args.max_mismatch_rate:.4f}"
        )
    if stats["empty_pred_rate"] > args.max_empty_pred_rate:
        alerts.append(
            f"empty_pred_rate={stats['empty_pred_rate']:.4f} > {args.max_empty_pred_rate:.4f}"
        )
    if stats["non_abcd_rate"] > args.max_non_abcd_rate:
        alerts.append(
            f"non_abcd_rate={stats['non_abcd_rate']:.4f} > {args.max_non_abcd_rate:.4f}"
        )
    if stats["stage_sep_rate"] < args.min_stage_sep_rate:
        alerts.append(
            f"stage_sep_rate={stats['stage_sep_rate']:.4f} < {args.min_stage_sep_rate:.4f}"
        )
    return alerts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor VideoMME extractor contract metrics.",
    )
    parser.add_argument("--input", required=True, help="Path to *_results.json")
    parser.add_argument("--task", default="videomme", help="Task name in samples")
    parser.add_argument("--max-mismatch-rate", type=float, default=0.05)
    parser.add_argument("--max-empty-pred-rate", type=float, default=0.05)
    parser.add_argument("--max-non-abcd-rate", type=float, default=0.01)
    parser.add_argument("--min-stage-sep-rate", type=float, default=0.0)
    parser.add_argument(
        "--fail-on-alert",
        action="store_true",
        help="Exit with code 2 when any alert is triggered.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    samples = _load_samples(input_path, args.task)
    stats = compute_stats(samples)
    alerts = check_alerts(stats, args)

    output = {
        "task": args.task,
        "input": str(input_path),
        "stats": stats,
        "alerts": alerts,
        "ok": len(alerts) == 0,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))

    if alerts and args.fail_on_alert:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
