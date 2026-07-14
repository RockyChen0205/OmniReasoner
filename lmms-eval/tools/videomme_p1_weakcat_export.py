"""
用途: 从 VideoMME 评测 samples 导出 P1 弱类错例复盘清单。

主要逻辑:
- 逐行读取 samples jsonl，抽取 GT/recorded pred/文本内 <answer>
- 将 task_category 归并到 weak bucket（counting/temporal/ocr/other）
- 导出错误样本清单与按 bucket 聚合统计，供训练候选筛选与人工复盘

输入:
- --samples: samples jsonl 路径
- --output-dir: 输出目录
- --run-name: 运行名（默认由 samples 文件名推断）
- --weak-buckets: 目标弱类列表，逗号分隔

输出:
- {run_name}_weakcat_errors.jsonl: 弱类错误样本清单
- {run_name}_weakcat_summary.json: 聚合统计
- {run_name}_weakcat_<bucket>.jsonl: 各弱类分桶清单
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


STAGE_SEPARATOR = "<|stage_sep|>"
ANSWER_RE = re.compile(r"<answer>\s*([ABCD])\s*</answer>", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export weak-category error review lists from VideoMME samples."
    )
    parser.add_argument("--samples", required=True, help="Path to samples jsonl")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write weak-category outputs",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run name prefix for output files",
    )
    parser.add_argument(
        "--weak-buckets",
        default="counting,temporal,ocr",
        help="Comma-separated weak buckets to export",
    )
    return parser.parse_args()


def normalize_bucket(task_category: str, sub_category: str) -> str:
    text = f"{task_category} {sub_category}".lower()
    if "count" in text:
        return "counting"
    if "temporal" in text or "sequence" in text or "order" in text:
        return "temporal"
    if "ocr" in text or "reading" in text or "text" in text:
        return "ocr"
    return "other"


def extract_last_answer(text: str) -> str | None:
    matches = ANSWER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].upper()


def split_stage_text(text: str) -> tuple[str, str | None]:
    if STAGE_SEPARATOR not in text:
        return text, None
    stage1, stage2 = text.split(STAGE_SEPARATOR, 1)
    return stage1.strip(), stage2.strip()


def infer_run_name(samples_path: Path) -> str:
    stem = samples_path.stem
    return stem.replace("_samples_videomme_local", "")


def main() -> None:
    args = parse_args()
    samples_path = Path(args.samples)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name or infer_run_name(samples_path)
    weak_buckets = {
        x.strip().lower() for x in args.weak_buckets.split(",") if x.strip()
    }

    summary: dict[str, Any] = {
        "run_name": run_name,
        "samples": str(samples_path),
        "weak_buckets": sorted(weak_buckets),
        "total_samples": 0,
        "total_errors": 0,
        "weak_errors": 0,
        "answer_pred_mismatch_in_weak_errors": 0,
    }

    bucket_total_counter: Counter[str] = Counter()
    bucket_error_counter: Counter[str] = Counter()
    weak_bucket_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_weak_errors: list[dict[str, Any]] = []

    with samples_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)

            summary["total_samples"] += 1
            score = row.get("videomme_perception_score", {})

            task_category = str(score.get("task_category", ""))
            sub_category = str(score.get("sub_category", ""))
            bucket = normalize_bucket(task_category, sub_category)
            bucket_total_counter[bucket] += 1

            gt_answer = str(score.get("answer", "")).upper()
            pred_answer = str(score.get("pred_answer", "")).upper()
            is_error = gt_answer != pred_answer
            if is_error:
                summary["total_errors"] += 1
                bucket_error_counter[bucket] += 1

            if bucket not in weak_buckets or not is_error:
                continue

            resp_list = row.get("filtered_resps") or row.get("resps") or []
            response_text = (
                resp_list[0]
                if isinstance(resp_list, list) and resp_list
                else str(resp_list)
            )

            parsed_answer = extract_last_answer(response_text)
            mismatch = parsed_answer is not None and parsed_answer != pred_answer
            if mismatch:
                summary["answer_pred_mismatch_in_weak_errors"] += 1

            stage1_text, stage2_text = split_stage_text(response_text)
            out_row = {
                "doc_id": row.get("doc_id"),
                "question_id": score.get("question_id"),
                "video_id": score.get("videoID"),
                "duration": score.get("duration"),
                "category": score.get("category"),
                "sub_category": sub_category,
                "task_category": task_category,
                "weak_bucket": bucket,
                "gt_answer": gt_answer,
                "pred_answer": pred_answer,
                "parsed_answer_from_text": parsed_answer,
                "answer_pred_mismatch": mismatch,
                "score": score.get("score"),
                "is_two_stage": stage2_text is not None,
                "stage1_text": stage1_text,
                "stage2_text": stage2_text,
                "raw_response": response_text,
                "input": row.get("input", ""),
            }
            summary["weak_errors"] += 1
            weak_bucket_rows[bucket].append(out_row)
            all_weak_errors.append(out_row)

    summary["bucket_total"] = dict(bucket_total_counter)
    summary["bucket_errors"] = dict(bucket_error_counter)
    summary["bucket_accuracy"] = {
        bucket: (
            (bucket_total_counter[bucket] - bucket_error_counter[bucket])
            / bucket_total_counter[bucket]
            if bucket_total_counter[bucket] > 0
            else 0.0
        )
        for bucket in sorted(bucket_total_counter)
    }
    summary["weak_bucket_error_counts"] = {
        bucket: len(rows) for bucket, rows in weak_bucket_rows.items()
    }

    all_file = output_dir / f"{run_name}_weakcat_errors.jsonl"
    with all_file.open("w", encoding="utf-8") as wf:
        for item in all_weak_errors:
            wf.write(json.dumps(item, ensure_ascii=False) + "\n")

    for bucket, rows in weak_bucket_rows.items():
        bucket_file = output_dir / f"{run_name}_weakcat_{bucket}.jsonl"
        with bucket_file.open("w", encoding="utf-8") as wf:
            for item in rows:
                wf.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary_file = output_dir / f"{run_name}_weakcat_summary.json"
    summary_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== P1 Weak Category Export ===")
    print(f"samples={samples_path}")
    print(f"run_name={run_name}")
    print(f"total_samples={summary['total_samples']}")
    print(f"total_errors={summary['total_errors']}")
    print(f"weak_errors={summary['weak_errors']}")
    print(
        "answer_pred_mismatch_in_weak_errors="
        f"{summary['answer_pred_mismatch_in_weak_errors']}"
    )
    print(f"output_all={all_file}")
    print(f"output_summary={summary_file}")


if __name__ == "__main__":
    main()
