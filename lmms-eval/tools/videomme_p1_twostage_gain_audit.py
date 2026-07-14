"""
用途: 量化 VideoMME two-stage 的低增益问题并导出复盘样本。

主要逻辑:
- 基于 stage 分隔符拆分 stage1/stage2 文本并提取 think/answer
- 统计 two-stage 触发率、高重复率、低增益率、改答收益与回归
- 导出 low-gain 样本清单与 summary，支撑 P1 增益治理

输入:
- --samples: samples jsonl 路径
- --output-dir: 输出目录
- --run-name: 运行名（默认由 samples 文件名推断）
- --repeat-threshold: stage1/stage2 think 相似度阈值
- --gain-threshold: stage2 新增词占比阈值

输出:
- {run_name}_twostage_gain_lowgain.jsonl: 低增益 two-stage 样本
- {run_name}_twostage_gain_summary.json: two-stage 增益汇总
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


STAGE_SEPARATOR = "<|stage_sep|>"
THINK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
ANSWER_RE = re.compile(r"<answer>\s*([ABCD])\s*</answer>", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit two-stage gain and low-gain repetition on VideoMME samples."
    )
    parser.add_argument("--samples", required=True, help="Path to samples jsonl")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write two-stage gain outputs",
    )
    parser.add_argument("--run-name", default=None, help="Run name for output files")
    parser.add_argument(
        "--repeat-threshold",
        type=float,
        default=0.85,
        help="Jaccard similarity threshold for repeat_high",
    )
    parser.add_argument(
        "--gain-threshold",
        type=float,
        default=0.12,
        help="Minimum new-token ratio for non-low-gain",
    )
    return parser.parse_args()


def infer_run_name(samples_path: Path) -> str:
    stem = samples_path.stem
    return stem.replace("_samples_videomme_local", "")


def split_stage_text(text: str) -> tuple[str, str | None]:
    if STAGE_SEPARATOR not in text:
        return text, None
    stage1, stage2 = text.split(STAGE_SEPARATOR, 1)
    return stage1.strip(), stage2.strip()


def extract_last_answer(text: str) -> str | None:
    matches = ANSWER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].upper()


def extract_think_text(text: str) -> str:
    matches = THINK_RE.findall(text)
    if not matches:
        return text.strip()
    return matches[-1].strip()


def tokenize(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    union = tokens_a | tokens_b
    if not union:
        return 1.0
    return len(tokens_a & tokens_b) / len(union)


def new_token_ratio(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_b:
        return 0.0
    return len(tokens_b - tokens_a) / len(tokens_b)


def main() -> None:
    args = parse_args()
    samples_path = Path(args.samples)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name or infer_run_name(samples_path)

    total_samples = 0
    two_stage_samples = 0
    two_stage_correct = 0
    repeat_high = 0
    repeat_low_gain = 0
    repeat_low_gain_and_wrong = 0

    answer_changed = 0
    answer_unchanged = 0
    answer_change_improve = 0
    answer_change_degrade = 0

    low_gain_rows: list[dict[str, Any]] = []

    with samples_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            total_samples += 1

            resp_list = row.get("filtered_resps") or row.get("resps") or []
            response_text = (
                resp_list[0]
                if isinstance(resp_list, list) and resp_list
                else str(resp_list)
            )
            stage1_text, stage2_text = split_stage_text(response_text)
            if stage2_text is None:
                continue

            two_stage_samples += 1
            score = row.get("videomme_perception_score", {})
            gt_answer = str(score.get("answer", "")).upper()
            pred_answer = str(score.get("pred_answer", "")).upper()
            is_correct = gt_answer == pred_answer
            if is_correct:
                two_stage_correct += 1

            stage1_think = extract_think_text(stage1_text)
            stage2_think = extract_think_text(stage2_text)
            tokens_1 = tokenize(stage1_think)
            tokens_2 = tokenize(stage2_think)
            similarity = jaccard_similarity(tokens_1, tokens_2)
            gain_ratio = new_token_ratio(tokens_1, tokens_2)

            is_repeat_high = similarity >= args.repeat_threshold
            is_low_gain = is_repeat_high and gain_ratio < args.gain_threshold
            if is_repeat_high:
                repeat_high += 1
            if is_low_gain:
                repeat_low_gain += 1
                if not is_correct:
                    repeat_low_gain_and_wrong += 1

            stage1_answer = extract_last_answer(stage1_text)
            stage2_answer = extract_last_answer(stage2_text)
            if stage1_answer is not None and stage2_answer is not None:
                if stage1_answer == stage2_answer:
                    answer_unchanged += 1
                else:
                    answer_changed += 1
                    if stage1_answer != gt_answer and stage2_answer == gt_answer:
                        answer_change_improve += 1
                    elif stage1_answer == gt_answer and stage2_answer != gt_answer:
                        answer_change_degrade += 1

            if is_low_gain:
                low_gain_rows.append(
                    {
                        "doc_id": row.get("doc_id"),
                        "question_id": score.get("question_id"),
                        "video_id": score.get("videoID"),
                        "task_category": score.get("task_category"),
                        "duration": score.get("duration"),
                        "gt_answer": gt_answer,
                        "pred_answer": pred_answer,
                        "stage1_answer": stage1_answer,
                        "stage2_answer": stage2_answer,
                        "is_correct": is_correct,
                        "think_jaccard": similarity,
                        "stage2_new_token_ratio": gain_ratio,
                        "stage1_text": stage1_text,
                        "stage2_text": stage2_text,
                        "input": row.get("input", ""),
                    }
                )

    summary = {
        "run_name": run_name,
        "samples": str(samples_path),
        "total_samples": total_samples,
        "two_stage_samples": two_stage_samples,
        "two_stage_rate": (
            two_stage_samples / total_samples if total_samples > 0 else 0.0
        ),
        "two_stage_correct": two_stage_correct,
        "two_stage_accuracy": (
            two_stage_correct / two_stage_samples if two_stage_samples > 0 else 0.0
        ),
        "repeat_threshold": args.repeat_threshold,
        "gain_threshold": args.gain_threshold,
        "repeat_high": repeat_high,
        "repeat_high_rate_in_two_stage": (
            repeat_high / two_stage_samples if two_stage_samples > 0 else 0.0
        ),
        "repeat_low_gain": repeat_low_gain,
        "repeat_low_gain_rate_in_two_stage": (
            repeat_low_gain / two_stage_samples if two_stage_samples > 0 else 0.0
        ),
        "repeat_low_gain_and_wrong": repeat_low_gain_and_wrong,
        "answer_unchanged": answer_unchanged,
        "answer_changed": answer_changed,
        "answer_change_improve": answer_change_improve,
        "answer_change_degrade": answer_change_degrade,
        "answer_change_net_gain": answer_change_improve - answer_change_degrade,
    }

    low_gain_file = output_dir / f"{run_name}_twostage_gain_lowgain.jsonl"
    with low_gain_file.open("w", encoding="utf-8") as wf:
        for item in low_gain_rows:
            wf.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary_file = output_dir / f"{run_name}_twostage_gain_summary.json"
    summary_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== P1 Two-Stage Gain Audit ===")
    print(f"samples={samples_path}")
    print(f"run_name={run_name}")
    print(f"total_samples={total_samples}")
    print(f"two_stage_samples={two_stage_samples}")
    print(f"two_stage_rate={summary['two_stage_rate']:.4f}")
    print(f"repeat_high={repeat_high}")
    print(f"repeat_low_gain={repeat_low_gain}")
    print(f"repeat_low_gain_and_wrong={repeat_low_gain_and_wrong}")
    print(f"answer_changed={answer_changed}")
    print(f"answer_change_improve={answer_change_improve}")
    print(f"answer_change_degrade={answer_change_degrade}")
    print(f"answer_change_net_gain={summary['answer_change_net_gain']}")
    print(f"output_lowgain={low_gain_file}")
    print(f"output_summary={summary_file}")


if __name__ == "__main__":
    main()
