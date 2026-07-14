#!/usr/bin/env python3
"""
Filter the dataset using the MCQ Text Inference Detector report.

Usage:
    python filter_dataset_by_report.py --dataset input.json --report report.json --output filtered.json
"""

import argparse
import json
from pathlib import Path
from typing import Set


def load_deletable_ids(report_path: str) -> Set[str]:
    """从报告加载需要删除的 question_id 集合"""
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    deletable_questions = report.get("deletable_questions", [])
    return set(deletable_questions)


def filter_dataset(dataset_path: str, deletable_ids: Set[str]) -> dict:
    """过滤数据集，移除 deletable 的 MCQ 题目"""
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    filtered_samples = []

    for sample in dataset:
        sample_id = sample.get("id", "unknown")
        original_mcqs = sample.get("mcq_questions", [])

        # 过滤掉 deletable 的问题
        filtered_mcqs = []
        for i, mcq in enumerate(original_mcqs):
            question_id = f"{sample_id}_q{i}"
            if question_id not in deletable_ids:
                filtered_mcqs.append(mcq)

        # 只保留还有问题的样本
        if filtered_mcqs:
            filtered_sample = sample.copy()
            filtered_sample["mcq_questions"] = filtered_mcqs
            filtered_samples.append(filtered_sample)
            kept_count = len(filtered_mcqs)
            total_count = len(original_mcqs)
            print(f"  {sample_id}: {total_count} -> {kept_count} (删除 {total_count - kept_count})")

    return filtered_samples


def main():
    parser = argparse.ArgumentParser(
        description="根据检测报告过滤数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python filter_dataset_by_report.py --dataset dataset.json --report report.json --output filtered.json
  python filter_dataset_by_report.py -d dataset.json -r report.json -o filtered.json --keep_empty
        """,
    )

    parser.add_argument(
        "--dataset", "-d", type=str, required=True, help="输入数据集 JSON 文件路径"
    )
    parser.add_argument(
        "--report", "-r", type=str, required=True, help="检测报告 JSON 文件路径"
    )
    parser.add_argument(
        "--output", "-o", type=str, required=True, help="输出过滤后数据集的路径"
    )
    parser.add_argument(
        "--keep_empty",
        action="store_true",
        help="保留没有 MCQ 问题的空样本（默认删除）",
    )

    args = parser.parse_args()

    # 验证输入文件
    if not Path(args.dataset).exists():
        print(f"Error: 数据集文件不存在: {args.dataset}")
        return 1

    if not Path(args.report).exists():
        print(f"Error: 报告文件不存在: {args.report}")
        return 1

    print("=" * 60)
    print("根据检测报告过滤数据集")
    print("=" * 60)

    # 加载 deletable ID
    print(f"\n[1/2] 加载检测报告: {args.report}")
    deletable_ids = load_deletable_ids(args.report)
    print(f"  需要删除的题目数: {len(deletable_ids)}")

    # 过滤数据集
    print(f"\n[2/2] 过滤数据集: {args.dataset}")
    with open(args.dataset, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    original_sample_count = len(dataset)
    original_mcq_count = sum(len(s.get("mcq_questions", [])) for s in dataset)

    filtered_samples = []
    for sample in dataset:
        sample_id = sample.get("id", "unknown")
        original_mcqs = sample.get("mcq_questions", [])

        filtered_mcqs = []
        for i, mcq in enumerate(original_mcqs):
            question_id = f"{sample_id}_q{i}"
            if question_id not in deletable_ids:
                filtered_mcqs.append(mcq)

        # 决定是否保留
        if filtered_mcqs:
            filtered_sample = sample.copy()
            filtered_sample["mcq_questions"] = filtered_mcqs
            filtered_samples.append(filtered_sample)
        elif args.keep_empty:
            filtered_samples.append(sample.copy())
            filtered_sample["mcq_questions"] = []
            print(f"  {sample_id}: 保留空样本")

    filtered_sample_count = len(filtered_samples)
    filtered_mcq_count = sum(len(s.get("mcq_questions", [])) for s in filtered_samples)

    # 保存结果
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(filtered_samples, f, ensure_ascii=False, indent=2)

    # 打印统计
    print("\n" + "=" * 60)
    print("过滤完成!")
    print("=" * 60)
    print(f"  样本数: {original_sample_count} -> {filtered_sample_count}")
    print(f"  MCQ 问题数: {original_mcq_count} -> {filtered_mcq_count}")
    print(f"  删除问题数: {original_mcq_count - filtered_mcq_count}")
    print(f"  删除比例: {original_mcq_count - filtered_mcq_count} / {original_mcq_count} = {(original_mcq_count - filtered_mcq_count) / original_mcq_count * 100:.1f}%")
    print(f"\n  输出文件: {args.output}")

    return 0


if __name__ == "__main__":
    exit(main())
