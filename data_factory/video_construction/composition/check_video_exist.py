#!/usr/bin/env python3
"""
Check whether merged_video_full_path entries in long_video_dataset.json exist on disk.
"""

import json
import os
import sys
from pathlib import Path


def check_dataset(dataset_path: str) -> dict:
    """
    检查数据集中所有视频文件的存在性

    Args:
        dataset_path: long_video_dataset.json 文件路径

    Returns:
        检查结果统计
    """
    if not os.path.exists(dataset_path):
        print(f"❌ 数据集文件不存在: {dataset_path}")
        return {}

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"📊 加载了 {len(dataset)} 个样本\n")

    stats = {
        "total": len(dataset),
        "exists": 0,
        "missing": 0,
        "no_path_field": 0,
        "missing_files": [],
    }

    for i, sample in enumerate(dataset):
        video_path = sample.get("merged_video_full_path", "")
        sample_id = sample.get("id", i + 1)

        if not video_path:
            stats["no_path_field"] += 1
            print(f"[{sample_id:04d}] ⚠️  无 merged_video_full_path 字段")
            continue

        if os.path.exists(video_path):
            stats["exists"] += 1
            if (i + 1) % 100 == 0 or i < 10:
                print(f"[{sample_id:04d}] ✅ 存在: {os.path.basename(video_path)}")
        else:
            stats["missing"] += 1
            stats["missing_files"].append({
                "sample_id": sample_id,
                "video_path": video_path,
            })
            print(f"[{sample_id:04d}] ❌ 缺失: {video_path}")

    return stats


def print_summary(stats: dict) -> None:
    """打印检查结果摘要"""
    print("\n" + "=" * 60)
    print("📋 检查结果摘要")
    print("=" * 60)
    print(f"总样本数:      {stats['total']}")
    print(f"视频存在:      {stats['exists']}")
    print(f"视频缺失:      {stats['missing']}")
    print(f"无路径字段:    {stats['no_path_field']}")
    print("-" * 60)

    if stats["missing"] > 0:
        missing_rate = stats["missing"] / (stats["total"] - stats["no_path_field"]) * 100
        print(f"缺失率:        {missing_rate:.2f}%")
        print("\n缺失的视频文件:")
        for item in stats["missing_files"][:20]:  # 只显示前20个
            print(f"  [{item['sample_id']:04d}] {os.path.basename(item['video_path'])}")
        if len(stats["missing_files"]) > 20:
            print(f"  ... 还有 {len(stats['missing_files']) - 20} 个")
    else:
        print("✅ 所有视频文件都存在！")

    print("=" * 60)


def save_missing_report(stats: dict, output_path: str) -> None:
    """保存缺失文件报告"""
    if not stats["missing_files"]:
        print("\n📝 无缺失文件，不生成报告")
        return

    report = {
        "check_time": str(Path(__file__).stat().st_mtime),
        "total_samples": stats["total"],
        "exists": stats["exists"],
        "missing": stats["missing"],
        "missing_files": stats["missing_files"],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n📝 缺失报告已保存到: {output_path}")


def main():
    # 默认路径
    default_dataset_path = "output/finevideo_long_video_dataset/long_video_dataset.json"
    default_output_path = "output/finevideo_long_video_dataset/missing_videos.json"

    # 支持命令行参数
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        dataset_path = default_dataset_path

    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    else:
        output_path = default_output_path

    print(f"📂 数据集路径: {dataset_path}\n")

    stats = check_dataset(dataset_path)
    print_summary(stats)
    save_missing_report(stats, output_path)


if __name__ == "__main__":
    main()
