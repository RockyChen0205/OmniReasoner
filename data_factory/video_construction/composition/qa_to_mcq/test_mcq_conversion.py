#!/usr/bin/env python3
"""
MCQ conversion feature test script

Quick test for converting a single video and QA pair into MCQ format.
Uses Google GenAI SDK.
"""

import argparse
import json
import os
import sys

# 导入转换器和默认配置
from qa_to_mcq_converter import QAToMCQConverter, DEFAULT_BASE_URL, DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(
        description="测试 MCQ 转换功能（使用 Google GenAI SDK）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
示例用法:
  # 测试单个视频和问答对
  python test_mcq_conversion.py \\
    --video test_video.mp4 \\
    --question "What is the main topic of this video?" \\
    --answer "The video discusses machine learning techniques."

  # 使用 JSON 文件输入多个问答对
  python test_mcq_conversion.py \\
    --video test_video.mp4 \\
    --qa_file questions.json

  # 使用自定义 base_url
  python test_mcq_conversion.py \\
    --video test_video.mp4 \\
    --question "Question?" \\
    --answer "Answer" \\
    --base_url https://your-api-endpoint.com/v1

questions.json 格式:
[
  {{"question": "Question 1?", "answer": "Answer 1"}},
  {{"question": "Question 2?", "answer": "Answer 2"}}
]

默认配置:
  base_url: {DEFAULT_BASE_URL}
  model: {DEFAULT_MODEL}
        """,
    )

    # 必需参数
    parser.add_argument("--video", "-v", type=str, required=True, help="视频文件路径")

    # QA 输入方式（二选一）
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question", "-q", type=str, help="问题文本")
    group.add_argument("--qa_file", type=str, help="包含多个 QA 对的 JSON 文件")

    parser.add_argument(
        "--answer",
        "-a",
        type=str,
        default=None,
        help="答案文本（与 --question 配合使用）",
    )

    # 可选参数
    parser.add_argument("--api_key", type=str, default=None, help="Gemini API Key")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Gemini 模型名称（默认: {DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=f"API base URL（默认: {DEFAULT_BASE_URL}）",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None, help="输出 JSON 文件路径（可选）"
    )

    args = parser.parse_args()

    # 验证参数
    if args.question and not args.answer:
        print("Error: --answer 是必需的，当使用 --question 时")
        sys.exit(1)

    # 获取 API Key
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: 请通过 --api_key 或环境变量 GEMINI_API_KEY 提供 API Key")
        sys.exit(1)

    # 验证视频文件
    if not os.path.exists(args.video):
        print(f"Error: 视频文件不存在: {args.video}")
        sys.exit(1)

    # 准备 QA 列表
    if args.question:
        qa_list = [{"question": args.question, "answer": args.answer}]
    else:
        with open(args.qa_file, "r", encoding="utf-8") as f:
            qa_list = json.load(f)

    print("=" * 60)
    print("MCQ Conversion Test (Google GenAI SDK)")
    print("=" * 60)
    print(f"Video: {args.video}")
    print(f"Base URL: {args.base_url}")
    print(f"Model: {args.model}")
    print(f"Number of QA pairs: {len(qa_list)}")
    print("=" * 60)

    # 创建转换器
    converter = QAToMCQConverter(
        api_key=api_key,
        model=args.model,
        base_url=args.base_url,
    )

    results = []

    for i, qa in enumerate(qa_list):
        print(f"\n--- QA {i + 1}/{len(qa_list)} ---")
        print(f"Q: {qa['question']}")
        print(f"A: {qa['answer']}")
        print("\nConverting to MCQ...")

        mcq = converter.convert_qa_to_mcq(
            video_path=args.video, question=qa["question"], answer=qa["answer"]
        )

        if mcq:
            print("\n✓ Conversion successful!")
            print(f"\nMCQ Question: {mcq.mcq_question}")
            print(f"\nOptions:")
            print(f"  A. {mcq.option_a}")
            print(f"  B. {mcq.option_b}")
            print(f"  C. {mcq.option_c}")
            print(f"  D. {mcq.option_d}")
            print(f"\nCorrect Answer: {mcq.correct_answer}")
            print(f"\nExplanation: {mcq.explanation}")

            results.append(
                {
                    "original_question": qa["question"],
                    "original_answer": qa["answer"],
                    "mcq_question": mcq.mcq_question,
                    "option_a": mcq.option_a,
                    "option_b": mcq.option_b,
                    "option_c": mcq.option_c,
                    "option_d": mcq.option_d,
                    "correct_answer": mcq.correct_answer,
                    "explanation": mcq.explanation,
                }
            )
        else:
            print("\n✗ Conversion failed!")
            results.append(
                {
                    "original_question": qa["question"],
                    "original_answer": qa["answer"],
                    "error": "Conversion failed",
                }
            )

    # 保存结果
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {args.output}")

    # 打印统计
    success_count = sum(1 for r in results if "error" not in r)
    print(f"\n" + "=" * 60)
    print(f"Summary: {success_count}/{len(qa_list)} successful")
    print("=" * 60)


if __name__ == "__main__":
    main()
