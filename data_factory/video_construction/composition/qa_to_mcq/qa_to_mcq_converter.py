#!/usr/bin/env python3
"""
QA to MCQ Converter using Gemini API (Google GenAI SDK)

Converts QA pairs from the long video reasoning dataset into multiple-choice question (MCQ) format.
Input: segment video files (with audio) and original QA pairs
Output: rewritten MCQs (including question, 4 options A B C D, correct answer)

Key design principles:
1. Options of similar length to avoid length bias
2. Options reasonably set based on audio/video content
3. Options should not reveal too much information to prevent guessing
4. Distractors should be somewhat plausible but incorrect
"""

import argparse
import json
import os
import sys
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, asdict

try:
    from google import genai
    from google.genai import types
except ImportError:
    print("Error: google-genai not installed. Run: pip install google-genai")
    sys.exit(1)


# 默认配置
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-2.0-flash-001"


@dataclass
class MCQQuestion:
    """多选题数据结构"""

    original_question: str
    original_answer: str
    mcq_question: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    correct_answer: str  # A, B, C, or D
    explanation: str  # 为什么其他选项是错误的


@dataclass
class SegmentMCQ:
    """Segment 级别的 MCQ 数据"""

    video_id: str
    video_path: str
    mcq_questions: List[MCQQuestion]


class QAToMCQConverter:
    """QA 到 MCQ 转换器"""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        """
        初始化转换器

        Args:
            api_key: Gemini API Key
            model: 模型名称
            base_url: API base URL
            max_retries: 最大重试次数
            retry_delay: 重试延迟（秒）
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # 初始化 GenAI Client
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version="v1",
                base_url=base_url,
            ),
        )

        # MCQ 生成的 system prompt
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        """Build system prompt for MCQ generation"""
        return """You are an expert multiple-choice question (MCQ) designer, skilled at creating high-quality questions based on video content.

Your task is to convert the given question-answer (QA) pairs into multiple-choice format (4 options A B C D).

## Design Principles

### 1. Option Length & Structure Balance (CRITICAL - HIGHEST PRIORITY)
This is the most important requirement. Test-takers often guess by comparing option lengths.

**Strict Length Requirements:**
- All 4 options MUST have nearly identical character/word counts (within 10-15% variance)
- The correct answer MUST NOT be the longest option
- The correct answer MUST NOT be the shortest option
- The correct answer MUST NOT be noticeably different in length from distractors
- If the correct answer is naturally long, EXTEND all distractors to match
- If the correct answer is naturally short, SHORTEN it or extend distractors

**Anti-Pattern Detection - AVOID THESE:**
- ❌ "Three short + one long" pattern (correct answer is the detailed one)
- ❌ "Three long + one short" pattern (correct answer is the concise one)
- ❌ Correct answer being the only option with specific details/numbers
- ❌ Correct answer being the only option without qualifiers
- ❌ Distractors that are obviously padded or truncated

**Structural Consistency:**
- All options MUST use the same grammatical structure
- All options MUST use the same sentence pattern (e.g., all start with verb, or all are noun phrases)
- All options MUST have the same level of specificity and detail
- If one option has a number, all should have numbers
- If one option has a time reference, all should have time references
- If one option has a location, all should have locations

**Self-Check Before Output:**
1. Count the characters/words in each option
2. Verify the longest and shortest options differ by less than 15%
3. Confirm the correct answer is NOT an outlier in length
4. Ensure all options follow the same sentence structure

### 2. Distractor Design Principles
- **Based on Video Content**: Distractors must be related to elements appearing in the video, not fabricated
- **Reasonable Deceptiveness**: Distractors should look plausible but can be ruled out after careful video viewing
- **Avoid Obvious Errors**: Do not use absurd options that contradict common sense
- **Consistent Types**: If the correct answer is a number/time/person name, distractors should also be of the same type
- **Equal Plausibility Appearance**: All options should appear equally reasonable at first glance

### 3. Anti-Guessing Strategies
- **Avoid Extreme Words**: Do not use extreme words like "always", "never", "all" in options
- **Avoid Patterning**: The correct answer position should be randomly distributed
- **Balanced Detail**: Do not make the correct answer more specific or vague than distractors
- **Avoid Clue Leakage**: Question and option wording should not hint at the correct answer
- **No Unique Features**: The correct answer should not have any unique characteristic that sets it apart

### 4. Video Understanding Requirements
- Carefully observe the visual content of the video
- Pay attention to audio/dialogue in the video
- Combine visual and auditory information to understand content
- Design distractors based on actual video content

## Output Format

Please output in the following JSON format without any additional explanations:

```json
{
  "mcq_question": "Rewritten question (fine-tune wording if needed to better fit multiple-choice format)",
  "option_a": "Content of option A",
  "option_b": "Content of option B",
  "option_c": "Content of option C",
  "option_d": "Content of option D",
  "correct_answer": "Letter of correct answer (A/B/C/D)",
  "explanation": "Brief explanation of why the correct answer is right and why other options are wrong"
}
```

## Final Checklist (MUST VERIFY)
Before generating output, verify:
1. ✓ All 4 options have similar length (within 15% variance)
2. ✓ The correct answer is NOT the longest or shortest option
3. ✓ All options use identical grammatical structure
4. ✓ All options have the same level of detail/specificity
5. ✓ No option stands out visually or structurally
6. ✓ A test-taker cannot guess the answer by comparing option formats

Notes:
1. Output must be valid JSON format
2. Correct answer position should be randomly distributed among A/B/C/D
3. All options must be complete sentences or phrases, cannot be empty
4. The explanation field should be concise and clear"""

    def read_video_bytes(self, video_path: str) -> Optional[bytes]:
        """读取视频文件字节数据"""
        if not os.path.exists(video_path):
            print(f"Error: 视频文件不存在: {video_path}")
            return None

        try:
            with open(video_path, "rb") as f:
                return f.read()
        except Exception as e:
            print(f"Error: 读取视频文件失败: {e}")
            return None

    def call_gemini_api(
        self, video_bytes: bytes, question: str, answer: str
    ) -> Dict[str, Any]:
        """
        调用 Gemini API 生成 MCQ

        Args:
            video_bytes: 视频文件字节数据
            question: 原始问题
            answer: 原始答案

        Returns:
            API 响应
        """
        # Build user request
        user_prompt = f"""Please watch the video below and convert the following Q&A pair into multiple-choice format.

## Original Question
{question}

## Original Answer
{answer}

Based on the video content, design three reasonable distractors and randomly arrange the correct answer position. Output the multiple-choice question in JSON format."""

        # 构建请求内容
        contents = [
            self.system_prompt,
            types.Part.from_bytes(
                data=video_bytes,
                mime_type="video/mp4",
            ),
            user_prompt,
        ]

        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        max_output_tokens=4096,
                        temperature=0.7,  # 适度的随机性以生成多样化的干扰项
                        top_p=0.95,
                        top_k=64,
                        response_mime_type="application/json",  # 请求 JSON 输出
                    ),
                )

                # 检查响应
                if response and response.text:
                    return {
                        "success": True,
                        "response_text": response.text,
                        "usage": {
                            "prompt_tokens": getattr(
                                response.usage_metadata, "prompt_token_count", 0
                            )
                            if response.usage_metadata
                            else 0,
                            "candidates_tokens": getattr(
                                response.usage_metadata, "candidates_token_count", 0
                            )
                            if response.usage_metadata
                            else 0,
                            "total_tokens": getattr(
                                response.usage_metadata, "total_token_count", 0
                            )
                            if response.usage_metadata
                            else 0,
                        },
                    }
                else:
                    return {
                        "success": False,
                        "error": "Empty response from API",
                        "response": str(response) if response else None,
                    }

            except Exception as e:
                error_str = str(e)
                print(f"Error on attempt {attempt + 1}/{self.max_retries}: {error_str}")

                # 检查是否是 rate limit 错误
                if "429" in error_str or "rate" in error_str.lower():
                    wait_time = self.retry_delay * (attempt + 1)
                    print(f"Rate limit hit, waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                    continue

                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                    continue

                return {"success": False, "error": error_str}

        return {"success": False, "error": "Max retries exceeded"}

    def parse_mcq_response(
        self, response_text: str, original_question: str, original_answer: str
    ) -> Optional[MCQQuestion]:
        """解析 Gemini 返回的 MCQ JSON"""
        try:
            # 尝试提取 JSON
            json_text = response_text.strip()

            # 如果返回包含 markdown 代码块，提取其中的 JSON
            if "```json" in json_text:
                start = json_text.find("```json") + 7
                end = json_text.find("```", start)
                json_text = json_text[start:end].strip()
            elif "```" in json_text:
                start = json_text.find("```") + 3
                end = json_text.find("```", start)
                json_text = json_text[start:end].strip()

            data = json.loads(json_text)

            # 验证必要字段
            required_fields = [
                "mcq_question",
                "option_a",
                "option_b",
                "option_c",
                "option_d",
                "correct_answer",
            ]

            for field in required_fields:
                if field not in data:
                    print(f"Warning: Missing field '{field}' in response")
                    return None

            # 验证 correct_answer 是有效的选项
            correct_answer = data["correct_answer"].upper()
            if correct_answer not in ["A", "B", "C", "D"]:
                print(f"Warning: Invalid correct_answer '{correct_answer}'")
                return None

            return MCQQuestion(
                original_question=original_question,
                original_answer=original_answer,
                mcq_question=data["mcq_question"],
                option_a=data["option_a"],
                option_b=data["option_b"],
                option_c=data["option_c"],
                option_d=data["option_d"],
                correct_answer=correct_answer,
                explanation=data.get("explanation", ""),
            )

        except json.JSONDecodeError as e:
            print(f"Error: Failed to parse JSON: {e}")
            print(f"Response text: {response_text[:500]}...")
            return None
        except Exception as e:
            print(f"Error parsing MCQ response: {e}")
            return None

    def convert_qa_to_mcq(
        self, video_path: str, question: str, answer: str
    ) -> Optional[MCQQuestion]:
        """
        将单个 QA 对转换为 MCQ

        Args:
            video_path: 视频文件路径
            question: 原始问题
            answer: 原始答案

        Returns:
            MCQQuestion 对象，失败返回 None
        """
        # 读取视频
        video_bytes = self.read_video_bytes(video_path)
        if video_bytes is None:
            return None

        # 调用 API
        result = self.call_gemini_api(video_bytes, question, answer)

        if not result["success"]:
            print(f"API call failed: {result.get('error', 'Unknown error')}")
            return None

        # 解析响应
        mcq = self.parse_mcq_response(result["response_text"], question, answer)

        return mcq

    def convert_segment_qas(
        self,
        video_path: str,
        video_id: str,
        qa_list: List[Dict[str, str]],
        max_questions: Optional[int] = None,
    ) -> SegmentMCQ:
        """
        转换一个 segment 的所有 QA

        Args:
            video_path: 视频文件路径
            video_id: 视频 ID
            qa_list: QA 列表
            max_questions: 最大问题数量（用于调试）

        Returns:
            SegmentMCQ 对象
        """
        mcq_questions = []

        # 限制问题数量（用于调试）
        questions_to_process = qa_list
        if max_questions is not None:
            questions_to_process = qa_list[:max_questions]

        for i, qa in enumerate(questions_to_process):
            print(
                f"  Converting Q{i + 1}/{len(questions_to_process)}: {qa['question'][:50]}..."
            )

            mcq = self.convert_qa_to_mcq(video_path, qa["question"], qa["answer"])

            if mcq is not None:
                mcq_questions.append(mcq)
                print("    ✓ Successfully converted to MCQ")
            else:
                print("    ✗ Failed to convert")

            # 添加延迟避免 rate limit
            time.sleep(0.5)

        return SegmentMCQ(
            video_id=video_id, video_path=video_path, mcq_questions=mcq_questions
        )


def load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    """加载长视频数据集 JSON"""
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_mcq_dataset(mcq_data: List[Dict[str, Any]], output_path: str):
    """保存 MCQ 数据集"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(mcq_data, f, ensure_ascii=False, indent=2)


def convert_mcq_to_dict(mcq: MCQQuestion) -> Dict[str, Any]:
    """将 MCQQuestion 转换为字典"""
    return asdict(mcq)


def main():
    parser = argparse.ArgumentParser(
        description="将长视频 QA 数据转换为 MCQ 格式（使用 Google GenAI SDK）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
示例用法:
  # 转换整个数据集
  python qa_to_mcq_converter.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json

  # 调试模式：只转换前 5 个 sample，每个 sample 最多 2 个问题
  python qa_to_mcq_converter.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json --max_samples 5 --max_questions 2

  # 使用自定义 base_url
  python qa_to_mcq_converter.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json --base_url https://your-api-endpoint.com/v1

  # 指定 API Key
  export GEMINI_API_KEY=your_api_key
  python qa_to_mcq_converter.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json

环境变量:
  GEMINI_API_KEY  Google API Key（也可以通过 --api_key 指定）

默认配置:
  base_url: {DEFAULT_BASE_URL}
  model: {DEFAULT_MODEL}
        """,
    )

    # 必需参数
    parser.add_argument(
        "--dataset", "-d", type=str, required=True, help="长视频数据集 JSON 文件路径"
    )
    parser.add_argument(
        "--video_dir",
        "-v",
        type=str,
        required=True,
        help="视频文件所在目录（temp_videos 目录）",
    )
    parser.add_argument(
        "--output", "-o", type=str, required=True, help="输出 MCQ 数据集的路径"
    )

    # 可选参数
    parser.add_argument(
        "--api_key", type=str, default=None, help="Gemini API Key（默认从环境变量读取）"
    )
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
        "--max_samples", type=int, default=None, help="最大处理 sample 数量（用于调试）"
    )
    parser.add_argument(
        "--max_questions",
        type=int,
        default=None,
        help="每个 segment 最大处理问题数量（用于调试）",
    )
    parser.add_argument(
        "--start_sample",
        type=int,
        default=0,
        help="从第几个 sample 开始处理（用于断点续传）",
    )
    parser.add_argument("--verbose", action="store_true", help="显示详细输出")

    args = parser.parse_args()

    # 获取 API Key
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: 请通过 --api_key 或环境变量 GEMINI_API_KEY 提供 API Key")
        sys.exit(1)

    # 验证输入文件
    if not os.path.exists(args.dataset):
        print(f"Error: 数据集文件不存在: {args.dataset}")
        sys.exit(1)

    if not os.path.exists(args.video_dir):
        print(f"Error: 视频目录不存在: {args.video_dir}")
        sys.exit(1)

    print("=" * 60)
    print("QA to MCQ Converter (Google GenAI SDK)")
    print("=" * 60)
    print(f"  Base URL: {args.base_url}")
    print(f"  Model: {args.model}")

    # 加载数据集
    print(f"\n[1/3] 加载数据集: {args.dataset}")
    dataset = load_dataset(args.dataset)
    print(f"  ✓ 加载了 {len(dataset)} 个 sample")

    # 应用 sample 限制
    samples_to_process = dataset[args.start_sample :]
    if args.max_samples is not None:
        samples_to_process = samples_to_process[: args.max_samples]

    print(
        f"  将处理 {len(samples_to_process)} 个 sample（从 #{args.start_sample + 1} 开始）"
    )

    # 创建转换器
    print("\n[2/3] 初始化转换器...")
    converter = QAToMCQConverter(
        api_key=api_key,
        model=args.model,
        base_url=args.base_url,
    )
    print("  ✓ 转换器已初始化")

    # 处理每个 sample
    print("\n[3/3] 开始转换...")

    mcq_dataset = []
    success_count = 0
    fail_count = 0

    for i, sample in enumerate(samples_to_process):
        sample_idx = args.start_sample + i
        print(f"\n--- Sample {sample_idx + 1} ---")

        sample_mcq = {
            "id": sample.get("id", sample_idx + 1),
            "merged_video_path": sample.get("merged_video_path", ""),
            "total_duration": sample.get("total_duration", 0),
            "num_segments": sample.get("num_segments", 0),
            "segments": [],
            "mcq_questions": [],
        }

        # 处理每个 segment
        for seg_idx, segment in enumerate(sample.get("segments", [])):
            video_id = segment.get("video_id", "")
            video_path = os.path.join(args.video_dir, f"{video_id}.mp4")

            # 检查视频文件是否存在
            if not os.path.exists(video_path):
                print(f"  ⚠ Segment {seg_idx + 1}: 视频文件不存在 ({video_id}.mp4)")
                continue

            print(f"\n  Segment {seg_idx + 1}: {video_id}")

            # 获取该 segment 的问题
            # 问题存储在 sample["questions"] 中，通过 source_segment_idx 关联
            segment_questions = [
                q
                for q in sample.get("questions", [])
                if q.get("source_segment_idx") == seg_idx
            ]

            if not segment_questions:
                print("    No questions for this segment")
                continue

            print(f"    Found {len(segment_questions)} questions")

            # 转换该 segment 的 QA 到 MCQ
            segment_mcq = converter.convert_segment_qas(
                video_path=video_path,
                video_id=video_id,
                qa_list=[
                    {"question": q["question"], "answer": q["answer"]}
                    for q in segment_questions
                ],
                max_questions=args.max_questions,
            )

            # 记录结果
            for j, mcq in enumerate(segment_mcq.mcq_questions):
                mcq_entry = {
                    "segment_idx": seg_idx,
                    "video_id": video_id,
                    "segment_start_time": segment.get("start_time", 0),
                    "segment_end_time": segment.get("end_time", 0),
                    **convert_mcq_to_dict(mcq),
                }
                sample_mcq["mcq_questions"].append(mcq_entry)
                success_count += 1

            fail_count += len(segment_questions) - len(segment_mcq.mcq_questions)

            # 保留原始 segment 信息
            sample_mcq["segments"].append(
                {
                    "video_id": video_id,
                    "start_time": segment.get("start_time", 0),
                    "end_time": segment.get("end_time", 0),
                    "duration": segment.get("duration", 0),
                    "metadata": segment.get("metadata", {}),
                }
            )

        mcq_dataset.append(sample_mcq)

        # 定期保存（每 10 个 sample）
        if (i + 1) % 10 == 0:
            save_mcq_dataset(mcq_dataset, args.output)
            print(f"\n  [Progress] Saved {len(mcq_dataset)} samples to {args.output}")

    # 最终保存
    save_mcq_dataset(mcq_dataset, args.output)

    # 打印统计
    print("\n" + "=" * 60)
    print("转换完成!")
    print("=" * 60)
    print(f"  处理的 sample 数: {len(samples_to_process)}")
    print(f"  成功转换的问题数: {success_count}")
    print(f"  失败的问题数: {fail_count}")
    print(
        f"  成功率: {success_count / (success_count + fail_count) * 100:.1f}%"
        if (success_count + fail_count) > 0
        else "N/A"
    )
    print(f"  输出文件: {args.output}")


if __name__ == "__main__":
    main()
