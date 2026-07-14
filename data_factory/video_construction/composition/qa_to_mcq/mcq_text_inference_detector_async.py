#!/usr/bin/env python3
"""
MCQ Text Inference Detector (Async Version) - Detect whether MCQ questions can be answered by text alone

Async concurrent version that significantly improves processing speed.

Used to filter out "guessable" questions (those answerable from text alone),
which are invalid for video understanding tests and should be removed.

Core design:
1. Give the model an "unable to determine" option (E) to avoid forced-choice false deletions
2. Require the model to output a confidence level, distinguishing "truly inferable" from "random guess correct"
3. Require the model to state the reasoning basis type, aiding future question design improvements
4. Perform secondary verification on high-confidence correct predictions (shuffled option order)
5. Use async concurrent processing with a configurable concurrency level
"""

import argparse
import asyncio
import json
import os
import sys
import random
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, asdict, field
from enum import Enum
from datetime import datetime

try:
    from openai import AsyncOpenAI
except ImportError:
    print("Error: openai not installed. Run: pip install openai")
    sys.exit(1)


# 默认配置
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-reasoner"
DEFAULT_CONCURRENCY = 5  # 默认并发数


class ReasoningType(str, Enum):
    """推理依据类型"""

    OPTION_LENGTH = "option_length"  # 选项长度差异明显
    OPTION_STRUCTURE = "option_structure"  # 选项结构/语法差异
    COMMON_SENSE = "common_sense"  # 常识推断
    OPTION_CONTENT = "option_content"  # 选项内容本身有明显对错
    QUESTION_HINT = "question_hint"  # 问题中有提示
    ELIMINATION = "elimination"  # 排除法
    CANNOT_DETERMINE = "cannot_determine"  # 无法确定


class Classification(str, Enum):
    """题目分类结果"""

    DELETABLE = "deletable"  # 可删除 - 仅凭文本可蒙
    KEEP = "keep"  # 保留 - 需要视频理解
    REVIEW = "review"  # 待人工审核


@dataclass
class InferenceResult:
    """单次推理结果"""

    can_infer: bool  # 模型认为仅凭文本能否推断答案
    answer: str  # 模型选择的答案 (A/B/C/D/E)
    confidence: int  # 置信度 0-100
    reasoning_type: str  # 推理依据类型
    reasoning: str  # 具体推理过程
    reasoning_content: str = ""  # DeepSeek Reasoner 的思考链（如果有）


@dataclass
class QuestionAnalysis:
    """题目分析结果"""

    question_id: str
    mcq_question: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    correct_answer: str

    # 第一轮测试结果
    first_round: Optional[InferenceResult] = None
    first_round_correct: bool = False

    # 第二轮验证结果（打乱选项后）
    second_round: Optional[InferenceResult] = None
    second_round_correct: bool = False
    shuffled_mapping: Dict[str, str] = field(default_factory=dict)  # 打乱后的选项映射

    # 最终分类
    classification: Classification = Classification.KEEP
    classification_reason: str = ""


@dataclass
class DetectionReport:
    """检测报告"""

    total_questions: int = 0
    deletable_count: int = 0
    keep_count: int = 0
    review_count: int = 0

    deletable_questions: List[str] = field(default_factory=list)
    review_questions: List[str] = field(default_factory=list)
    details: List[Dict[str, Any]] = field(default_factory=list)


class AsyncMCQTextInferenceDetector:
    """异步 MCQ 文本推理检测器"""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        high_confidence_threshold: int = 70,
        low_confidence_threshold: int = 40,
        concurrency: int = DEFAULT_CONCURRENCY,
    ):
        """
        初始化检测器

        Args:
            api_key: DeepSeek API Key
            model: 模型名称
            base_url: API base URL
            max_retries: 最大重试次数
            retry_delay: 重试延迟（秒）
            high_confidence_threshold: 高置信度阈值
            low_confidence_threshold: 低置信度阈值
            concurrency: 并发请求数
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.high_confidence_threshold = high_confidence_threshold
        self.low_confidence_threshold = low_confidence_threshold
        self.concurrency = concurrency

        # 初始化异步 OpenAI Client
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        )

        # 并发控制信号量
        self.semaphore = asyncio.Semaphore(concurrency)

        # 统计信息
        self.processed_count = 0
        self.total_count = 0
        self._lock = asyncio.Lock()

        # 构建 system prompt
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        """构建 system prompt"""
        return """You are a test analysis expert. Your task is to analyze whether a multiple-choice question about video content can be answered correctly using ONLY the text information (question and options), WITHOUT watching the actual video.

## Your Task

Given a multiple-choice question that was originally designed to test video understanding:
1. Analyze if the correct answer can be inferred from text alone
2. If yes, identify what text-based clues allow this inference
3. Provide your confidence level (0-100)

## Important Guidelines

- You CANNOT watch the video - you only have access to the question text and options
- Be honest about whether you can infer the answer or not
- If you're guessing randomly, say so with low confidence
- If you find clear text-based clues, explain them specifically

## Output Format

You MUST respond in the following JSON format:

```json
{
  "can_infer": true/false,
  "answer": "A/B/C/D/E",
  "confidence": 0-100,
  "reasoning_type": "option_length|option_structure|common_sense|option_content|question_hint|elimination|cannot_determine",
  "reasoning": "Detailed explanation of your reasoning process"
}
```

Where:
- `can_infer`: Whether you believe the answer can be determined from text alone
- `answer`: Your chosen answer (A/B/C/D), or E if you truly cannot determine
- `confidence`: Your confidence level (0-100)
  - 0-30: Random guess, no real basis
  - 31-50: Slight inclination but uncertain
  - 51-70: Reasonable inference but not certain
  - 71-100: High confidence based on clear text clues
- `reasoning_type`: The primary type of reasoning used
  - "option_length": Options have noticeably different lengths
  - "option_structure": Options have different grammatical structures
  - "common_sense": Answer can be inferred from general knowledge
  - "option_content": Some options are obviously wrong/absurd
  - "question_hint": The question itself hints at the answer
  - "elimination": Can eliminate options to narrow down
  - "cannot_determine": No text-based way to determine
- `reasoning`: Your detailed reasoning process

## Critical Reminders

1. This is a VIDEO understanding question - the "correct" answer is based on video content you cannot see
2. Your goal is to detect if the question design has FLAWS that allow text-only inference
3. If you can answer correctly with high confidence without the video, the question is poorly designed
4. Be rigorous - don't claim you can infer if you're actually guessing"""

    def _build_user_prompt(
        self,
        question: str,
        option_a: str,
        option_b: str,
        option_c: str,
        option_d: str,
    ) -> str:
        """构建 user prompt"""
        return f"""Please analyze the following multiple-choice question. Remember: this is a VIDEO understanding question, but you can ONLY see the text.

## Question
{question}

## Options
A. {option_a}
B. {option_b}
C. {option_c}
D. {option_d}

Analyze whether you can determine the correct answer using ONLY the text information above, WITHOUT watching the video. Respond in JSON format."""

    async def call_api(self, user_prompt: str) -> Dict[str, Any]:
        """
        异步调用 DeepSeek API

        Args:
            user_prompt: 用户提示

        Returns:
            API 响应
        """
        for attempt in range(self.max_retries):
            try:
                async with self.semaphore:
                    response = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        max_tokens=4096,
                        temperature=0.0,  # 使用确定性输出
                    )

                if response and response.choices:
                    choice = response.choices[0]
                    content = choice.message.content or ""

                    # 获取 reasoning_content（如果模型支持）
                    reasoning_content = ""
                    if (
                        hasattr(choice.message, "reasoning_content")
                        and choice.message.reasoning_content
                    ):
                        reasoning_content = choice.message.reasoning_content

                    return {
                        "success": True,
                        "content": content,
                        "reasoning_content": reasoning_content,
                        "usage": {
                            "prompt_tokens": response.usage.prompt_tokens
                            if response.usage
                            else 0,
                            "completion_tokens": response.usage.completion_tokens
                            if response.usage
                            else 0,
                            "total_tokens": response.usage.total_tokens
                            if response.usage
                            else 0,
                        },
                    }
                else:
                    return {
                        "success": False,
                        "error": "Empty response from API",
                    }

            except Exception as e:
                error_str = str(e)

                # 检查是否是 rate limit 错误
                if "429" in error_str or "rate" in error_str.lower():
                    wait_time = self.retry_delay * (attempt + 1) * 2
                    print(
                        f"    [Rate limit] Waiting {wait_time}s before retry (attempt {attempt + 1}/{self.max_retries})..."
                    )
                    await asyncio.sleep(wait_time)
                    continue

                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue

                return {"success": False, "error": error_str}

        return {"success": False, "error": "Max retries exceeded"}

    def parse_response(
        self, content: str, reasoning_content: str = ""
    ) -> Optional[InferenceResult]:
        """解析 API 响应"""
        try:
            # 尝试提取 JSON
            json_text = content.strip()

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
            can_infer = data.get("can_infer", False)
            answer = data.get("answer", "E").upper()
            confidence = int(data.get("confidence", 0))
            reasoning_type = data.get("reasoning_type", "cannot_determine")
            reasoning = data.get("reasoning", "")

            # 验证 answer
            if answer not in ["A", "B", "C", "D", "E"]:
                answer = "E"

            # 验证 confidence
            confidence = max(0, min(100, confidence))

            return InferenceResult(
                can_infer=can_infer,
                answer=answer,
                confidence=confidence,
                reasoning_type=reasoning_type,
                reasoning=reasoning,
                reasoning_content=reasoning_content,
            )

        except json.JSONDecodeError as e:
            print(f"    [Parse Error] Failed to parse JSON: {e}")
            return None
        except Exception as e:
            print(f"    [Parse Error] {e}")
            return None

    def shuffle_options(
        self,
        option_a: str,
        option_b: str,
        option_c: str,
        option_d: str,
        correct_answer: str,
    ) -> Tuple[str, str, str, str, str, Dict[str, str]]:
        """
        打乱选项顺序

        Returns:
            (new_a, new_b, new_c, new_d, new_correct, mapping)
            mapping: 新选项 -> 原选项 的映射
        """
        options = [
            ("A", option_a),
            ("B", option_b),
            ("C", option_c),
            ("D", option_d),
        ]

        # 打乱顺序
        random.shuffle(options)

        # 构建新选项和映射
        new_options = []
        mapping = {}  # new_label -> old_label
        new_correct = ""

        for i, (old_label, content) in enumerate(options):
            new_label = chr(ord("A") + i)
            new_options.append(content)
            mapping[new_label] = old_label

            if old_label == correct_answer:
                new_correct = new_label

        return (
            new_options[0],
            new_options[1],
            new_options[2],
            new_options[3],
            new_correct,
            mapping,
        )

    async def analyze_question(
        self,
        question_id: str,
        mcq_question: str,
        option_a: str,
        option_b: str,
        option_c: str,
        option_d: str,
        correct_answer: str,
        verify: bool = True,
        question_index: int = 0,
    ) -> QuestionAnalysis:
        """
        异步分析单个题目

        Args:
            question_id: 题目 ID
            mcq_question: 问题
            option_a/b/c/d: 选项
            correct_answer: 正确答案
            verify: 是否对高置信度题目进行二次验证
            question_index: 题目索引（用于显示进度）

        Returns:
            QuestionAnalysis 对象
        """
        analysis = QuestionAnalysis(
            question_id=question_id,
            mcq_question=mcq_question,
            option_a=option_a,
            option_b=option_b,
            option_c=option_c,
            option_d=option_d,
            correct_answer=correct_answer,
        )

        # 第一轮测试
        user_prompt = self._build_user_prompt(
            mcq_question, option_a, option_b, option_c, option_d
        )

        result = await self.call_api(user_prompt)

        # 更新进度
        async with self._lock:
            self.processed_count += 1
            progress = f"[{self.processed_count}/{self.total_count}]"

        if not result["success"]:
            print(
                f"  {progress} [{question_id}] ✗ API failed: {result.get('error', 'Unknown')[:50]}"
            )
            analysis.classification = Classification.KEEP
            analysis.classification_reason = "API call failed"
            return analysis

        first_round = self.parse_response(
            result["content"],
            result.get("reasoning_content", ""),
        )

        if first_round is None:
            print(f"  {progress} [{question_id}] ✗ Parse failed")
            analysis.classification = Classification.KEEP
            analysis.classification_reason = "Failed to parse response"
            return analysis

        analysis.first_round = first_round
        analysis.first_round_correct = first_round.answer == correct_answer

        # 根据第一轮结果决定分类
        if first_round.answer == "E":
            analysis.classification = Classification.KEEP
            analysis.classification_reason = "Model selected E (cannot determine)"
            print(
                f"  {progress} [{question_id}] → KEEP (selected E, conf={first_round.confidence})"
            )
            return analysis

        if not analysis.first_round_correct:
            analysis.classification = Classification.KEEP
            analysis.classification_reason = "Model answered incorrectly"
            print(
                f"  {progress} [{question_id}] → KEEP (wrong: {first_round.answer}≠{correct_answer}, conf={first_round.confidence})"
            )
            return analysis

        # 选对了，根据置信度分类
        if first_round.confidence < self.low_confidence_threshold:
            analysis.classification = Classification.KEEP
            analysis.classification_reason = f"Low confidence ({first_round.confidence}) correct - likely random guess"
            print(
                f"  {progress} [{question_id}] → KEEP (low conf correct: {first_round.confidence})"
            )
            return analysis

        if first_round.confidence >= self.high_confidence_threshold:
            # 高置信度选对 - 需要二次验证
            if verify:
                # 打乱选项
                (
                    shuffled_a,
                    shuffled_b,
                    shuffled_c,
                    shuffled_d,
                    shuffled_correct,
                    mapping,
                ) = self.shuffle_options(
                    option_a, option_b, option_c, option_d, correct_answer
                )

                analysis.shuffled_mapping = mapping

                # 第二轮测试
                user_prompt_2 = self._build_user_prompt(
                    mcq_question, shuffled_a, shuffled_b, shuffled_c, shuffled_d
                )

                result_2 = await self.call_api(user_prompt_2)

                if result_2["success"]:
                    second_round = self.parse_response(
                        result_2["content"],
                        result_2.get("reasoning_content", ""),
                    )

                    if second_round:
                        analysis.second_round = second_round
                        analysis.second_round_correct = (
                            second_round.answer == shuffled_correct
                        )

                        if (
                            analysis.second_round_correct
                            and second_round.confidence
                            >= self.high_confidence_threshold
                        ):
                            # 两轮都高置信度选对 - 确认可删除
                            analysis.classification = Classification.DELETABLE
                            analysis.classification_reason = (
                                f"High confidence correct in both rounds "
                                f"(R1: {first_round.confidence}, R2: {second_round.confidence})"
                            )
                            print(
                                f"  {progress} [{question_id}] → DELETABLE (verified: R1={first_round.confidence}, R2={second_round.confidence})"
                            )
                        else:
                            # 第二轮失败或置信度下降 - 可能是巧合
                            analysis.classification = Classification.REVIEW
                            analysis.classification_reason = (
                                f"First round high confidence but second round "
                                f"{'incorrect' if not analysis.second_round_correct else f'lower confidence ({second_round.confidence})'}"
                            )
                            print(
                                f"  {progress} [{question_id}] → REVIEW (R2 inconsistent: {second_round.answer}, conf={second_round.confidence})"
                            )
                    else:
                        analysis.classification = Classification.REVIEW
                        analysis.classification_reason = "Second round parse failed"
                        print(
                            f"  {progress} [{question_id}] → REVIEW (R2 parse failed)"
                        )
                else:
                    analysis.classification = Classification.REVIEW
                    analysis.classification_reason = "Second round API call failed"
                    print(f"  {progress} [{question_id}] → REVIEW (R2 API failed)")
            else:
                # 不验证，直接标记为可删除
                analysis.classification = Classification.DELETABLE
                analysis.classification_reason = f"High confidence ({first_round.confidence}) correct - no verification"
                print(
                    f"  {progress} [{question_id}] → DELETABLE (no verify, conf={first_round.confidence})"
                )
        else:
            # 中等置信度选对 - 待审核
            analysis.classification = Classification.REVIEW
            analysis.classification_reason = (
                f"Medium confidence ({first_round.confidence}) correct"
            )
            print(
                f"  {progress} [{question_id}] → REVIEW (medium conf: {first_round.confidence})"
            )

        return analysis

    async def analyze_batch(
        self,
        questions: List[Dict[str, Any]],
        verify: bool = True,
        save_callback=None,
        save_interval: int = 10,
    ) -> List[QuestionAnalysis]:
        """
        异步批量分析题目

        Args:
            questions: 题目列表
            verify: 是否进行二次验证
            save_callback: 保存回调函数
            save_interval: 保存间隔

        Returns:
            分析结果列表
        """
        self.total_count = len(questions)
        self.processed_count = 0

        # 创建所有任务
        tasks = []
        for i, q in enumerate(questions):
            task = self.analyze_question(
                question_id=q["question_id"],
                mcq_question=q["mcq_question"],
                option_a=q["option_a"],
                option_b=q["option_b"],
                option_c=q["option_c"],
                option_d=q["option_d"],
                correct_answer=q["correct_answer"],
                verify=verify,
                question_index=i,
            )
            tasks.append(task)

        # 使用 asyncio.gather 并发执行，但保持结果顺序
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果
        analyses = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"  [Error] Question {i} failed with exception: {result}")
                # 创建一个默认的分析结果
                q = questions[i]
                analysis = QuestionAnalysis(
                    question_id=q["question_id"],
                    mcq_question=q["mcq_question"],
                    option_a=q["option_a"],
                    option_b=q["option_b"],
                    option_c=q["option_c"],
                    option_d=q["option_d"],
                    correct_answer=q["correct_answer"],
                    classification=Classification.KEEP,
                    classification_reason=f"Exception: {str(result)[:100]}",
                )
                analyses.append(analysis)
            else:
                analyses.append(result)

        return analyses


def load_mcq_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    """加载 MCQ 数据集"""
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_report(report: DetectionReport, output_path: str):
    """保存检测报告"""
    report_dict = {
        "summary": {
            "total_questions": report.total_questions,
            "deletable": report.deletable_count,
            "keep": report.keep_count,
            "review": report.review_count,
            "deletable_rate": f"{report.deletable_count / report.total_questions * 100:.1f}%"
            if report.total_questions > 0
            else "N/A",
        },
        "deletable_questions": report.deletable_questions,
        "review_questions": report.review_questions,
        "details": report.details,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)


async def main_async(args):
    """异步主函数"""
    # 获取 API Key
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("Error: 请通过 --api_key 或环境变量 DEEPSEEK_API_KEY 提供 API Key")
        sys.exit(1)

    # 验证输入文件
    if not os.path.exists(args.mcq_file):
        print(f"Error: MCQ 数据集文件不存在: {args.mcq_file}")
        sys.exit(1)

    print("=" * 70)
    print("MCQ Text Inference Detector (Async Version)")
    print("=" * 70)
    print(f"  Base URL: {args.base_url}")
    print(f"  Model: {args.model}")
    print(f"  Concurrency: {args.concurrency}")
    print(f"  High confidence threshold: {args.high_threshold}")
    print(f"  Low confidence threshold: {args.low_threshold}")
    print(f"  Verification: {'Disabled' if args.no_verify else 'Enabled'}")

    # 加载数据集
    print(f"\n[1/3] 加载 MCQ 数据集: {args.mcq_file}")
    dataset = load_mcq_dataset(args.mcq_file)

    # 提取所有 MCQ 问题
    all_questions = []
    for sample in dataset:
        sample_id = sample.get("id", "unknown")
        for i, mcq in enumerate(sample.get("mcq_questions", [])):
            question_id = f"{sample_id}_q{i}"
            all_questions.append(
                {
                    "question_id": question_id,
                    "sample_id": sample_id,
                    "mcq_question": mcq.get("mcq_question", ""),
                    "option_a": mcq.get("option_a", ""),
                    "option_b": mcq.get("option_b", ""),
                    "option_c": mcq.get("option_c", ""),
                    "option_d": mcq.get("option_d", ""),
                    "correct_answer": mcq.get("correct_answer", ""),
                    "original_question": mcq.get("original_question", ""),
                    "original_answer": mcq.get("original_answer", ""),
                }
            )

    print(f"  ✓ 加载了 {len(all_questions)} 个 MCQ 问题")

    # 应用数量限制
    questions_to_test = all_questions
    if args.max_questions is not None:
        questions_to_test = all_questions[: args.max_questions]

    print(f"  将测试 {len(questions_to_test)} 个问题")

    # 创建检测器
    print("\n[2/3] 初始化异步检测器...")
    detector = AsyncMCQTextInferenceDetector(
        api_key=api_key,
        model=args.model,
        base_url=args.base_url,
        high_confidence_threshold=args.high_threshold,
        low_confidence_threshold=args.low_threshold,
        concurrency=args.concurrency,
    )
    print(f"  ✓ 检测器已初始化 (并发数: {args.concurrency})")

    # 开始检测
    print("\n[3/3] 开始异步检测...")
    start_time = datetime.now()

    analyses = await detector.analyze_batch(
        questions=questions_to_test,
        verify=not args.no_verify,
        save_interval=args.save_interval,
    )

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    # 构建报告
    report = DetectionReport()
    report.total_questions = len(questions_to_test)

    for i, analysis in enumerate(analyses):
        q = questions_to_test[i]

        # 更新统计
        if analysis.classification == Classification.DELETABLE:
            report.deletable_count += 1
            report.deletable_questions.append(q["question_id"])
        elif analysis.classification == Classification.REVIEW:
            report.review_count += 1
            report.review_questions.append(q["question_id"])
        else:
            report.keep_count += 1

        # 记录详细信息
        detail = {
            "question_id": q["question_id"],
            "sample_id": q["sample_id"],
            "mcq_question": q["mcq_question"],
            "options": {
                "A": q["option_a"],
                "B": q["option_b"],
                "C": q["option_c"],
                "D": q["option_d"],
            },
            "correct_answer": q["correct_answer"],
            "classification": analysis.classification.value,
            "classification_reason": analysis.classification_reason,
            "first_round": asdict(analysis.first_round)
            if analysis.first_round
            else None,
            "first_round_correct": analysis.first_round_correct,
            "second_round": asdict(analysis.second_round)
            if analysis.second_round
            else None,
            "second_round_correct": analysis.second_round_correct,
            "shuffled_mapping": analysis.shuffled_mapping,
        }
        report.details.append(detail)

    # 保存报告
    save_report(report, args.output)

    # 打印统计
    print("\n" + "=" * 70)
    print("检测完成!")
    print("=" * 70)
    print(f"  总题目数: {report.total_questions}")
    print(
        f"  可删除: {report.deletable_count} ({report.deletable_count / report.total_questions * 100:.1f}%)"
    )
    print(
        f"  保留: {report.keep_count} ({report.keep_count / report.total_questions * 100:.1f}%)"
    )
    print(
        f"  待审核: {report.review_count} ({report.review_count / report.total_questions * 100:.1f}%)"
    )
    print(f"\n  耗时: {duration:.1f} 秒")
    print(f"  平均速度: {report.total_questions / duration:.2f} 题/秒")
    print(f"  输出文件: {args.output}")

    if report.deletable_questions:
        print(f"\n  可删除的题目 ID:")
        for qid in report.deletable_questions[:10]:
            print(f"    - {qid}")
        if len(report.deletable_questions) > 10:
            print(f"    ... 还有 {len(report.deletable_questions) - 10} 个")


def main():
    parser = argparse.ArgumentParser(
        description="检测 MCQ 题目是否仅凭文本就能推断答案（异步并发版本）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
示例用法:
  # 基本用法（默认并发数 {DEFAULT_CONCURRENCY}）
  python mcq_text_inference_detector_async.py --mcq_file mcq_dataset.json --output report.json

  # 自定义并发数
  python mcq_text_inference_detector_async.py --mcq_file mcq_dataset.json --output report.json --concurrency 10

  # 限制测试数量（用于调试）
  python mcq_text_inference_detector_async.py --mcq_file mcq_dataset.json --output report.json --max_questions 10

  # 跳过二次验证
  python mcq_text_inference_detector_async.py --mcq_file mcq_dataset.json --output report.json --no_verify

  # 自定义置信度阈值
  python mcq_text_inference_detector_async.py --mcq_file mcq_dataset.json --output report.json --high_threshold 80 --low_threshold 30

环境变量:
  DEEPSEEK_API_KEY  DeepSeek API Key（也可以通过 --api_key 指定）

默认配置:
  base_url: {DEFAULT_BASE_URL}
  model: {DEFAULT_MODEL}
  concurrency: {DEFAULT_CONCURRENCY}
        """,
    )

    # 必需参数
    parser.add_argument(
        "--mcq_file",
        "-m",
        type=str,
        required=True,
        help="MCQ 数据集 JSON 文件路径（qa_to_mcq_converter.py 的输出）",
    )
    parser.add_argument(
        "--output", "-o", type=str, required=True, help="输出报告的路径"
    )

    # 可选参数
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="DeepSeek API Key（默认从环境变量读取）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"模型名称（默认: {DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=f"API base URL（默认: {DEFAULT_BASE_URL}）",
    )
    parser.add_argument(
        "--concurrency",
        "-c",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"并发请求数（默认: {DEFAULT_CONCURRENCY}）",
    )
    parser.add_argument(
        "--max_questions", type=int, default=None, help="最大测试题目数量（用于调试）"
    )
    parser.add_argument(
        "--no_verify", action="store_true", help="跳过二次验证（打乱选项验证）"
    )
    parser.add_argument(
        "--high_threshold", type=int, default=70, help="高置信度阈值（默认: 70）"
    )
    parser.add_argument(
        "--low_threshold", type=int, default=40, help="低置信度阈值（默认: 40）"
    )
    parser.add_argument(
        "--save_interval", type=int, default=10, help="每处理多少题保存一次（默认: 10）"
    )

    args = parser.parse_args()

    # 运行异步主函数
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

