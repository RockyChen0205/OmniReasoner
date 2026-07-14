#!/usr/bin/env python3
"""
QA to MCQ Converter using Gemini API (Google GenAI SDK) - Async Version

Async version with concurrent processing and checkpoint-based resume.

Features:
1. Async concurrent API calls, significantly improving processing speed
2. Fine-grained checkpoint resume mechanism (checkpoint file)
3. Concurrency control to avoid rate limits
4. Progress bar display
5. Automatic retry of failed tasks

Key design principles:
1. Options of similar length to avoid length bias
2. Options reasonably set based on audio/video content
3. Options should not reveal too much information to prevent guessing
4. Distractors should be somewhat plausible but incorrect
"""

import argparse
import asyncio
import json
import os
import sys
import time
import hashlib
from typing import Optional, Dict, Any, List, Set, Tuple
from dataclasses import dataclass, asdict, field
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

try:
    from google import genai
    from google.genai import types
except ImportError:
    print("Error: google-genai not installed. Run: pip install google-genai")
    sys.exit(1)

try:
    import aiofiles
except ImportError:
    print("Warning: aiofiles not installed. Run: pip install aiofiles")
    print("Falling back to sync file operations.")
    aiofiles = None

try:
    from tqdm.asyncio import tqdm as async_tqdm
    from tqdm import tqdm
except ImportError:
    print("Warning: tqdm not installed. Run: pip install tqdm")
    async_tqdm = None
    tqdm = None


# 默认配置
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-2.0-flash-001"
DEFAULT_CONCURRENCY = 5  # 默认并发数
DEFAULT_CHECKPOINT_INTERVAL = 10  # 每处理 N 个问题保存一次 checkpoint
DEFAULT_BATCH_SIZE = 5  # 默认批量大小（同一视频最多处理多少问题）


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
class TaskKey:
    """任务唯一标识"""

    sample_id: int
    segment_idx: int
    question_idx: int
    question_hash: str  # 问题内容的 hash，用于检测问题是否变化

    def to_string(self) -> str:
        return f"{self.sample_id}_{self.segment_idx}_{self.question_idx}_{self.question_hash[:8]}"

    @classmethod
    def from_string(cls, s: str) -> "TaskKey":
        parts = s.split("_")
        return cls(
            sample_id=int(parts[0]),
            segment_idx=int(parts[1]),
            question_idx=int(parts[2]),
            question_hash=parts[3],
        )


@dataclass
class ConversionTask:
    """转换任务"""

    task_key: TaskKey
    sample_id: int
    segment_idx: int
    question_idx: int
    video_path: str
    video_id: str
    question: str
    answer: str
    segment_start_time: float
    segment_end_time: float


@dataclass
class ConversionResult:
    """转换结果"""

    task: ConversionTask
    success: bool
    mcq: Optional[MCQQuestion] = None
    error: Optional[str] = None


@dataclass
class BatchTask:
    """批量任务：同一视频的多个问题"""

    video_path: str
    video_id: str
    sample_id: int
    segment_idx: int
    segment_start_time: float
    segment_end_time: float
    tasks: List[ConversionTask]  # 该视频对应的所有问题任务

    def get_batch_key(self) -> str:
        """获取批量任务的唯一标识"""
        return f"{self.sample_id}_{self.segment_idx}_{self.video_id}"


@dataclass
class BatchResult:
    """批量任务结果"""

    batch_task: BatchTask
    success: bool
    results: List[ConversionResult] = field(default_factory=list)  # 每个问题的结果
    error: Optional[str] = None  # 整批失败时的错误信息
    pending_retry_tasks: List[ConversionTask] = field(
        default_factory=list
    )  # 需要单独重试的任务


@dataclass
class CheckpointData:
    """Checkpoint 数据结构"""

    completed_tasks: Set[str] = field(default_factory=set)  # 已完成任务的 key
    failed_tasks: Dict[str, str] = field(default_factory=dict)  # 失败任务及错误信息
    pending_retry_tasks: Set[str] = field(
        default_factory=set
    )  # 需要单独重试的任务（批量处理中部分失败）
    results: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # 成功结果
    last_update: str = ""
    total_processed: int = 0
    total_success: int = 0
    total_failed: int = 0
    total_batch_calls: int = 0  # 批量 API 调用次数
    total_single_retry_calls: int = 0  # 单独重试 API 调用次数

    def to_dict(self) -> Dict[str, Any]:
        return {
            "completed_tasks": list(self.completed_tasks),
            "failed_tasks": self.failed_tasks,
            "pending_retry_tasks": list(self.pending_retry_tasks),
            "results": self.results,
            "last_update": self.last_update,
            "total_processed": self.total_processed,
            "total_success": self.total_success,
            "total_failed": self.total_failed,
            "total_batch_calls": self.total_batch_calls,
            "total_single_retry_calls": self.total_single_retry_calls,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CheckpointData":
        return cls(
            completed_tasks=set(data.get("completed_tasks", [])),
            failed_tasks=data.get("failed_tasks", {}),
            pending_retry_tasks=set(data.get("pending_retry_tasks", [])),
            results=data.get("results", {}),
            last_update=data.get("last_update", ""),
            total_processed=data.get("total_processed", 0),
            total_success=data.get("total_success", 0),
            total_failed=data.get("total_failed", 0),
            total_batch_calls=data.get("total_batch_calls", 0),
            total_single_retry_calls=data.get("total_single_retry_calls", 0),
        )


class AsyncQAToMCQConverter:
    """异步 QA 到 MCQ 转换器"""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        concurrency: int = DEFAULT_CONCURRENCY,
    ):
        """
        初始化转换器

        Args:
            api_key: Gemini API Key
            model: 模型名称
            base_url: API base URL
            max_retries: 最大重试次数
            retry_delay: 重试延迟（秒）
            concurrency: 并发数
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.concurrency = concurrency

        # 初始化 GenAI Client
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version="v1",
                base_url=base_url,
            ),
        )

        # 并发控制信号量
        self.semaphore = asyncio.Semaphore(concurrency)

        # 用于在异步环境中执行同步 API 调用的线程池
        self.executor = ThreadPoolExecutor(max_workers=concurrency)

        # MCQ 生成的 system prompt（单问题模式和批量模式）
        self.system_prompt_single = self._build_system_prompt(batch_mode=False)
        self.system_prompt_batch = self._build_system_prompt(batch_mode=True)

        # 视频缓存（避免重复读取同一视频）
        self._video_cache: Dict[str, bytes] = {}
        self._video_cache_lock = asyncio.Lock()

    def _build_system_prompt(self, batch_mode: bool = False) -> str:
        """Build system prompt for MCQ generation

        Args:
            batch_mode: 是否为批量模式（一次处理多个问题）
        """
        base_prompt = """You are an expert multiple-choice question (MCQ) designer, skilled at creating high-quality questions based on video content.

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
- **No Common-Sense Solvable**: Options MUST NOT be solvable by general world knowledge/common sense alone. The question should require video-specific visual/audio evidence to answer.
- **No Unique Features**: The correct answer should not have any unique characteristic that sets it apart

### 4. Video Understanding Requirements
- Carefully observe the visual content of the video
- Pay attention to audio/dialogue in the video
- Combine visual and auditory information to understand content
- Design distractors based on actual video content

"""
        if batch_mode:
            # 批量模式的输出格式
            output_format = """## Output Format (BATCH MODE)

You will receive MULTIPLE Q&A pairs. Convert ALL of them into MCQ format in a single response.

Please output in the following JSON format without any additional explanations:

```json
{
  "results": [
    {
      "question_idx": 0,
      "mcq_question": "Rewritten question for Q&A #0",
      "option_a": "Content of option A",
      "option_b": "Content of option B",
      "option_c": "Content of option C",
      "option_d": "Content of option D",
      "correct_answer": "A/B/C/D",
      "explanation": "Brief explanation"
    },
    {
      "question_idx": 1,
      "mcq_question": "Rewritten question for Q&A #1",
      "option_a": "Content of option A",
      "option_b": "Content of option B",
      "option_c": "Content of option C",
      "option_d": "Content of option D",
      "correct_answer": "A/B/C/D",
      "explanation": "Brief explanation"
    }
  ]
}
```

IMPORTANT:
- The "question_idx" MUST match the index from the input Q&A list (starting from 0)
- You MUST process ALL questions in the input
- Each MCQ must follow all the design principles above
- Output must be valid JSON format"""
        else:
            # 单问题模式的输出格式
            output_format = """## Output Format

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
```"""

        final_checklist = """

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

        return base_prompt + output_format + final_checklist

    def _build_batch_user_prompt(self, qa_list: List[Dict[str, str]]) -> str:
        """构建批量模式的 user prompt

        Args:
            qa_list: 问题列表，每个元素包含 question 和 answer
        """
        prompt_parts = [
            "Please watch the video below and convert the following Q&A pairs into multiple-choice format.",
            "",
            f"## Q&A Pairs to Convert (Total: {len(qa_list)})",
            "",
        ]

        for idx, qa in enumerate(qa_list):
            prompt_parts.extend(
                [
                    f"### Q&A #{idx}",
                    f"**Question:** {qa['question']}",
                    f"**Answer:** {qa['answer']}",
                    "",
                ]
            )

        prompt_parts.extend(
            [
                "Based on the video content, design three reasonable distractors for EACH question "
                "and randomly arrange the correct answer positions.",
                "Output ALL multiple-choice questions in JSON format with the 'results' array.",
            ]
        )

        return "\n".join(prompt_parts)

    async def read_video_bytes(self, video_path: str) -> Optional[bytes]:
        """异步读取视频文件字节数据（带缓存）"""
        # 检查缓存
        async with self._video_cache_lock:
            if video_path in self._video_cache:
                return self._video_cache[video_path]

        if not os.path.exists(video_path):
            print(f"Error: 视频文件不存在: {video_path}")
            return None

        try:
            if aiofiles:
                async with aiofiles.open(video_path, "rb") as f:
                    video_bytes = await f.read()
            else:
                # 回退到同步读取
                loop = asyncio.get_event_loop()
                video_bytes = await loop.run_in_executor(
                    self.executor, lambda: open(video_path, "rb").read()
                )

            # 缓存视频（限制缓存大小，避免内存溢出）
            async with self._video_cache_lock:
                # 只缓存小于 50MB 的视频
                if len(video_bytes) < 50 * 1024 * 1024:
                    # 如果缓存超过 500MB，清空缓存
                    cache_size = sum(len(v) for v in self._video_cache.values())
                    if cache_size > 500 * 1024 * 1024:
                        self._video_cache.clear()
                    self._video_cache[video_path] = video_bytes

            return video_bytes
        except Exception as e:
            print(f"Error: 读取视频文件失败: {e}")
            return None

    def _call_gemini_api_sync(
        self, video_bytes: bytes, question: str, answer: str
    ) -> Dict[str, Any]:
        """同步调用 Gemini API - 单问题模式（将在线程池中执行）"""
        user_prompt = f"""Please watch the video below and convert the following Q&A pair into multiple-choice format.

## Original Question
{question}

## Original Answer
{answer}

Based on the video content, design three reasonable distractors and randomly arrange the correct answer position. Output the multiple-choice question in JSON format."""

        contents = [
            self.system_prompt_single,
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
                        temperature=0.7,
                        top_p=0.95,
                        top_k=64,
                        response_mime_type="application/json",
                    ),
                )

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

                # 检查是否是 rate limit 错误
                if "429" in error_str or "rate" in error_str.lower():
                    wait_time = self.retry_delay * (attempt + 1) * 2  # 指数退避
                    time.sleep(wait_time)
                    continue

                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                    continue

                return {"success": False, "error": error_str}

        return {"success": False, "error": "Max retries exceeded"}

    def _call_gemini_api_batch_sync(
        self, video_bytes: bytes, qa_list: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """同步调用 Gemini API - 批量模式（将在线程池中执行）

        Args:
            video_bytes: 视频文件字节数据
            qa_list: 问题列表，每个元素包含 question 和 answer
        """
        user_prompt = self._build_batch_user_prompt(qa_list)

        contents = [
            self.system_prompt_batch,
            types.Part.from_bytes(
                data=video_bytes,
                mime_type="video/mp4",
            ),
            user_prompt,
        ]

        # 根据问题数量调整 max_output_tokens
        # 每个 MCQ 大约需要 300-500 tokens
        estimated_tokens = len(qa_list) * 500 + 500
        max_output_tokens = min(max(estimated_tokens, 4096), 8192)

        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        max_output_tokens=max_output_tokens,
                        temperature=0.7,
                        top_p=0.95,
                        top_k=64,
                        response_mime_type="application/json",
                    ),
                )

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

                # 检查是否是 rate limit 错误
                if "429" in error_str or "rate" in error_str.lower():
                    wait_time = self.retry_delay * (attempt + 1) * 2  # 指数退避
                    time.sleep(wait_time)
                    continue

                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                    continue

                return {"success": False, "error": error_str}

        return {"success": False, "error": "Max retries exceeded"}

    async def call_gemini_api(
        self, video_bytes: bytes, question: str, answer: str
    ) -> Dict[str, Any]:
        """异步调用 Gemini API - 单问题模式"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor, self._call_gemini_api_sync, video_bytes, question, answer
        )

    async def call_gemini_api_batch(
        self, video_bytes: bytes, qa_list: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """异步调用 Gemini API - 批量模式"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor, self._call_gemini_api_batch_sync, video_bytes, qa_list
        )

    def _extract_json_from_response(self, response_text: str) -> str:
        """从响应文本中提取 JSON"""
        json_text = response_text.strip()

        if "```json" in json_text:
            start = json_text.find("```json") + 7
            end = json_text.find("```", start)
            json_text = json_text[start:end].strip()
        elif "```" in json_text:
            start = json_text.find("```") + 3
            end = json_text.find("```", start)
            json_text = json_text[start:end].strip()

        return json_text

    def parse_mcq_response(
        self, response_text: str, original_question: str, original_answer: str
    ) -> Optional[MCQQuestion]:
        """解析 Gemini 返回的 MCQ JSON - 单问题模式"""
        try:
            json_text = self._extract_json_from_response(response_text)
            data = json.loads(json_text)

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
                    return None

            correct_answer = data["correct_answer"].upper()
            if correct_answer not in ["A", "B", "C", "D"]:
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

        except (json.JSONDecodeError, Exception):
            return None

    def parse_batch_mcq_response(
        self, response_text: str, tasks: List[ConversionTask]
    ) -> Tuple[Dict[int, MCQQuestion], List[int]]:
        """解析 Gemini 返回的批量 MCQ JSON

        Args:
            response_text: API 响应文本
            tasks: 原始任务列表（用于获取原始问题和答案）

        Returns:
            (成功解析的 MCQ 字典 {question_idx: MCQQuestion}, 失败的 question_idx 列表)
        """
        successful_mcqs: Dict[int, MCQQuestion] = {}
        failed_indices: List[int] = list(range(len(tasks)))  # 初始假设全部失败

        try:
            json_text = self._extract_json_from_response(response_text)
            data = json.loads(json_text)

            # 检查是否有 results 数组
            if "results" not in data or not isinstance(data["results"], list):
                return successful_mcqs, failed_indices

            required_fields = [
                "question_idx",
                "mcq_question",
                "option_a",
                "option_b",
                "option_c",
                "option_d",
                "correct_answer",
            ]

            for result in data["results"]:
                # 检查必要字段
                if not all(field in result for field in required_fields):
                    continue

                question_idx = result["question_idx"]

                # 验证 question_idx 是否有效
                if (
                    not isinstance(question_idx, int)
                    or question_idx < 0
                    or question_idx >= len(tasks)
                ):
                    continue

                # 验证 correct_answer
                correct_answer = result["correct_answer"].upper()
                if correct_answer not in ["A", "B", "C", "D"]:
                    continue

                # 获取原始问题和答案
                task = tasks[question_idx]

                mcq = MCQQuestion(
                    original_question=task.question,
                    original_answer=task.answer,
                    mcq_question=result["mcq_question"],
                    option_a=result["option_a"],
                    option_b=result["option_b"],
                    option_c=result["option_c"],
                    option_d=result["option_d"],
                    correct_answer=correct_answer,
                    explanation=result.get("explanation", ""),
                )

                successful_mcqs[question_idx] = mcq

                # 从失败列表中移除
                if question_idx in failed_indices:
                    failed_indices.remove(question_idx)

        except (json.JSONDecodeError, Exception):
            pass

        return successful_mcqs, failed_indices

    async def convert_single_task(self, task: ConversionTask) -> ConversionResult:
        """转换单个任务（单问题模式）"""
        async with self.semaphore:
            try:
                # 读取视频
                video_bytes = await self.read_video_bytes(task.video_path)
                if video_bytes is None:
                    return ConversionResult(
                        task=task, success=False, error="Failed to read video file"
                    )

                # 调用 API
                result = await self.call_gemini_api(
                    video_bytes, task.question, task.answer
                )

                if not result["success"]:
                    return ConversionResult(
                        task=task,
                        success=False,
                        error=result.get("error", "Unknown error"),
                    )

                # 解析响应
                mcq = self.parse_mcq_response(
                    result["response_text"], task.question, task.answer
                )

                if mcq is None:
                    return ConversionResult(
                        task=task, success=False, error="Failed to parse MCQ response"
                    )

                return ConversionResult(task=task, success=True, mcq=mcq)

            except Exception as e:
                return ConversionResult(task=task, success=False, error=str(e))

    async def convert_batch_task(self, batch_task: BatchTask) -> BatchResult:
        """转换批量任务（一个视频对应多个问题）

        一次 API 调用处理同一视频的多个问题，大幅减少 API 调用次数和 token 消耗。
        """
        async with self.semaphore:
            try:
                # 读取视频
                video_bytes = await self.read_video_bytes(batch_task.video_path)
                if video_bytes is None:
                    # 整批失败
                    return BatchResult(
                        batch_task=batch_task,
                        success=False,
                        error="Failed to read video file",
                        pending_retry_tasks=batch_task.tasks,  # 所有任务需要重试
                    )

                # 构建 QA 列表
                qa_list = [
                    {"question": task.question, "answer": task.answer}
                    for task in batch_task.tasks
                ]

                # 调用批量 API
                result = await self.call_gemini_api_batch(video_bytes, qa_list)

                if not result["success"]:
                    # API 调用失败，整批需要重试
                    return BatchResult(
                        batch_task=batch_task,
                        success=False,
                        error=result.get("error", "Unknown error"),
                        pending_retry_tasks=batch_task.tasks,
                    )

                # 解析批量响应
                successful_mcqs, failed_indices = self.parse_batch_mcq_response(
                    result["response_text"], batch_task.tasks
                )

                # 构建结果
                results = []
                pending_retry_tasks = []

                for idx, task in enumerate(batch_task.tasks):
                    if idx in successful_mcqs:
                        results.append(
                            ConversionResult(
                                task=task, success=True, mcq=successful_mcqs[idx]
                            )
                        )
                    else:
                        # 该问题解析失败，标记为需要单独重试
                        results.append(
                            ConversionResult(
                                task=task,
                                success=False,
                                error="Failed to parse in batch response",
                            )
                        )
                        pending_retry_tasks.append(task)

                # 如果有任何成功的结果，认为批量调用部分成功
                overall_success = len(successful_mcqs) > 0

                return BatchResult(
                    batch_task=batch_task,
                    success=overall_success,
                    results=results,
                    pending_retry_tasks=pending_retry_tasks,
                )

            except Exception as e:
                return BatchResult(
                    batch_task=batch_task,
                    success=False,
                    error=str(e),
                    pending_retry_tasks=batch_task.tasks,
                )

    async def convert_batch(
        self,
        tasks: List[ConversionTask],
        checkpoint_manager: "CheckpointManager",
        progress_callback: Optional[callable] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        use_batch_mode: bool = True,
    ) -> List[ConversionResult]:
        """批量转换任务

        Args:
            tasks: 任务列表
            checkpoint_manager: Checkpoint 管理器
            progress_callback: 进度回调函数
            batch_size: 每批最大问题数量
            use_batch_mode: 是否使用批量模式（同一视频多问题合并）
        """
        results = []

        # 过滤已完成的任务
        pending_tasks = [
            t
            for t in tasks
            if not checkpoint_manager.is_completed(t.task_key.to_string())
        ]

        if len(pending_tasks) < len(tasks):
            skipped = len(tasks) - len(pending_tasks)
            print(f"  跳过 {skipped} 个已完成的任务（从 checkpoint 恢复）")

        if not pending_tasks:
            return results

        if use_batch_mode:
            # 使用批量模式
            results = await self._convert_batch_mode(
                pending_tasks, checkpoint_manager, progress_callback, batch_size
            )
        else:
            # 使用单问题模式（向后兼容）
            results = await self._convert_single_mode(
                pending_tasks, checkpoint_manager, progress_callback
            )

        return results

    async def _convert_single_mode(
        self,
        tasks: List[ConversionTask],
        checkpoint_manager: "CheckpointManager",
        progress_callback: Optional[callable] = None,
    ) -> List[ConversionResult]:
        """单问题模式转换"""
        results = []

        # 创建异步任务
        async_tasks = [self.convert_single_task(task) for task in tasks]

        # 使用 tqdm 显示进度
        if async_tqdm:
            completed_results = []
            for coro in async_tqdm.as_completed(
                async_tasks, desc="Converting (single)", total=len(async_tasks)
            ):
                result = await coro
                completed_results.append(result)

                # 更新 checkpoint
                checkpoint_manager.update(result)

                if progress_callback:
                    progress_callback(result)

            results = completed_results
        else:
            # 不使用进度条
            for i, coro in enumerate(asyncio.as_completed(async_tasks)):
                result = await coro
                results.append(result)

                checkpoint_manager.update(result)

                if progress_callback:
                    progress_callback(result)

                # 定期打印进度
                if (i + 1) % 10 == 0:
                    print(f"  Progress: {i + 1}/{len(async_tasks)}")

        return results

    async def _convert_batch_mode(
        self,
        tasks: List[ConversionTask],
        checkpoint_manager: "CheckpointManager",
        progress_callback: Optional[callable] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> List[ConversionResult]:
        """批量模式转换（同一视频多问题合并）"""
        all_results = []

        # 按视频分组
        batch_tasks = group_tasks_by_video(tasks, batch_size)
        print(f"  任务分组: {len(tasks)} 个问题 -> {len(batch_tasks)} 个批次")

        # 统计
        total_questions = sum(len(bt.tasks) for bt in batch_tasks)
        processed_questions = 0

        # 创建异步任务
        async def process_batch_task(batch_task: BatchTask) -> List[ConversionResult]:
            """处理单个批量任务"""
            if should_use_batch_mode(batch_task):
                # 多问题，使用批量 API
                batch_result = await self.convert_batch_task(batch_task)
                checkpoint_manager.data.total_batch_calls += 1
                return batch_result.results, batch_result.pending_retry_tasks
            else:
                # 单问题，使用单问题 API
                task = batch_task.tasks[0]
                result = await self.convert_single_task(task)
                return [result], []

        # 并发处理所有批次
        async_batch_tasks = [process_batch_task(bt) for bt in batch_tasks]

        pending_retry_all = []

        if async_tqdm:
            pbar = tqdm(total=total_questions, desc="Converting (batch)")
            for coro in async_tqdm.as_completed(
                async_batch_tasks, desc="Batches", total=len(async_batch_tasks)
            ):
                batch_results, pending_retry = await coro

                for result in batch_results:
                    all_results.append(result)
                    checkpoint_manager.update(result)

                    if progress_callback:
                        progress_callback(result)

                    pbar.update(1)

                pending_retry_all.extend(pending_retry)

            pbar.close()
        else:
            for i, coro in enumerate(asyncio.as_completed(async_batch_tasks)):
                batch_results, pending_retry = await coro

                for result in batch_results:
                    all_results.append(result)
                    checkpoint_manager.update(result)

                    if progress_callback:
                        progress_callback(result)

                    processed_questions += 1

                pending_retry_all.extend(pending_retry)

                # 定期打印进度
                if (i + 1) % 5 == 0:
                    print(
                        f"  Batch progress: {i + 1}/{len(async_batch_tasks)} batches, {processed_questions}/{total_questions} questions"
                    )

        # 处理需要单独重试的任务
        if pending_retry_all:
            print(f"\n  重试 {len(pending_retry_all)} 个批量处理中失败的问题...")
            retry_results = await self._retry_failed_tasks(
                pending_retry_all, checkpoint_manager, progress_callback
            )
            all_results.extend(retry_results)

        return all_results

    async def _retry_failed_tasks(
        self,
        tasks: List[ConversionTask],
        checkpoint_manager: "CheckpointManager",
        progress_callback: Optional[callable] = None,
    ) -> List[ConversionResult]:
        """重试失败的任务（使用单问题模式）"""
        results = []

        for task in tasks:
            # 标记为待重试
            checkpoint_manager.add_pending_retry(task.task_key.to_string())

        # 使用单问题模式重试
        async_tasks = [self.convert_single_task(task) for task in tasks]

        if async_tqdm:
            for coro in async_tqdm.as_completed(
                async_tasks, desc="Retrying", total=len(async_tasks)
            ):
                result = await coro
                results.append(result)

                # 更新 checkpoint
                checkpoint_manager.update(result)
                checkpoint_manager.data.total_single_retry_calls += 1

                # 从待重试列表移除
                checkpoint_manager.remove_pending_retry(
                    result.task.task_key.to_string()
                )

                if progress_callback:
                    progress_callback(result)
        else:
            for i, coro in enumerate(asyncio.as_completed(async_tasks)):
                result = await coro
                results.append(result)

                checkpoint_manager.update(result)
                checkpoint_manager.data.total_single_retry_calls += 1
                checkpoint_manager.remove_pending_retry(
                    result.task.task_key.to_string()
                )

                if progress_callback:
                    progress_callback(result)

        return results


class CheckpointManager:
    """Checkpoint 管理器"""

    def __init__(self, checkpoint_path: str, auto_save_interval: int = 10):
        """
        初始化 Checkpoint 管理器

        Args:
            checkpoint_path: Checkpoint 文件路径
            auto_save_interval: 自动保存间隔（处理多少个任务后保存）
        """
        self.checkpoint_path = checkpoint_path
        self.auto_save_interval = auto_save_interval
        self.data = CheckpointData()
        self._update_count = 0
        self._lock = asyncio.Lock()

        # 加载已有的 checkpoint
        self.load()

    def load(self):
        """加载 checkpoint"""
        if os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.data = CheckpointData.from_dict(data)
                print(
                    f"  ✓ 从 checkpoint 恢复: {len(self.data.completed_tasks)} 个已完成任务"
                )
            except Exception as e:
                print(f"  ⚠ 加载 checkpoint 失败: {e}")
                self.data = CheckpointData()

    def save(self):
        """保存 checkpoint"""
        self.data.last_update = datetime.now().isoformat()
        try:
            # 先写入临时文件，再重命名（原子操作）
            temp_path = self.checkpoint_path + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self.data.to_dict(), f, ensure_ascii=False, indent=2)
            os.replace(temp_path, self.checkpoint_path)
        except Exception as e:
            print(f"  ⚠ 保存 checkpoint 失败: {e}")

    def is_completed(self, task_key: str) -> bool:
        """检查任务是否已完成"""
        return task_key in self.data.completed_tasks

    def is_pending_retry(self, task_key: str) -> bool:
        """检查任务是否在待重试列表中"""
        return task_key in self.data.pending_retry_tasks

    def add_pending_retry(self, task_key: str):
        """添加到待重试列表"""
        self.data.pending_retry_tasks.add(task_key)

    def remove_pending_retry(self, task_key: str):
        """从待重试列表移除"""
        self.data.pending_retry_tasks.discard(task_key)

    def update(self, result: ConversionResult):
        """更新任务状态"""
        task_key = result.task.task_key.to_string()

        if result.success:
            self.data.completed_tasks.add(task_key)
            self.data.results[task_key] = {
                "sample_id": result.task.sample_id,
                "segment_idx": result.task.segment_idx,
                "question_idx": result.task.question_idx,
                "video_id": result.task.video_id,
                "segment_start_time": result.task.segment_start_time,
                "segment_end_time": result.task.segment_end_time,
                "mcq": asdict(result.mcq) if result.mcq else None,
            }
            self.data.total_success += 1

            # 如果之前在失败列表中，移除
            if task_key in self.data.failed_tasks:
                del self.data.failed_tasks[task_key]
        else:
            self.data.failed_tasks[task_key] = result.error or "Unknown error"
            self.data.total_failed += 1

        self.data.total_processed += 1
        self._update_count += 1

        # 自动保存
        if self._update_count >= self.auto_save_interval:
            self.save()
            self._update_count = 0

    def update_batch(self, results: List[ConversionResult]):
        """批量更新任务状态"""
        for result in results:
            task_key = result.task.task_key.to_string()

            if result.success:
                self.data.completed_tasks.add(task_key)
                self.data.results[task_key] = {
                    "sample_id": result.task.sample_id,
                    "segment_idx": result.task.segment_idx,
                    "question_idx": result.task.question_idx,
                    "video_id": result.task.video_id,
                    "segment_start_time": result.task.segment_start_time,
                    "segment_end_time": result.task.segment_end_time,
                    "mcq": asdict(result.mcq) if result.mcq else None,
                }
                self.data.total_success += 1

                if task_key in self.data.failed_tasks:
                    del self.data.failed_tasks[task_key]
            else:
                self.data.failed_tasks[task_key] = result.error or "Unknown error"
                self.data.total_failed += 1

            self.data.total_processed += 1

        self._update_count += len(results)

        # 自动保存
        if self._update_count >= self.auto_save_interval:
            self.save()
            self._update_count = 0

    def get_results_by_sample(self) -> Dict[int, List[Dict[str, Any]]]:
        """按 sample_id 分组获取结果"""
        grouped = {}
        for task_key, result in self.data.results.items():
            sample_id = result["sample_id"]
            if sample_id not in grouped:
                grouped[sample_id] = []
            grouped[sample_id].append(result)
        return grouped

    def get_pending_retry_count(self) -> int:
        """获取待重试任务数量"""
        return len(self.data.pending_retry_tasks)


def compute_question_hash(question: str, answer: str) -> str:
    """计算问题的 hash 值"""
    content = f"{question}||{answer}"
    return hashlib.md5(content.encode()).hexdigest()


def group_tasks_by_video(
    tasks: List[ConversionTask], batch_size: int = DEFAULT_BATCH_SIZE
) -> List[BatchTask]:
    """将任务按视频分组，并应用自适应批量大小

    Args:
        tasks: 任务列表
        batch_size: 每批最大问题数量

    Returns:
        BatchTask 列表
    """
    # 按 (sample_id, segment_idx, video_id) 分组
    grouped: Dict[str, List[ConversionTask]] = {}

    for task in tasks:
        key = f"{task.sample_id}_{task.segment_idx}_{task.video_id}"
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(task)

    # 创建 BatchTask，应用自适应批量大小
    batch_tasks = []

    for key, group_tasks in grouped.items():
        # 按 question_idx 排序
        group_tasks.sort(key=lambda t: t.question_idx)

        # 自适应批量大小：
        # - 问题数 <= batch_size：全部批量处理
        # - 问题数 > batch_size：分成多个批次
        for i in range(0, len(group_tasks), batch_size):
            batch_chunk = group_tasks[i : i + batch_size]
            first_task = batch_chunk[0]

            batch_task = BatchTask(
                video_path=first_task.video_path,
                video_id=first_task.video_id,
                sample_id=first_task.sample_id,
                segment_idx=first_task.segment_idx,
                segment_start_time=first_task.segment_start_time,
                segment_end_time=first_task.segment_end_time,
                tasks=batch_chunk,
            )
            batch_tasks.append(batch_task)

    return batch_tasks


def should_use_batch_mode(batch_task: BatchTask) -> bool:
    """判断是否应该使用批量模式

    只有一个问题时，使用单问题模式更高效
    """
    return len(batch_task.tasks) > 1


def build_tasks_from_dataset(
    dataset: List[Dict[str, Any]],
    video_dir: str,
    start_sample: int = 0,
    max_samples: Optional[int] = None,
    max_questions: Optional[int] = None,
) -> Tuple[List[ConversionTask], Dict[int, Dict[str, Any]]]:
    """
    从数据集构建任务列表

    Returns:
        (tasks, sample_metadata) - 任务列表和 sample 元数据
    """
    tasks = []
    sample_metadata = {}

    # 应用 sample 限制
    samples_to_process = dataset[start_sample:]
    if max_samples is not None:
        samples_to_process = samples_to_process[:max_samples]

    for i, sample in enumerate(samples_to_process):
        sample_idx = start_sample + i
        sample_id = sample.get("id", sample_idx + 1)

        # 保存 sample 元数据
        sample_metadata[sample_id] = {
            "id": sample_id,
            "merged_video_path": sample.get("merged_video_path", ""),
            "total_duration": sample.get("total_duration", 0),
            "num_segments": sample.get("num_segments", 0),
            "segments": [],
        }

        # 处理每个 segment
        for seg_idx, segment in enumerate(sample.get("segments", [])):
            video_id = segment.get("video_id", "")
            video_path = os.path.join(video_dir, f"{video_id}.mp4")

            # 检查视频文件是否存在
            if not os.path.exists(video_path):
                continue

            # 保存 segment 信息
            sample_metadata[sample_id]["segments"].append(
                {
                    "video_id": video_id,
                    "start_time": segment.get("start_time", 0),
                    "end_time": segment.get("end_time", 0),
                    "duration": segment.get("duration", 0),
                    "metadata": segment.get("metadata", {}),
                }
            )

            # 获取该 segment 的问题
            segment_questions = [
                q
                for q in sample.get("questions", [])
                if q.get("source_segment_idx") == seg_idx
            ]

            # 限制问题数量
            if max_questions is not None:
                segment_questions = segment_questions[:max_questions]

            # 创建任务
            for q_idx, q in enumerate(segment_questions):
                question = q["question"]
                answer = q["answer"]
                question_hash = compute_question_hash(question, answer)

                task_key = TaskKey(
                    sample_id=sample_id,
                    segment_idx=seg_idx,
                    question_idx=q_idx,
                    question_hash=question_hash,
                )

                task = ConversionTask(
                    task_key=task_key,
                    sample_id=sample_id,
                    segment_idx=seg_idx,
                    question_idx=q_idx,
                    video_path=video_path,
                    video_id=video_id,
                    question=question,
                    answer=answer,
                    segment_start_time=segment.get("start_time", 0),
                    segment_end_time=segment.get("end_time", 0),
                )
                tasks.append(task)

    return tasks, sample_metadata


def build_output_from_checkpoint(
    checkpoint_manager: CheckpointManager, sample_metadata: Dict[int, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """从 checkpoint 构建输出数据"""
    results_by_sample = checkpoint_manager.get_results_by_sample()
    output = []

    for sample_id, metadata in sorted(sample_metadata.items()):
        sample_output = {
            **metadata,
            "mcq_questions": [],
        }

        # 添加该 sample 的所有 MCQ 结果
        if sample_id in results_by_sample:
            for result in sorted(
                results_by_sample[sample_id],
                key=lambda x: (x["segment_idx"], x["question_idx"]),
            ):
                if result["mcq"]:
                    mcq_entry = {
                        "segment_idx": result["segment_idx"],
                        "video_id": result["video_id"],
                        "segment_start_time": result["segment_start_time"],
                        "segment_end_time": result["segment_end_time"],
                        **result["mcq"],
                    }
                    sample_output["mcq_questions"].append(mcq_entry)

        output.append(sample_output)

    return output


def load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    """加载长视频数据集 JSON"""
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_mcq_dataset(mcq_data: List[Dict[str, Any]], output_path: str):
    """保存 MCQ 数据集"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(mcq_data, f, ensure_ascii=False, indent=2)


async def main_async():
    parser = argparse.ArgumentParser(
        description="将长视频 QA 数据转换为 MCQ 格式（异步版本，支持断点续传）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
示例用法:
  # 转换整个数据集（默认启用批量模式，同一视频的问题合并处理）
  python qa_to_mcq_converter_async.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json

  # 使用更高并发（注意 rate limit）
  python qa_to_mcq_converter_async.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json --concurrency 10

  # 调整批量大小（每批最多处理 N 个问题）
  python qa_to_mcq_converter_async.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json --batch_size 3

  # 禁用批量模式（每个问题单独调用 API，向后兼容）
  python qa_to_mcq_converter_async.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json --no-batch

  # 断点续传：程序中断后重新运行会自动从上次位置继续
  python qa_to_mcq_converter_async.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json

  # 强制重新开始（清除 checkpoint）
  python qa_to_mcq_converter_async.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json --reset

  # 只重试失败的任务
  python qa_to_mcq_converter_async.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json --retry-failed

  # 调试模式
  python qa_to_mcq_converter_async.py --dataset dataset.json --video_dir ./videos --output mcq_dataset.json --max_samples 5 --max_questions 2

环境变量:
  GEMINI_API_KEY  Google API Key（也可以通过 --api_key 指定）

默认配置:
  base_url: {DEFAULT_BASE_URL}
  model: {DEFAULT_MODEL}
  concurrency: {DEFAULT_CONCURRENCY}
  batch_size: {DEFAULT_BATCH_SIZE}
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
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"并发数（默认: {DEFAULT_CONCURRENCY}）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"每批最大问题数量，同一视频的问题会合并处理（默认: {DEFAULT_BATCH_SIZE}）",
    )
    parser.add_argument(
        "--no-batch",
        action="store_true",
        help="禁用批量模式，每个问题单独调用 API（向后兼容）",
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
        help="从第几个 sample 开始处理",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint 文件路径（默认: <output>.checkpoint.json）",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="清除 checkpoint，强制重新开始",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="只重试之前失败的任务",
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

    # 设置 checkpoint 路径
    checkpoint_path = args.checkpoint or f"{args.output}.checkpoint.json"

    # 如果需要重置，删除 checkpoint
    if args.reset and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"  ✓ 已删除 checkpoint: {checkpoint_path}")

    print("=" * 60)
    print("QA to MCQ Converter - Async Version")
    print("=" * 60)
    print(f"  Base URL: {args.base_url}")
    print(f"  Model: {args.model}")
    print(f"  Concurrency: {args.concurrency}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Batch Mode: {'Disabled' if args.no_batch else 'Enabled'}")
    print(f"  Checkpoint: {checkpoint_path}")

    # 加载数据集
    print(f"\n[1/4] 加载数据集: {args.dataset}")
    dataset = load_dataset(args.dataset)
    print(f"  ✓ 加载了 {len(dataset)} 个 sample")

    # 构建任务
    print("\n[2/4] 构建任务列表...")
    tasks, sample_metadata = build_tasks_from_dataset(
        dataset=dataset,
        video_dir=args.video_dir,
        start_sample=args.start_sample,
        max_samples=args.max_samples,
        max_questions=args.max_questions,
    )
    print(f"  ✓ 共 {len(tasks)} 个任务待处理")
    print(f"  ✓ 涉及 {len(sample_metadata)} 个 sample")

    # 初始化 checkpoint 管理器
    print("\n[3/4] 初始化 checkpoint 管理器...")
    checkpoint_manager = CheckpointManager(
        checkpoint_path=checkpoint_path,
        auto_save_interval=DEFAULT_CHECKPOINT_INTERVAL,
    )

    # 如果只重试失败的任务
    if args.retry_failed:
        failed_keys = set(checkpoint_manager.data.failed_tasks.keys())
        tasks = [t for t in tasks if t.task_key.to_string() in failed_keys]
        # 清除失败记录以便重试
        for task in tasks:
            key = task.task_key.to_string()
            if key in checkpoint_manager.data.failed_tasks:
                del checkpoint_manager.data.failed_tasks[key]
        print(f"  ✓ 将重试 {len(tasks)} 个失败的任务")

    # 创建转换器
    print("\n[4/4] 开始转换...")
    converter = AsyncQAToMCQConverter(
        api_key=api_key,
        model=args.model,
        base_url=args.base_url,
        concurrency=args.concurrency,
    )

    # 统计
    success_count = 0
    fail_count = 0

    def progress_callback(result: ConversionResult):
        nonlocal success_count, fail_count
        if result.success:
            success_count += 1
        else:
            fail_count += 1
            if args.verbose:
                print(f"    ✗ Failed: {result.task.question[:50]}... - {result.error}")

    # 执行转换
    start_time = time.time()
    await converter.convert_batch(
        tasks=tasks,
        checkpoint_manager=checkpoint_manager,
        progress_callback=progress_callback,
        batch_size=args.batch_size,
        use_batch_mode=not args.no_batch,
    )
    elapsed_time = time.time() - start_time

    # 最终保存 checkpoint
    checkpoint_manager.save()

    # 构建输出
    output_data = build_output_from_checkpoint(checkpoint_manager, sample_metadata)

    # 保存输出
    save_mcq_dataset(output_data, args.output)

    # 打印统计
    print("\n" + "=" * 60)
    print("转换完成!")
    print("=" * 60)
    print(f"  处理的 sample 数: {len(sample_metadata)}")
    print(f"  本次成功转换: {success_count}")
    print(f"  本次失败: {fail_count}")
    print(f"  总成功数: {checkpoint_manager.data.total_success}")
    print(f"  总失败数: {checkpoint_manager.data.total_failed}")
    total = checkpoint_manager.data.total_success + checkpoint_manager.data.total_failed
    if total > 0:
        print(f"  总成功率: {checkpoint_manager.data.total_success / total * 100:.1f}%")
    print(f"  耗时: {elapsed_time:.1f}s")
    if success_count > 0:
        print(f"  平均速度: {success_count / elapsed_time:.2f} 问题/秒")

    # 批量模式统计
    if not args.no_batch:
        print("\n  [批量模式统计]")
        print(f"  批量 API 调用次数: {checkpoint_manager.data.total_batch_calls}")
        print(
            f"  单独重试 API 调用次数: {checkpoint_manager.data.total_single_retry_calls}"
        )
        total_api_calls = (
            checkpoint_manager.data.total_batch_calls
            + checkpoint_manager.data.total_single_retry_calls
        )
        if total_api_calls > 0 and success_count > 0:
            print(
                f"  平均每次 API 调用处理问题数: {success_count / total_api_calls:.2f}"
            )

    print(f"\n  输出文件: {args.output}")
    print(f"  Checkpoint: {checkpoint_path}")

    # 如果有失败的任务，提示重试
    if checkpoint_manager.data.failed_tasks:
        print(f"\n  ⚠ 有 {len(checkpoint_manager.data.failed_tasks)} 个任务失败")
        print("  运行以下命令重试失败的任务:")
        print(f"    python {sys.argv[0]} --retry-failed ...")


def main():
    """主入口"""
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
