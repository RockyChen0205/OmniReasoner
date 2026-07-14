#!/usr/bin/env python3
"""
Purpose: Convert open-ended QA to legacy MCQ dataset using FineVideo text metadata.

Main logic:
- Build conversion tasks from metadata-only or composition JSONL
- Generate text-only MCQ prompts using FineVideo scene annotations
- Call DeepSeek/OpenAI-compatible API with checkpoint-based resume
- Output in the legacy schema compatible with existing MCQ detector, filter, and unified RL migrator

Input:
- --metadata_only: FineVideo metadata JSON file, uses content_metadata.qAndA for smoke testing
- --composition_jsonl: composition/open_ended JSONL file
- --metadata_json: FineVideo metadata JSON file, used for joining by video_id_in_segment
- --output: Output path for the legacy MCQ dataset JSON

Output:
- mcq_dataset.json: legacy MCQ dataset JSON
- <output>.checkpoint.json: Conversion checkpoint (no API key included)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

try:
    from openai import AsyncOpenAI
except ImportError:  # pragma: no cover - exercised only in missing dependency envs.
    AsyncOpenAI = None


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_CONCURRENCY = 64
DEFAULT_CHECKPOINT_INTERVAL = 10


@dataclass
class MCQQuestion:
    """Legacy MCQ question schema."""

    original_question: str
    original_answer: str
    mcq_question: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    correct_answer: str
    explanation: str


@dataclass
class TextConversionTask:
    """One text-only QA-to-MCQ conversion task."""

    task_key: str
    sample_id: str
    question_idx: int
    question: str
    answer: str
    segment_start_time: float
    segment_end_time: float
    video_id: str
    source_record: dict[str, Any]
    segment_idx: int = 0
    merged_video_path: str = ""
    merged_video_full_path: str = ""
    total_duration: float = 0.0
    num_segments: int = 1


@dataclass
class ConversionResult:
    """Conversion result for checkpoint update."""

    task: TextConversionTask
    success: bool
    mcq: MCQQuestion | None = None
    error: str | None = None


@dataclass
class CheckpointData:
    """Checkpoint payload. API credentials are intentionally excluded."""

    completed_tasks: set[str] = field(default_factory=set)
    failed_tasks: dict[str, str] = field(default_factory=dict)
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_update: str = ""
    total_processed: int = 0
    total_success: int = 0
    total_failed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "completed_tasks": sorted(self.completed_tasks),
            "failed_tasks": self.failed_tasks,
            "results": self.results,
            "last_update": self.last_update,
            "total_processed": self.total_processed,
            "total_success": self.total_success,
            "total_failed": self.total_failed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointData":
        return cls(
            completed_tasks=set(data.get("completed_tasks", [])),
            failed_tasks=dict(data.get("failed_tasks", {})),
            results=dict(data.get("results", {})),
            last_update=str(data.get("last_update", "")),
            total_processed=int(data.get("total_processed", 0)),
            total_success=int(data.get("total_success", 0)),
            total_failed=int(data.get("total_failed", 0)),
        )


class CheckpointManager:
    """Atomic JSON checkpoint manager."""

    def __init__(self, checkpoint_path: str, auto_save_interval: int):
        self.checkpoint_path = checkpoint_path
        self.auto_save_interval = auto_save_interval
        self.data = CheckpointData()
        self._dirty_updates = 0
        self.load()

    def load(self) -> None:
        if not os.path.exists(self.checkpoint_path):
            return
        with open(self.checkpoint_path, "r", encoding="utf-8") as f:
            self.data = CheckpointData.from_dict(json.load(f))
        print(f"  Restored checkpoint: {len(self.data.completed_tasks)} completed tasks")

    def save(self) -> None:
        self.data.last_update = datetime.now().isoformat()
        output_dir = os.path.dirname(self.checkpoint_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        temp_path = self.checkpoint_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(self.data.to_dict(), f, ensure_ascii=False, indent=2)
        os.replace(temp_path, self.checkpoint_path)
        self._dirty_updates = 0

    def is_completed(self, task_key: str) -> bool:
        return task_key in self.data.completed_tasks

    def update(self, result: ConversionResult) -> None:
        task_key = result.task.task_key
        self.data.total_processed += 1
        self._dirty_updates += 1

        if result.success and result.mcq:
            self.data.completed_tasks.add(task_key)
            self.data.failed_tasks.pop(task_key, None)
            self.data.total_success += 1
            self.data.results[task_key] = {
                "task": task_to_checkpoint(result.task),
                "mcq": asdict(result.mcq),
            }
        else:
            self.data.failed_tasks[task_key] = result.error or "Unknown error"
            self.data.total_failed += 1

        if self._dirty_updates >= self.auto_save_interval:
            self.save()


def task_to_checkpoint(task: TextConversionTask) -> dict[str, Any]:
    """Serialize task metadata without embedding full source metadata."""
    return {
        "task_key": task.task_key,
        "sample_id": task.sample_id,
        "question_idx": task.question_idx,
        "question": task.question,
        "answer": task.answer,
        "segment_start_time": task.segment_start_time,
        "segment_end_time": task.segment_end_time,
        "video_id": task.video_id,
        "segment_idx": task.segment_idx,
        "merged_video_path": task.merged_video_path,
        "merged_video_full_path": task.merged_video_full_path,
        "total_duration": task.total_duration,
        "num_segments": task.num_segments,
    }


def task_from_checkpoint(data: dict[str, Any]) -> TextConversionTask:
    """Rehydrate task metadata from checkpoint for output reconstruction."""
    return TextConversionTask(
        task_key=str(data.get("task_key", "")),
        sample_id=str(data.get("sample_id", "")),
        question_idx=int(data.get("question_idx", 0)),
        question=str(data.get("question", "")),
        answer=str(data.get("answer", "")),
        segment_start_time=float(data.get("segment_start_time", 0.0)),
        segment_end_time=float(data.get("segment_end_time", 0.0)),
        video_id=str(data.get("video_id", "")),
        source_record={},
        segment_idx=int(data.get("segment_idx", 0)),
        merged_video_path=str(data.get("merged_video_path", "")),
        merged_video_full_path=str(data.get("merged_video_full_path", "")),
        total_duration=float(data.get("total_duration", 0.0)),
        num_segments=int(data.get("num_segments", 1)),
    )


def iter_json_records(path: str) -> Iterator[dict[str, Any]]:
    """Yield records from a JSON object or top-level JSON array without json.load for arrays."""
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        first = _read_first_non_ws(f)
        if first == "":
            return
        if first == "{":
            payload = json.loads(first + f.read())
            if isinstance(payload, dict):
                yield payload
            return
        if first != "[":
            raise ValueError(f"Unsupported JSON root in {path}: {first!r}")

        buffer = ""
        eof = False
        while True:
            buffer = buffer.lstrip()
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()
            if buffer.startswith("]"):
                return
            if not buffer and eof:
                return

            try:
                record, offset = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    eof = True
                    if not buffer.strip():
                        return
                    raise
                buffer += chunk
                continue

            if isinstance(record, dict):
                yield record
            buffer = buffer[offset:]


def _read_first_non_ws(handle: Any) -> str:
    while True:
        char = handle.read(1)
        if char == "" or not char.isspace():
            return char


def _content_metadata(record: dict[str, Any]) -> dict[str, Any]:
    content = record.get("content_metadata")
    return content if isinstance(content, dict) else record


def _stem(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return Path(value.strip()).stem


def metadata_join_keys(record: dict[str, Any]) -> set[str]:
    """Return supported join keys from root and content metadata filename fields."""
    keys: set[str] = set()
    content = _content_metadata(record)
    for container in (record, content):
        for field_name in (
            "_video_filename",
            "original_video_filename",
            "original_json_filename",
        ):
            key = _stem(container.get(field_name))
            if key:
                keys.add(key)
    return keys


def build_metadata_index(
    metadata_path: str,
    target_video_ids: Iterable[str],
) -> dict[str, dict[str, Any]]:
    """Stream metadata and retain only records whose filename stem matches target ids."""
    targets = {str(video_id) for video_id in target_video_ids if video_id}
    index: dict[str, dict[str, Any]] = {}
    if not targets:
        return index

    for record in iter_json_records(metadata_path):
        matched = metadata_join_keys(record) & targets
        if not matched:
            continue
        for key in matched:
            index[key] = record
        if len(index) >= len(targets):
            break
    return index


def build_scene_evidence(
    record: dict[str, Any],
    max_scenes: int = 8,
    max_chars: int = 12000,
    include_transcript_excerpt: bool = False,
) -> str:
    """Build scene-only evidence text. Neighboring qAndA is intentionally excluded."""
    content = _content_metadata(record)
    lines: list[str] = []

    _append_field(lines, "Title", content.get("title"))
    _append_field(lines, "Description", content.get("description"))

    scenes = content.get("scenes", [])
    if isinstance(scenes, list):
        for scene_idx, scene in enumerate(scenes[:max_scenes]):
            if not isinstance(scene, dict):
                continue
            lines.append(f"\nScene {scene_idx}:")
            _append_field(lines, "Scene title", scene.get("title"))
            _append_field(lines, "Cast", scene.get("cast"))
            _append_field(lines, "Props", scene.get("props"))
            _append_field(lines, "Thematic elements", scene.get("thematicElements"))
            _append_field(lines, "Mood", scene.get("mood"))
            _append_descriptions(lines, "Activities", scene.get("activities"))
            _append_descriptions(
                lines,
                "Narrative progression",
                scene.get("narrativeProgression"),
            )

    if include_transcript_excerpt:
        transcript = content.get("transcript") or content.get("transcript_text")
        if isinstance(transcript, str):
            _append_field(lines, "Transcript excerpt", transcript[:2000])

    evidence = "\n".join(line for line in lines if line.strip())
    return evidence[:max_chars]


def _append_field(lines: list[str], label: str, value: Any) -> None:
    text = _compact_value(value)
    if text:
        lines.append(f"{label}: {text}")


def _append_descriptions(lines: list[str], label: str, items: Any) -> None:
    if not isinstance(items, list):
        return
    descriptions = []
    for item in items[:8]:
        if not isinstance(item, dict):
            continue
        description = item.get("description")
        timestamp = _compact_value(item.get("timestamp"))
        if description and timestamp:
            descriptions.append(f"{timestamp}: {description}")
        elif description:
            descriptions.append(str(description))
    if descriptions:
        lines.append(f"{label}: " + " | ".join(descriptions))


def _compact_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [_compact_value(item) for item in value]
        return "; ".join(part for part in parts if part)
    if isinstance(value, dict):
        if "description" in value and len(value) <= 3:
            return _compact_value(value.get("description"))
        if "name" in value and len(value) <= 3:
            return _compact_value(value.get("name"))
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def build_system_prompt() -> str:
    """Build system prompt for scene-text MCQ generation."""
    return """You are an expert multiple-choice question designer for video understanding datasets.

Convert each open-ended QA pair into one 4-option MCQ using ONLY the supplied FineVideo scene annotations as evidence. Do not invent visual facts that are absent from the annotations.

Critical option-balance rules:
- All four options must have nearly identical length, within about 10-15% variance.
- The correct answer must not be the longest option.
- The correct answer must not be the shortest option.
- All options must use the same grammatical structure and the same specificity level.
- If one option contains a number, time, person, location, or named object, the other options should use the same type.

Distractor rules:
- Distractors should be plausible alternatives grounded in scene annotations.
- Distractors must be the same semantic type as the correct answer.
- Avoid absurd options, extreme words such as always or never, and options that can be eliminated by common sense.
- The answer must require video-specific scene evidence, not option formatting or general knowledge.

Output valid JSON only:
{
  "mcq_question": "rewritten MCQ question",
  "option_a": "option A",
  "option_b": "option B",
  "option_c": "option C",
  "option_d": "option D",
  "correct_answer": "A/B/C/D",
  "explanation": "brief evidence-based explanation"
}"""


def build_user_prompt(task: TextConversionTask, scene_evidence: str) -> str:
    """Build user prompt for one task."""
    return f"""## Original open-ended QA
Question: {task.question}
Answer: {task.answer}

## FineVideo scene evidence
{scene_evidence or "No scene evidence was found for this video."}

Create one balanced 4-option MCQ. Use the original answer as the correct content, and design three plausible distractors from the scene evidence."""


class AsyncTextQAToMCQConverter:
    """Async DeepSeek/OpenAI-compatible text-only MCQ converter."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        concurrency: int = DEFAULT_CONCURRENCY,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        include_transcript_excerpt: bool = False,
    ):
        if AsyncOpenAI is None:
            raise RuntimeError("openai is not installed. Run: pip install openai")
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.include_transcript_excerpt = include_transcript_excerpt
        self.semaphore = asyncio.Semaphore(concurrency)
        self.system_prompt = build_system_prompt()

    async def convert_task(self, task: TextConversionTask) -> ConversionResult:
        evidence = build_scene_evidence(
            task.source_record,
            include_transcript_excerpt=self.include_transcript_excerpt,
        )
        user_prompt = build_user_prompt(task, evidence)

        for attempt in range(self.max_retries):
            try:
                async with self.semaphore:
                    response = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.7,
                        max_tokens=2048,
                        response_format={"type": "json_object"},
                    )
                content = response.choices[0].message.content if response.choices else ""
                mcq = parse_mcq_response(content or "", task.question, task.answer)
                if mcq:
                    return ConversionResult(task=task, success=True, mcq=mcq)
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                return ConversionResult(
                    task=task,
                    success=False,
                    error="Failed to parse valid MCQ JSON response",
                )
            except Exception as exc:
                error = str(exc)
                if "429" in error or "rate" in error.lower():
                    await asyncio.sleep(self.retry_delay * (attempt + 1) * 2)
                    continue
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                return ConversionResult(task=task, success=False, error=error)

        return ConversionResult(task=task, success=False, error="Max retries exceeded")

    async def convert_all(
        self,
        tasks: list[TextConversionTask],
        checkpoint_manager: CheckpointManager,
    ) -> None:
        pending = [
            task for task in tasks if not checkpoint_manager.is_completed(task.task_key)
        ]
        if len(pending) != len(tasks):
            print(f"  Skipped {len(tasks) - len(pending)} completed tasks from checkpoint")
        if not pending:
            return

        async_tasks = [self.convert_task(task) for task in pending]
        completed = 0
        total = len(async_tasks)
        for future in asyncio.as_completed(async_tasks):
            result = await future
            checkpoint_manager.update(result)
            completed += 1
            if result.success:
                status = "ok"
            else:
                status = f"failed: {(result.error or '')[:80]}"
            print(f"  [{completed}/{total}] {result.task.task_key} {status}")
        checkpoint_manager.save()


def _extract_json_from_response(response_text: str) -> str:
    json_text = response_text.strip()
    if "```json" in json_text:
        start = json_text.find("```json") + len("```json")
        end = json_text.find("```", start)
        return json_text[start:end].strip()
    if "```" in json_text:
        start = json_text.find("```") + len("```")
        end = json_text.find("```", start)
        return json_text[start:end].strip()
    return json_text


def parse_mcq_response(
    response_text: str,
    original_question: str,
    original_answer: str,
) -> MCQQuestion | None:
    """Parse and validate a single MCQ JSON response."""
    try:
        data = json.loads(_extract_json_from_response(response_text))
    except json.JSONDecodeError:
        return None

    required = [
        "mcq_question",
        "option_a",
        "option_b",
        "option_c",
        "option_d",
        "correct_answer",
    ]
    if not all(isinstance(data.get(field_name), str) for field_name in required):
        return None

    correct_answer = data["correct_answer"].strip().upper()
    if correct_answer not in {"A", "B", "C", "D"}:
        return None

    options = [
        data["option_a"].strip(),
        data["option_b"].strip(),
        data["option_c"].strip(),
        data["option_d"].strip(),
    ]
    if not all(options):
        return None

    return MCQQuestion(
        original_question=original_question,
        original_answer=original_answer,
        mcq_question=data["mcq_question"].strip(),
        option_a=options[0],
        option_b=options[1],
        option_c=options[2],
        option_d=options[3],
        correct_answer=correct_answer,
        explanation=str(data.get("explanation", "")).strip(),
    )


def compute_task_key(sample_id: str, question_idx: int, question: str, answer: str) -> str:
    digest = hashlib.md5(f"{sample_id}|{question_idx}|{question}|{answer}".encode()).hexdigest()
    return f"{sample_id}_{question_idx}_{digest[:8]}"


def load_composition_rows(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_tasks_from_metadata_records(
    metadata_records: Iterable[dict[str, Any]],
    max_questions: int | None = None,
) -> list[TextConversionTask]:
    tasks: list[TextConversionTask] = []
    for record_idx, record in enumerate(metadata_records):
        content = _content_metadata(record)
        video_id = next(iter(metadata_join_keys(record)), f"metadata_{record_idx}")
        q_and_a = content.get("qAndA", [])
        if not isinstance(q_and_a, list):
            continue
        duration = infer_duration(record)
        sample_id = f"metadata:{video_id}"
        for question_idx, qa in enumerate(q_and_a):
            if max_questions is not None and len(tasks) >= max_questions:
                return tasks
            if not isinstance(qa, dict) or not qa.get("question") or not qa.get("answer"):
                continue
            tasks.append(
                TextConversionTask(
                    task_key=compute_task_key(
                        sample_id,
                        question_idx,
                        str(qa["question"]),
                        str(qa["answer"]),
                    ),
                    sample_id=sample_id,
                    question_idx=question_idx,
                    question=str(qa["question"]),
                    answer=str(qa["answer"]),
                    segment_start_time=0.0,
                    segment_end_time=duration,
                    video_id=video_id,
                    source_record=record,
                    merged_video_path=f"{video_id}.mp4",
                    total_duration=duration,
                )
            )
    return tasks


def build_tasks_from_composition_rows(
    rows: list[dict[str, Any]],
    metadata_by_video_id: dict[str, dict[str, Any]],
    max_questions: int | None = None,
) -> list[TextConversionTask]:
    tasks: list[TextConversionTask] = []
    for row_idx, row in enumerate(rows):
        if max_questions is not None and len(tasks) >= max_questions:
            break
        video_id = str(row.get("video_id_in_segment", ""))
        record = metadata_by_video_id.get(video_id, {})
        question = str(row.get("question", ""))
        answer = str(row.get("answer", ""))
        if not question or not answer:
            continue

        sample_id = str(row.get("id") or f"composition:{row_idx}")
        segment_start, segment_end = _first_interval(row.get("gt_intervals"))
        duration = float(row.get("duration") or infer_duration(record) or segment_end)
        video_path = str(row.get("video_path", ""))
        tasks.append(
            TextConversionTask(
                task_key=compute_task_key(sample_id, 0, question, answer),
                sample_id=sample_id,
                question_idx=0,
                question=question,
                answer=answer,
                segment_start_time=segment_start,
                segment_end_time=segment_end,
                video_id=video_id,
                source_record=record,
                segment_idx=int(row.get("segment_idx", 0)),
                merged_video_path=os.path.basename(video_path),
                merged_video_full_path=video_path,
                total_duration=duration,
                num_segments=int(row.get("num_segments", 1)),
            )
        )
    return tasks


def _first_interval(intervals: Any) -> tuple[float, float]:
    if (
        isinstance(intervals, list)
        and intervals
        and isinstance(intervals[0], list)
        and len(intervals[0]) >= 2
    ):
        return float(intervals[0][0]), float(intervals[0][1])
    return 0.0, 0.0


def infer_duration(record: dict[str, Any]) -> float:
    content = _content_metadata(record)
    for key in ("duration", "video_duration", "length"):
        value = content.get(key) or record.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    max_seconds = 0.0
    scenes = content.get("scenes", [])
    if isinstance(scenes, list):
        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            for activity in scene.get("activities", []) or []:
                if not isinstance(activity, dict):
                    continue
                timestamp = activity.get("timestamp")
                if isinstance(timestamp, dict):
                    max_seconds = max(
                        max_seconds,
                        parse_timestamp(timestamp.get("end_timestamp")),
                    )
    return max_seconds


def parse_timestamp(value: Any) -> float:
    if not isinstance(value, str):
        return 0.0
    match = re.match(r"^(\d+):(\d+):(\d+(?:\.\d+)?)$", value.strip())
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def build_output_dataset(
    tasks: list[TextConversionTask],
    results: dict[str, MCQQuestion],
) -> list[dict[str, Any]]:
    task_by_key = {task.task_key: task for task in tasks}
    grouped: dict[str, dict[str, Any]] = {}

    for task_key, mcq in results.items():
        task = task_by_key.get(task_key)
        if not task:
            continue
        sample = grouped.setdefault(
            task.sample_id,
            {
                "id": task.sample_id,
                "merged_video_path": task.merged_video_path,
                "merged_video_full_path": task.merged_video_full_path,
                "total_duration": task.total_duration,
                "num_segments": task.num_segments,
                "source_video_id": task.video_id,
                "mcq_questions": [],
            },
        )
        mcq_entry = {
            "segment_idx": task.segment_idx,
            "video_id": task.video_id,
            "segment_start_time": task.segment_start_time,
            "segment_end_time": task.segment_end_time,
            **asdict(mcq),
        }
        sample["mcq_questions"].append(mcq_entry)

    output = list(grouped.values())
    for sample in output:
        sample["mcq_questions"].sort(key=lambda item: (item["segment_idx"], item["segment_start_time"]))
    output.sort(key=lambda item: item["id"])
    return output


def build_output_from_checkpoint(
    checkpoint: CheckpointManager,
    current_tasks: list[TextConversionTask],
) -> list[dict[str, Any]]:
    tasks_by_key = {task.task_key: task for task in current_tasks}
    results: dict[str, MCQQuestion] = {}
    output_tasks: list[TextConversionTask] = []

    for task_key, payload in checkpoint.data.results.items():
        task = tasks_by_key.get(task_key) or task_from_checkpoint(payload.get("task", {}))
        if not task.task_key:
            continue
        output_tasks.append(task)
        results[task_key] = MCQQuestion(**payload["mcq"])

    return build_output_dataset(output_tasks, results)


def save_mcq_dataset(dataset: list[dict[str, Any]], output_path: str) -> None:
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)


async def main_async(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("Error: provide DeepSeek API key through --api_key or DEEPSEEK_API_KEY")
        return 1

    checkpoint_path = args.checkpoint or f"{args.output}.checkpoint.json"
    if args.reset and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"  Removed checkpoint: {checkpoint_path}")

    print("=" * 70)
    print("Text-only QA to MCQ Converter")
    print("=" * 70)
    print(f"  Base URL: {args.base_url}")
    print(f"  Model: {args.model}")
    print(f"  Concurrency: {args.concurrency}")
    print(f"  Checkpoint: {checkpoint_path}")

    if args.metadata_only:
        print(f"\n[1/4] Loading metadata-only QA: {args.metadata_only}")
        tasks = build_tasks_from_metadata_records(
            iter_json_records(args.metadata_only),
            max_questions=args.max_questions,
        )
    else:
        print(f"\n[1/4] Loading composition rows: {args.composition_jsonl}")
        rows = load_composition_rows(args.composition_jsonl)
        target_video_ids = {str(row.get("video_id_in_segment", "")) for row in rows}
        print(f"  Rows: {len(rows)}")
        print(f"  Target FineVideo ids: {len(target_video_ids)}")
        print(f"\n[2/4] Streaming metadata index: {args.metadata_json}")
        metadata_index = build_metadata_index(args.metadata_json, target_video_ids)
        print(f"  Matched metadata records: {len(metadata_index)}")
        tasks = build_tasks_from_composition_rows(
            rows,
            metadata_index,
            max_questions=args.max_questions,
        )

    print(f"  Tasks: {len(tasks)}")
    if not tasks:
        print("Error: no conversion tasks were built")
        return 1

    print("\n[3/4] Initializing converter")
    checkpoint_manager = CheckpointManager(
        checkpoint_path=checkpoint_path,
        auto_save_interval=args.checkpoint_interval,
    )
    if args.retry_failed:
        failed_keys = set(checkpoint_manager.data.failed_tasks)
        tasks = [task for task in tasks if task.task_key in failed_keys]
        for task in tasks:
            checkpoint_manager.data.failed_tasks.pop(task.task_key, None)
        print(f"  Retrying failed tasks: {len(tasks)}")

    converter = AsyncTextQAToMCQConverter(
        api_key=api_key,
        model=args.model,
        base_url=args.base_url,
        concurrency=args.concurrency,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        include_transcript_excerpt=args.include_transcript_excerpt,
    )

    print("\n[4/4] Converting")
    started_at = time.time()
    await converter.convert_all(tasks, checkpoint_manager)
    elapsed = time.time() - started_at

    output_dataset = build_output_from_checkpoint(checkpoint_manager, tasks)
    save_mcq_dataset(output_dataset, args.output)

    print("\n" + "=" * 70)
    print("Conversion finished")
    print("=" * 70)
    print(f"  Output samples: {len(output_dataset)}")
    print(f"  Output MCQs: {sum(len(s.get('mcq_questions', [])) for s in output_dataset)}")
    print(f"  Total success: {checkpoint_manager.data.total_success}")
    print(f"  Total failed: {checkpoint_manager.data.total_failed}")
    print(f"  Elapsed: {elapsed:.1f}s")
    print(f"  Output: {args.output}")
    print(f"  Checkpoint: {checkpoint_path}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert FineVideo text metadata QA to balanced MCQ dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--metadata_only", type=str, default=None)
    source_group.add_argument("--composition_jsonl", type=str, default=None)
    parser.add_argument("--metadata_json", type=str, default=None)
    parser.add_argument("--output", "-o", type=str, required=True)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", "-c", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--max_questions", type=int, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--checkpoint_interval", type=int, default=DEFAULT_CHECKPOINT_INTERVAL)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--retry_failed", action="store_true")
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--retry_delay", type=float, default=2.0)
    parser.add_argument(
        "--include_transcript_excerpt",
        action="store_true",
        help="Include short transcript excerpt as fallback evidence. Default is scene-only.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.metadata_only and not os.path.exists(args.metadata_only):
        raise FileNotFoundError(args.metadata_only)
    if args.composition_jsonl:
        if not os.path.exists(args.composition_jsonl):
            raise FileNotFoundError(args.composition_jsonl)
        if not args.metadata_json:
            raise ValueError("--metadata_json is required with --composition_jsonl")
        if not os.path.exists(args.metadata_json):
            raise FileNotFoundError(args.metadata_json)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
