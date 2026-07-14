#!/usr/bin/env python3
"""
Purpose: Generate reasoning trajectories (CoT SFT) for AVQA R1 image+audio data using a Gemini hindsight teacher.

Main logic:
- Read avqa_pool.jsonl (from 10_pool/avqa_sample_pool.py)
- For each record: send image + audio to Gemini, get think + answer as JSON
- Format as 3-turn SFT sample (system, user[image+audio+question], assistant[think+answer])
- MCQ: preserve options, answer is a letter; open-ended: drop options, answer is text

Input:
- --pool: Path to avqa_pool.jsonl
- --media_root: AVQA_R1/train/ directory (root for image/audio relative paths)

Output:
- full.jsonl: SFT training samples (JSONL, append-only)
- metadata.ndjson: Metadata (append-only)
- checkpoint.json: Resume state
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

try:
    from two_stage.constants import COMBINED_SYSTEM_PROMPT
except Exception:
    try:
        from open_r1.two_stage.constants import COMBINED_SYSTEM_PROMPT
    except Exception:
        COMBINED_SYSTEM_PROMPT = (
            "You are an expert at audio-visual reasoning and temporal understanding. "
            "Use <think> with <answer>."
        )

TEACHER_SYSTEM_PROMPT = (
    "You are a hindsight teacher for image-audio multiple-choice and open-ended reasoning.\n"
    "You are given a STILL IMAGE with an accompanying AUDIO CLIP — this is NOT a video.\n"
    "Analyze the visual content of the image and audio information together.\n"
    "Output exactly one JSON object with keys: think, answer.\n"
    "Hard constraints:\n"
    "- think: 3-5 sentences with evidence from both image and audio.\n"
    "- Keep reasoning evidence-driven; do not mention supervision, reference answer, or ground truth.\n"
    "- Do NOT describe this as a video; it is a still image with audio.\n"
    "- Do not output markdown/code fences or any extra text.\n"
)


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def stable_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def parse_json_object(text: str) -> Dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("empty model output")
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        raise ValueError("no json object found")
    candidate = m.group(0)
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("json output is not object")
    return obj


def format_answer_completion(think: str, answer: str) -> str:
    return f"<think>{think}</think><answer>{answer}</answer>"


def parse_mcq_answer_letter(answer_raw: str, valid_letters: Set[str]) -> str:
    text = (answer_raw or "").strip()
    if not text:
        return ""

    text = re.sub(r"</?answer>", "", text, flags=re.IGNORECASE).strip()

    patterns = [
        r"^\s*\(?\s*([A-Z])\s*[\)\.]?\s*$",
        r"\b(?:option|answer|choice)\s*[:\-]?\s*\(?\s*([A-Z])\s*\)?\b",
        r"^\s*([A-Z])\s*[\.:\-)]\s*",
    ]

    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if not m:
            continue
        candidate = m.group(1).upper()
        if candidate in valid_letters:
            return candidate

    for token in re.findall(r"\b([A-Z])\b", text.upper()):
        if token in valid_letters:
            return token

    return ""


def build_mcq_text(question: str, options: List[str]) -> str:
    lines = [question.strip(), "", "Options:"]
    for opt in options:
        lines.append(opt.strip())
    return "\n".join(lines)


def build_open_text(question: str) -> str:
    return question.strip()


def detect_mime(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".wav"):
        return "audio/wav"
    if lower.endswith(".mp3"):
        return "audio/mpeg"
    if lower.endswith(".flac"):
        return "audio/flac"
    return "image/jpeg"


# ---------------------------------------------------------------------------
# Checkpoint + Writers (same pattern as CG-Bench 30)
# ---------------------------------------------------------------------------


class RunCheckpoint:
    def __init__(self, path: str):
        self.path = str(path)
        self.completed: Set[str] = set()
        self.failed: Dict[str, Dict[str, str]] = {}
        self.stats: Dict[str, int] = {
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "skipped_completed": 0,
        }
        self._lock = threading.Lock()

    def load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                self.completed = set(obj.get("completed", []))
                self.failed = dict(obj.get("failed", {}))
                self.stats.update(obj.get("stats", {}))
        except Exception as e:
            print(f"[WARN] Failed to load checkpoint: {e}")

    def save(self) -> None:
        with self._lock:
            tmp = self.path + ".tmp"
            payload = {
                "completed": sorted(self.completed),
                "failed": self.failed,
                "stats": self.stats,
            }
            ensure_parent(Path(self.path))
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp, self.path)

    def mark_completed(self, sample_id: str) -> None:
        with self._lock:
            self.completed.add(sample_id)
            self.failed.pop(sample_id, None)
            self.stats["processed"] = int(self.stats.get("processed", 0)) + 1
            self.stats["succeeded"] = int(self.stats.get("succeeded", 0)) + 1

    def mark_failed(self, sample_id: str, code: str, message: str) -> None:
        with self._lock:
            self.failed[sample_id] = {"code": code, "message": message[:600]}
            self.stats["processed"] = int(self.stats.get("processed", 0)) + 1
            self.stats["failed"] = int(self.stats.get("failed", 0)) + 1

    def mark_skipped(self) -> None:
        with self._lock:
            self.stats["skipped_completed"] = (
                int(self.stats.get("skipped_completed", 0)) + 1
            )


class StreamingWriters:
    def __init__(self, *, data_jsonl_path: str, metadata_path: Optional[str]):
        self.data_jsonl_path = str(data_jsonl_path)
        self.metadata_path = str(metadata_path) if metadata_path else None
        ensure_parent(Path(self.data_jsonl_path))
        self._data_f = open(self.data_jsonl_path, "a", encoding="utf-8")
        self._meta_f = None
        if self.metadata_path:
            ensure_parent(Path(self.metadata_path))
            self._meta_f = open(self.metadata_path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(
        self, sample: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        line = json.dumps(sample, ensure_ascii=False)
        meta_line = (
            json.dumps(metadata, ensure_ascii=False) if metadata is not None else None
        )
        with self._lock:
            self._data_f.write(line + "\n")
            self._data_f.flush()
            if self._meta_f is not None and meta_line is not None:
                self._meta_f.write(meta_line + "\n")
                self._meta_f.flush()

    def close(self) -> None:
        with self._lock:
            try:
                self._data_f.close()
            except Exception:
                pass
            if self._meta_f is not None:
                try:
                    self._meta_f.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Gemini client (image + audio)
# ---------------------------------------------------------------------------


class GeminiInlineClient:
    """Gemini API client supporting inline image + audio bytes."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        max_retries: int,
        retry_delay_s: float,
        max_output_tokens: int,
        temperature: float,
    ):
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=str(api_key),
            http_options=types.HttpOptions(api_version="v1", base_url=str(base_url)),
        )
        self.model = str(model)
        self.max_retries = int(max_retries)
        self.retry_delay_s = float(retry_delay_s)
        self.max_output_tokens = int(max_output_tokens)
        self.temperature = float(temperature)

    def _is_rate_limit_error(self, err: str) -> bool:
        s = (err or "").lower()
        return (
            ("429" in s)
            or ("rate" in s)
            or ("quota" in s)
            or ("resource_exhausted" in s)
        )

    def _generate_json_from_contents(self, *, contents: list) -> Dict[str, Any]:
        last_err: Optional[str] = None
        for attempt in range(max(1, self.max_retries)):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=self._types.GenerateContentConfig(
                        max_output_tokens=self.max_output_tokens,
                        temperature=self.temperature,
                        response_mime_type="application/json",
                    ),
                )
                text = ((response.text or "").strip() if response else "").strip()
                return parse_json_object(text)
            except Exception as e:
                last_err = str(e)
                if attempt < self.max_retries - 1:
                    wait = (
                        self.retry_delay_s
                        * (2 if self._is_rate_limit_error(last_err) else 1)
                        * (attempt + 1)
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Gemini call failed: {last_err}") from e
        raise RuntimeError(f"Gemini call failed: {last_err}")

    def generate_json_image_audio(
        self,
        *,
        image_path: str,
        audio_path: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Dict[str, Any]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"image not found: {image_path}")
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"audio not found: {audio_path}")

        with open(image_path, "rb") as f:
            img_bytes = f.read()
        with open(audio_path, "rb") as f:
            aud_bytes = f.read()

        img_mime = detect_mime(image_path)
        aud_mime = detect_mime(audio_path)

        return self._generate_json_from_contents(
            contents=[
                system_prompt,
                self._types.Part.from_bytes(data=img_bytes, mime_type=img_mime),
                self._types.Part.from_bytes(data=aud_bytes, mime_type=aud_mime),
                user_prompt,
            ]
        )


class ThreadLocalClientFactory:
    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs
        self._local = threading.local()

    def get(self) -> GeminiInlineClient:
        c = getattr(self._local, "client", None)
        if c is None:
            c = GeminiInlineClient(**self.kwargs)
            self._local.client = c
        return c


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def build_teacher_prompt_mcq(
    *,
    question_text: str,
    options: List[str],
    gt_label: str,
) -> str:
    q = build_mcq_text(question_text, options)
    valid = ", ".join(chr(ord("A") + i) for i in range(len(options)))
    return (
        "HINDSIGHT TEACHER MODE (Image-Audio MCQ).\n"
        "You are given a STILL IMAGE and its accompanying AUDIO CLIP — NOT a video.\n"
        "Analyze the visual content and the audio together to reason about the question.\n\n"
        f"{q}\n\n"
        f"Reference answer (for supervision): {gt_label}\n"
        f"Answer must be exactly one letter from: {valid}\n\n"
        "Return JSON only with keys:\n"
        '{"think":"...","answer":"X"}\n\n'
        "Constraints:\n"
        "- think: 3-5 sentences with evidence from both image and audio.\n"
        "- Keep reasoning evidence-driven; do not mention supervision or ground truth.\n"
        "- Do NOT describe this as a video; it is a still image with audio.\n"
    )


def build_teacher_prompt_open(
    *,
    question_text: str,
    gt_answer_text: str,
) -> str:
    q = build_open_text(question_text)
    return (
        "HINDSIGHT TEACHER MODE (Image-Audio Open-ended QA).\n"
        "You are given a STILL IMAGE and its accompanying AUDIO CLIP — NOT a video.\n"
        "Analyze the visual content and the audio together to reason about the question.\n\n"
        f"{q}\n\n"
        f"Reference answer (for supervision): {gt_answer_text}\n"
        "Provide the answer as a concise phrase or short sentence.\n\n"
        "Return JSON only with keys:\n"
        '{"think":"...","answer":"..."}\n\n'
        "Constraints:\n"
        "- think: 3-5 sentences with evidence from both image and audio.\n"
        "- answer: a concise phrase matching the reference answer's meaning.\n"
        "- Keep reasoning evidence-driven; do not mention supervision or ground truth.\n"
        "- Do NOT describe this as a video; it is a still image with audio.\n"
    )


# ---------------------------------------------------------------------------
# Build result type
# ---------------------------------------------------------------------------


class BuildResult:
    __slots__ = ("sample_id", "sample", "metadata", "error_code", "error_message")

    def __init__(
        self,
        sample_id: str,
        sample: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]],
        error_code: Optional[str],
        error_message: Optional[str],
    ):
        self.sample_id = sample_id
        self.sample = sample
        self.metadata = metadata
        self.error_code = error_code
        self.error_message = error_message


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build AVQA R1 image-audio SFT samples via Gemini hindsight"
    )
    parser.add_argument("--pool", required=True, help="avqa_pool.jsonl path")
    parser.add_argument(
        "--media_root",
        required=True,
        help="Root dir for relative image/audio paths (e.g. AVQA_R1/train/)",
    )
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--gemini_api_key", default=None)
    parser.add_argument("--gemini_model", default="gemini-2.5-flash")
    parser.add_argument(
        "--gemini_base_url",
        default=os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    )
    parser.add_argument("--gemini_max_output_tokens", type=int, default=4096)
    parser.add_argument("--gemini_temperature", type=float, default=0.7)
    parser.add_argument("--gemini_max_retries", type=int, default=5)
    parser.add_argument("--gemini_retry_delay_s", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--min_think_chars", type=int, default=40)
    parser.add_argument("--strict_teacher", action="store_true")
    parser.add_argument("--checkpoint_save_every", type=int, default=20)
    args = parser.parse_args()

    api_key = args.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("ERROR: --gemini_api_key or GEMINI_API_KEY env required", file=sys.stderr)
        return 1

    base_url = args.gemini_base_url or os.environ.get(
        "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
    )

    pool_path = Path(args.pool)
    if not pool_path.exists():
        print(f"ERROR: pool not found: {pool_path}", file=sys.stderr)
        return 1

    media_root = Path(args.media_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    full_jsonl = output_dir / "full.jsonl"
    metadata_ndjson = output_dir / "metadata.ndjson"
    checkpoint_path = output_dir / "checkpoint.json"

    # Load pool
    pool: List[Dict[str, Any]] = []
    with pool_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                pool.append(json.loads(s))
    print(f"Loaded {len(pool)} records from {pool_path}")

    # Checkpoint
    ckpt = RunCheckpoint(str(checkpoint_path))
    ckpt.load()
    print(f"Checkpoint: {len(ckpt.completed)} completed, {len(ckpt.failed)} failed")

    # Filter pending
    pending: List[Dict[str, Any]] = []
    for row in pool:
        pid = row.get("problem_id")
        split = row.get("split", "mcq")
        sample_id = f"avqa:{pid}:{split}"
        if sample_id in ckpt.completed:
            ckpt.mark_skipped()
            continue
        pending.append(row)
    print(f"Pending: {len(pending)} (skipped {len(pool) - len(pending)} completed)")

    if not pending:
        print("Nothing to do.")
        return 0

    # Writers
    writers = StreamingWriters(
        data_jsonl_path=str(full_jsonl),
        metadata_path=str(metadata_ndjson),
    )

    # Client factory
    client_factory = ThreadLocalClientFactory(
        api_key=api_key,
        model=args.gemini_model,
        base_url=base_url,
        max_retries=args.gemini_max_retries,
        retry_delay_s=args.gemini_retry_delay_s,
        max_output_tokens=args.gemini_max_output_tokens,
        temperature=args.gemini_temperature,
    )

    strict_teacher = args.strict_teacher
    min_think = int(args.min_think_chars)
    save_every = max(1, int(args.checkpoint_save_every))
    processed_since_save = 0

    def process_one(row: Dict[str, Any]) -> BuildResult:
        pid = row.get("problem_id")
        split = row.get("split", "mcq")
        sample_id = f"avqa:{pid}:{split}"
        is_mcq = split == "mcq"

        try:
            rel_image = row.get("path", {}).get("image", "")
            rel_audio = row.get("path", {}).get("audio", "")
            image_path = str(media_root / rel_image)
            audio_path = str(media_root / rel_audio)

            if not os.path.exists(image_path):
                return BuildResult(
                    sample_id,
                    None,
                    None,
                    "missing_image",
                    f"image not found: {image_path}",
                )
            if not os.path.exists(audio_path):
                return BuildResult(
                    sample_id,
                    None,
                    None,
                    "missing_audio",
                    f"audio not found: {audio_path}",
                )

            question = str(row.get("problem", "")).strip()
            options = row.get("options", [])
            gt_label = str(row.get("correct_answer_label", "")).strip()
            gt_text = str(row.get("correct_answer_text", "")).strip()

            if is_mcq:
                teacher_prompt = build_teacher_prompt_mcq(
                    question_text=question,
                    options=options,
                    gt_label=gt_label,
                )
                correct_answer = gt_label
                user_q_text = build_mcq_text(question, options)
            else:
                teacher_prompt = build_teacher_prompt_open(
                    question_text=question,
                    gt_answer_text=gt_text,
                )
                correct_answer = gt_text
                user_q_text = build_open_text(question)

            c = client_factory.get()
            t0 = time.time()
            result_obj = c.generate_json_image_audio(
                image_path=image_path,
                audio_path=audio_path,
                system_prompt=TEACHER_SYSTEM_PROMPT,
                user_prompt=teacher_prompt,
            )
            t1 = time.time()

            think = str(result_obj.get("think", "")).strip()
            answer_raw = str(result_obj.get("answer", "")).strip()

            if len(think) < min_think:
                msg = f"think too short: {len(think)} chars"
                if strict_teacher:
                    return BuildResult(sample_id, None, None, "short_think", msg)
                think = (
                    "I examine the image carefully and listen to the audio clip. "
                    "Based on the visual and auditory evidence, I identify the relevant details "
                    "to determine the correct answer."
                )

            if is_mcq:
                valid_letters = {chr(ord("A") + i) for i in range(max(1, len(options)))}
                answer_letter = parse_mcq_answer_letter(answer_raw, valid_letters)
                if not answer_letter:
                    answer_letter = gt_label
                completion = format_answer_completion(think, answer_letter)
            else:
                answer_text = answer_raw if answer_raw else gt_text
                completion = format_answer_completion(think, answer_text)

            sample = {
                "schema_version": "open_r1.coldstart_sft.v2",
                "id": sample_id,
                "dataset_type": "avqa_r1",
                "problem_type": "multiple_choice" if is_mcq else "open_ended",
                "data_type": "image_audio",
                "image_path": image_path,
                "audio_path": audio_path,
                "correct_answer": correct_answer,
                "messages": [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": COMBINED_SYSTEM_PROMPT}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_path},
                            {"type": "audio", "audio": audio_path},
                            {"type": "text", "text": user_q_text},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": completion}],
                    },
                ],
                "hindsight_trace": {
                    "source": {
                        "problem_id": pid,
                        "data_source": row.get("data_source", ""),
                        "original_problem_type": row.get("problem_type", ""),
                    },
                    "teacher_generation": {
                        "gemini_model": args.gemini_model,
                        "latency_s": round(t1 - t0, 3),
                        "teacher_prompt_style": "avqa_hindsight",
                        "split": split,
                    },
                },
            }

            metadata = {
                "id": sample_id,
                "problem_id": pid,
                "split": split,
                "image_path": image_path,
                "audio_path": audio_path,
                "gemini_model": args.gemini_model,
                "latency_s": round(t1 - t0, 3),
            }

            return BuildResult(sample_id, sample, metadata, None, None)

        except Exception as e:
            return BuildResult(sample_id, None, None, "runtime_error", str(e))

    # Run processing
    concurrency = max(1, int(args.concurrency))
    pool_executor = (
        ThreadPoolExecutor(max_workers=concurrency) if concurrency > 1 else None
    )

    try:
        if pool_executor is None:
            for row in pending:
                result = process_one(row)
                if result.sample is not None:
                    writers.write(result.sample, result.metadata)
                    ckpt.mark_completed(result.sample_id)
                else:
                    ckpt.mark_failed(
                        result.sample_id,
                        result.error_code or "unknown",
                        result.error_message or "",
                    )
                    print(
                        f"  FAIL [{result.error_code}] {result.sample_id}: "
                        f"{(result.error_message or '')[:120]}"
                    )
                processed_since_save += 1
                if processed_since_save >= save_every:
                    ckpt.save()
                    processed_since_save = 0
        else:
            futures = {pool_executor.submit(process_one, row): row for row in pending}
            for future in as_completed(futures):
                result = future.result()
                if result.sample is not None:
                    writers.write(result.sample, result.metadata)
                    ckpt.mark_completed(result.sample_id)
                else:
                    ckpt.mark_failed(
                        result.sample_id,
                        result.error_code or "unknown",
                        result.error_message or "",
                    )
                    print(
                        f"  FAIL [{result.error_code}] {result.sample_id}: "
                        f"{(result.error_message or '')[:120]}"
                    )
                processed_since_save += 1
                if processed_since_save >= save_every:
                    ckpt.save()
                    processed_since_save = 0
    finally:
        ckpt.save()
        writers.close()
        if pool_executor is not None:
            pool_executor.shutdown(wait=False)

    print(f"\nDone. Stats: {json.dumps(ckpt.stats, indent=2)}")
    print(f"Output: {full_jsonl}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
