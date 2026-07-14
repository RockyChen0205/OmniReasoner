#!/usr/bin/env python3
"""
Purpose: FineVideo — online CoT generation with no reference answer and multi-path (Gemini candidate_count), writing to SFT candidate full.jsonl.

Main logic:
- Read finevideo_pool.jsonl (with video_path, question, answer = qAndA GT, used only for metadata and later filtering, not sent to Gemini)
- One generate_content per QA, candidate_count=K, response_mime_type=application/json
- Parse each candidate into think/answer, format as 3-turn open_r1.coldstart_sft.v2 (system uses COMBINED_SYSTEM_PROMPT)
- Append-only full.jsonl + metadata.ndjson + checkpoint.json; parse failures are written to parse_reject.ndjson

Input:
- --pool: finevideo_pool.jsonl
- --output_dir: Output directory

Output:
- full.jsonl: One SFT sample per candidate
- metadata.ndjson / checkpoint.json
- parse_reject.ndjson: JSON parse failure details
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from two_stage.constants import COMBINED_SYSTEM_PROMPT
except Exception:
    try:
        from open_r1.two_stage.constants import COMBINED_SYSTEM_PROMPT
    except Exception:
        COMBINED_SYSTEM_PROMPT = (
            "You are an expert at audio-visual reasoning and temporal understanding. "
            "Use </think> with <answer>."
        )

ONLINE_GEMINI_SYSTEM = (
    "You are a video reasoning solver. You only receive the video and the question — "
    "no reference answer and no time-interval labels.\n"
    "Output exactly one JSON object with keys: think, answer.\n"
    "- think: 3-8 sentences grounded in audio-visual evidence from the video.\n"
    "- answer: a concise phrase or short sentence.\n"
    "Do not output markdown code fences or any text outside the JSON object.\n"
)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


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
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("json output is not object")
    return obj


def format_answer_completion(think: str, answer: str) -> str:
    return f"<think>{think}</think><answer>{answer}</answer>"


def build_user_text_question_only(question: str) -> str:
    return (question or "").strip()


def build_gemini_user_block(question: str) -> str:
    q = (question or "").strip()
    return f"Answer using only information from the video.\n\nQuestion:\n{q}\n"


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
            "candidates_written": 0,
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

    def mark_completed(self, qa_id: str) -> None:
        with self._lock:
            self.completed.add(qa_id)
            self.failed.pop(qa_id, None)

    def mark_failed(self, qa_id: str, code: str, msg: str) -> None:
        with self._lock:
            self.failed[qa_id] = {"error_code": code, "error_message": msg[:2000]}


class StreamingWriters:
    def __init__(self, data_jsonl_path: str, metadata_path: str):
        self.data_jsonl_path = data_jsonl_path
        self.metadata_path = metadata_path
        ensure_parent(Path(data_jsonl_path))
        self._data_f = open(data_jsonl_path, "a", encoding="utf-8")
        self._meta_f = open(metadata_path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, sample: Dict[str, Any], metadata: Dict[str, Any]) -> None:
        line = json.dumps(sample, ensure_ascii=False) + "\n"
        meta_line = json.dumps(metadata, ensure_ascii=False)
        with self._lock:
            self._data_f.write(line)
            self._data_f.flush()
            self._meta_f.write(meta_line + "\n")
            self._meta_f.flush()

    def close(self) -> None:
        with self._lock:
            try:
                self._data_f.close()
            except Exception:
                pass
            try:
                self._meta_f.close()
            except Exception:
                pass


class GeminiVideoOnlineClient:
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
        candidate_count: int,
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
        self.candidate_count = max(1, int(candidate_count))

    def _is_rate_limit_error(self, err: str) -> bool:
        s = (err or "").lower()
        return (
            ("429" in s)
            or ("rate" in s)
            or ("quota" in s)
            or ("resource_exhausted" in s)
        )

    def _candidate_text(self, cand: Any) -> str:
        parts: List[str] = []
        try:
            c = getattr(cand, "content", None)
            if c and getattr(c, "parts", None):
                for p in c.parts:
                    t = getattr(p, "text", None)
                    if t:
                        parts.append(str(t))
        except Exception:
            pass
        return "".join(parts).strip()

    def generate_multicandidate_json(
        self, *, video_path: str, user_block: str
    ) -> List[Tuple[int, str]]:
        from google.genai import types as T

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"video not found: {video_path}")
        with open(video_path, "rb") as f:
            video_bytes = f.read()

        last_err: Optional[str] = None
        for attempt in range(max(1, self.max_retries)):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=[
                        ONLINE_GEMINI_SYSTEM,
                        T.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
                        user_block,
                    ],
                    config=T.GenerateContentConfig(
                        max_output_tokens=self.max_output_tokens,
                        temperature=self.temperature,
                        response_mime_type="application/json",
                        candidate_count=self.candidate_count,
                    ),
                )
                out: List[Tuple[int, str]] = []
                cands = getattr(response, "candidates", None) or []
                for i, cand in enumerate(cands):
                    txt = self._candidate_text(cand)
                    if txt:
                        out.append((i, txt))
                if not out and response and getattr(response, "text", None):
                    out = [(0, (response.text or "").strip())]
                return out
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


class ThreadLocalClientFactory:
    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs
        self._local = threading.local()

    def get(self) -> GeminiVideoOnlineClient:
        c = getattr(self._local, "client", None)
        if c is None:
            c = GeminiVideoOnlineClient(**self.kwargs)
            self._local.client = c
        return c


def process_one_row(
    row: Dict[str, Any],
    *,
    client_factory: ThreadLocalClientFactory,
    min_think_chars: int,
    strict_teacher: bool,
    gemini_model: str,
) -> Tuple[
    str,
    int,
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Optional[str],
    Optional[str],
]:
    qa_id = str(row.get("qa_id", "")).strip()
    video_path = str(row.get("video_path", "")).strip()
    question = str(row.get("question", "")).strip()
    gt_answer = str(row.get("answer", "")).strip()

    if not qa_id or not video_path or not question:
        return (
            qa_id,
            0,
            [],
            [],
            [],
            "missing_fields",
            "qa_id/video_path/question required",
        )

    if not os.path.exists(video_path):
        return qa_id, 0, [], [], [], "missing_video", f"video not found: {video_path}"

    user_block = build_gemini_user_block(question)
    t0 = time.time()
    try:
        c = client_factory.get()
        cand_texts = c.generate_multicandidate_json(
            video_path=video_path, user_block=user_block
        )
    except Exception as e:
        return qa_id, 0, [], [], [], "gemini_error", str(e)[:1200]
    t1 = time.time()

    samples: List[Dict[str, Any]] = []
    metas: List[Dict[str, Any]] = []
    rejects: List[Dict[str, Any]] = []

    for cand_idx, raw_text in cand_texts:
        sid = f"finevideo:{qa_id}::c{cand_idx}"
        try:
            obj = parse_json_object(raw_text)
            think = str(obj.get("think", "")).strip()
            ans = str(obj.get("answer", "")).strip()
            if len(think) < min_think_chars:
                rejects.append(
                    {
                        "sample_id": sid,
                        "qa_id": qa_id,
                        "candidate_index": cand_idx,
                        "reason": "short_think",
                        "raw_excerpt": raw_text[:800],
                    }
                )
                continue
            if not ans:
                rejects.append(
                    {
                        "sample_id": sid,
                        "qa_id": qa_id,
                        "candidate_index": cand_idx,
                        "reason": "empty_answer_json",
                        "raw_excerpt": raw_text[:800],
                    }
                )
                continue
            completion = format_answer_completion(think, ans)
            user_q_text = build_user_text_question_only(question)
            sample = {
                "schema_version": "open_r1.coldstart_sft.v2",
                "id": sid,
                "dataset_type": "finevideo_online",
                "problem_type": "open_ended",
                "video_path": video_path,
                "duration": float(
                    row.get("duration_seconds") or row.get("duration") or 0.0
                ),
                "qa_id": qa_id,
                "correct_answer": gt_answer,
                "messages": [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": COMBINED_SYSTEM_PROMPT}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": video_path},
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
                        "qa_id": qa_id,
                        "video_id": row.get("video_id"),
                        "source_sample_index": row.get("source_sample_index"),
                        "source_qa_index": row.get("source_qa_index"),
                    },
                    "teacher_generation": {
                        "gemini_model": gemini_model,
                        "latency_s": round(t1 - t0, 3),
                        "mode": "online_no_reference",
                        "candidate_index": cand_idx,
                        "candidate_count_requested": c.candidate_count,
                    },
                },
            }
            meta = {
                "id": sid,
                "qa_id": qa_id,
                "candidate_index": cand_idx,
                "gemini_model": gemini_model,
                "latency_s": round(t1 - t0, 3),
            }
            samples.append(sample)
            metas.append(meta)
        except Exception as e:
            rejects.append(
                {
                    "sample_id": sid,
                    "qa_id": qa_id,
                    "candidate_index": cand_idx,
                    "reason": "json_parse_error",
                    "error": str(e)[:500],
                    "raw_excerpt": raw_text[:1200],
                }
            )

    return qa_id, len(samples), samples, metas, rejects, None, None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="FineVideo online multi-candidate CoT (no reference at generation)"
    )
    parser.add_argument("--pool", required=True, help="finevideo_pool.jsonl")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gemini_api_key", default=None)
    parser.add_argument("--gemini_model", default="gemini-2.5-flash")
    parser.add_argument(
        "--gemini_base_url",
        default=os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    )
    parser.add_argument("--gemini_max_output_tokens", type=int, default=4096)
    parser.add_argument("--gemini_temperature", type=float, default=0.9)
    parser.add_argument("--gemini_max_retries", type=int, default=5)
    parser.add_argument("--gemini_retry_delay_s", type=float, default=2.0)
    parser.add_argument(
        "--candidate_count",
        type=int,
        default=4,
        help="Gemini candidate_count (K paths per QA)",
    )
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--min_think_chars", type=int, default=40)
    parser.add_argument("--strict_teacher", action="store_true")
    parser.add_argument("--checkpoint_save_every", type=int, default=10)
    args = parser.parse_args()

    api_key = args.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("ERROR: --gemini_api_key or GEMINI_API_KEY required", file=sys.stderr)
        return 1

    base_url = os.environ.get("GEMINI_BASE_URL", args.gemini_base_url)

    pool_path = Path(args.pool)
    if not pool_path.exists():
        print(f"ERROR: pool not found: {pool_path}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    full_jsonl = output_dir / "full.jsonl"
    metadata_ndjson = output_dir / "metadata.ndjson"
    checkpoint_path = output_dir / "checkpoint.json"
    parse_reject_path = output_dir / "parse_reject.ndjson"

    pool: List[Dict[str, Any]] = []
    with pool_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                pool.append(json.loads(s))

    ckpt = RunCheckpoint(str(checkpoint_path))
    ckpt.load()
    pending = [r for r in pool if str(r.get("qa_id", "")).strip() not in ckpt.completed]
    print(f"Pool={len(pool)} pending={len(pending)} completed={len(ckpt.completed)}")

    if not pending:
        print("Nothing to do.")
        return 0

    writers = StreamingWriters(str(full_jsonl), str(metadata_ndjson))
    factory = ThreadLocalClientFactory(
        api_key=api_key,
        model=args.gemini_model,
        base_url=base_url,
        max_retries=args.gemini_max_retries,
        retry_delay_s=args.gemini_retry_delay_s,
        max_output_tokens=args.gemini_max_output_tokens,
        temperature=args.gemini_temperature,
        candidate_count=args.candidate_count,
    )

    save_every = max(1, int(args.checkpoint_save_every))
    processed_since_save = 0
    lock = threading.Lock()

    def worker(row: Dict[str, Any]) -> None:
        nonlocal processed_since_save
        qa_id = str(row.get("qa_id", "")).strip()
        qid, n, samples, metas, rejects, err, msg = process_one_row(
            row,
            client_factory=factory,
            min_think_chars=int(args.min_think_chars),
            strict_teacher=bool(args.strict_teacher),
            gemini_model=str(args.gemini_model),
        )
        with lock:
            if rejects:
                with parse_reject_path.open("a", encoding="utf-8") as fp:
                    for rj in rejects:
                        fp.write(json.dumps(rj, ensure_ascii=False) + "\n")
            if err:
                ckpt.mark_failed(qa_id, err or "error", msg or "")
                ckpt.stats["processed"] = int(ckpt.stats.get("processed", 0)) + 1
                ckpt.stats["failed"] = int(ckpt.stats.get("failed", 0)) + 1
            else:
                if n <= 0:
                    ckpt.mark_failed(
                        qa_id,
                        "no_valid_candidates",
                        "all paths failed parse or strict reject",
                    )
                    ckpt.stats["processed"] = int(ckpt.stats.get("processed", 0)) + 1
                    ckpt.stats["failed"] = int(ckpt.stats.get("failed", 0)) + 1
                else:
                    for s, m in zip(samples, metas):
                        writers.write(s, m)
                    ckpt.stats["candidates_written"] = (
                        int(ckpt.stats.get("candidates_written", 0)) + n
                    )
                    ckpt.mark_completed(qa_id)
                    ckpt.stats["processed"] = int(ckpt.stats.get("processed", 0)) + 1
                    ckpt.stats["succeeded"] = int(ckpt.stats.get("succeeded", 0)) + 1
            processed_since_save += 1
            if processed_since_save >= save_every:
                ckpt.save()
                processed_since_save = 0

    conc = max(1, int(args.concurrency))
    if conc == 1:
        for row in pending:
            worker(row)
    else:
        with ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [ex.submit(worker, row) for row in pending]
            for _ in as_completed(futs):
                pass

    ckpt.save()
    writers.close()
    print(
        json.dumps(
            {"status": "ok", "output_dir": str(output_dir), "stats": ckpt.stats},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
