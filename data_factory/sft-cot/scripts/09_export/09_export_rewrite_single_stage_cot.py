#!/usr/bin/env python3
"""
Purpose: Extract single-stage samples from SFT data and use DeepSeek to rewrite tool-decision traces in the assistant CoT

Main logic:
- Filter single-stage samples where len(messages) == 3 from the SFT JSONL
- Rewrite only the last assistant turn's <think>...</think>, keeping <answer>...</answer> unchanged
- High-concurrency calls to DeepSeek with retry, resume, and incremental write support
- Save training data, rewrite metadata, statistics, and checkpoints separately

Input:
- --input_jsonl: Original SFT JSONL
- --output_jsonl: Rewritten single-stage-only training JSONL
- --metadata_jsonl: Rewrite metadata and raw response for each sample
- --stats_json: Summary statistics
- --checkpoint_json: Checkpoint info

Output:
- [output_jsonl]: Single-stage rewritten training data JSONL
- [metadata_jsonl]: Rewrite status, original/new think, error info
- [stats_json]: Summary statistics
- [checkpoint_json]: Completed ids and runtime state
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any

import requests


DEFAULT_INPUT = (
    "data_factory/sft-cot/output/sft_final.jsonl"
)
DEFAULT_OUTPUT_DIR = "data_factory/sft-cot/output/sft_single_stage_dpsk_rewrite"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com"

THINK_ANSWER_RE = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\s*$",
    re.DOTALL,
)

FORBIDDEN_PATTERNS = [
    r"\btool\b",
    r"\btools\b",
    r"\bzoom\b",
    r"\bzoom[- ]?in\b",
    r"\binterval\b",
    r"no need",
    r"do not need",
    r"don't need",
    r"without (?:using )?(?:a )?(?:tool|zoom)",
    r"current evidence is sufficient",
    r"evidence is sufficient",
    r"无需",
    r"不需要",
    r"不用",
    r"调用工具",
    r"使用工具",
    r"工具调用",
    r"放大",
    r"缩放",
    r"区间",
    r"证据足够",
    r"当前证据",
]
FORBIDDEN_RE = re.compile("|".join(f"(?:{p})" for p in FORBIDDEN_PATTERNS), re.IGNORECASE)


SYSTEM_PROMPT = """You rewrite supervised fine-tuning chain-of-thought text.

Return strict JSON only:
{"rewritten_think": "..."}

Rules:
1. Rewrite only the reasoning text that belongs inside <think>.
2. Preserve the final answer exactly. Do not mention the answer tag in rewritten_think.
3. Remove any explicit discussion of tool use, zooming, interval selection, sufficient evidence, or deciding not to call a tool.
4. Keep the reasoning grounded in the question, options, and audiovisual evidence.
5. Do not add facts that are not implied by the original reasoning.
6. Keep the language natural and concise. One short paragraph is enough.
7. Do not include <think>, </think>, <answer>, markdown, or extra commentary.
"""

ANSWER_ONLY_SYSTEM_PROMPT = """You are an audio-visual assistant.

Output tags only, with no text outside tags.
Use exactly this format:
<think>...</think><answer>...</answer>

Base the answer on the provided audiovisual evidence and the question."""

MCQ_ANSWER_ONLY_FORMAT = """Answer format requirement (STRICT):
- Your output MUST contain ONLY tags, with NO extra text outside tags.
- Use exactly this format:
  <think>...</think><answer>A</answer>
- The final answer MUST be inside <answer> and MUST be ONLY ONE option letter from the provided choices.

Answer with exactly one option letter from the provided choices."""

OPEN_ENDED_ANSWER_ONLY_FORMAT = """Answer format requirement (STRICT):
- Your output MUST contain ONLY tags, with NO extra text outside tags.
- Use exactly this format:
  <think>...</think><answer>short grounded answer</answer>
- Write a short natural-language answer grounded in the relevant audiovisual evidence."""


def parse_args() -> argparse.Namespace:
    output_dir = Path(DEFAULT_OUTPUT_DIR)
    parser = argparse.ArgumentParser(description="Rewrite single-stage SFT CoT with DeepSeek")
    parser.add_argument("--input_jsonl", default=DEFAULT_INPUT)
    parser.add_argument("--output_jsonl", default=str(output_dir / "single_stage_rewritten_lmms.jsonl"))
    parser.add_argument("--metadata_jsonl", default=str(output_dir / "rewrite_metadata.jsonl"))
    parser.add_argument("--stats_json", default=str(output_dir / "rewrite_stats.json"))
    parser.add_argument("--checkpoint_json", default=str(output_dir / "checkpoint.json"))
    parser.add_argument("--base_url", default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument("--timeout_s", type=float, default=90.0)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep_original_on_error", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Do not call API; apply deterministic sanitizer")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} invalid JSON: {exc}") from exc
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def first_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part)
    return ""


def set_first_text(content: Any, text: str) -> Any:
    if isinstance(content, str):
        return text
    if isinstance(content, list):
        out = deepcopy(content)
        for item in out:
            if isinstance(item, dict) and item.get("type") == "text":
                item["text"] = text
                return out
        out.append({"type": "text", "text": text})
        return out
    return [{"type": "text", "text": text}]


def normalize_single_stage_user_text(text: str, problem_type: str | None) -> str:
    text = re.sub(
        r"^\s*If current evidence is sufficient, output <answer>\.\.\.</answer>\. "
        r"Otherwise, request one zoom interval with <interval>\[start, end\]</interval>\.\s*\n\n",
        "Answer the question directly from the provided audiovisual evidence.\n\n",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"Your job in Stage 1 is to .*?(?:\n\n|$)",
        "Your job is to watch the provided video and answer the question using the relevant audiovisual evidence.\n\n",
        text,
        flags=re.DOTALL,
    )
    if "Answer format requirement (STRICT):" in text:
        prefix = text.split("Answer format requirement (STRICT):", 1)[0].rstrip()
    else:
        prefix = text.rstrip()
    format_block = (
        OPEN_ENDED_ANSWER_ONLY_FORMAT
        if problem_type == "open_ended"
        else MCQ_ANSWER_ONLY_FORMAT
    )
    return prefix + "\n\n" + format_block


def normalize_single_stage_prompts(record: dict[str, Any]) -> None:
    messages = record.get("messages") or []
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = set_first_text(
            messages[0].get("content"), ANSWER_ONLY_SYSTEM_PROMPT
        )
    if len(messages) >= 2 and messages[1].get("role") == "user":
        user_text = first_text(messages[1].get("content"))
        if user_text:
            messages[1]["content"] = set_first_text(
                messages[1].get("content"),
                normalize_single_stage_user_text(user_text, record.get("problem_type")),
            )


def extract_user_text(record: dict[str, Any]) -> str:
    messages = record.get("messages") or []
    if len(messages) < 2:
        return ""
    text = first_text(messages[1].get("content"))
    return re.sub(r"\s+", " ", text).strip()[:5000]


def parse_assistant(text: str) -> tuple[str, str] | None:
    match = THINK_ANSWER_RE.match(text)
    if not match:
        return None
    return match.group("think").strip(), match.group("answer")


def has_forbidden(text: str) -> bool:
    return bool(FORBIDDEN_RE.search(text))


def forbidden_hits(text: str) -> list[str]:
    hits = []
    for match in FORBIDDEN_RE.finditer(text):
        value = match.group(0).strip()
        if value and value.lower() not in [h.lower() for h in hits]:
            hits.append(value)
    return hits[:20]


def strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_rewrite_response(text: str) -> str:
    data = json.loads(strip_json_fence(text))
    rewritten = str(data.get("rewritten_think", "")).strip()
    rewritten = re.sub(r"^<think>|</think>$", "", rewritten).strip()
    rewritten = re.sub(r"<answer>.*?</answer>", "", rewritten, flags=re.DOTALL).strip()
    if not rewritten:
        raise ValueError("empty rewritten_think")
    return rewritten


def sentence_sanitize(text: str) -> str:
    parts = re.split(r"(?<=[.!?。！？])\s+", text.strip())
    kept = [part for part in parts if part and not has_forbidden(part)]
    if kept:
        return " ".join(kept).strip()
    cleaned = FORBIDDEN_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;，；。")
    return cleaned or "I identify the relevant visual and textual cues in the prompt, compare them with the answer choices, and select the option that best matches those cues."


def build_payload(record: dict[str, Any], original_think: str, answer: str, retry_note: str = "") -> dict[str, Any]:
    return {
        "sample_id": record.get("id"),
        "dataset_type": record.get("dataset_type"),
        "problem_type": record.get("problem_type"),
        "question_context": extract_user_text(record),
        "original_think": original_think,
        "final_answer_to_preserve": answer,
        "extra_instruction": retry_note,
    }


def call_deepseek(
    *,
    api_key: str,
    base_url: str,
    model: str,
    payload: dict[str, Any],
    timeout_s: float,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0.0,
        "max_tokens": 700,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    response = requests.post(url, headers=headers, json=body, timeout=timeout_s)
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"] or ""


def rewrite_one(record: dict[str, Any], args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    sid = str(record.get("id") or "")
    messages = record.get("messages") or []
    assistant_text = first_text(messages[-1].get("content") if messages else "")
    parsed = parse_assistant(assistant_text)
    if parsed is None:
        return {
            "id": sid,
            "status": "error",
            "error": "assistant_text_not_think_answer",
            "record": None,
        }

    original_think, answer = parsed
    raw_response = ""
    rewritten = ""
    post_sanitized = False
    error = None

    if args.mock:
        rewritten = sentence_sanitize(original_think)
        raw_response = json.dumps({"rewritten_think": rewritten}, ensure_ascii=False)
        post_sanitized = rewritten != original_think
    else:
        retry_note = ""
        last_exc: Exception | None = None
        for attempt in range(args.max_retries + 1):
            try:
                payload = build_payload(record, original_think, answer, retry_note)
                raw_response = call_deepseek(
                    api_key=api_key,
                    base_url=args.base_url,
                    model=args.model,
                    payload=payload,
                    timeout_s=args.timeout_s,
                )
                rewritten = parse_rewrite_response(raw_response)
                hits = forbidden_hits(rewritten)
                if hits and attempt < args.max_retries:
                    retry_note = (
                        "Your previous rewrite still contained forbidden tool/zoom language: "
                        + ", ".join(hits)
                        + ". Rewrite again and remove those ideas completely."
                    )
                    time.sleep(0.5 * (attempt + 1))
                    continue
                if hits:
                    sanitized = sentence_sanitize(rewritten)
                    post_sanitized = sanitized != rewritten
                    rewritten = sanitized
                break
            except Exception as exc:  # pragma: no cover
                last_exc = exc
                if attempt < args.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                error = str(last_exc)[:1000]

    if error and not args.keep_original_on_error:
        return {
            "id": sid,
            "status": "error",
            "error": error,
            "original_think": original_think,
            "raw_response": raw_response,
            "record": None,
        }

    if error:
        rewritten = original_think

    new_text = f"<think>{rewritten}</think><answer>{answer}</answer>"
    new_record = deepcopy(record)
    new_record["messages"][-1]["content"] = set_first_text(new_record["messages"][-1].get("content"), new_text)
    normalize_single_stage_prompts(new_record)

    return {
        "id": sid,
        "status": "ok" if not error else "original_on_error",
        "error": error,
        "dataset_type": record.get("dataset_type"),
        "problem_type": record.get("problem_type"),
        "stage1_mode": record.get("stage1_mode"),
        "original_forbidden_hits": forbidden_hits(original_think),
        "rewritten_forbidden_hits": forbidden_hits(rewritten),
        "post_sanitized": post_sanitized,
        "original_think": original_think,
        "rewritten_think": rewritten,
        "answer": answer,
        "raw_response": raw_response,
        "record": new_record,
    }


def load_done_ids(output_path: Path, metadata_path: Path, resume: bool) -> set[str]:
    if not resume:
        return set()
    done: set[str] = set()
    if output_path.exists():
        for row in read_jsonl(output_path):
            sid = str(row.get("id") or "")
            if sid:
                done.add(sid)
    if metadata_path.exists():
        metadata_done = set()
        for row in read_jsonl(metadata_path):
            if row.get("status") in {"ok", "original_on_error"}:
                sid = str(row.get("id") or "")
                if sid:
                    metadata_done.add(sid)
        done &= metadata_done if done else set()
    return done


def remove_stale_outputs(paths: list[Path]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def build_stats(
    source_rows: list[dict[str, Any]],
    output_rows: list[dict[str, Any]],
    metadata_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    selected = [row for row in source_rows if len(row.get("messages") or []) == 3]
    meta_counter = Counter(str(row.get("status")) for row in metadata_rows)
    output_counter = Counter(str(row.get("dataset_type")) for row in output_rows)
    original_hit_count = sum(1 for row in metadata_rows if row.get("original_forbidden_hits"))
    rewritten_hit_count = sum(1 for row in metadata_rows if row.get("rewritten_forbidden_hits"))
    return {
        "input_jsonl": args.input_jsonl,
        "output_jsonl": args.output_jsonl,
        "metadata_jsonl": args.metadata_jsonl,
        "model": args.model,
        "base_url": args.base_url,
        "total_source_rows": len(source_rows),
        "selected_single_stage_rows": len(selected),
        "output_rows": len(output_rows),
        "metadata_rows": len(metadata_rows),
        "status_counts": dict(meta_counter),
        "output_by_dataset_type": dict(output_counter),
        "original_forbidden_hit_rows": original_hit_count,
        "rewritten_forbidden_hit_rows": rewritten_hit_count,
        "concurrency": args.concurrency,
        "max_retries": args.max_retries,
        "mock": args.mock,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    metadata_path = Path(args.metadata_jsonl)
    stats_path = Path(args.stats_json)
    checkpoint_path = Path(args.checkpoint_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not args.mock and not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required in environment")

    if not args.resume:
        remove_stale_outputs([output_path, metadata_path, stats_path, checkpoint_path])

    source_rows = read_jsonl(input_path)
    selected = [row for row in source_rows if len(row.get("messages") or []) == 3]
    if args.max_samples > 0:
        selected = selected[: args.max_samples]

    done = load_done_ids(output_path, metadata_path, args.resume)
    pending = [row for row in selected if str(row.get("id") or "") not in done]

    checkpoint = {
        "input_jsonl": args.input_jsonl,
        "output_jsonl": args.output_jsonl,
        "metadata_jsonl": args.metadata_jsonl,
        "selected": len(selected),
        "done_before": len(done),
        "pending_start": len(pending),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
    }
    write_json(checkpoint_path, checkpoint)

    completed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(rewrite_one, row, args, api_key) for row in pending]
        for future in as_completed(futures):
            result = future.result()
            record = result.pop("record", None)
            append_jsonl(metadata_path, result)
            if record is not None:
                append_jsonl(output_path, record)
            completed += 1
            if completed % 100 == 0 or completed == len(pending):
                checkpoint.update(
                    {
                        "completed_this_run": completed,
                        "remaining_this_run": len(pending) - completed,
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                write_json(checkpoint_path, checkpoint)
                print(
                    f"[progress] completed={completed}/{len(pending)} "
                    f"output={sum(1 for _ in output_path.open(encoding='utf-8')) if output_path.exists() else 0}",
                    file=sys.stderr,
                )

    output_rows = read_jsonl(output_path) if output_path.exists() else []
    metadata_rows = read_jsonl(metadata_path) if metadata_path.exists() else []
    stats = build_stats(source_rows, output_rows, metadata_rows, args)
    write_json(stats_path, stats)
    checkpoint.update(
        {
            "completed_this_run": completed,
            "remaining_this_run": 0,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "finished",
            "output_rows": len(output_rows),
            "metadata_rows": len(metadata_rows),
        }
    )
    write_json(checkpoint_path, checkpoint)
    return stats


def main() -> None:
    args = parse_args()
    stats = run(args)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
