#!/usr/bin/env python3
"""
Purpose: Common logic for pass@k-not-pass@1 mining on SFT CG-Bench / FineVideo samples.

Main logic:
- Convert SFT message samples into unified RL samples
- Support CG-Bench MCQ A-Z single-letter scoring and FineVideo open-ended semantic scoring
- Serially generate multiple completions for the same sample, using early-stop to filter pass@k-correct but pass@1-incorrect samples

Input:
- SFT JSONL record
- omnireasoner_infer inferencer

Output:
- unified RL sample
- judge record with attempts/trajectory/provenance
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


# Prompt-protocol constants live in the shared module so they cannot drift
# across files. See rl_mcq.scripts.prompts.protocol for the single source.
from rl_mcq.scripts.prompts.protocol import ANSWER_RE, MCQ_SUFFIX, OPEN_ENDED_SUFFIX  # noqa: E402,F401


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def get_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                chunks.append(str(item.get("text", "")))
        return "\n".join(chunks)
    return ""


def first_user_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            return get_text_content(message.get("content"))
    return ""


def strip_online_instruction(user_text: str) -> str:
    text = str(user_text or "").strip()
    markers = [
        "If current evidence is sufficient",
        "ONLINE TEACHER MODE",
    ]
    if any(text.startswith(marker) for marker in markers) and "\n\n" in text:
        return text.split("\n\n", 1)[1].strip()
    return text


def normalize_problem_type(problem_type: Any) -> str:
    text = str(problem_type or "").strip().lower().replace(" ", "_").replace("-", "_")
    if "choice" in text or text == "mcq":
        return "multiple_choice"
    if "anomaly" in text:
        return "anomaly_detection"
    return "open_ended"


def normalize_interval(interval: Any) -> Optional[List[float]]:
    if isinstance(interval, (list, tuple)) and len(interval) == 2:
        try:
            start = float(interval[0])
            end = float(interval[1])
        except Exception:
            return None
        if end > start:
            return [start, end]
    return None


def normalize_interval_list(value: Any) -> Optional[List[List[float]]]:
    if value is None:
        return None
    if not isinstance(value, list):
        return None
    out: List[List[float]] = []
    for item in value:
        interval = normalize_interval(item)
        if interval is not None:
            out.append(interval)
    return out


def sft_record_to_unified_sample(record: Dict[str, Any]) -> Dict[str, Any]:
    problem_type = normalize_problem_type(record.get("problem_type"))
    problem = strip_online_instruction(first_user_text(record.get("messages")))
    video_path = str(record.get("video_path") or record.get("path") or "").strip()
    source_id = str(record.get("id") or "").strip()
    correct_answer = record.get("correct_answer")
    zoom_interval = normalize_interval(record.get("zoomin_interval"))
    gt_intervals = normalize_interval_list(record.get("gt_intervals"))
    labels = {
        "correct_answer": correct_answer,
        "anomaly": None,
        "gt_intervals": gt_intervals,
        "tgt": None,
    }
    sample = {
        "schema_version": "v1",
        "sample_id": f"sft::{source_id}",
        "source_sft_id": source_id,
        "source_dataset_type": record.get("dataset_type"),
        "source_stage1_mode": record.get("stage1_mode"),
        "path": video_path,
        "duration": float(record.get("duration") or 0.0),
        "problem": problem,
        "problem_type": problem_type,
        "solution": f"<answer>{str(correct_answer or '').strip()}</answer>",
        "data_type": str(record.get("dataset_type") or "sft"),
        "labels": labels,
        "zoomin_intervals": [zoom_interval] if zoom_interval is not None else [],
        "correct_answer": correct_answer,
    }
    return sample


def make_infer_prompt(sample: Dict[str, Any]) -> str:
    problem_type = normalize_problem_type(sample.get("problem_type"))
    suffix = MCQ_SUFFIX if problem_type == "multiple_choice" else OPEN_ENDED_SUFFIX
    return f"{str(sample.get('problem') or '').strip()}{suffix}"


def extract_answer_text(output: str) -> str:
    matches = ANSWER_RE.findall(str(output or ""))
    return matches[-1].strip() if matches else ""


def extract_single_letter_answer(output: str) -> str:
    answer = extract_answer_text(output).strip().upper()
    return answer if re.fullmatch(r"[A-Z]", answer) else ""


def build_logged_trajectory(stage1_text: str, stage2_text: Optional[str], has_stage2: bool) -> str:
    if not has_stage2:
        return str(stage1_text or "")
    return f"{str(stage1_text or '')}\n<STAGE2>\n{str(stage2_text or '')}"


def result_to_text_and_meta(output: Any) -> Dict[str, Any]:
    if hasattr(output, "final_output"):
        final_output = str(getattr(output, "final_output", "") or "")
        stage1_output = str(getattr(output, "stage1_output", "") or "")
        raw_stage2 = getattr(output, "stage2_output", None)
        stage2_output = None if raw_stage2 is None else str(raw_stage2)
        requested_zoom = bool(getattr(output, "requested_zoom", False))
        has_stage2 = bool(requested_zoom and stage2_output is not None)
        return {
            "final_output": final_output,
            "stage1_output": stage1_output,
            "stage2_output": stage2_output,
            "trajectory": build_logged_trajectory(stage1_output or final_output, stage2_output, has_stage2),
            "requested_zoom": requested_zoom,
            "has_stage2": has_stage2,
            "interval": getattr(output, "interval", None),
            "stage2_mode": str(getattr(output, "stage2_mode", "none")),
            "metadata": dict(getattr(output, "metadata", {}) or {}),
        }
    text = str(output or "")
    return {
        "final_output": text,
        "stage1_output": text,
        "stage2_output": None,
        "trajectory": text,
        "requested_zoom": "<interval>" in text,
        "has_stage2": False,
        "interval": None,
        "stage2_mode": "unknown",
        "metadata": {},
    }


def judge_mcq_letter(output: Any, sample: Dict[str, Any]) -> Dict[str, Any]:
    meta = result_to_text_and_meta(output)
    pred = extract_single_letter_answer(meta["final_output"])
    gt = str(sample.get("correct_answer") or "").strip().upper()
    meta.update(
        {
            "pred_answer": pred,
            "correct_answer": gt,
            "correct": bool(pred and pred == gt),
            "has_answer": bool(pred),
        }
    )
    return meta


def coerce_judge_bool(value: Any) -> bool:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes"}:
            return True
        if normalized in {"0", "false", "no", ""}:
            return False
    if isinstance(value, (int, float)):
        return bool(int(value))
    return bool(value)


class MockOpenEndedJudge:
    def __init__(self, equivalence_map: Optional[Dict[str, bool]] = None) -> None:
        self.equivalence_map = {str(k).lower(): bool(v) for k, v in (equivalence_map or {}).items()}

    def is_equivalent(self, predicted_answer: str, correct_answer: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        del correct_answer, context
        key = str(predicted_answer or "").strip().lower()
        value = self.equivalence_map.get(key, key != "")
        return {
            "answer_equivalent": bool(value),
            "raw_response": json.dumps({"answer_equivalent": int(bool(value))}),
            "judge_model": "mock",
        }


@dataclass
class DeepSeekOpenEndedJudge:
    api_key: str
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-v4-flash"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_s: float = 120.0
    max_retries: int = 3

    def is_equivalent(self, predicted_answer: str, correct_answer: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if OpenAI is None:
            raise RuntimeError("openai package is required for DeepSeek open-ended judge")
        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout_s)
        payload = {
            "question": (context or {}).get("problem", ""),
            "predicted_answer": predicted_answer,
            "correct_answer": correct_answer,
        }
        system_prompt = (
            "You are judging open-ended video QA answer equivalence. "
            "Return JSON only: {\"answer_equivalent\": 0 or 1, \"reason\": \"...\"}. "
            "Accept paraphrases and minor wording differences. Reject contradictions or missing key facts."
        )
        last_error: Optional[Exception] = None
        last_raw = ""
        for attempt in range(self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                )
                last_raw = response.choices[0].message.content or ""
                parsed = json.loads(last_raw)
                value = parsed.get("answer_equivalent", 0)
                return {
                    "answer_equivalent": coerce_judge_bool(value),
                    "raw_response": last_raw,
                    "judge_model": self.model,
                }
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        return {
            "answer_equivalent": False,
            "raw_response": last_raw,
            "judge_model": self.model,
            "error": repr(last_error),
        }


def judge_open_ended_semantic(output: Any, sample: Dict[str, Any], semantic_judge: Any) -> Dict[str, Any]:
    meta = result_to_text_and_meta(output)
    pred = extract_answer_text(meta["final_output"])
    gt = str(sample.get("correct_answer") or "").strip()
    judge = semantic_judge.is_equivalent(pred, gt, context=sample)
    meta.update(
        {
            "pred_answer": pred,
            "correct_answer": gt,
            "correct": bool(judge.get("answer_equivalent")),
            "has_answer": bool(pred),
            "semantic_judge": judge,
        }
    )
    return meta


def _call_generate_result(
    inferencer: Any,
    video_path: str,
    prompt: str,
    generation_kwargs: Dict[str, Any],
    stage1_cache: Any,
    max_retries: int,
) -> Any:
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            if hasattr(inferencer, "generate_result"):
                return inferencer.generate_result(
                    video_path=video_path,
                    prompt=prompt,
                    generation_kwargs=generation_kwargs,
                    stage1_cache=stage1_cache,
                )
            return inferencer.generate(
                video_path=video_path,
                prompt=prompt,
                generation_kwargs=generation_kwargs,
            )
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2.0 ** attempt, 8.0))
    raise RuntimeError(f"inference failed after {max_retries + 1} attempts") from last_error


def filter_sample_passk_not_pass1(
    *,
    sample: Dict[str, Any],
    inferencer: Any,
    correctness_fn: Callable[[Any, Dict[str, Any]], Dict[str, Any]],
    num_generations: int,
    generation_kwargs: Dict[str, Any],
    early_stop: bool = True,
    max_retries: int = 2,
) -> Dict[str, Any]:
    prompt = make_infer_prompt(sample)
    stage1_cache = (
        inferencer.prepare_stage1_media(sample["path"], prompt)
        if hasattr(inferencer, "prepare_stage1_media")
        else None
    )
    attempts: List[Dict[str, Any]] = []
    early_stop_reason = "completed"
    for generation_idx in range(int(num_generations)):
        output = _call_generate_result(
            inferencer=inferencer,
            video_path=sample["path"],
            prompt=prompt,
            generation_kwargs=generation_kwargs,
            stage1_cache=stage1_cache,
            max_retries=max_retries,
        )
        judged = correctness_fn(output, sample)
        judged["generation_idx"] = generation_idx
        attempts.append(judged)
        if early_stop:
            if generation_idx == 0 and judged["correct"]:
                early_stop_reason = "gen0_correct"
                break
            if generation_idx > 0 and judged["correct"]:
                early_stop_reason = "later_correct"
                break

    if not attempts:
        first_correct = False
        any_correct = False
    else:
        first_correct = bool(attempts[0]["correct"])
        any_correct = any(bool(item["correct"]) for item in attempts)
    if early_stop_reason == "completed" and not any_correct:
        early_stop_reason = "all_wrong"
    keep = bool((not first_correct) and any_correct)
    correct_count = sum(1 for item in attempts if item["correct"])
    format_ok_count = sum(1 for item in attempts if item["has_answer"])
    zoom_count = sum(1 for item in attempts if item["requested_zoom"])
    return {
        "sample_id": sample.get("sample_id"),
        "source_sft_id": sample.get("source_sft_id"),
        "source_dataset_type": sample.get("source_dataset_type"),
        "path": sample.get("path"),
        "problem": sample.get("problem"),
        "infer_prompt": prompt,
        "problem_type": sample.get("problem_type"),
        "correct_answer": sample.get("correct_answer"),
        "num_generations": int(num_generations),
        "actual_generations": len(attempts),
        "first_correct": first_correct,
        "has_later_correct": bool((not first_correct) and any_correct),
        "correct_count": int(correct_count),
        "format_ok_rate": float(format_ok_count / max(len(attempts), 1)),
        "zoom_rate": float(zoom_count / max(len(attempts), 1)),
        "early_stop": bool(early_stop),
        "early_stop_reason": early_stop_reason,
        "keep": keep,
        "attempts": attempts,
    }


def load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"next_source_index": 0}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def reset_outputs(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def iter_sft_source_records(input_path: Path, dataset_type: str, num_shards: int = 1, shard_index: int = 0) -> Iterable[tuple[int, int, Dict[str, Any]]]:
    seen = 0
    for raw_idx, record in enumerate(read_jsonl(input_path)):
        if record.get("dataset_type") != dataset_type:
            continue
        source_idx = seen
        seen += 1
        if source_idx % int(num_shards) != int(shard_index):
            continue
        yield raw_idx, source_idx, record


def filter_sft_source(
    *,
    input_path: Path,
    output_dir: Path,
    dataset_type: str,
    inferencer: Any,
    correctness_fn: Callable[[Any, Dict[str, Any]], Dict[str, Any]],
    num_generations: int,
    generation_kwargs: Dict[str, Any],
    num_shards: int = 1,
    shard_index: int = 0,
    early_stop: bool = True,
    max_retries: int = 2,
    overwrite: bool = False,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    filtered_path = output_dir / "filtered.jsonl"
    judge_path = output_dir / "judge.jsonl"
    report_path = output_dir / "report.json"
    checkpoint_path = output_dir / "checkpoint.json"
    if overwrite:
        reset_outputs([filtered_path, judge_path, report_path, checkpoint_path])

    checkpoint = load_checkpoint(checkpoint_path)
    start_source_index = int(checkpoint.get("next_source_index", 0))
    report = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "dataset_type": dataset_type,
        "num_generations": int(num_generations),
        "num_shards": int(num_shards),
        "shard_index": int(shard_index),
        "early_stop": bool(early_stop),
        "start_source_index": start_source_index,
        "total": int(checkpoint.get("total", 0)),
        "kept": int(checkpoint.get("kept", 0)),
        "rejected": int(checkpoint.get("rejected", 0)),
        "errors": int(checkpoint.get("errors", 0)),
        "actual_generations": int(checkpoint.get("actual_generations", 0)),
    }

    for raw_idx, source_idx, record in iter_sft_source_records(
        input_path=input_path,
        dataset_type=dataset_type,
        num_shards=num_shards,
        shard_index=shard_index,
    ):
        if source_idx < start_source_index:
            continue
        try:
            sample = sft_record_to_unified_sample(record)
            sample["source_raw_index"] = raw_idx
            sample["source_dataset_index"] = source_idx
            judge = filter_sample_passk_not_pass1(
                sample=sample,
                inferencer=inferencer,
                correctness_fn=correctness_fn,
                num_generations=num_generations,
                generation_kwargs=generation_kwargs,
                early_stop=early_stop,
                max_retries=max_retries,
            )
            judge["source_raw_index"] = raw_idx
            judge["source_dataset_index"] = source_idx
            append_jsonl(judge_path, judge)
            report["actual_generations"] += int(judge.get("actual_generations", 0))
            if judge["keep"]:
                output_sample = dict(sample)
                output_sample["filter_num_generations"] = int(num_generations)
                output_sample["filter_actual_generations"] = int(judge["actual_generations"])
                output_sample["filter_first_correct"] = bool(judge["first_correct"])
                output_sample["filter_correct_count"] = int(judge["correct_count"])
                output_sample["filter_early_stop_reason"] = str(judge["early_stop_reason"])
                output_sample["filter_judge_path"] = str(judge_path)
                append_jsonl(filtered_path, output_sample)
                report["kept"] += 1
            else:
                report["rejected"] += 1
        except Exception as exc:
            append_jsonl(
                judge_path,
                {
                    "source_raw_index": raw_idx,
                    "source_dataset_index": source_idx,
                    "source_sft_id": record.get("id"),
                    "error": repr(exc),
                    "keep": False,
                },
            )
            report["errors"] += 1

        report["total"] += 1
        checkpoint_payload = dict(report)
        checkpoint_payload["next_source_index"] = source_idx + 1
        write_json(checkpoint_path, checkpoint_payload)
        write_json(report_path, report)

    return report
