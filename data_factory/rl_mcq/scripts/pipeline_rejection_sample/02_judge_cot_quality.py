#!/usr/bin/env python3
"""
Purpose: Use the OpenAI-compatible DeepSeek API to perform CoT quality review on composition open-ended MCQ correct trajectories.

Main logic:
- Read the shard judge.jsonl and filtered.jsonl from OmniReasoner filter
- Collect only trajectories where keep=true and attempt.correct=true
- High-concurrency calls to the OpenAI-compatible API, outputting attempt-level judging and sample-level summary

Input:
- --input_roots: One or more filter output roots
- --output_dir: judge output directory
- --model: DeepSeek model name

Output:
- judge_attempts.jsonl: Quality review for each correct trajectory
- sample_summary.jsonl: Quality summary of correct trajectories per keep sample
- high_risk_samples.jsonl: Summary of low-quality samples
- report.json: Runtime statistics
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
import re
import time
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "DeepSeek-V3.2"


SYSTEM_PROMPT = """You are a strict data quality judge for multimodal RL training.

Evaluate whether a correct multiple-choice trajectory has useful reasoning quality.
The model may guess MCQ answers, so correctness alone is not enough.

Return ONLY one JSON object with this schema:
{
  "quality_score": 0.0-1.0,
  "grounding_score": 0.0-1.0,
  "reasoning_score": 0.0-1.0,
  "answer_consistency_score": 0.0-1.0,
  "tool_use_score": 0.0-1.0,
  "decision": "pass" | "borderline" | "reject",
  "issues": ["option_matching" | "generic_cot" | "unsupported_claim" | "weak_stage2_use" | "answer_jump" | "format_problem" | "none"],
  "rationale": "short explanation"
}

Scoring guidance:
- pass: concrete visual/audio/temporal evidence supports the answer, score >= 0.70.
- borderline: partially grounded but weak or generic, 0.45 <= score < 0.70.
- reject: likely guessed, option-matched, unsupported, or inconsistent, score < 0.45.
- Penalize generic reasoning that could be written without seeing the video.
- Penalize trajectories that restate options without evidence.
- For two-stage outputs, stage2 should use the zoomed evidence. If stage2 ignores the zoom, lower tool_use_score.
"""


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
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


def parse_json_object(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = JSON_RE.search(raw)
    if not match:
        raise ValueError("no json object found in judge response")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("judge response is not a json object")
    return parsed


def clamp01(value: Any, default: float = 0.0) -> float:
    try:
        val = float(value)
    except Exception:
        return default
    return max(0.0, min(1.0, val))


def normalize_judge(parsed: Dict[str, Any]) -> Dict[str, Any]:
    quality = clamp01(parsed.get("quality_score"))
    decision = str(parsed.get("decision", "")).strip().lower()
    if decision not in {"pass", "borderline", "reject"}:
        if quality >= 0.70:
            decision = "pass"
        elif quality >= 0.45:
            decision = "borderline"
        else:
            decision = "reject"
    issues = parsed.get("issues", [])
    if not isinstance(issues, list):
        issues = [str(issues)]
    issues = [str(x).strip() for x in issues if str(x).strip()]
    return {
        "quality_score": quality,
        "grounding_score": clamp01(parsed.get("grounding_score")),
        "reasoning_score": clamp01(parsed.get("reasoning_score")),
        "answer_consistency_score": clamp01(parsed.get("answer_consistency_score")),
        "tool_use_score": clamp01(parsed.get("tool_use_score")),
        "decision": decision,
        "issues": issues or ["none"],
        "rationale": str(parsed.get("rationale", "")).strip(),
    }


def _filtered_source_map(root: Path) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    for filtered_path in sorted(root.glob("shard_*/filtered.jsonl")):
        for row in read_jsonl(filtered_path):
            local_sample_id = str(row.get("sample_id", ""))
            if not local_sample_id:
                continue
            mapping[local_sample_id] = {
                "source_sample_id": row.get("source_sample_id"),
                "source_sample_index": row.get("source_sample_index"),
                "filter_source_shard": filtered_path.parent.name,
            }
    return mapping


def collect_correct_attempt_records(input_roots: List[Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for root in input_roots:
        root = Path(root)
        source_map = _filtered_source_map(root)
        root_name = root.name
        for judge_path in sorted(root.glob("shard_*/judge.jsonl")):
            shard_name = judge_path.parent.name
            for sample in read_jsonl(judge_path):
                if not sample.get("keep"):
                    continue
                sample_id = str(sample.get("sample_id", ""))
                provenance = source_map.get(sample_id, {})
                sample_key = f"{root_name}:{sample_id}"
                for attempt in sample.get("attempts", []):
                    if not attempt.get("correct"):
                        continue
                    generation_idx = int(attempt.get("generation_idx", 0))
                    trajectory = str(attempt.get("trajectory", "") or "")
                    record = {
                        "trajectory_id": f"{sample_key}:g{generation_idx}",
                        "sample_key": sample_key,
                        "sample_id": sample_id,
                        "source_sample_id": provenance.get("source_sample_id"),
                        "source_sample_index": provenance.get("source_sample_index"),
                        "source_root": root_name,
                        "source_shard": shard_name,
                        "judge_path": str(judge_path),
                        "sample_index": sample.get("sample_index"),
                        "generation_idx": generation_idx,
                        "problem": sample.get("problem"),
                        "correct_answer": sample.get("correct_answer"),
                        "pred_answer": attempt.get("pred_answer"),
                        "correct_count": sample.get("correct_count"),
                        "pass_rate": sample.get("pass_rate"),
                        "format_ok_rate": sample.get("format_ok_rate"),
                        "zoom_rate": sample.get("zoom_rate"),
                        "requested_zoom": attempt.get("requested_zoom"),
                        "has_stage2": attempt.get("has_stage2"),
                        "stage2_mode": attempt.get("stage2_mode"),
                        "interval": attempt.get("interval"),
                        "metadata": attempt.get("metadata") or {},
                        "trajectory": trajectory,
                        "stage1_output": attempt.get("stage1_output"),
                        "stage2_output": attempt.get("stage2_output"),
                    }
                    records.append(record)
    records.sort(key=lambda x: (str(x["source_root"]), int(x.get("sample_index") or 0), int(x["generation_idx"])))
    return records


def build_user_payload(record: Dict[str, Any]) -> str:
    stage1 = str(record.get("stage1_output") or "")
    stage2 = str(record.get("stage2_output") or "")
    trajectory = str(record.get("trajectory") or "")
    final_answer_match = ANSWER_RE.findall(trajectory)
    final_answer_text = final_answer_match[-1].strip() if final_answer_match else ""
    think_chunks = THINK_RE.findall(trajectory)
    return json.dumps(
        {
            "task": "Judge whether this correct MCQ trajectory is high-quality enough for RL positive advantage.",
            "problem": record.get("problem"),
            "correct_answer": record.get("correct_answer"),
            "pred_answer": record.get("pred_answer"),
            "final_answer_text": final_answer_text,
            "correct_count_in_group": record.get("correct_count"),
            "group_pass_rate": record.get("pass_rate"),
            "requested_zoom": record.get("requested_zoom"),
            "has_stage2": record.get("has_stage2"),
            "stage2_mode": record.get("stage2_mode"),
            "interval": record.get("interval"),
            "metadata": record.get("metadata"),
            "stage1_output": stage1,
            "stage2_output": stage2,
            "trajectory": trajectory,
            "think_chunk_count": len(think_chunks),
        },
        ensure_ascii=False,
    )


def mock_judge_record(record: Dict[str, Any]) -> Dict[str, Any]:
    text = str(record.get("trajectory", "")).lower()
    quality = 0.82
    issues = ["none"]
    if len(text) < 80 or "guess" in text or "option" in text:
        quality = 0.38
        issues = ["generic_cot"]
    elif not record.get("has_stage2") and record.get("requested_zoom"):
        quality = 0.50
        issues = ["format_problem"]
    return normalize_judge(
        {
            "quality_score": quality,
            "grounding_score": quality,
            "reasoning_score": quality,
            "answer_consistency_score": 0.9,
            "tool_use_score": 0.8 if record.get("has_stage2") else 0.6,
            "issues": issues,
            "rationale": "mock judge",
        }
    )


def call_judge_api(
    *,
    record: Dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
    max_retries: int,
    mock_mode: bool,
) -> Dict[str, Any]:
    if mock_mode:
        return {
            "trajectory_id": record["trajectory_id"],
            "ok": True,
            "model": model,
            "judge": mock_judge_record(record),
            "raw_response": json.dumps(mock_judge_record(record), ensure_ascii=False),
            "error": "",
        }
    if OpenAI is None:
        raise RuntimeError("openai package is required")

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s)
    last_error: Optional[Exception] = None
    last_raw_response = ""
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_payload(record)},
                ],
            )
            text = response.choices[0].message.content or ""
            last_raw_response = text
            parsed = normalize_judge(parse_json_object(text))
            return {
                "trajectory_id": record["trajectory_id"],
                "ok": True,
                "model": model,
                "judge": parsed,
                "raw_response": text,
                "error": "",
            }
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2.0 ** attempt, 8.0))
    return {
        "trajectory_id": record["trajectory_id"],
        "ok": False,
        "model": model,
        "judge": {},
        "raw_response": last_raw_response,
        "error": repr(last_error),
    }


def summarize_samples(attempt_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in attempt_results:
        grouped.setdefault(str(row["sample_key"]), []).append(row)

    summaries: List[Dict[str, Any]] = []
    for sample_key, rows in sorted(grouped.items()):
        scores = [
            float(row.get("judge", {}).get("quality_score", 0.0))
            for row in rows
            if row.get("ok")
        ]
        decisions = CounterLike(row.get("judge", {}).get("decision", "error") for row in rows)
        source = rows[0]
        min_score = min(scores) if scores else 0.0
        avg_score = mean(scores) if scores else 0.0
        reject_count = int(decisions.get("reject", 0))
        borderline_count = int(decisions.get("borderline", 0))
        pass_count = int(decisions.get("pass", 0))
        summaries.append(
            {
                "sample_key": sample_key,
                "sample_id": source.get("sample_id"),
                "source_sample_id": source.get("source_sample_id"),
                "source_sample_index": source.get("source_sample_index"),
                "source_root": source.get("source_root"),
                "sample_index": source.get("sample_index"),
                "problem": source.get("problem"),
                "correct_answer": source.get("correct_answer"),
                "correct_count": source.get("correct_count"),
                "judged_correct_attempts": len(rows),
                "success": sum(1 for row in rows if row.get("ok")),
                "avg_quality_score": avg_score,
                "min_quality_score": min_score,
                "pass_count": pass_count,
                "borderline_count": borderline_count,
                "reject_count": reject_count,
                "high_risk": bool(reject_count > 0 or avg_score < 0.55),
            }
        )
    return summaries


def CounterLike(values: Iterable[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def run_judge(
    *,
    input_roots: List[Path],
    output_dir: Path,
    model: str,
    base_url: str,
    api_key: str,
    concurrency: int,
    max_samples: int,
    mock_mode: bool,
    overwrite: bool,
    temperature: float = 0.0,
    max_tokens: int = 1536,
    timeout_s: float = 120.0,
    max_retries: int = 2,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    attempts_path = output_dir / "judge_attempts.jsonl"
    summary_path = output_dir / "sample_summary.jsonl"
    high_risk_path = output_dir / "high_risk_samples.jsonl"
    report_path = output_dir / "report.json"
    if overwrite:
        for path in [attempts_path, summary_path, high_risk_path, report_path]:
            if path.exists():
                path.unlink()
    else:
        for path in [summary_path, high_risk_path, report_path]:
            if path.exists():
                path.unlink()

    records = collect_correct_attempt_records(input_roots)
    if max_samples and max_samples > 0:
        records = records[: int(max_samples)]
    completed: List[Dict[str, Any]] = []
    completed_ok_ids = set()
    if attempts_path.exists():
        for row in read_jsonl(attempts_path):
            if row.get("ok") and row.get("trajectory_id"):
                completed.append(row)
                completed_ok_ids.add(str(row["trajectory_id"]))
    records = [
        record
        for record in records
        if str(record.get("trajectory_id")) not in completed_ok_ids
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    if not mock_mode and not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required unless --mock_mode is set")

    started_at = utc_now_iso()
    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as executor:
        future_map = {
            executor.submit(
                call_judge_api,
                record=record,
                api_key=api_key,
                base_url=base_url,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                max_retries=max_retries,
                mock_mode=mock_mode,
            ): record
            for record in records
        }
        for future in as_completed(future_map):
            record = future_map[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "trajectory_id": record["trajectory_id"],
                    "ok": False,
                    "model": model,
                    "judge": {},
                    "raw_response": "",
                    "error": repr(exc),
                }
            row = dict(record)
            row.update(result)
            row["judged_at"] = utc_now_iso()
            append_jsonl(attempts_path, row)
            completed.append(row)

    completed.sort(key=lambda x: x["trajectory_id"])
    summaries = summarize_samples(completed)
    for item in summaries:
        append_jsonl(summary_path, item)
        if item["high_risk"]:
            append_jsonl(high_risk_path, item)

    success = sum(1 for row in completed if row.get("ok"))
    decisions = CounterLike(str(row.get("judge", {}).get("decision", "error")) for row in completed)
    scores = [
        float(row.get("judge", {}).get("quality_score", 0.0))
        for row in completed
        if row.get("ok")
    ]
    report = {
        "started_at": started_at,
        "finished_at": utc_now_iso(),
        "input_roots": [str(p) for p in input_roots],
        "output_dir": str(output_dir),
        "model": model,
        "base_url": base_url,
        "attempt_total": len(completed),
        "attempt_skipped_ok": len(completed_ok_ids),
        "attempt_requested": len(records),
        "success": success,
        "failed": len(completed) - success,
        "sample_total": len(summaries),
        "high_risk_samples": sum(1 for item in summaries if item["high_risk"]),
        "decision_counts": decisions,
        "avg_quality_score": mean(scores) if scores else 0.0,
        "min_quality_score": min(scores) if scores else 0.0,
        "max_quality_score": max(scores) if scores else 0.0,
        "concurrency": int(concurrency),
        "max_samples": int(max_samples),
        "mock_mode": bool(mock_mode),
    }
    write_json(report_path, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge composition open-ended MCQ correct CoT trajectories with DeepSeek.")
    parser.add_argument(
        "--input_roots",
        nargs="+",
        type=Path,
        default=[
            Path("data_factory/rl_mcq/output/omnireasoner_filter_g8_0"),
            Path("data_factory/rl_mcq/output/omnireasoner_filter_g8_1"),
        ],
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data_factory/rl_mcq/output/composition_cot_quality"),
    )
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))
    parser.add_argument("--base_url", default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument(
        "--api_key",
        default=os.environ.get("DEEPSEEK_API_KEY", ""),
    )
    parser.add_argument("--concurrency", type=int, default=int(os.environ.get("CONCURRENCY", "64")))
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1536)
    parser.add_argument("--timeout_s", type=float, default=120.0)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--mock_mode", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_judge(
        input_roots=args.input_roots,
        output_dir=args.output_dir,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        concurrency=args.concurrency,
        max_samples=args.max_samples,
        mock_mode=args.mock_mode,
        overwrite=args.overwrite,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        max_retries=args.max_retries,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
