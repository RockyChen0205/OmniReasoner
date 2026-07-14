#!/usr/bin/env python3
"""
Purpose: Perform offline evidence quality judging on MCQ tool-advantage candidate samples.

Main logic:
- Select tool_necessary/tool_helpful candidates from the tool-advantage judge.jsonl
- Extract the correct forced-tool trajectory and ask DeepSeek whether it truly uses zoom evidence
- Incrementally write evidence_judged.jsonl and output evidence_summary.json

Input:
- --input_path: tool-advantage judge.jsonl
- --output_dir: evidence judge output directory

Output:
- evidence_judged.jsonl: Evidence judge results per candidate sample
- evidence_summary.json: evidence_quality threshold statistics
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


TOOL_NEEDED_CLASSES = {"tool_necessary", "tool_helpful"}


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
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


def select_evidence_candidates(rows: Iterable[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    for row in rows:
        label = row.get("tool_advantage_class") or row.get("classification")
        if label in TOOL_NEEDED_CLASSES:
            yield row


def _attempts(row: Dict[str, Any], mode_key: str) -> List[Dict[str, Any]]:
    value = row.get(mode_key) or {}
    attempts = value.get("attempts") if isinstance(value, dict) else None
    return list(attempts or [])


def choose_tool_trajectory(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    forced_attempts = _attempts(row, "forced_tool")
    preferred = [
        item
        for item in forced_attempts
        if item.get("correct") and item.get("tool_valid")
    ]
    if preferred:
        return preferred[0]
    fallback = [item for item in forced_attempts if item.get("tool_valid")]
    if fallback:
        return fallback[0]
    return forced_attempts[0] if forced_attempts else None


def build_judge_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    trajectory = choose_tool_trajectory(row)
    return {
        "sample_id": row.get("sample_id"),
        "classification": row.get("classification") or row.get("tool_advantage_class"),
        "problem": row.get("problem"),
        "correct_answer": row.get("correct_answer"),
        "metrics": row.get("metrics") or row.get("tool_advantage_metrics"),
        "trajectory": None if trajectory is None else trajectory.get("trajectory"),
        "pred_answer": None if trajectory is None else trajectory.get("pred_answer"),
        "trajectory_correct": None if trajectory is None else trajectory.get("correct"),
        "tool_valid": None if trajectory is None else trajectory.get("tool_valid"),
    }


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


class MockEvidenceJudge:
    def judge(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        has_traj = bool(payload.get("trajectory"))
        return {
            "evidence_quality": 0.75 if has_traj else 0.0,
            "guessing_risk": 0.25 if has_traj else 1.0,
            "uses_zoom_evidence": bool(has_traj),
            "reason": "mock",
            "judge_model": "mock",
        }


class DeepSeekEvidenceJudge:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 768,
        timeout_s: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        if OpenAI is None:
            raise RuntimeError("openai package is required for DeepSeek evidence judge")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s)
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_retries = int(max_retries)

    def judge(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        system_prompt = (
            "You judge whether a two-stage video QA trajectory genuinely uses the zoom-in evidence. "
            "Return JSON only with keys: evidence_quality, guessing_risk, uses_zoom_evidence, reason. "
            "evidence_quality and guessing_risk must be numbers from 0 to 1."
        )
        last_raw = ""
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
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
                return {
                    "evidence_quality": _coerce_float(parsed.get("evidence_quality"), 0.0),
                    "guessing_risk": _coerce_float(parsed.get("guessing_risk"), 1.0),
                    "uses_zoom_evidence": bool(parsed.get("uses_zoom_evidence")),
                    "reason": str(parsed.get("reason") or ""),
                    "raw_response": last_raw,
                    "judge_model": self.model,
                }
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        return {
            "evidence_quality": 0.0,
            "guessing_risk": 1.0,
            "uses_zoom_evidence": False,
            "reason": "judge_error",
            "raw_response": last_raw,
            "judge_model": self.model,
            "error": repr(last_error),
        }


def summarize_judged_records(
    rows: Iterable[Dict[str, Any]],
    evidence_threshold: float = 0.5,
) -> Dict[str, Any]:
    total = 0
    accepted = 0
    rejected = 0
    errors = 0
    qualities: List[float] = []
    for row in rows:
        total += 1
        if row.get("error"):
            errors += 1
            continue
        judge = row.get("evidence_judge") or {}
        quality = _coerce_float(judge.get("evidence_quality"), 0.0)
        qualities.append(quality)
        if quality >= float(evidence_threshold):
            accepted += 1
        else:
            rejected += 1
    mean_quality = sum(qualities) / len(qualities) if qualities else 0.0
    return {
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "errors": errors,
        "evidence_threshold": float(evidence_threshold),
        "evidence_quality_mean": mean_quality,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Judge MCQ tool-advantage candidates with DeepSeek evidence quality."
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--base_url", default="https://api.deepseek.com/v1")
    parser.add_argument("--max_tokens", type=int, default=768)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--evidence_threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock_judge", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def build_judge(args: argparse.Namespace) -> Any:
    if args.mock_judge:
        return MockEvidenceJudge()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("Please set DEEPSEEK_API_KEY, or pass --mock_judge.")
    return DeepSeekEvidenceJudge(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    judged_path = args.output_dir / "evidence_judged.jsonl"
    summary_path = args.output_dir / "evidence_summary.json"
    if args.overwrite and judged_path.exists():
        judged_path.unlink()
    judge = build_judge(args)

    written: List[Dict[str, Any]] = []
    for idx, row in enumerate(select_evidence_candidates(read_jsonl(args.input_path))):
        if args.limit is not None and idx >= int(args.limit):
            break
        payload = build_judge_payload(row)
        out = {
            "sample_id": row.get("sample_id"),
            "classification": payload.get("classification"),
            "payload": payload,
            "evidence_judge": judge.judge(payload),
        }
        append_jsonl(judged_path, out)
        written.append(out)

    summary = summarize_judged_records(written, evidence_threshold=args.evidence_threshold)
    summary["input_path"] = str(args.input_path)
    summary["output_path"] = str(judged_path)
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
