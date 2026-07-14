"""
Purpose: Provide LLM judge accuracy reward for open-ended RL samples.

Main logic:
- Call OpenAI-compatible chat completion to judge the consistency tier between predicted answer and ground truth
- Compress judge F/P/I results into GRPO accuracy reward scalars of 1/0.5/0
- Support legacy answer_equivalent bool judge results
- Support constructing judge client from training parameters and environment variables

Input:
- predicted_answer: Model <answer> content
- correct_answer: Dataset ground truth answer
- problem: Original question text
- judge: Judge object with is_equivalent method

Output:
- accuracy reward: F=1.0, P=0.5, I=0.0
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


def coerce_judge_bool(value: Any) -> bool:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y"}:
            return True
        if normalized in {"0", "false", "no", "n", ""}:
            return False
    if isinstance(value, (int, float)):
        return bool(int(value))
    return bool(value)


VERDICT_REWARDS = {
    "F": 1.0,
    "P": 0.5,
    "I": 0.0,
}


def normalize_judge_verdict(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = value.strip().upper()
    aliases = {
        "F": "F",
        "FULL": "F",
        "FULLY_CONSISTENT": "F",
        "FULLY CONSISTENT": "F",
        "P": "P",
        "PARTIAL": "P",
        "PARTIALLY_CONSISTENT": "P",
        "PARTIALLY CONSISTENT": "P",
        "I": "I",
        "INCONSISTENT": "I",
    }
    return aliases.get(normalized)


def compute_judge_result_reward(result: dict[str, Any]) -> float:
    verdict = normalize_judge_verdict(result.get("verdict"))
    if verdict is not None:
        return VERDICT_REWARDS[verdict]
    return 1.0 if coerce_judge_bool(result.get("answer_equivalent", False)) else 0.0


@dataclass
class OpenAICompatibleOpenEndedJudge:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_s: float = 120.0
    max_retries: int = 2

    def is_equivalent(
        self,
        predicted_answer: str,
        correct_answer: str,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if OpenAI is None:
            raise RuntimeError("openai package is required for open-ended LLM judge")
        if not self.api_key:
            raise RuntimeError("open-ended LLM judge API key is required")

        client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout_s,
        )
        payload = {
            "question": (context or {}).get("problem", ""),
            "predicted_answer": predicted_answer,
            "correct_answer": correct_answer,
        }
        system_prompt = (
            "You are judging open-ended video QA answer consistency. "
            "Return JSON only: {\"verdict\": \"F\" or \"P\" or \"I\", \"reason\": \"...\"}. "
            "Use F when the prediction is fully consistent with the correct answer. "
            "Use P when the prediction captures some key facts but misses details, "
            "is underspecified, or is only partially consistent. "
            "Use I when the prediction contradicts, omits the main answer, "
            "or is unrelated to the correct answer."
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
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                )
                last_raw = response.choices[0].message.content or ""
                parsed = json.loads(last_raw)
                verdict = normalize_judge_verdict(parsed.get("verdict"))
                if verdict is None:
                    verdict = (
                        "F"
                        if coerce_judge_bool(parsed.get("answer_equivalent", False))
                        else "I"
                    )
                return {
                    "verdict": verdict,
                    "answer_equivalent": verdict == "F",
                    "judge_model": self.model,
                    "raw_response": last_raw,
                }
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 8.0))

        return {
            "verdict": "I",
            "answer_equivalent": False,
            "judge_model": self.model,
            "raw_response": last_raw,
            "error": repr(last_error),
        }


def build_open_ended_judge_from_args(script_args: Any) -> OpenAICompatibleOpenEndedJudge:
    api_key = (
        getattr(script_args, "open_ended_judge_api_key", None)
        or os.environ.get("OPEN_ENDED_JUDGE_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("COMPASS_API_KEY")
        or ""
    )
    base_url = (
        getattr(script_args, "open_ended_judge_base_url", None)
        or os.environ.get("OPEN_ENDED_JUDGE_BASE_URL")
        or os.environ.get("JUDGE_BASE_URL")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or "https://api.deepseek.com/v1"
    )
    model = (
        getattr(script_args, "open_ended_judge_model", None)
        or os.environ.get("OPEN_ENDED_JUDGE_MODEL")
        or os.environ.get("JUDGE_MODEL")
        or "deepseek-v4-flash"
    )
    max_retries = int(getattr(script_args, "open_ended_judge_max_retries", 2))
    timeout_s = float(getattr(script_args, "open_ended_judge_timeout_s", 120.0))
    if not api_key:
        raise RuntimeError(
            "open-ended LLM judge requires OPEN_ENDED_JUDGE_API_KEY, "
            "DEEPSEEK_API_KEY, COMPASS_API_KEY, or --open_ended_judge_api_key"
        )
    return OpenAICompatibleOpenEndedJudge(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout_s=timeout_s,
        max_retries=max_retries,
    )


def compute_open_ended_accuracy_reward(
    predicted_answer: str,
    correct_answer: str,
    problem: str,
    judge: Any,
) -> float:
    pred = str(predicted_answer or "").strip()
    gt = str(correct_answer or "").strip()
    if not pred or not gt:
        return 0.0
    try:
        result = judge.is_equivalent(
            pred,
            gt,
            context={"problem": str(problem or "")},
        )
    except Exception:
        return 0.0
    return compute_judge_result_reward(result)
