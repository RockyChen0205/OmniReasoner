"""
Purpose: Run protocol health LLM judge on completions where format reward has already passed.

Main logic:
- Only process trajectories whose existing format reward is non-zero, to avoid overlap with basic format rewards
- Call OpenAI-compatible DeepSeek judge to detect cases where the format is valid but the output is collapsed
- Map none/minor/major/fatal severity to reward gating decisions

Input:
- stage1_text: First-stage completion text
- stage2_text: Second-stage completion text, may be empty
- stage1_format_valid: Whether stage1 format reward has already passed
- stage2_format_valid: Whether stage2 format reward has already passed

Output:
- ProtocolHealthResult: Health status, severity, failure_modes, stage issues and reason
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


SEVERITY_RANK = {
    "none": 0,
    "minor": 1,
    "major": 2,
    "fatal": 3,
}

COLLAPSE_TYPES = {
    "none",
    "meaningless_repetition",
    "letter_spaced",
    "gibberish",
    "template_zoom_shortcut",
    "overlong_nonconvergent_think",
    "other_format_valid_collapse",
}


@dataclass
class ProtocolHealthResult:
    healthy: bool = True
    severity: str = "none"
    collapse_type: str = "none"
    failure_modes: list[str] = field(default_factory=list)
    stage1_issue: bool = False
    stage2_issue: bool = False
    reason: str = ""
    source: str = "not_judged"
    judge_called: bool = False
    skipped_by_format_reward: bool = False

    def should_zero_rewards(self) -> bool:
        return SEVERITY_RANK.get(self.severity, 0) >= SEVERITY_RANK["major"]


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _normalize_llm_result(raw: dict[str, Any]) -> ProtocolHealthResult:
    severity = str(raw.get("severity") or "none").strip().lower()
    if severity not in SEVERITY_RANK:
        severity = "fatal" if not _normalize_bool(raw.get("healthy", True)) else "none"

    collapse_type = str(raw.get("collapse_type") or "none").strip()
    if collapse_type not in COLLAPSE_TYPES:
        collapse_type = "other_format_valid_collapse" if severity != "none" else "none"

    failure_modes = raw.get("failure_modes")
    if not isinstance(failure_modes, list):
        failure_modes = [] if collapse_type == "none" else [collapse_type]
    failure_modes = [
        str(item)
        for item in failure_modes
        if str(item) in COLLAPSE_TYPES and str(item) != "none"
    ]
    if collapse_type != "none" and collapse_type not in failure_modes:
        failure_modes.append(collapse_type)

    healthy = _normalize_bool(raw.get("healthy", severity in {"none", "minor"}))
    if severity in {"major", "fatal"}:
        healthy = False

    return ProtocolHealthResult(
        healthy=healthy,
        severity=severity,
        collapse_type=collapse_type,
        failure_modes=failure_modes,
        stage1_issue=_normalize_bool(raw.get("stage1_issue", False)),
        stage2_issue=_normalize_bool(raw.get("stage2_issue", False)),
        reason=str(raw.get("reason") or ""),
        source="llm",
        judge_called=True,
    )


@dataclass
class OpenAICompatibleProtocolHealthJudge:
    api_key: str
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-v4-flash"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_s: float = 60.0
    max_retries: int = 1

    def judge(
        self,
        stage1_text: str,
        stage2_text: Optional[str] = None,
        expect_stage2: bool = False,
    ) -> ProtocolHealthResult:
        if OpenAI is None:
            raise RuntimeError("openai package is required for protocol health judge")
        if not self.api_key:
            raise RuntimeError("protocol health judge API key is required")

        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout_s)
        user_prompt = (
            f"expect_stage2: {bool(expect_stage2)}\n\n"
            f"STAGE1 FORMAT-VALID COMPLETION:\n```text\n{stage1_text}\n```\n\n"
            f"STAGE2 FORMAT-VALID COMPLETION:\n```text\n{stage2_text or ''}\n```"
        )
        system_prompt = (
            "Return compact JSON only. You judge only format-valid OmniReasoner RL "
            "outputs. A separate format reward has already checked tag closure, missing "
            "actions, extra text outside tags, repeated protocol tags, and final answer "
            "syntax. Do not judge factual correctness, answer quality, CoT depth, or "
            "interval optimality. Mark unhealthy only when the output is format-valid but "
            "still collapsed: letter-spaced text like 'T h e m u s i c', gibberish, "
            "meaningless repeated prose, overlong non-convergent thinking, or Stage1 "
            "generic zoom shortcut with no concrete video/audio content such as 'I need "
            "zoom in to inspect'. Use severity major or fatal only for these collapse "
            "cases. Otherwise return healthy true. Schema: {\"healthy\":bool,"
            "\"collapse_type\":\"none|meaningless_repetition|letter_spaced|gibberish|"
            "template_zoom_shortcut|overlong_nonconvergent_think|other_format_valid_collapse\","
            "\"failure_modes\":[string],\"stage1_issue\":bool,\"stage2_issue\":bool,"
            "\"severity\":\"none|minor|major|fatal\",\"reason\":string}."
        )

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                raw = response.choices[0].message.content
                if not raw:
                    raise ValueError("empty protocol health judge response")
                return _normalize_llm_result(json.loads(raw))
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 4.0))

        return ProtocolHealthResult(
            healthy=True,
            severity="none",
            reason=f"protocol health judge failed open: {type(last_error).__name__}",
            source="llm_error",
            judge_called=True,
        )


def build_protocol_health_judge_from_args(script_args: Any) -> OpenAICompatibleProtocolHealthJudge:
    api_key = (
        getattr(script_args, "protocol_health_judge_api_key", None)
        or os.environ.get("PROTOCOL_HEALTH_JUDGE_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or ""
    )
    base_url = (
        getattr(script_args, "protocol_health_judge_base_url", None)
        or os.environ.get("PROTOCOL_HEALTH_JUDGE_BASE_URL")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or "https://api.deepseek.com/v1"
    )
    model = (
        getattr(script_args, "protocol_health_judge_model", None)
        or os.environ.get("PROTOCOL_HEALTH_JUDGE_MODEL")
        or "deepseek-v4-flash"
    )
    timeout_s = float(getattr(script_args, "protocol_health_judge_timeout_s", 60.0))
    max_retries = int(getattr(script_args, "protocol_health_judge_max_retries", 1))
    if not api_key:
        raise RuntimeError(
            "protocol health judge requires PROTOCOL_HEALTH_JUDGE_API_KEY, "
            "DEEPSEEK_API_KEY, or --protocol_health_judge_api_key"
        )
    return OpenAICompatibleProtocolHealthJudge(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout_s=timeout_s,
        max_retries=max_retries,
    )


def assess_protocol_health(
    stage1_text: str,
    stage2_text: Optional[str] = None,
    *,
    expect_stage2: bool = False,
    stage1_format_valid: bool = True,
    stage2_format_valid: bool = True,
    llm_judge: Optional[OpenAICompatibleProtocolHealthJudge] = None,
) -> ProtocolHealthResult:
    if not stage1_format_valid or (expect_stage2 and not stage2_format_valid):
        return ProtocolHealthResult(
            source="format_reward",
            skipped_by_format_reward=True,
            reason="format reward already handles this trajectory",
        )

    if llm_judge is None:
        return ProtocolHealthResult(
            source="llm_disabled",
            reason="protocol health judge requires an LLM judge",
        )

    return llm_judge.judge(
        stage1_text=stage1_text or "",
        stage2_text=stage2_text,
        expect_stage2=expect_stage2,
    )
