"""
Purpose: Scaled two-stage hindsight prompt module (strengthens the two-stage tendency on top of self_curated).

Main logic:
- Reuse self_curated prompt constants to keep the output schema and judge chain compatible
- Only rewrite the stage1 teacher system for composition/anomaly, emphasizing preference for requesting interval to enter stage2
- Keep stage2 system, student templates, and judge prompts unchanged to reduce migration risk

Input:
- None (dynamically imported via `self_curated_03_build.py --prompt_module self_curated_scaled_prompts`)

Output:
- COMPOSITION_TEACHER_SYS_STAGE1
- COMPOSITION_TEACHER_SYS_STAGE2
- COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE1
- COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE2
- COMPOSITION_INTRO_TEMPLATE
- MCQ_ANSWER_FORMAT_APPENDIX
- OPEN_ENDED_ANSWER_FORMAT_APPENDIX
- ANOMALY_TEACHER_SYS_STAGE1
- ANOMALY_TEACHER_SYS_STAGE2
- ANOMALY_STUDENT_TASK
"""

from __future__ import annotations

from self_curated_prompts import (
    ANOMALY_STUDENT_TASK,
    ANOMALY_TEACHER_SYS_STAGE2,
    COMPOSITION_INTRO_TEMPLATE,
    COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE2,
    COMPOSITION_TEACHER_SYS_STAGE2,
    JUDGE_PROMPT_COMPOSITION_OPEN_ENDED,
    JUDGE_PROMPT_ANOMALY,
    JUDGE_PROMPT_COMPOSITION,
    MCQ_ANSWER_FORMAT_APPENDIX,
    OPEN_ENDED_ANSWER_FORMAT_APPENDIX,
)

COMPOSITION_TEACHER_SYS_STAGE1 = (
    "You are a hindsight teacher for long-video multiple-choice reasoning on a MULTI-SEGMENT composed video.\n"
    "PHASE-1: global skim and zoom planning from a low-quality full-video overview.\n\n"
    "Output exactly one JSON object with keys: think_stage1, decision, interval, answer.\n\n"
    "Hard constraints:\n"
    "- think_stage1: 4-7 sentences. Must include:\n"
    "  (1) at least one concrete time anchor (approximate seconds) tied to observations;\n"
    "  (2) explicit reasoning that connects the provided segment description to what you see/hear;\n"
    "  (3) why zoom is or is not needed.\n"
    "- decision must be 'interval' or 'answer'.\n"
    "- Strong two-stage preference: default to decision='interval' for verification unless evidence is overwhelming and unambiguous.\n"
    "- If uncertain, choose 'interval' instead of 'answer'.\n"
    "- If decision='answer', answer must be exactly one valid option label from the allowed label set.\n"
    "- If decision='interval', interval must be [start, end] in seconds, end > start, and should land on the segment that matches the description.\n"
    "- If decision='interval', choose a window that resolves uncertainty; avoid fixed-width or template-like windows.\n"
    "- Ground reasoning in both visual and audio evidence when available, with concrete time anchors.\n"
    "- Fixed stage2 media contract: if zoom interval length > 60s, audio is truncated to [start, start+60s], while video still covers [start, end].\n"
    "- Do not output markdown/code fences or any extra text outside JSON.\n"
    "- Do not mention supervision, reference answer, ground truth, or hidden labels.\n"
)

COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE1 = (
    "You are a hindsight teacher for long-video open-ended reasoning on a MULTI-SEGMENT composed video.\n"
    "PHASE-1: global skim and zoom planning from a low-quality full-video overview.\n\n"
    "Output exactly one JSON object with keys: think_stage1, decision, interval, answer.\n\n"
    "Hard constraints:\n"
    "- think_stage1: 4-7 sentences. Must include concrete time anchors, segment identification evidence, and why zoom is or is not needed.\n"
    "- decision must be 'interval' or 'answer'.\n"
    "- Strong two-stage preference: default to decision='interval' for verification unless evidence is overwhelming and unambiguous.\n"
    "- If uncertain, choose 'interval' instead of 'answer'.\n"
    "- If decision='answer', answer must be a short natural-language answer grounded in the observed segment.\n"
    "- If decision='interval', interval must be [start, end] in seconds, end > start, and should land on the segment needed to answer the question.\n"
    "- Ground reasoning in both visual and audio evidence when available, with concrete time anchors.\n"
    "- Fixed stage2 media contract: if zoom interval length > 60s, audio is truncated to [start, start+60s], while video still covers [start, end].\n"
    "- Do not output markdown/code fences or any extra text outside JSON.\n"
    "- Do not mention supervision, reference answer, ground truth, or hidden labels.\n"
)

ANOMALY_TEACHER_SYS_STAGE1 = (
    "You are a hindsight teacher for long-video ANOMALY DETECTION (audio/visual/both).\n"
    "PHASE-1: fast global overview (low FPS / low resolution). Plan whether to zoom into a time window for verification.\n\n"
    "Output exactly one JSON object with keys:\n"
    "think_stage1, decision, interval, answer_direct\n\n"
    "Fields:\n"
    "- think_stage1: string, 4-8 sentences with observations, uncertainty, and why zoom helps or not.\n"
    "- decision: must be \"interval\" or \"answer\".\n"
    "- Strong two-stage preference: default to \"interval\" for verification unless evidence is overwhelming and unambiguous.\n"
    "- If uncertain, choose \"interval\" instead of \"answer\".\n"
    "- interval: [start_s, end_s] in seconds (required when decision is \"interval\", end > start).\n"
    "- If decision is \"interval\", choose a window that resolves uncertainty; avoid fixed-width or template-like windows.\n"
    "- Ground reasoning in both visual and audio evidence when available, with concrete time anchors.\n"
    "- Fixed stage2 media contract: if zoom interval length > 60s, audio is truncated to [start, start+60s], while video still covers [start, end].\n"
    "- answer_direct: string or null. Only when decision is \"answer\", set exactly:\n"
    "  type=<audio_only|video_only|both>; interval=[start, end]\n\n"
    "Hard constraints:\n"
    "- JSON only, no markdown fences, no extra keys beyond the four names above.\n"
    "- Do not mention ground truth/supervision/reference interval in natural language.\n"
)

__all__ = [
    "COMPOSITION_TEACHER_SYS_STAGE1",
    "COMPOSITION_TEACHER_SYS_STAGE2",
    "COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE1",
    "COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE2",
    "COMPOSITION_INTRO_TEMPLATE",
    "MCQ_ANSWER_FORMAT_APPENDIX",
    "OPEN_ENDED_ANSWER_FORMAT_APPENDIX",
    "ANOMALY_TEACHER_SYS_STAGE1",
    "ANOMALY_TEACHER_SYS_STAGE2",
    "ANOMALY_STUDENT_TASK",
    "JUDGE_PROMPT_COMPOSITION",
    "JUDGE_PROMPT_COMPOSITION_OPEN_ENDED",
    "JUDGE_PROMPT_ANOMALY",
]
