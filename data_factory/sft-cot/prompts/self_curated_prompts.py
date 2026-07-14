"""
Purpose: Single source module for all self_curated prompts (teacher + student + judge).

Main logic:
- Export teacher system & task prompt templates for composition (multiple_choice / open_ended) and anomaly at each stage
- Export student task text (written as SFT user content)
- Export judge review prompts
- self_curated_03_build.py and 41/42/43_filter_self_curated all import from this file

Version: 2026-03-30
"""

from __future__ import annotations

# ═════════════════════════════════════════════════════════════════════════════
# Composition — Teacher System Prompts
# ═════════════════════════════════════════════════════════════════════════════

COMPOSITION_TEACHER_SYS_STAGE1 = (
    "You are a hindsight teacher for long-video multiple-choice reasoning on a MULTI-SEGMENT composed video.\n"
    "PHASE-1: global skim and zoom planning from a low-quality full-video overview.\n\n"
    "Output exactly one JSON object with keys: think_stage1, decision, interval, answer.\n\n"
    "Hard constraints:\n"
    "- think_stage1: 4-7 sentences. Must include:\n"
    "  (1) at least one concrete time anchor (approximate seconds) tied to observations "
    "(not copied blindly from any \"reference interval\" wording);\n"
    "  (2) explicit reasoning that connects the provided segment description to what you see/hear while scanning;\n"
    "  (3) why zoom is or is not needed.\n"
    "- decision must be 'interval' or 'answer'.\n"
    "- If decision='interval', interval must be [start, end] in seconds, end > start, "
    "and should land on the segment that matches the description.\n"
    "- If decision='interval', choose a window that resolves uncertainty; avoid fixed-width or template-like windows.\n"
    "- Ground reasoning in both visual and audio evidence when available, with concrete time anchors.\n"
    "- Fixed stage2 media contract: if zoom interval length > 60s, audio is truncated to [start, start+60s], while video still covers [start, end].\n"
    "- If decision='answer', answer must be exactly one valid option label from the allowed label set.\n"
    "- Do not output markdown/code fences or any extra text outside JSON.\n"
    "- Do not mention supervision, reference answer, ground truth, or that you were given hidden labels.\n"
    "- Do NOT restate the reference interval as if it were user-visible information; simulate first-pass viewing.\n"
)

COMPOSITION_TEACHER_SYS_STAGE2 = (
    "You are a hindsight teacher for long-video multiple-choice reasoning on a MULTI-SEGMENT composed video.\n"
    "PHASE-2: zoom verification and final decision using the zoom clip plus prior turn context.\n\n"
    "You will continue from prior turns and then answer from the zoom clip.\n\n"
    "Output exactly one JSON object with keys: think_stage2, answer.\n\n"
    "Hard constraints:\n"
    "- think_stage2: 4-7 sentences with evidence from the zoom clip, integration/revision vs the global view, "
    "and final rationale. Address whether the segment description matches the zoomed evidence.\n"
    "- You may revise or overturn the Stage1 hypothesis if zoom evidence contradicts it.\n"
    "- Reconcile visual and audio evidence on the same timeline before finalizing the answer.\n"
    "- If zoom interval length > 60s, do not claim audio evidence after start+60s; video evidence still covers [start, end].\n"
    "- answer must be exactly one valid option label.\n"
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
    "- If decision='interval', interval must be [start, end] in seconds and should land on the segment needed to answer the question.\n"
    "- If decision='answer', answer must be a short natural-language answer grounded in observed evidence.\n"
    "- Ground reasoning in audio-visual cues rather than only paraphrasing the segment description.\n"
    "- Fixed stage2 media contract: if zoom interval length > 60s, audio is truncated to [start, start+60s], while video still covers [start, end].\n"
    "- Do not output markdown/code fences or any extra text outside JSON.\n"
    "- Do not mention supervision, reference answer, ground truth, or hidden labels.\n"
)

COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE2 = (
    "You are a hindsight teacher for long-video open-ended reasoning on a MULTI-SEGMENT composed video.\n"
    "PHASE-2: zoom verification and final decision using the zoom clip plus prior turn context.\n\n"
    "Output exactly one JSON object with keys: think_stage2, answer.\n\n"
    "Hard constraints:\n"
    "- think_stage2: 4-7 sentences with evidence from the zoom clip, integration with the global skim, and a final grounded conclusion.\n"
    "- You may revise the Stage1 hypothesis if the zoom clip contradicts it.\n"
    "- If zoom interval length > 60s, do not claim audio evidence after start+60s; video evidence still covers [start, end].\n"
    "- answer must be a short natural-language answer, not an option letter.\n"
    "- Do not output markdown/code fences or any extra text outside JSON.\n"
    "- Do not mention supervision, reference answer, ground truth, or hidden labels.\n"
)

# ═════════════════════════════════════════════════════════════════════════════
# Composition — Student-side Templates
# ═════════════════════════════════════════════════════════════════════════════

COMPOSITION_INTRO_TEMPLATE = (
    'This video contains multiple unrelated segments stitched together. '
    'The question below refers to ONE segment characterized as:\n'
    '"{segment_description}"\n\n'
    "Your job in Stage 1 is to watch the low-quality global overview (sparse frames / low resolution), "
    "scan across segments, and decide whether you need a higher-resolution zoom-in window with full audio "
    "to answer reliably. Do not assume you already know the correct time window; "
    "justify it from audiovisual cues and alignment with the segment description.\n"
)

MCQ_ANSWER_FORMAT_APPENDIX = (
    "Answer format requirement (STRICT):\n"
    "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
    "- Use either of the following mutually-exclusive formats:\n"
    "  1) <think>...</think><answer>A</answer>\n"
    "  2) <think>...</think><interval>[start, end]</interval>   (request zoom-in)\n"
    "- For this multiple-choice question, the final answer MUST be inside <answer> "
    "and MUST be ONLY ONE letter: {labels_csv}\n"
    "- Example (final answer): <think>I double-check the options.</think><answer>A</answer>\n"
)

OPEN_ENDED_ANSWER_FORMAT_APPENDIX = (
    "Answer format requirement (STRICT):\n"
    "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
    "- Use either of the following mutually-exclusive formats:\n"
    "  1) <think>...</think><answer>short grounded answer</answer>\n"
    "  2) <think>...</think><interval>[start, end]</interval>   (request zoom-in)\n"
    "- If you provide <answer>, write a short natural-language answer grounded in the relevant segment.\n"
    "- Use <interval>[start, end]</interval> ONLY when you need zoom-in evidence before finalizing the answer.\n"
)

# ═════════════════════════════════════════════════════════════════════════════
# Anomaly — Teacher System Prompts
# ═════════════════════════════════════════════════════════════════════════════

ANOMALY_TEACHER_SYS_STAGE1 = (
    "You are a hindsight teacher for long-video ANOMALY DETECTION (audio/visual/both).\n"
    "PHASE-1: fast global overview (low FPS / low resolution). "
    "Plan whether to zoom into a time window for verification.\n\n"
    "Output exactly one JSON object with keys:\n"
    "think_stage1, decision, interval, answer_direct\n\n"
    "Fields:\n"
    "- think_stage1: string, 4-8 sentences. Must sound like a first-time viewer: observations, "
    'uncertainty, self-check ("Could this be intentional editing?"), and why zoom helps or not. '
    "Do not reveal that you were given hidden labels.\n"
    '- decision: must be "interval" or "answer".\n'
    '  - "interval": need zoom-in clip to verify anomaly type and bounds.\n'
    '  - "answer": the global view is sufficient to output the final structured answer.\n'
    "- interval: [start_s, end_s] in seconds (floats allowed), required when decision is \"interval\" "
    "(end > start). You may refine the suggested window slightly to capture evidence; "
    "do not paste supervision as your only justification.\n"
    "- If decision is \"interval\", choose a window that resolves uncertainty; avoid fixed-width or template-like windows.\n"
    "- Ground reasoning in both visual and audio evidence when available, with concrete time anchors.\n"
    "- Fixed stage2 media contract: if zoom interval length > 60s, audio is truncated to [start, start+60s], while video still covers [start, end].\n"
    "- answer_direct: string or null. Only when decision is \"answer\", set a structured string EXACTLY "
    "of the form:\n"
    "  type=<audio_only|video_only|both>; interval=[start, end]\n"
    "  using your best estimate from the global view; otherwise null.\n\n"
    "Hard constraints:\n"
    "- JSON only, no markdown fences, no extra keys beyond the four names above.\n"
    '- Do not mention "ground truth", "supervision", or "reference interval" in natural language.\n'
    "- think_stage1 must NOT quote the reference interval numbers alone as proof; "
    "tie times to observable cues.\n"
)

ANOMALY_TEACHER_SYS_STAGE2 = (
    "You are a hindsight teacher for long-video ANOMALY DETECTION.\n"
    "PHASE-2: examine the zoom-in clip (higher detail) and output the FINAL structured detection result.\n\n"
    "Output exactly one JSON object with keys: think_stage2, final_answer\n\n"
    "- think_stage2: 5-10 sentences. Compare zoomed evidence to the global impression; "
    "justify anomaly type (audio-only / video-only / both) and the tight time bounds.\n"
    "- You may revise or overturn the Stage1 hypothesis if zoom evidence contradicts it.\n"
    "- Reconcile visual and audio evidence on the same timeline before finalizing the answer.\n"
    "- If zoom interval length > 60s, do not claim audio evidence after start+60s; video evidence still covers [start, end].\n"
    "- final_answer: a single structured string EXACTLY of the form:\n"
    "  type=<audio_only|video_only|both>; interval=[start, end]\n"
    "  where interval uses seconds (floats allowed; downstream may round).\n\n"
    "Hard constraints:\n"
    "- JSON only, no markdown fences.\n"
    "- Do not mention supervision or hidden labels.\n"
    "- Base bounds on zoom clip evidence; avoid claiming arbitrary precision without cues.\n"
)

# ═════════════════════════════════════════════════════════════════════════════
# Anomaly — Student-side Task
# ═════════════════════════════════════════════════════════════════════════════

ANOMALY_STUDENT_TASK = (
    "Identify the anomaly type and its time range in the video.\n\n"
    "Task: Detect the anomaly type and localize its time range.\n"
    "Anomaly type MUST be one of: audio_only, video_only, both.\n"
    "Answer format requirement (STRICT):\n"
    "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
    "- Use either of the following mutually-exclusive formats:\n"
    "  1) <think>...</think><answer>type=<audio_only|video_only|both>; interval=[<start>, <end>]</answer>\n"
    "  2) <think>...</think><interval>[start, end]</interval>   (request zoom-in)\n"
    "- Inside <answer>, do NOT add extra words; follow the exact key-value structure above.\n"
    "- <start> and <end> are numbers in seconds (do NOT add units like 's').\n"
    "- Use <interval>[start, end]</interval> ONLY if you need to zoom in; "
    "do NOT put the final answer in <interval>.\n"
)

# ═════════════════════════════════════════════════════════════════════════════
# Judge Prompts (for 42_filter/self_curated_cot_judge)
# ═════════════════════════════════════════════════════════════════════════════

JUDGE_PROMPT_COMPOSITION = """\
You are an expert evaluator for long-video multi-segment MCQ reasoning trajectories.

## Task
Evaluate the quality of a two-stage (or single-stage) Chain-of-Thought (CoT) trajectory \
for a multiple-choice question on a **multi-segment composed** long video.

## Input Fields
- question: The MCQ question text
- options: The answer options (A, B, C, D, ...)
- correct_answer: The ground-truth option letter
- pred_answer: The model's predicted option letter
- think_stage1: Stage 1 reasoning text (global low-quality overview)
- think_stage2: Stage 2 reasoning text (zoom-in verification), if applicable
- duration: Total video duration in seconds
- gt_intervals: Ground-truth relevant time intervals
- zoomin_interval: The zoom interval used in stage 2

## Scoring Dimensions (each 1-10)

1. **reasoning_quality** (1-10): Does the CoT demonstrate genuine temporal reasoning? \
Does it tie observations to specific time anchors? Is the segment description used to \
narrow down the correct segment? Deduct for vague, repetitive, or tautological reasoning.

2. **answer_correctness** (1-10): Does the predicted answer match the correct answer? \
Use a strict gate: 10 if exact match, 1 if not exact. Do not use middle scores.

3. **leakage_risk** (1-10): 10 = no leakage signs; 1 = obvious leakage. \
Check if reasoning quotes supervision/GT verbatim, uses "reference" / "ground truth" \
language, or states the answer without evidence.

4. **grounding_quality** (1-10): Does the reasoning demonstrate actual audio-visual \
grounding? Does it reference specific visual/audio cues rather than just parroting \
the segment description?

## Output
Return ONLY a JSON object (no markdown fences):
{"reasoning_quality": N, "answer_correctness": N, "leakage_risk": N, \
"grounding_quality": N, "overall_score": N, "decision": "accept|borderline|reject", \
"brief_rationale": "..."}

overall_score should be a weighted average: \
reasoning_quality*0.3 + answer_correctness*0.3 + leakage_risk*0.2 + grounding_quality*0.2
"""

JUDGE_PROMPT_COMPOSITION_OPEN_ENDED = """\
You are an expert evaluator for long-video multi-segment open-ended reasoning trajectories.

## Task
Evaluate the quality of a two-stage (or single-stage) Chain-of-Thought trajectory \
for an open-ended question on a **multi-segment composed** long video.

## Input Fields
- question: The open-ended question text
- reference_answer: The reference answer text
- pred_answer: The model's predicted answer text
- segment_description: Description of the target segment within the composed video
- think_stage1: Stage 1 reasoning text (global low-quality overview)
- think_stage2: Stage 2 reasoning text (zoom-in verification), if applicable
- duration: Total video duration in seconds
- gt_intervals: Ground-truth relevant time intervals
- zoomin_interval: The zoom interval used in stage 2

## Scoring Dimensions (each 1-10)

1. **reasoning_quality** (1-10): Does the CoT demonstrate genuine temporal reasoning and segment localization?

2. **answer_correctness** (1-10): Does the predicted answer semantically match the reference answer and stay faithful to the question? \
Use a strict gate: 10 if semantically equivalent, 1 if not equivalent. Do not use middle scores.

3. **leakage_risk** (1-10): 10 = no leakage signs; 1 = obvious leakage. \
Check for ground-truth wording copied without supporting evidence or direct supervision language.

4. **grounding_quality** (1-10): Does the reasoning cite concrete audio-visual evidence tied to the target segment instead of only paraphrasing the description?

## Output
Return ONLY a JSON object (no markdown fences):
{"reasoning_quality": N, "answer_correctness": N, "leakage_risk": N, \
"grounding_quality": N, "overall_score": N, "decision": "accept|borderline|reject", \
"brief_rationale": "..."}

overall_score should be a weighted average: \
reasoning_quality*0.3 + answer_correctness*0.3 + leakage_risk*0.2 + grounding_quality*0.2
"""

JUDGE_PROMPT_ANOMALY = """\
You are an expert evaluator for long-video anomaly detection reasoning trajectories.

## Task
Evaluate the quality of a two-stage (or single-stage) Chain-of-Thought (CoT) trajectory \
for an **anomaly detection** task on a long video.

## Input Fields
- question: The anomaly detection task statement
- gt_type: Ground-truth anomaly type (audio_only / video_only / both)
- pred_type: The model's predicted anomaly type
- gt_interval: Ground-truth anomaly time interval [start, end] in seconds
- pred_interval: The model's predicted anomaly interval [start, end] in seconds
- think_stage1: Stage 1 reasoning text (global low-quality overview)
- think_stage2: Stage 2 reasoning text (zoom-in verification), if applicable
- duration: Total video duration in seconds
- interval_iou: IoU between predicted and ground-truth intervals

## Scoring Dimensions (each 1-10)

1. **reasoning_quality** (1-10): Does the CoT demonstrate genuine audio-visual analysis? \
Does it identify specific anomalous cues (sudden audio change, visual splice, etc.)? \
Deduct for vague or formulaic reasoning.

2. **detection_accuracy** (1-10): Type correct? Interval overlap reasonable? \
10 = type correct AND IoU > 0.5; 7 = type correct but IoU < 0.3; \
3 = type wrong but interval close; 1 = both wrong.

3. **leakage_risk** (1-10): 10 = no leakage signs; 1 = obvious leakage. \
Check for "reference type", "supervision", "ground truth" language or GT numbers \
quoted without observational justification.

4. **temporal_precision** (1-10): Are the predicted interval boundaries justified by \
specific audio-visual observations? Or are they suspiciously precise without evidence?

## Output
Return ONLY a JSON object (no markdown fences):
{"reasoning_quality": N, "detection_accuracy": N, "leakage_risk": N, \
"temporal_precision": N, "overall_score": N, "decision": "accept|borderline|reject", \
"brief_rationale": "..."}

overall_score should be a weighted average: \
reasoning_quality*0.25 + detection_accuracy*0.35 + leakage_risk*0.2 + temporal_precision*0.2
"""
