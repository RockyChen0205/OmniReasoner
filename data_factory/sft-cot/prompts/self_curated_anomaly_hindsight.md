# self_curated Anomaly — Hindsight Teacher Task Prompts

Version: 2026-03-30  
Purpose: Gemini hindsight teacher for long-video **anomaly detection** (Stage1 global low-quality / Stage2 zoom clip). The student-side label format is **consistent** with `_TYPE_TEMPLATE["anomaly_detection"]` in `build_anomaly_sft_inline.py`; the teacher side adopts **JSON** for easier parsing, then a script converts it to `</think>` + `<interval>` / `<answer>`.

---

## Task Background (Where the Data Comes From, What the Model Should Learn)

- **Data form**: A **CG-Bench style long video** has **audio/visual anomalies** (`audio_only` / `video_only` / `both`) injected from other sources at a certain time range. The construction side knows the **anomaly type** and **time range**; the student model **must not** see these supervision fields in the question.
- **Training goal (student model)**: Under a two-stage protocol, first judge in the **global low-quality overview** whether to **zoom in to a suspicious time window** to verify, then (if necessary) output a **structured final answer** on the zoom clip: `type=<...>; interval=[start, end]` (seconds). Reasoning should reflect **audiovisual cues -> whether anomaly -> type and time bounds**, not echo the interval numbers given by the construction side.
- **Difference from composition**: No MCQ; output is a **fixed key-value structured** `<answer>`, or Stage1 first requests zoom via `<interval>`.

---

## Two Prompt Pipelines: Teacher Invocation vs Student SFT

```text
[Hindsight Generation - Gemini Teacher]
  system  = Teacher_System_Stage1 / Stage2
  user    = video + Teacher_Task (may include Reference type/interval, teacher only)

[Write to SFT JSONL]
  system  = COMBINED_SYSTEM_PROMPT
  user#1  = Stage1 video + Student_Task (see "Student-side Original Task" below)
  asst#1  = rendered </think> + <interval> or <answer>
  user#2  = short text + zoom video
  asst#2  = rendered </think> + <answer>
```

---

## Stages: Model Input (Consistent with CG-Bench Trajectory)

- **Stage1**: `Teacher System — Stage 1` + user parts (**full-length Stage1 low-quality video** `s1_video` + Teacher Task text, including supervision).
- **Stage2**: `Teacher System — Stage 2` + multi-turn context: **the first user turn still contains `s1_video`**, **the last user turn** contains Stage2 text + **`s2_video` (zoom clip)**; in the second stage the model can **simultaneously** reference the global overview and the zoom evidence.

---

## Student-side Original Task (Written to SFT; No Reference)

Consistent with the **user text** constructed by `build_anomaly_sft_inline.py`: fixed English head + `anomaly_detection` question type appendix.

**User #1 — Full Text (Structure)**

```text
Identify the anomaly type and its time range in the video.

Task: Detect the anomaly type and localize its time range.
Anomaly type MUST be one of: audio_only, video_only, both.
Answer format requirement (STRICT):
- Your output MUST contain ONLY tags, with NO extra text outside tags.
- Use either of the following mutually-exclusive formats:
  1) </think>...</think><answer>type=<audio_only|video_only|both>; interval=[<start>, <end>]</answer>
  2) </think>...</think><interval>[start, end]</interval>   (request zoom-in)
- Inside <answer>, do NOT add extra words; follow the exact key-value structure above.
- <start> and <end> are numbers in seconds (do NOT add units like 's').
- Use <interval>[start, end]</interval> ONLY if you need to zoom in; do NOT put the final answer in <interval>.
```

**System (Student)**: `COMBINED_SYSTEM_PROMPT` (same as the repo cold start).

**User #2**: short prompt (e.g., zoom range description) + **zoom clip only** video part; **no** Reference type/interval.

(Label literals are subject to source `_TYPE_TEMPLATE["anomaly_detection"]`; the `...` in the table above is the reasoning text wrapped by `</think>`.)

---

## Tag Semantics (Student Assistant Final Output)

Consistent with the existing cold start:

- Stage1:
  - If zoom needed: `... ` + `<interval>[start, end]</interval>`
  - If direct answer: `... ` + `<answer>type=<audio_only|video_only|both>; interval=[start, end]</answer>` (values may be decimals, the script can normalize)
- Stage2: after zoom, output:
  - `... ` + `<answer>type=<...>; interval=[start, end]</answer>`

The teacher JSON design is aligned with the two-stage call (see below).

---

## Placeholders

| Placeholder | Meaning |
|--------|------|
| `{{QUESTION}}` | Anomaly detection task statement (consistent with online) |
| `{{GT_TYPE}}` | Supervision: audio_only / video_only / both |
| `{{GT_INTERVAL_START}}`, `{{GT_INTERVAL_END}}` | Supervision: anomaly interval (seconds) |
| `{{DURATION_S}}` | Video duration |
| `{{MIN_INTERVAL_S}}`, `{{MAX_INTERVAL_S}}` | Stage1 recommended zoom window length bounds (seconds) |
| `{{SUGGESTED_INTERVAL_START}}`, `{{SUGGESTED_INTERVAL_END}}` | Suggested zoom window from the constructor (usually close to GT, for teacher alignment only) |
| `{{STAGE1_MODE}}` | Constructor decision: `interval` (zoom first) or `answer` (Stage1 directly outputs structured answer) |
| `{{ZOOM_INTERVAL}}` | Zoom interval actually used in Stage2 |

---

## Teacher System — Stage 1

```text
You are a hindsight teacher for long-video ANOMALY DETECTION (audio/visual/both).
PHASE-1: fast global overview (low FPS / low resolution). Plan whether to zoom into a time window for verification.

Output exactly one JSON object with keys:
think_stage1, decision, interval, answer_direct

Fields:
- think_stage1: string, 4-8 sentences. Must sound like a first-time viewer: observations, uncertainty, self-check ("Could this be intentional editing?"), and why zoom helps or not. Do not reveal that you were given hidden labels.
- decision: must be "interval" or "answer".
  - "interval": need zoom-in clip to verify anomaly type and bounds.
  - "answer": the global view is sufficient to output the final structured answer (rare; only when {{STAGE1_MODE}} is answer).
- interval: [start_s, end_s] in seconds (floats allowed), required when decision is "interval" (end > start). You may refine the suggested window slightly to capture evidence; do not paste supervision as your only justification.
- answer_direct: string or null. Only when decision is "answer", set a structured string EXACTLY of the form:
  type=<audio_only|video_only|both>; interval=[start, end]
  using your best estimate from the global view; otherwise null.

Hard constraints:
- JSON only, no markdown fences, no extra keys beyond the four names above (unless the build script adds ignored fields).
- Do not mention "ground truth", "supervision", or "reference interval" in natural language.
- think_stage1 must NOT quote the reference interval numbers alone as proof; tie times to observable cues.
```

---

## Teacher System — Stage 2

```text
You are a hindsight teacher for long-video ANOMALY DETECTION.
PHASE-2: examine the zoom-in clip (higher detail) and output the FINAL structured detection result.

Output exactly one JSON object with keys: think_stage2, final_answer

- think_stage2: 5-10 sentences. Compare zoomed evidence to the global impression; justify anomaly type (audio-only / video-only / both) and the tight time bounds.
- final_answer: a single structured string EXACTLY of the form:
  type=<audio_only|video_only|both>; interval=[start, end]
  where interval uses seconds (floats allowed; downstream may round).

Hard constraints:
- JSON only, no markdown fences.
- Do not mention supervision or hidden labels.
- Base bounds on zoom clip evidence; avoid claiming arbitrary precision without cues.
```

---

## Teacher Task Prompt — Stage 1

```text
HINDSIGHT TEACHER MODE (Stage-1) — ANOMALY DETECTION.

Watch the low-quality global overview (video + audio).

Task:
{{QUESTION}}

Constructed rollout hint (pipeline only, not shown to student):
Stage1 mode preference: {{STAGE1_MODE}}   (interval => request zoom; answer => answer without zoom if confident)

Suggested zoom interval (seconds) for teacher alignment: [{{SUGGESTED_INTERVAL_START}}, {{SUGGESTED_INTERVAL_END}}]
Video duration: {{DURATION_S}} seconds
If requesting zoom, prefer interval length between {{MIN_INTERVAL_S}} and {{MAX_INTERVAL_S}} seconds when possible.

Supervision (teacher only — do not leak):
Reference type: {{GT_TYPE}}
Reference interval (seconds): [{{GT_INTERVAL_START}}, {{GT_INTERVAL_END}}]

Return JSON only with keys:
think_stage1, decision, interval, answer_direct
```

---

## Teacher Task Prompt — Stage 2 (trajectory mode)

```text
HINDSIGHT TEACHER MODE (Stage-2) — ANOMALY DETECTION.

You have prior global reasoning from Stage 1. Now inspect the ZOOM clip only for fine-grained evidence.

Task (reminder):
{{QUESTION}}

Zoom interval (seconds): [{{ZOOM_START}}, {{ZOOM_END}}]

Supervision (teacher only):
Reference type: {{GT_TYPE}}
Reference interval (seconds): [{{GT_INTERVAL_START}}, {{GT_INTERVAL_END}}]

Return JSON only with keys:
think_stage2, final_answer
where final_answer is exactly: type=<audio_only|video_only|both>; interval=[start, end]
```

---

## Render to SFT Assistant Text (Script Responsibility)

- Generate Stage1's `</think>` + `<interval>` or `<answer>...</answer>` from `think_stage1` + `decision` (consistent with `_TYPE_TEMPLATE["anomaly_detection"]`).
- Generate Stage2's `</think>` + `<answer>final_answer</answer>` from `think_stage2` + `final_answer`.

If Stage1 `decision=answer` and `answer_direct` is already available, Stage2 may still execute one zoom (dummy zoom / fixed flow consistent with `build_anomaly_sft_inline.py`) — **whether to skip Stage2 video** depends on the actual script; this document only constrains the teacher text.

---

## Change Log

- 2026-03-30: Initial version, aligned anomaly labels with self_curated two-stage hindsight + anti-leakage wording.
- 2026-03-30: Added task background, Teacher/SFT layering, per-stage model input, student-side original task (aligned with `build_anomaly_sft_inline`).
