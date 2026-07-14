# SFT-CoT Step Protocol (v1)

## 1. Design Goals
- Each step independently runnable, traceable, and replayable.
- Steps connect only through file protocols, not in-memory state coupling.
- Intermediate results do not embed original large JSON; use lightweight provenance fields to trace back source data.

## 2. Overall Data Flow

```text
video-level metadata.json
   -> step0_flatten.py
qa_flattened.jsonl + rejects_step0.jsonl
   -> scripts/04_filter/04_filter_step1_hard.py
pool_hard_filtered.jsonl + rejects_step1.jsonl
   -> step2_quality_score.py
pool_quality.jsonl + rejects_step2.jsonl
   -> step3_verifiable_judge.py
pool_verifiable.jsonl + rejects_step3.jsonl + llm_judge_cache.jsonl
   -> step4_finalize_dataset.py
final_sft_dataset.jsonl + finalization_report.json + rejects_step4_dedupe.jsonl
```

### 2.1 Directory Convention (Mandatory)

Each run uses a separate run directory, organized by step folders:

```text
output/run_xxx/
  step0/
  step1/
  step2/
  step3/
  step4/
```

Rule: the main file consumed by downstream steps must use the protocol standard filename (no extra suffix); auxiliary/analysis/backup files may add a suffix and stay in the corresponding step directory.

## 3. Common Record Structure (For Step0~Step3 Main Output)

```json
{
  "protocol_version": "sft-cot-v1",
  "sample_id": "finevideo:abc123::q2",
  "source": {
    "dataset": "finevideo",
    "video_id": "abc123",
    "sample_index": 123,
    "qa_index": 2,
    "metadata_file": "metadata.json"
  },
  "qa": {
    "question": "...",
    "answer": "..."
  },
  "meta": {
    "duration_seconds": 283.0,
    "content_parent_category": "Education",
    "content_fine_category": "Physics",
    "scene_count": 4,
    "asr_segment_count": 42,
    "avcorr_mean": 0.88
  },
  "scores": {
    "q_quality": null,
    "a_verifiable_rule": null,
    "a_verifiable_llm": null,
    "a_verifiable": null
  },
  "judge": {
    "judge_version": null,
    "judge_confidence": null,
    "evidence_spans": []
  },
  "trace": {
    "step_name": "step0_flatten",
    "created_at": "2026-03-20T01:23:45Z",
    "upstream_file": "metadata.json"
  },
  "provenance": {
    "source_sample_index": 123,
    "source_qa_index": 2,
    "source_video_id": "abc123"
  }
}
```

## 4. I/O Protocol for Each Step

## 4.1 Step0 (`step0_flatten.py`)
- Input:
  - video-level metadata JSON (list[video])
- Output:
  - `step0/qa_flattened.jsonl` (common record structure, `scores` all empty)
- Reject:
  - `step0/rejects_step0.jsonl` (only structurally corrupted samples or samples missing key fields)

## 4.2 Step1 (`scripts/04_filter/04_filter_step1_hard.py`)
- Input:
  - `step0/qa_flattened.jsonl`
- Output:
  - `step1/pool_hard_filtered.jsonl`
- Reject:
  - `step1/rejects_step1.jsonl`, `reject_reason` must be one of the following enum:
  - `missing_required_field`
  - `duration_out_of_range`
  - `invalid_avcorr_range`
  - `low_avcorr`
  - `duplicate_question_normalized`
  - `template_cap_exceeded`
- Step1 default duration convention: `1min~30min` (`60 <= duration_seconds <= 1800`).

## 4.3 Step2 (`step2_quality_score.py`)
- Input:
  - `step1/pool_hard_filtered.jsonl`
- Output:
  - `step2/pool_quality.jsonl` (populates `scores.q_quality`)
- Reject:
  - `step2/rejects_step2.jsonl`, `reject_reason=low_q_quality`

## 4.4 Step3 (`step3_verifiable_judge.py`)
- Input:
  - `step2/pool_quality.jsonl`
  - `prompts/step3_verifiable_judge_prompt.md`
- Output:
  - `step3/pool_verifiable.jsonl` (populates `scores.a_verifiable_*` and `judge.*`)
- Reject:
  - `step3/rejects_step3.jsonl`, `reject_reason=low_a_verifiable`
- Cache:
  - `step3/llm_judge_cache.jsonl` (key: `sample_id + prompt_hash + model`)

## 4.5 Step4 (`step4_finalize_dataset.py`)
- Input:
  - `step3/pool_verifiable.jsonl`
  - old recipe deduplication index (from `video_construction/anomaly` / `video_construction/composition` / `data_factory/video_construction`)
- Output:
  - `step4/final_sft_dataset.jsonl` (training consumption format)
  - `step4/finalization_report.json` (field pruning statistics)
  - `step4/rejects_step4_dedupe.jsonl` (cross-recipe dedup hit details)
- Default behavior:
  - Retain the `source_sample_index/source_qa_index/source_video_id` triple.
  - Perform cross-recipe deduplication, key priority is:
  - 1) `source_video_id + source_qa_index`
  - 2) `source_video_id + normalize_question(question)`

## 5. Checkpoint Protocol

Each step has its own `stepX/checkpoint.stepX.json`:

```json
{
  "step_name": "step2_quality_score",
  "protocol_version": "sft-cot-v1",
  "last_offset": 12345,
  "processed_ids": 12345,
  "pass_count": 8342,
  "reject_count": 4003,
  "last_update_ts": "2026-03-20T01:40:00Z"
}
```

## 6. Immutable Constraints
- `protocol_version` is mandatory.
- `sample_id` does not change across the pipeline.
- `source.sample_index + source.qa_index + source.video_id` does not change across the pipeline.
- `reject_reason` only allows enum values; free text is forbidden.

## 7. SFT Training-Side Protocol (prompt-protocol-v2)

This section defines the protocol applied to trajectories **after** CoT construction,
i.e. when samples are merged from multiple sources and exported for lmms-engine SFT.
It governs the assistant's output topology and the user prompts that drive it.

### 7.1 Topology

Every training sample is a `messages` trajectory of exactly **3 or 5** turns:

| Mode | Turns | Schema | When to use |
| --- | --- | --- | --- |
| `answer` | 3 | `system + user + assistant(answer)` | The model can answer from the full-clip evidence alone. |
| `zoom`   | 5 | `system + user + assistant(interval) + user + assistant(answer)` | The model requests a zoom-in interval first. |

`stage1_mode` on the record is one of `answer` | `zoom`. An `answer`-mode record
**must** have exactly 3 turns; a 5-turn `answer`-mode record is a topology violation
and must be repaired (see `scripts/08_common/08_extract_answer_mode_violations.py` /
`scripts/08_common/08_repair_answer_mode_with_hard_pass.py`).

### 7.2 Assistant Output Tags (strict)

The assistant's text content must contain **only** tags, no extra prose:

```text
<think>...</think><answer>...</answer>
```

or

```text
<think>...</think><interval>[start, end]</interval>
```

Rules:
- The text between `<think>` and `</think>` is free-form reasoning.
- `<answer>...</answer>` carries the final natural-language or option-letter answer.
- `<interval>[s, e]</interval>` carries a numeric second pair on the same timeline.
- **Never** emit both `<interval>` and `<answer>` in the same turn.
- **Stage 2 (turn 5) must not** emit `<interval>` — only `<answer>`.
- `<interval>` values must be a numeric pair; non-numeric placeholders are forbidden.

Violations are detected by `tests/test_prompt_protocol_compliance.py`.

### 7.3 System / Stage Prompts (canonical text)

These are the canonical strings; export scripts (`scripts/09_export/09_export_sft_v1.py`,
`scripts/09_export/09_export_sft_lmms.py`, etc.) inject them into every record so that
trained models always see the same prompts.

#### 7.3.1 `SYSTEM_CORE_PROMPT`

```text
You are an audio-visual assistant.

Output tags only, with no text outside tags.
Use exactly one:
<think>...</think><interval>[start, end]</interval>
or
<think>...</think><answer>...</answer>
Never output both <interval> and <answer>.

All time values are in seconds on the same timeline.
```

#### 7.3.2 `STAGE1_USER_INSTRUCTION`

```text
If current evidence is sufficient, output <answer>...</answer>.
Otherwise, request one zoom interval with <interval>[start, end]</interval>.
```

Injected as a prefix to the first user turn.

#### 7.3.3 `STAGE2_USER_INSTRUCTION`

```text
Use the provided zoom-in clip (and prior context) to output final
<answer>...</answer>. Do not output <interval> in this turn.
```

Appended to the second user turn when present (5-turn zoom trajectories).

#### 7.3.4 `MCQ_TASK_POST_PROMPT`

```text
Answer with exactly one option letter from the provided choices.
```

Appended to the first user turn **only** when `problem_type == "multiple_choice"`
(after normalization: lowercased, spaces → underscores).

### 7.4 Schema Boundary (SFT vs RL)

| Aspect | SFT (this protocol) | RL (VERL export) |
| --- | --- | --- |
| Container | `messages` (list of role turns) | flat sample with `problem`, `solution`, `labels`, `path`, `duration` |
| Media field | `video_path` (or `image_path` + `audio_path`) | same |
| Media type tag (raw) | `type: video` / `image` / `audio` | — |
| Media type tag (lmms-engine) | `type: video_url` / `image_url` / `audio_url` with `file://` prefix | — |
| Answer | tag-enclosed (`<answer>` / `<interval>`) | plain text or numeric |
| Intervals | inside assistant turn | optional `intervals` field on the sample |

Conversion from SFT-shape to RL-shape is handled by the rl_mcq/ pipeline (verl export).

### 7.5 Record Schema (SFT)

```json
{
  "schema_version": "open_r1.coldstart_sft.v2",
  "id": "<source>:<video_id>::q<n>",
  "dataset_type": "cgbench" | "avqa-r1" | "finevideo" | "composition" | "anomaly" | ...,
  "problem_type": "multiple_choice" | "open_ended",
  "stage1_mode": "answer" | "zoom",
  "video_path": "<abs-or-rel path>",
  "image_path": "<optional, paired with audio_path>",
  "audio_path": "<optional, paired with image_path>",
  "messages": [ ...3 or 5 turns, see §7.1... ],
  "gt_intervals": [[start, end], ...]
}
```

`REQUIRED_FIELDS` for any merged SFT record: `id`, `dataset_type`, `problem_type`,
`messages`. Media is satisfied by either `video_path` or
`image_path`+`audio_path`.

### 7.6 CoT Sanitization (single-stage, answer-mode only)

When single-stage 3-turn samples are exported, the assistant `<think>` is rewritten
to remove all references to tool use, zooming, intervals, or "evidence is
sufficient" reasoning, so the model learns to answer directly without mentioning
the staged protocol. See `scripts/09_export/09_export_rewrite_single_stage_cot.py`. Forbidden patterns
include (non-exhaustive):

- `tool`, `tools`, `zoom`, `zoom in`, `interval`
- `no need`, `do not need`, `don't need`, `without (using) (a) tool/zoom`
- `current evidence is sufficient`, `evidence is sufficient`
- Chinese: `无需`, `不需要`, `不用`, `调用工具`, `使用工具`, `工具调用`,
  `放大`, `缩放`, `区间`, `证据足够`, `当前证据`

Rewriting uses a teacher LLM (DeepSeek by default) with high concurrency,
checkpoint-based resume, and a deterministic mock mode for offline tests.

### 7.7 Composition Sample Augmentation

For `dataset_type == "composition"` samples (multi-segment long videos), the
first user turn is prefixed with a segment description so the model knows which
segment the question is about:

```text
This video contains multiple unrelated segments. The following question is about a segment described as:
"<description>"

Watch the video and locate the relevant segment to get higher-resolution video frames and complete audio, then answer the question.

<original user text>
```

Description is truncated to ~200 chars at sentence boundary; falls back to
`metadata.title` if `metadata.description` is missing. Implementation:
`scripts/09_export/09_export_patch_composition_prompts.py`.
