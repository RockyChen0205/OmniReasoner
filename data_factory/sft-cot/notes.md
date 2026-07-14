# Notes: FineVideo SFT-CoT Approach Rationale

## Approach Summary

The sft-cot pipeline was designed against the following 5-step funnel, with
Steps 1-3 prioritized first as a minimum viable artifact:

- **Step 1 — Hard filtering**: field completeness, duration (`60s–1800s`),
  audio/visual correlation, deduplication.
- **Step 2 — Question quality**: clarity, answer readability, sample completeness.
- **Step 3 — Answer verifiability**: anchorable evidence, time-alignable,
  objectively verifiable. An LLM judge is permitted and recommended here;
  rule scores are auxiliary features.
- **Step 4 — Fuse and dedupe across recipes** (cgbench / avqa-r1 / finevideo /
  self-curated) so the final set is a single training JSONL.
- **Step 5 — Stratified balancing** by category / modality.

Empirical target: roughly `18%–24%` of the candidate pool survives Steps 1-3.

## Why the funnel is split into independent scripts

User constraints captured at design time:

- Each step must be a separate script. A single script that serializes all
  steps makes resume/checkpoint hard and step-level debugging impossible.
- Each step must define explicit input/output protocols (file formats,
  output names, reject reasons) so any step can be replayed or replaced
  in isolation.
- Intermediate results must not embed the original large JSON (volume
  explosion); instead keep `sample_index + qa_index + video_id` for
  traceability back to the source.
- Step 3 permits and recommends an LLM judge; rule-based scores are
  auxiliary features, not the primary signal.

## Source Dataset (FineVideo) characteristics

- Video count `43,751`, fine-grained categories `122`, mean duration
  about `4.72` minutes.
- `content_metadata.scenes` and `content_metadata.qAndA` fields have
  high completeness and are suitable as rule-scoring input.
- Each QA can be flattened into a QA-level sample, supporting
  per-question filtering and scoring.
- See `video_construction/composition/findvideo_readme.md` for the
  full FineVideo dataset description.

## Structural and Engineering Conclusions

- FineVideo is originally video-level; Steps 1-3 need to convert to
  QA-level records for fine-grained filtering.
- The pre-screening stage does not depend on large models; rule-based
  and statistical signals alone can reduce the candidate set
  significantly before invoking the LLM judge.
- The first-stage minimum viable artifact should be the pool of
  QA-level records (the `pool_verifiable.jsonl` equivalent) plus its
  statistics and checkpoint files.
- If the I/O contract is fixed first, then integrating Step 4 (fuse
  across recipes) and CoT generation costs the least.

## Known Risks

- Over-filtering causes category collapse; Step 5 needs stratified
  balancing to recover category diversity.
- Setting thresholds definitively in one shot is risky. Keep
  thresholds config-driven and tune via small-sample dry runs.

## Engineering Requirements (apply to every step)

- **Resume**: every step reads a checkpoint on entry and skips already
  processed samples. Crashes mid-run must not force a full restart.
- **Concurrency**: bounded parallelism (e.g. process pools, asyncio
  semaphores) for any API or media processing.
- **Retry**: transient failures (network, ffmpeg, file I/O) retry with
  bounded attempts and exponential backoff.
- **Incremental write**: outputs stream to disk; never accumulate in
  memory and dump at the end.
- **Separate train metadata from stats and reports**: training JSONL
  must not embed aggregate stats or report fields. Stats and reports
  live in adjacent files.
- **Do not commit**: generated videos, JSONL training data, model
  outputs, or API keys.
