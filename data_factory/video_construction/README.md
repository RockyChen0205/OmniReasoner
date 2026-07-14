# Video Construction

This directory contains the two video-construction pipelines that produce the
raw long-video datasets consumed downstream by the SFT-CoT and RL-MCQ
pipelines:

```text
video_construction/
├── anomaly/         # Insert audio/video anomalies into source long videos.
└── composition/     # Stitch multiple short clips into one long video.
```

## anomaly/

`anomaly/` builds an anomaly-insertion dataset. Given a source long video and
a short anomaly clip, it splices the anomaly (audio-only, video-only, or
both) at a configured time range and writes a metadata JSON + the new
video file.

Entry point: `anomaly/main.py` (CLI with `--mode sample | custom | cgbench_llava`).

See `anomaly/README.md` and `anomaly/QUICK_START.md` for the full workflow.

## composition/

`composition/` stitches multiple short clips into one long video, then
generates open-ended reasoning QA on the resulting video, and optionally
converts the open-ended QA into multiple-choice questions (MCQ).

Entry point: `composition/long_video_reasoning_generator.py`. Configuration is
read from `composition/config.yaml`.

Sub-pipelines:
- `composition/qa_to_mcq/` — Convert open-ended QA to MCQ, with text-only
  inference filtering (rejects MCQs answerable from the question text alone).

See `composition/README.md` for the full workflow.

## Downstream

Both `anomaly/` and `composition/` produce JSON metadata + video files that
flow into the shared preprocessing / verification tools under
`utils/preprocess_*.py` and `utils/verify_*.py`, and then into
`data_factory/sft-cot/` for teacher-CoT generation and `data_factory/rl_mcq/`
for RL candidate mining.
