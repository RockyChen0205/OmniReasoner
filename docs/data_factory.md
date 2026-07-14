# Data Factory

`data_factory/` contains all data construction pipelines.

```text
data_factory/
├── video_construction/

├── sft-cot/
├── rl_mcq/
└── (source videos: bring your own; data factory does not download them)
```

The repository-level `utils/` directory is part of the data workflow. It
handles media normalization and verification after raw data construction and
before SFT/RL schema export.

```text
construct raw data
  -> preprocess / verify video files
  -> build CoT or mine RL candidates
  -> export SFT or RL schema
```

## Anomaly Insertion

Path: `data_factory/video_construction/anomaly/`

This pipeline creates long-video anomaly samples by inserting audio-only,
video-only, or audio-video anomalies into source videos.

Important files:

- `main.py`: CLI entrypoint.
- `data_loader.py`: source dataset loaders.
- `anomaly_generator.py`: anomaly sample planning, resume, parallelism.
- `video_processor.py`: ffmpeg/ffprobe media processing.

## Multi-segment Composition

Path: `data_factory/video_construction/composition/`

This pipeline composes multiple short source clips into a longer video and
builds temporal reasoning QA samples.

Important files:

- `long_video_reasoning_generator.py`: main composition pipeline.
- `config.yaml`: example configuration.
- `qa_to_mcq/`: converts open-ended QA into MCQ and filters text-guessable items.

## SFT CoT

Path: `data_factory/sft-cot/`

This is part of the data factory. It builds teacher trajectories and filters
them before SFT export.

```text
pool -> teacher generation -> hard rules -> LLM judge -> fuse -> final SFT
```

## Preprocess And Verify Workflow

Path: `utils/`

These scripts are shared by anomaly, composition, SFT, and RL data flows:

- `preprocess_dataset.py`: mixed anomaly and composition preprocessing.
- `preprocess_anomaly_dataset.py`: anomaly-only video normalization.
- `preprocess_composition_dataset.py`: composition-only video normalization.
- `verify_anomaly_dataset.py`: anomaly video verification without speed video creation.
- `video_track_detector.py`: audio/video stream inspection and comparison.

- `video_utils.py`: common ffprobe, ffmpeg, and optional decord helpers.

Recommended order:

```text
data_factory/video_construction/anomaly or data_factory/video_construction/composition
  -> utils/preprocess_*.py
  -> utils/verify_*.py when a verification-only pass is needed
  -> data_factory/sft-cot or data_factory/rl_mcq
  -> data_factory/sft-cot/scripts/09_export/
```

Example:

```bash
python utils/preprocess_composition_dataset.py \
  --input_dataset /path/to/long_video_dataset.json \
  --output_dir ./outputs/preprocess_composition \
  --speed_factor 1.5 \
  --num_retries 3 \
  --parallel 8 \
  --checkpoint_interval 100 \
  --require_audio \
  --resume
```

## Cold-start Export

Path: `data_factory/sft-cot/scripts/50_*.py`

The SFT merge and lmms-engine export scripts (scripts/09_export/09_export_sft_v1.py,
scripts/09_export/09_export_sft_lmms.py, scripts/09_export/09_export_rewrite_single_stage_cot.py,
scripts/09_export/09_export_patch_composition_prompts.py) plus the topology audit
(scripts/07_audit/07_audit_prompt_protocol.py) and the answer-mode repair pair
(scripts/08_common/08_extract_answer_mode_violations.py / scripts/08_common/08_repair_answer_mode_with_hard_pass.py)
live under `data_factory/sft-cot/scripts/`. The canonical prompt-protocol-v2
constants are centralized in `data_factory/sft-cot/prompts/sft_protocol.py`
and documented in `data_factory/sft-cot/protocol.md` §7. Large generated
JSONL files are intentionally not included.

## RL MCQ

Path: `data_factory/rl_mcq/`

This directory keeps MCQ mining, rejection sampling, tool-advantage filtering,
and RL data mixing scripts.
