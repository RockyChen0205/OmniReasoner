# Utility Workflows

`utils/` contains lightweight workflows that sit between data construction and
training. They are intentionally kept outside `data_factory/` because they are
shared by anomaly insertion, multi-segment composition, SFT export, and RL data
preparation.

```text
data_factory output
  -> utils/preprocess_*.py
  -> utils/verify_*.py
  -> data_factory/sft-cot/scripts/50_*.py or data_factory/rl_mcq export
  -> lmms-engine SFT or src/r1-v GRPO
```

## Video Requirements

The video tools use:

- `ffprobe` to inspect duration, container, video streams, and audio streams.
- `ffmpeg` to create strict speed videos that preserve both video and audio.
- `decord` optionally to verify that frames can be decoded.

Shared helper functions live in `utils/video_utils.py`. The preprocess and
verify scripts import that module directly, so there is no separate top-level
video utility package.

> `ffmpeg` / `ffprobe` are **system binaries**, not Python packages. See
> [Quick Start → System Dependencies](../../README.md#system-dependencies)
> in the project root README for platform-specific install commands.
>
> `decord` is optional. If it is not installed, frame-level verification is
> skipped and the ffprobe checks still run.

## Common Commands

Preprocess both anomaly and composition datasets:

```bash
python utils/preprocess_dataset.py \
  --anomaly_dataset /path/to/anomaly/metadata.json \
  --composition_dataset /path/to/composition/long_video_dataset.json \
  --output_dir ./outputs/preprocess \
  --temp_dir ./outputs/preprocess/speed_videos \
  --require_audio \
  --parallel 8 \
  --resume
```

Preprocess only multi-segment composition data:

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

Verify anomaly data without speed processing:

```bash
python utils/verify_anomaly_dataset.py \
  --anomaly_dataset /path/to/meta.json \
  --output_json ./outputs/metadata_verified.json \
  --require_audio \
  --parallel 8 \
  --resume
```

Inspect one video's tracks:

```bash
python utils/video_track_detector.py /path/to/video.mp4
```

Compare original and processed tracks:

```bash
python utils/video_track_detector.py --compare original.mp4 processed.mp4
```

## Outputs

The preprocess and verify scripts write:

- Filtered dataset JSON or NDJSON.
- `*_removal_report.json` with invalid or failed samples.
- `*_checkpoint.json` for resume.
- Optional speed videos under the selected output directory.

Generated media, checkpoints, and reports are local artifacts and should not be
committed.
