# Data Factory

`data_factory/` keeps the data construction code used by OmniReasoner. It
contains generation pipelines, CoT construction scripts, filtering scripts, and
schema export helpers. Generated datasets and videos are intentionally excluded.

```text
raw videos / benchmark records
  -> video_construction
  -> utils/preprocess_*.py and utils/verify_*.py
  -> sft-cot teacher CoT construction or rl_mcq mining
  -> sft-cot/scripts/09_export/ schema export
  -> lmms-engine SFT or src/r1-v GRPO
```

## Directory Map

```text
data_factory/
├── video_construction/              # anomaly insertion + multi-segment composition
├── sft-cot/                        # teacher CoT generation, judge, fuse
├── rl_mcq/                         # MCQ mining and RL data filtering
├── sft-cot/                         # teacher CoT generation, judge, fuse, SFT export
└── (source videos: bring your own; data factory does not download them)
```

## Recommended Workflow

```text
1. Construct videos and raw QA
   - anomaly: data_factory/video_construction/anomaly/main.py
   - composition: data_factory/video_construction/composition/long_video_reasoning_generator.py

2. Normalize and verify media
   - utils/preprocess_anomaly_dataset.py
   - utils/preprocess_composition_dataset.py
   - utils/preprocess_dataset.py for mixed sources
   - utils/verify_anomaly_dataset.py for verification-only anomaly passes

3. Build reasoning trajectories
   - data_factory/sft-cot/scripts/30_*.py for teacher trajectories
   - data_factory/sft-cot/scripts/41_*.py for hard filters
   - data_factory/sft-cot/scripts/42_*.py for LLM judges
   - data_factory/sft-cot/scripts/43_*.py for fuse steps

4. Export training schemas
   - sft-cot/scripts/50_*.py for lmms-engine SFT JSONL
   - rl_mcq/ for RL data export
   - data_factory/rl_mcq/scripts/*.py for RL MCQ mining and mixing
```

## Preprocess And Verify

The preprocess and verify tools live in repository-level `utils/` because they
are shared by multiple data sources. Shared ffprobe, ffmpeg, and optional
decord checks live in `utils/video_utils.py`.

Typical composition preprocessing:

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

Typical anomaly verification without speed processing:

```bash
python utils/verify_anomaly_dataset.py \
  --anomaly_dataset /path/to/meta.json \
  --output_json ./outputs/metadata_verified.json \
  --require_audio \
  --parallel 8 \
  --resume
```

## Data Engine Rules

Public data construction scripts should follow these rules:

- Resume through checkpoint files.
- Use bounded concurrency for API or media processing.
- Retry transient failures.
- Write outputs incrementally where possible.
- Keep train metadata separate from stats, reports, and checkpoints.
- Do not commit generated videos, JSONL training data, model outputs, or API keys.

## Schema Boundary

SFT and RL data use different schemas:

- SFT data is exported as lmms-engine message trajectories with 3-turn direct
  answer samples or 5-turn two-stage zoom samples.
- RL data is exported as unified samples with `problem`, `solution`, `labels`,
  `path`, `duration`, and optional temporal intervals.

See `docs/schemas.md` for concrete examples.
