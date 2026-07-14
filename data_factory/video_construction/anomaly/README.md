# Long Video Anomaly Dataset Generator

This tool generates long-video anomaly datasets by inserting audio/video frame/audio-visual clips from other videos into long videos, helping models practice long-video reasoning and anomaly localization.

## Data Construction Purpose

The primary goal of this tool is to create long-video datasets with anomaly clips for training and evaluating models in the following capabilities:

1. **Temporal Anomaly Localization**: Identify when and where anomalies occur in the video
2. **Multi-modal Anomaly Detection**: Detect audio, video, or combined audio-visual anomalies
3. **Long Video Understanding**: Understand temporal relationships and content coherence in long videos
4. **Fine-grained Video Analysis**: Analyze localized changes and inconsistencies in video content

---

## Entry Points and Usage

### Entry Script

```bash
cd data_factory/video_construction/anomaly
python main.py [OPTIONS]
```

### Supported Run Modes

| Mode | Description | Command Example |
|------|------|---------|
| `cgbench_llava` | Use CG-Bench (main videos) and LLaVA-Video-178K (anomaly videos) datasets | `python main.py --mode cgbench_llava` |
| `custom` | Use custom video directories | `python main.py --mode custom --main_dir path --anomaly_dir path` |
| `sample` | Create a small-scale sample dataset for testing | `python main.py --mode sample` |

### Common Command Examples

```bash
# Basic usage: generate dataset using CG-Bench and LLaVA-Video-178K
python main.py --mode cgbench_llava \
  --cgbench_dir /path/to/CG-Bench \
  --llava_dir /path/to/LLaVA-Video-178K \
  --output_dir output/dataset

# Parallel generation (recommended for large datasets)
python main.py --mode cgbench_llava \
  --parallel --num_workers 8 \
  --output_dir output/dataset

# Generate 3 variants per main video (3 types x 3 variants = 9 samples/main video)
python main.py --mode cgbench_llava \
  --variants_per_type 3 \
  --max_retries 10 \
  --output_dir output/dataset

# Limit the number of main videos processed
python main.py --mode cgbench_llava \
  --num_main_videos 100 \
  --output_dir output/dataset
```

### Key Parameters

| Parameter | Default | Description |
|------|--------|------|
| `--variants_per_type` | 2 | Number of variants generated per anomaly type (higher = better data utilization) |
| `--anomaly_ratios` | 0.2 0.25 0.5 | Anomaly duration as a proportion of the main video duration |
| `--min_duration` | 60 | Minimum anomaly duration (seconds) |
| `--max_duration` | 900 | Maximum anomaly duration (seconds) |
| `--max_overall_duration` | 1800 | Maximum output video duration (seconds) |
| `--max_retries` | 5 | Maximum retry attempts when anomaly insertion fails |
| `--parallel` | False | Enable multi-process parallel generation |
| `--num_workers` | 4 | Number of parallel processes |

---

## Data Synthesis Logic

### Overall Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                    main.py Entry Pipeline                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Argument parsing -> AnomalyConfig                            │
│         ↓                                                       │
│  2. Load data sources                                           │
│     ├── CG-Bench (main videos / long videos)                    │
│     └── LLaVA-Video-178K (anomaly videos / short clips)         │
│         ↓                                                       │
│  3. Initialize LongVideoAnomalyGenerator                        │
│         ↓                                                       │
│  4. Select main videos (count configurable)                     │
│         ↓                                                       │
│  5. Call generate_dataset_all_types() for each main video       │
│         ↓                                                       │
│  6. Generate metadata.json (streaming append) + video files     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Per-Video Generation Logic

```
Main Video A (e.g., 600s)
    │
    ├── audio_only variant 1 -> select anomaly video -> compute anomaly duration -> generate sample_000001.mp4
    ├── audio_only variant 2 -> select anomaly video -> compute anomaly duration -> generate sample_000002.mp4
    ├── video_only variant 1 -> select anomaly video -> compute anomaly duration -> generate sample_000003.mp4
    ├── video_only variant 2 -> select anomaly video -> compute anomaly duration -> generate sample_000004.mp4
    ├── both variant 1     -> select anomaly video -> compute anomaly duration -> generate sample_000005.mp4
    └── both variant 2     -> select anomaly video -> compute anomaly duration -> generate sample_000006.mp4

Theoretical output: 6 samples per main video (3 types x 2 variants)
```

### Anomaly Duration Calculation

```python
# Input: main video duration 600s, anomaly_ratios = [0.2, 0.25, 0.5]

# Step 1: Randomly select a ratio
ratio = random.choice([0.2, 0.25, 0.5])  # e.g., 0.25

# Step 2: Compute theoretical anomaly duration
duration = 600 * 0.25  # = 150s

# Step 3: Apply boundary limits
duration = max(min_duration, duration)   # max(60, 150) = 150
duration = min(max_duration, duration)   # min(900, 150) = 150

# Step 4: Clamp to actual anomaly video duration
if duration > anomaly_video.duration:
    duration = anomaly_video.duration

# Final anomaly duration: 150s
```

### Anomaly Position Selection

```python
# Randomly select a start position within the main video range
max_start_time = effective_duration - anomaly_duration
anomaly_start = random.uniform(0.0, max_start_time)
anomaly_end = anomaly_start + anomaly_duration
```

### Three Anomaly Types

| Type | Description | FFmpeg Operation |
|------|------|-------------|
| `audio_only` | Only replace audio; video frames unchanged | Extract main video video track + anomaly video audio track |
| `video_only` | Only replace video frames; audio unchanged | Extract main video audio track + anomaly video video track |
| `both` | Replace both audio and video frames | Directly use anomaly video audio/video tracks |

### Retry Mechanism

```python
# Each variant retries up to max_retries times
for attempt in range(max_retries):
    anomaly_video = select_suitable_anomaly_video()  # Pick a different anomaly video
    result = create_video_with_anomaly(...)
    if result:
        return sample  # Success
# Skip this variant if all attempts fail
```

### Parallel Processing Pipeline

```
Main Process
    │
    ├── Load all video info (precomputed duration cache)
    │
    ├── ProcessPoolExecutor (num_workers workers)
    │       │
    │       ├── Worker 1: Process main videos 1~N/4
    │       │       └── Each video -> 6 samples (done within independent process)
    │       │
    │       ├── Worker 2: Process main videos N/4~N/2
    │       │       └── ...
    │       │
    │       ├── Worker 3: Process main videos N/2~3N/4
    │       │       └── ...
    │       │
    │       └── Worker 4: Process main videos 3N/4~N
    │               └── ...
    │
    └── Collect results, stream write metadata.json
```

**Checkpoint/Resume**: Each worker checks `checkpoint.json` before processing and skips already-completed samples.

---

## Output Directory Structure

```
output/dataset_merged/
├── metadata_with_duration.json    # Final data interface (recommended)
├── metadata_merged.json           # Merged raw metadata
├── 00_small.json                  # Small-scale test set
├── 01_large.json                  # Large-scale training set
├── sample_000001_audio_only.mp4
├── sample_000002_audio_only.mp4
├── sample_000003_video_only.mp4
├── ...
└── sample_005278_both.mp4
```

---

## Data Interface Specification

### metadata_with_duration.json Structure

```json
{
  "config": {
    "anomaly_types": ["audio_only", "video_only", "both"],
    "anomaly_ratios": [0.125, 0.25, 0.5],
    "min_anomaly_duration": 45,
    "max_anomaly_duration": 600,
    "max_overall_duration": 1800.0,
    "random_seed": 42
  },
  "samples": [
    {
      "sample_id": 1,
      "main_video": "/path/to/CG-Bench/video/BV1cF411o72x.mp4",
      "anomaly_video": "/path/to/LLaVA-Video-178K/.../D7KU2.mp4",
      "anomaly_type": "audio_only",
      "anomaly_start_time": 204.54,
      "anomaly_end_time": 235.97,
      "anomaly_duration": 31.42,
      "output_video": "sample_000001_audio_only.mp4",
      "duration": 960.295
    },
    ...
  ]
}
```

### Field Description

| Field | Type | Description |
|------|------|------|
| `sample_id` | int | Sample unique identifier (1~5278) |
| `main_video` | string | Main video path (CG-Bench) |
| `anomaly_video` | string | Anomaly video path (LLaVA-Video-178K) |
| `anomaly_type` | string | Anomaly type: audio_only / video_only / both |
| `anomaly_start_time` | float | Anomaly start time (seconds) |
| `anomaly_end_time` | float | Anomaly end time (seconds) |
| `anomaly_duration` | float | Anomaly duration (seconds) |
| `output_video` | string | Output video filename |
| `duration` | float | Total output video duration (seconds) |

---

## Dataset Statistics

### Overall Statistics

| Metric | Value |
|------|------|
| **Total Samples** | 5,278 |
| **Unique Main Videos** | 632 |
| **Unique Anomaly Videos** | 4,320 |

### Anomaly Type Distribution

| Type | Count | Proportion |
|------|------|------|
| `audio_only` | 2,016 | 38.2% |
| `both` | 2,014 | 38.2% |
| `video_only` | 1,248 | 23.6% |

### Duration Statistics

| Metric | Total Video Duration | Anomaly Duration |
|------|-----------|---------|
| Mean | 1,441.8s (~24min) | 141.5s (~2.4min) |
| Min | 547.7s (~9min) | 31.4s |
| Max | 1,800.5s (30min) | 180.5s (~3min) |

### Anomaly Position Distribution

| Metric | Value |
|------|------|
| Mean Anomaly Start Time | 645.6s (~10.8min) |
| Anomaly Proportion of Video | ~9.8% |

### Data Sources

- **Main Videos**: CG-Bench dataset (long videos, mean ~24min)
- **Anomaly Videos**: LLaVA-Video-178K dataset (short video clips, 30s~3min)

---

## File Descriptions

| File | Purpose |
|------|------|
| `main.py` | Main entry point, argument parsing and flow control |
| `anomaly_generator.py` | Core anomaly generation logic |
| `video_processor.py` | FFmpeg video processing wrapper |
| `data_loader.py` | CG-Bench / LLaVA-Video-178K data loading |

---

## Training Usage

This dataset is used for the anomaly detection task in **OmniReasoner GRPO training**:

```python
# Data format corresponding to training labels
{
    "problem_type": "anomaly_detection",
    "video_path": "sample_000001_audio_only.mp4",
    "answer": "<answer>type=audio_only; interval=[204.54, 235.97]</answer>"
}
```

The model needs to:
1. Identify the anomaly type (audio_only / video_only / both)
2. Localize the temporal interval where the anomaly occurs

---

## License

This project is for research and educational purposes only.
