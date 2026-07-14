# Quick Start Guide

## Overview

This tool generates long-video anomaly datasets by inserting audio/video frame/audio-visual clips from other videos into long videos, helping models practice long-video reasoning and anomaly localization.

## File Structure

```
video_construction/anomaly/
├── video_processor.py      # Video processing utility class
├── anomaly_generator.py    # Anomaly generator
├── main.py                 # Main program
├── example_usage.py        # Usage examples
├── test_functionality.py   # Functionality tests
├── README.md               # Detailed documentation
├── QUICK_START.md          # Quick start guide
└── requirements.txt        # Dependencies
```

## Quick Usage

### 1. Prepare Video Files

```bash
# Create directory structure
mkdir -p videos/main videos/anomaly

# Place main long videos in videos/main/
# Place videos used for anomaly clips in videos/anomaly/
```

### 2. Generate Dataset

```bash
# Generate 100 samples
python main.py --mode custom --num_samples 100

# Or use more customization options
python main.py --mode custom \
  --main_dir videos/main \
  --anomaly_dir videos/anomaly \
  --output_dir output/dataset \
  --num_samples 200 \
  --anomaly_types audio_only video_only \
  --anomaly_ratios 0.125 0.25 \
  --min_duration 3.0 \
  --max_duration 8.0 \
  --seed 42
```

### 3. View Results

```bash
# View generated videos
ls output/dataset/*.mp4

# View metadata
# metadata.json is JSONL/NDJSON (one sample per line); use head to view the first few
head -n 3 output/dataset/metadata.json

# Generation config and statistics are stored separately
cat output/dataset/config.json
cat output/dataset/statistics.json
```

## Parameter Description

- `--mode`: Mode (`sample` test mode, `custom` custom mode)
- `--main_dir`: Main video directory
- `--anomaly_dir`: Anomaly video directory
- `--output_dir`: Output directory
- `--num_samples`: Number of samples to generate
- `--anomaly_types`: Anomaly types (`audio_only`, `video_only`, `both`)
- `--anomaly_ratios`: Anomaly duration ratio (e.g., 0.125 means 1/8 of video length)
- `--min_duration`: Minimum anomaly duration (seconds)
- `--max_duration`: Maximum anomaly duration (seconds)
- `--seed`: Random seed

## Anomaly Type Description

- **audio_only**: Only replace the audio; video frames remain unchanged
- **video_only**: Only replace the video frames; audio remains unchanged
- **both**: Replace both audio and video frames

## Server Deployment

When running on a server, make sure:

1. **Install FFmpeg**:
   ```bash
   # Ubuntu/Debian
   sudo apt update && sudo apt install ffmpeg

   # CentOS/RHEL
   sudo yum install ffmpeg

   # Or build from source
   ```

2. **Check FFmpeg**:
   ```bash
   ffmpeg -version
   ```

3. **Set up video directories**:
   ```bash
   mkdir -p /path/to/your/videos/main /path/to/your/videos/anomaly
   ```

4. **Run the generator**:
   ```bash
   python main.py --mode custom --main_dir /path/to/your/videos/main --anomaly_dir /path/to/your/videos/anomaly --num_samples 1000
   ```

## Output Format

Each generated sample contains:
- The video file with anomaly
- Detailed metadata
- Anomaly location and type description

Metadata example:
```json
{
  "sample_id": 1,
  "main_video": "videos/main/long_video.mp4",
  "anomaly_video": "videos/anomaly/short_video.mp4",
  "anomaly_start_time": 45.2,
  "anomaly_end_time": 52.7,
  "anomaly_duration": 7.5,
  "anomaly_type": "audio_only",
  "description": "Audio replaced with different content from short_video.mp4 for 7.5s"
}
```

## FAQ

**Q: How to control anomaly position and duration?**
A: Use `--anomaly_ratios` to control the anomaly duration ratio, and `--min_duration` and `--max_duration` to control the absolute duration range.

**Q: Which video formats are supported?**
A: Supports common formats such as MP4, AVI, MOV, MKV.

**Q: How to handle a large number of videos?**
A: The tool automatically discovers all video files in the directory, supporting large-scale dataset generation.

**Q: How to reproduce experimental results?**
A: Using the same `--seed` parameter ensures the same dataset is generated.
