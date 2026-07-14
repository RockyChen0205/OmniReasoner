#!/bin/bash
set -euo pipefail

# Required - user must set
MAIN_VIDEO_DIR="${MAIN_VIDEO_DIR:-}"
ANOMALY_VIDEO_DIR="${ANOMALY_VIDEO_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

# Optional
PARALLEL="${PARALLEL:-4}"
MAX_SAMPLES="${MAX_SAMPLES:-100}"

if [[ -z "$MAIN_VIDEO_DIR" || -z "$ANOMALY_VIDEO_DIR" || -z "$OUTPUT_DIR" ]]; then
  echo "Set MAIN_VIDEO_DIR, ANOMALY_VIDEO_DIR, and OUTPUT_DIR before running." >&2
  exit 1
fi

python data_factory/video_construction/anomaly/main.py \
  --mode custom \
  --main_dir "$MAIN_VIDEO_DIR" \
  --anomaly_dir "$ANOMALY_VIDEO_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --parallel "$PARALLEL" \
  --max_samples "$MAX_SAMPLES"
