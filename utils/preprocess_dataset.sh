#!/bin/bash
# Required - user must set at least one dataset path
ANOMALY_DATASET=""
COMPOSITION_DATASET=""

# Optional - sensible defaults
OUTPUT_DIR="./outputs/preprocess"
TEMP_DIR="./outputs/preprocess/speed_videos"
SPEED_FACTOR=1.5
NUM_RETRIES=3
PARALLEL=4
REQUIRE_AUDIO=1
RESUME=1
CLEAR_CHECKPOINT=""
CHECKPOINT_INTERVAL=100

mkdir -p "$OUTPUT_DIR" "$TEMP_DIR"

python "$(dirname "$0")/preprocess_dataset.py" \
  ${ANOMALY_DATASET:+--anomaly_dataset "$ANOMALY_DATASET"} \
  ${COMPOSITION_DATASET:+--composition_dataset "$COMPOSITION_DATASET"} \
  --output_dir "$OUTPUT_DIR" \
  --temp_dir "$TEMP_DIR" \
  --speed_factor "$SPEED_FACTOR" \
  --num_retries "$NUM_RETRIES" \
  --parallel "$PARALLEL" \
  --checkpoint_interval "$CHECKPOINT_INTERVAL" \
  ${REQUIRE_AUDIO:+--require_audio} \
  ${RESUME:+--resume} \
  ${CLEAR_CHECKPOINT:+--clear_checkpoint}
