#!/bin/bash
# Required - user must set
ANOMALY_DATASET=""

# Optional - sensible defaults
OUTPUT_JSON=""
OUTPUT_DIR="./outputs/preprocess_anomaly/speed_videos"
SPEED_FACTOR=1.5
NUM_RETRIES=3
PARALLEL=4
CHECKPOINT_INTERVAL=100
REQUIRE_AUDIO=1
RESUME=1
CLEAR_CHECKPOINT=""

mkdir -p "$OUTPUT_DIR"

python "$(dirname "$0")/preprocess_anomaly_dataset.py" \
  --anomaly_dataset "$ANOMALY_DATASET" \
  --speed_factor "$SPEED_FACTOR" \
  --output_dir "$OUTPUT_DIR" \
  --num_retries "$NUM_RETRIES" \
  --parallel "$PARALLEL" \
  --checkpoint_interval "$CHECKPOINT_INTERVAL" \
  ${OUTPUT_JSON:+--output_json "$OUTPUT_JSON"} \
  ${REQUIRE_AUDIO:+--require_audio} \
  ${RESUME:+--resume} \
  ${CLEAR_CHECKPOINT:+--clear_checkpoint}
