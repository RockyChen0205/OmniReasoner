#!/bin/bash
# Required - user must set
ANOMALY_DATASET=""

# Optional - sensible defaults
OUTPUT_JSON=""
NUM_RETRIES=3
PARALLEL=4
REQUIRE_AUDIO=1
RESUME=1
CLEAR_CHECKPOINT=""
CHECKPOINT_PATH=""
CHECKPOINT_INTERVAL=100

python "$(dirname "$0")/verify_anomaly_dataset.py" \
  --anomaly_dataset "$ANOMALY_DATASET" \
  ${OUTPUT_JSON:+--output_json "$OUTPUT_JSON"} \
  --num_retries "$NUM_RETRIES" \
  --parallel "$PARALLEL" \
  --checkpoint_interval "$CHECKPOINT_INTERVAL" \
  ${REQUIRE_AUDIO:+--require_audio} \
  ${RESUME:+--resume} \
  ${CLEAR_CHECKPOINT:+--clear_checkpoint} \
  ${CHECKPOINT_PATH:+--checkpoint_path "$CHECKPOINT_PATH"}
