#!/bin/bash
# Required - user must set
INPUT_DATASET=""

# Optional - sensible defaults
OUTPUT_DIR="./outputs/preprocess_composition"
SPEED_FACTOR=1.5
NUM_RETRIES=3
PARALLEL=4
CHECKPOINT_INTERVAL=100
REQUIRE_AUDIO=1
SKIP_SPEED_PROCESSING=""
RESUME=1
CLEAR_CHECKPOINT=""

mkdir -p "$OUTPUT_DIR"

python -u "$(dirname "$0")/preprocess_composition_dataset.py" \
  --input_dataset "$INPUT_DATASET" \
  --output_dir "$OUTPUT_DIR" \
  --speed_factor "$SPEED_FACTOR" \
  --num_retries "$NUM_RETRIES" \
  --parallel "$PARALLEL" \
  --checkpoint_interval "$CHECKPOINT_INTERVAL" \
  ${REQUIRE_AUDIO:+--require_audio} \
  ${SKIP_SPEED_PROCESSING:+--skip_speed_processing} \
  ${RESUME:+--resume} \
  ${CLEAR_CHECKPOINT:+--clear_checkpoint}
