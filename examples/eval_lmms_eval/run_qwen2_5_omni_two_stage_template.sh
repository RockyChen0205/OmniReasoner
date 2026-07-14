#!/bin/bash
set -euo pipefail

# Required - user must set
MODEL_PATH="${MODEL_PATH:-}"
TASK_NAME="${TASK_NAME:-}"
INCLUDE_PATH="${INCLUDE_PATH:-$(pwd)/lmms-eval/custom_tasks}"
OUTPUT_PATH="${OUTPUT_PATH:-}"

# Optional - sensible defaults
CUDA_DEVICES="${CUDA_DEVICES:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MODEL_ARGS="${MODEL_ARGS:-pretrained=$MODEL_PATH,use_two_stage=True}"

if [[ -z "$MODEL_PATH" || -z "$TASK_NAME" || -z "$OUTPUT_PATH" ]]; then
  echo "Set MODEL_PATH, TASK_NAME, and OUTPUT_PATH before running." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export PYTHONPATH="$(pwd)/lmms-eval:$(pwd)/src/qwen-omni-utils/src:${PYTHONPATH:-}"

python -m lmms_eval \
  --model qwen2_5_omni_two_stage \
  --model_args "$MODEL_ARGS" \
  --tasks "$TASK_NAME" \
  --include_path "$INCLUDE_PATH" \
  --batch_size "$BATCH_SIZE" \
  --output_path "$OUTPUT_PATH"
