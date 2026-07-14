#!/bin/bash
set -euo pipefail

# Required - user must set
MODEL_PATH="${MODEL_PATH:-}"
DATASET_PATH="${DATASET_PATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

# Optional - sensible defaults
CONFIG_PATH="${CONFIG_PATH:-configs/sft/omnireasoner_sft_template.yaml}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

if [[ -z "$MODEL_PATH" || -z "$DATASET_PATH" || -z "$OUTPUT_DIR" ]]; then
  echo "Set MODEL_PATH, DATASET_PATH, and OUTPUT_DIR before running." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export PYTHONPATH="$(pwd)/lmms-engine/src:${PYTHONPATH:-}"

torchrun --nproc_per_node "$NPROC_PER_NODE" \
  -m lmms_engine.launch.cli \
  --config "$CONFIG_PATH" \
  model.load_from_pretrained_path="$MODEL_PATH" \
  dataset.dataset_path="$DATASET_PATH" \
  trainer.output_dir="$OUTPUT_DIR"
