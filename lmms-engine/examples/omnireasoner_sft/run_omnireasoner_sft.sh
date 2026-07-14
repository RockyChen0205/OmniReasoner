#!/bin/bash
################################################################################
# OmniReasoner Cold-Start SFT - Single Node, 8 GPUs, 2 epochs
################################################################################
#
# DESCRIPTION:
#   Cold-start supervised fine-tuning for OmniReasoner on Qwen2.5-Omni-7B
#   (thinker). Implements the two-stage video reasoning protocol
#   (fast global overview + slow zoomed-in re-read) using the
#   `coldstart_sft` dataset type with `force_two_stage_video_params`.
#
# HARDWARE:
#   - 8 GPUs on a single node (A100/H100 80GB recommended)
#
# REQUIREMENTS:
#   - flash-attn:  pip install flash-attn --no-build-isolation
#   - liger-kernel: pip install liger-kernel
#
# CONFIGURATION (via environment variables, all required):
#   MODEL_PATH     Path to the Qwen2.5-Omni-7B (or thinker variant) checkpoint
#                  e.g. /path/to/Qwen2.5-Omni-Thinker-7B
#   DATASET_PATH   Path to the coldstart SFT jsonl produced by the data factory
#                  e.g. /path/to/coldstart_sft.jsonl
#   OUTPUT_DIR     Directory where training outputs (ckpt, logs) are written
#                  e.g. /path/to/output/omnireasoner_sft
#
# OPTIONAL ENVIRONMENT VARIABLES:
#   CUDA_VISIBLE_DEVICES  GPU ids to use (default: 0,1,2,3,4,5,6,7)
#   NUM_GPUS              Number of GPUs per node (default: 8)
#   MASTER_PORT           torchrun master port (default: 29500)
#   WANDB_PROJECT         wandb project name (default: omnireasoner_sft)
#   WANDB_NAME            wandb run name (default: omnireasoner_sft_8gpu_e2)
#   WANDB_MODE            wandb mode: online | offline | disabled
#                         (default: disabled so the launcher is offline-safe;
#                          set to online and export WANDB_API_KEY to enable)
#
# USAGE:
#   MODEL_PATH=/path/to/Qwen2.5-Omni-Thinker-7B \
#   DATASET_PATH=/path/to/coldstart_sft.jsonl \
#   OUTPUT_DIR=/path/to/output/omnireasoner_sft \
#   bash examples/omnireasoner_sft/run_omnireasoner_sft.sh
#
# NOTES:
#   - This launcher mirrors the recipe used in the paper / repo (bs=2 per
#     device, ga=8, gbs=128, lr=5e-6, cosine schedule, visual encoder frozen,
#     FSDP2 + liger + rmpad + flash-attn). Epoch count was reduced from 3
#     to 2 by request; step budget was recomputed accordingly.
################################################################################

set -euo pipefail

# -----------------------------------------------------------------------------
# Required environment variables
# -----------------------------------------------------------------------------
: "${MODEL_PATH:?MODEL_PATH must be set to the Qwen2.5-Omni checkpoint path}"
: "${DATASET_PATH:?DATASET_PATH must be set to the coldstart SFT jsonl path}"
: "${OUTPUT_DIR:?OUTPUT_DIR must be set to the training output directory}"

# -----------------------------------------------------------------------------
# Optional environment variables with defaults
# -----------------------------------------------------------------------------
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
WANDB_PROJECT="${WANDB_PROJECT:-omnireasoner_sft}"
WANDB_NAME="${WANDB_NAME:-omnireasoner_sft_8gpu_e2}"
WANDB_MODE="${WANDB_MODE:-disabled}"

# If WANDB_MODE was left at default and the user did not opt-in, force offline.
# WANDB_API_KEY is read by wandb directly when WANDB_MODE=online.
export WANDB_PROJECT WANDB_NAME WANDB_MODE

# -----------------------------------------------------------------------------
# Runtime environment (paths relative to repo / cwd, never absolute personal)
# -----------------------------------------------------------------------------
export NCCL_BLOCKING_WAIT=0
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=INFO
export NCCL_TIMEOUT=7200
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export SYNC_SAMPLER=1
export MMINFO_PREFETCH=1

# Cache directories default to ~/.cache; users can override per-environment.
export TMPDIR="${TMPDIR:-${HOME}/.tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${HOME}/.cache}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${XDG_CACHE_HOME}/numba}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR"

export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# -----------------------------------------------------------------------------
# Locate config yaml relative to this script (works from any cwd)
# -----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PATH="${SCRIPT_DIR}/omnireasoner_sft_config.yaml"

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "ERROR: config yaml not found at ${CONFIG_PATH}" >&2
    exit 1
fi

# -----------------------------------------------------------------------------
# Echo effective configuration for the log
# -----------------------------------------------------------------------------
echo "============================================"
echo "OmniReasoner SFT (single node, 8 GPUs, 2 epochs)"
echo "  NUM_GPUS:           ${NUM_GPUS}"
echo "  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset, using node default>}"
echo "  MASTER_PORT:        ${MASTER_PORT}"
echo "  MODEL_PATH:         ${MODEL_PATH}"
echo "  DATASET_PATH:       ${DATASET_PATH}"
echo "  OUTPUT_DIR:         ${OUTPUT_DIR}"
echo "  WANDB:              project=${WANDB_PROJECT} name=${WANDB_NAME} mode=${WANDB_MODE}"
echo "  CONFIG_PATH:        ${CONFIG_PATH}"
echo "============================================"

# -----------------------------------------------------------------------------
# Launch
# -----------------------------------------------------------------------------
torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="127.0.0.1" \
    --master_port="${MASTER_PORT}" \
    -m lmms_engine.launch.cli \
    config_yaml="${CONFIG_PATH}"