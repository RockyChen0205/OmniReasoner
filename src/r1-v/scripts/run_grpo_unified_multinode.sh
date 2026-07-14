#!/usr/bin/env bash
set -euo pipefail

# Public OmniReasoner GRPO launcher for multi-node training.
#
# Required:
#   MODEL_PATH: base/SFT checkpoint path.
#   UNIFIED_DATASET_PATH: unified RL JSON/JSONL dataset.
#   WORLD_SIZE/RANK/MASTER_ADDR or NNODES/NODE_RANK/MASTER_ADDR.
#
# Common optional knobs:
#   MASTER_PORT, NUM_GPUS_PER_NODE, RUN_NAME, OUTPUT_ROOT, OUTPUT_DIR,
#   REWARD_FUNCS, NUM_GENERATIONS, GRADIENT_ACCUMULATION_STEPS,
#   MAX_PROMPT_LENGTH, MAX_COMPLETION_LENGTH, DEEPSPEED_CONFIG,
#   WANDB_MODE, WANDB_PROJECT.
#
# Optional judge knobs:
#   OPEN_ENDED_JUDGE_BASE_URL, OPEN_ENDED_JUDGE_MODEL,
#   OPEN_ENDED_JUDGE_API_KEY, PROTOCOL_HEALTH_GATE,
#   PROTOCOL_HEALTH_USE_LLM, PROTOCOL_HEALTH_JUDGE_BASE_URL,
#   PROTOCOL_HEALTH_JUDGE_MODEL, PROTOCOL_HEALTH_JUDGE_API_KEY.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R1V_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${R1V_ROOT}/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-}"
UNIFIED_DATASET_PATH="${UNIFIED_DATASET_PATH:-}"

NNODES="${NNODES:-${WORLD_SIZE:-}}"
NODE_RANK="${NODE_RANK:-${RANK:-}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-29504}"
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-1}"

RUN_NAME="${RUN_NAME:-omnireasoner-grpo-unified-multinode}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${R1V_ROOT}/output}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}"
TRAIN_LOG_FILE="${TRAIN_LOG_FILE:-${OUTPUT_DIR}/train_node_${NODE_RANK:-unknown}.log}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-local_scripts/zero3_offload.json}"

REWARD_FUNCS="${REWARD_FUNCS:-accuracy format tool time}"
NUM_GENERATIONS="${NUM_GENERATIONS:-16}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-64000}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-4096}"
THINKER_MAX_NEW_TOKENS="${THINKER_MAX_NEW_TOKENS:-8192}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
SAVE_STEPS="${SAVE_STEPS:-200}"
BETA="${BETA:-0.0}"

OPEN_ENDED_JUDGE_BASE_URL="${OPEN_ENDED_JUDGE_BASE_URL:-${JUDGE_BASE_URL:-https://api.deepseek.com/v1}}"
OPEN_ENDED_JUDGE_MODEL="${OPEN_ENDED_JUDGE_MODEL:-${JUDGE_MODEL:-openai-compatible-judge}}"
OPEN_ENDED_JUDGE_TIMEOUT_S="${OPEN_ENDED_JUDGE_TIMEOUT_S:-120}"
OPEN_ENDED_JUDGE_MAX_RETRIES="${OPEN_ENDED_JUDGE_MAX_RETRIES:-2}"
REQUIRE_OPEN_ENDED_JUDGE="${REQUIRE_OPEN_ENDED_JUDGE:-0}"

PROTOCOL_HEALTH_GATE="${PROTOCOL_HEALTH_GATE:-false}"
PROTOCOL_HEALTH_USE_LLM="${PROTOCOL_HEALTH_USE_LLM:-false}"
PROTOCOL_HEALTH_JUDGE_BASE_URL="${PROTOCOL_HEALTH_JUDGE_BASE_URL:-https://api.deepseek.com/v1}"
PROTOCOL_HEALTH_JUDGE_MODEL="${PROTOCOL_HEALTH_JUDGE_MODEL:-openai-compatible-judge}"
PROTOCOL_HEALTH_JUDGE_TIMEOUT_S="${PROTOCOL_HEALTH_JUDGE_TIMEOUT_S:-60}"
PROTOCOL_HEALTH_JUDGE_MAX_RETRIES="${PROTOCOL_HEALTH_JUDGE_MAX_RETRIES:-1}"

if [[ -z "${MODEL_PATH}" || -z "${UNIFIED_DATASET_PATH}" ]]; then
  echo "Set MODEL_PATH and UNIFIED_DATASET_PATH before running." >&2
  exit 1
fi

if [[ -z "${NNODES}" || -z "${NODE_RANK}" || -z "${MASTER_ADDR}" ]]; then
  echo "Set WORLD_SIZE/RANK/MASTER_ADDR or NNODES/NODE_RANK/MASTER_ADDR for multi-node training." >&2
  exit 1
fi

if [[ ! -f "${UNIFIED_DATASET_PATH}" ]]; then
  echo "UNIFIED_DATASET_PATH not found: ${UNIFIED_DATASET_PATH}" >&2
  exit 1
fi

if [[ ! -f "${R1V_ROOT}/${DEEPSPEED_CONFIG}" ]]; then
  echo "DEEPSPEED_CONFIG not found under src/r1-v: ${DEEPSPEED_CONFIG}" >&2
  exit 1
fi

if [[ "${REQUIRE_OPEN_ENDED_JUDGE}" == "1" && -z "${OPEN_ENDED_JUDGE_API_KEY:-${DEEPSEEK_API_KEY:-${COMPASS_API_KEY:-}}}" ]]; then
  echo "Open-ended judge requires OPEN_ENDED_JUDGE_API_KEY, DEEPSEEK_API_KEY, or COMPASS_API_KEY." >&2
  exit 1
fi

if [[ "${PROTOCOL_HEALTH_GATE}" == "true" && "${PROTOCOL_HEALTH_USE_LLM}" == "true" && -z "${PROTOCOL_HEALTH_JUDGE_API_KEY:-${DEEPSEEK_API_KEY:-}}" ]]; then
  echo "Protocol health judge requires PROTOCOL_HEALTH_JUDGE_API_KEY or DEEPSEEK_API_KEY." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"

export MMINFO_PREFETCH="${MMINFO_PREFETCH:-0}"
export GRPO_DISABLE_ENTROPY="${GRPO_DISABLE_ENTROPY:-1}"
export OR_REUSE_STAGE1_MM_IN_STAGE2="${OR_REUSE_STAGE1_MM_IN_STAGE2:-1}"
export OR_REUSE_PROMPT_INPUTS_FOR_TRAJECTORY="${OR_REUSE_PROMPT_INPUTS_FOR_TRAJECTORY:-1}"
export OR_STAGE2_FORCE_TENSOR_ZOOM="${OR_STAGE2_FORCE_TENSOR_ZOOM:-1}"
export OR_GENERATION_BARRIER="${OR_GENERATION_BARRIER:-1}"
export OR_SKIP_BAD_PROMPT_ON_MM_ERROR="${OR_SKIP_BAD_PROMPT_ON_MM_ERROR:-1}"
export OR_SKIP_BAD_PROMPT_SYNC_BACKEND="${OR_SKIP_BAD_PROMPT_SYNC_BACKEND:-file}"
export OR_SKIP_BAD_PROMPT_SYNC_TIMEOUT_S="${OR_SKIP_BAD_PROMPT_SYNC_TIMEOUT_S:-300}"

export OMNI_AUDIO_CHECK_AUDIO_TRACK="${OMNI_AUDIO_CHECK_AUDIO_TRACK:-0}"
export OMNI_AUDIO_FAST_FFMPEG="${OMNI_AUDIO_FAST_FFMPEG:-1}"
export OMNI_AUDIO_DECODE_TIMEOUT_S="${OMNI_AUDIO_DECODE_TIMEOUT_S:-120}"
export OMNI_VIDEO_FAST_FFMPEG="${OMNI_VIDEO_FAST_FFMPEG:-0}"
export OMNI_VIDEO_DECODE_TIMEOUT_S="${OMNI_VIDEO_DECODE_TIMEOUT_S:-180}"
export OMNI_VIDEO_FFMPEG_THREADS="${OMNI_VIDEO_FFMPEG_THREADS:-2}"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export OMNI_VIDEO_RAISE_ON_READER_ERROR="${OMNI_VIDEO_RAISE_ON_READER_ERROR:-1}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-Omni-Reasoning}"
export WANDB_NAME="${WANDB_NAME:-${RUN_NAME}}"
REPORT_TO="${REPORT_TO:-wandb}"

export PYTHONPATH="${R1V_ROOT}/src:${REPO_ROOT}/src/qwen-omni-utils/src:${PYTHONPATH:-}"

cd "${R1V_ROOT}"

echo "OmniReasoner GRPO multi-node training"
echo "  model: ${MODEL_PATH}"
echo "  dataset: ${UNIFIED_DATASET_PATH}"
echo "  output: ${OUTPUT_DIR}"
echo "  rewards: ${REWARD_FUNCS}"
echo "  nnodes: ${NNODES}"
echo "  node_rank: ${NODE_RANK}"
echo "  master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "  log: ${TRAIN_LOG_FILE}"

exec > >(tee -a "${TRAIN_LOG_FILE}") 2>&1

torchrun --nproc_per_node "${NUM_GPUS_PER_NODE}" \
  --nnodes "${NNODES}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  src/open_r1/grpo.py \
  --unified_dataset_path "${UNIFIED_DATASET_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --model_name_or_path "${MODEL_PATH}" \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --temperature 1.0 \
  --top_p 0.95 \
  --reward_funcs ${REWARD_FUNCS} \
  --max_prompt_length "${MAX_PROMPT_LENGTH}" \
  --max_completion_length "${MAX_COMPLETION_LENGTH}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}" \
  --num_iterations 1 \
  --learning_rate "${LEARNING_RATE}" \
  --lr_scheduler_type cosine \
  --weight_decay 0.01 \
  --bf16 \
  --torch_dtype bfloat16 \
  --data_seed 42 \
  --logging_steps 1 \
  --gradient_checkpointing True \
  --attn_implementation flash_attention_2 \
  --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
  --run_name "${WANDB_NAME}" \
  --report_to "${REPORT_TO}" \
  --save_steps "${SAVE_STEPS}" \
  --beta "${BETA}" \
  --max_grad_norm 5 \
  --save_only_model false \
  --freeze_vision_modules true \
  --thinker_max_new_tokens "${THINKER_MAX_NEW_TOKENS}" \
  --open_ended_judge_base_url "${OPEN_ENDED_JUDGE_BASE_URL}" \
  --open_ended_judge_model "${OPEN_ENDED_JUDGE_MODEL}" \
  --open_ended_judge_timeout_s "${OPEN_ENDED_JUDGE_TIMEOUT_S}" \
  --open_ended_judge_max_retries "${OPEN_ENDED_JUDGE_MAX_RETRIES}" \
  --protocol_health_gate "${PROTOCOL_HEALTH_GATE}" \
  --protocol_health_use_llm "${PROTOCOL_HEALTH_USE_LLM}" \
  --protocol_health_judge_base_url "${PROTOCOL_HEALTH_JUDGE_BASE_URL}" \
  --protocol_health_judge_model "${PROTOCOL_HEALTH_JUDGE_MODEL}" \
  --protocol_health_judge_timeout_s "${PROTOCOL_HEALTH_JUDGE_TIMEOUT_S}" \
  --protocol_health_judge_max_retries "${PROTOCOL_HEALTH_JUDGE_MAX_RETRIES}" \
  --num_generations "${NUM_GENERATIONS}"
