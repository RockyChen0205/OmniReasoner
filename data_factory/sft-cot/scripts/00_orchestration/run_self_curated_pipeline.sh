#!/bin/bash
# self_curated: full filter chain (leakage → hard → judge → fuse)
# Pipeline:
#   scripts/04_filter/self_curated_04_filter_leakage.py
#   scripts/04_filter/self_curated_04_filter.py
#   scripts/05_judge/self_curated_05_judge.py
#   scripts/06_fuse/self_curated_06_fuse.py
#
# Usage: set environment variables below (or export before invocation).

set -euo pipefail

INPUT_JSONL="${INPUT_JSONL:-data_factory/sft-cot/output/self_curated_hindsight/full.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "${INPUT_JSONL}")}"
SKIP_JUDGE="${SKIP_JUDGE:-false}"
JUDGE_MOCK="${JUDGE_MOCK:-false}"
JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-6}"
JUDGE_API_KEY="${JUDGE_API_KEY:-}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-}"
DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}"
DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "═══════════════════════════════════════════════════════════════════"
echo "  self_curated filter chain: leakage(04) → hard(04) → judge(05) → fuse(06)"
echo "═══════════════════════════════════════════════════════════════════"
echo "[INFO] INPUT_JSONL=${INPUT_JSONL}"
echo "[INFO] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[INFO] JUDGE_CONCURRENCY=${JUDGE_CONCURRENCY}"
echo "[INFO] JUDGE_MOCK=${JUDGE_MOCK}"

# Inherit judge credentials from DEEPSEEK_* if JUDGE_* not set.
if [[ -z "${JUDGE_API_KEY}" && -n "${DEEPSEEK_API_KEY}" ]]; then
  JUDGE_API_KEY="${DEEPSEEK_API_KEY}"
fi
if [[ -z "${JUDGE_BASE_URL}" && -n "${DEEPSEEK_BASE_URL}" ]]; then
  JUDGE_BASE_URL="${DEEPSEEK_BASE_URL}"
fi

if [[ "${SKIP_JUDGE}" != "true" && "${JUDGE_MOCK}" != "true" && -z "${JUDGE_API_KEY}" ]]; then
  echo "[ERROR] Judge API key is empty. Set JUDGE_API_KEY or DEEPSEEK_API_KEY."
  exit 1
fi

# ── Step 0: Leakage detection ────────────────────────────────────────────
echo ""
echo "══ Step 0: Leakage detection ══════════════════════════════════════"
python3 "${SCRIPT_DIR}/04_filter/self_curated_04_filter_leakage.py" \
  --input_jsonl "${INPUT_JSONL}" \
  --output_dir "${OUTPUT_DIR}"

LEAK_PASS="${OUTPUT_DIR}/leakage/leak_pass.ndjson"
if [[ ! -f "${LEAK_PASS}" ]]; then
  echo "[ERROR] leak_pass.ndjson not found"
  exit 1
fi

LEAK_PASS_SAMPLES="${OUTPUT_DIR}/leakage/leak_pass_samples.jsonl"
python3 -c "
import json
with open('${LEAK_PASS}') as f:
    for line in f:
        s = line.strip()
        if not s: continue
        obj = json.loads(s)
        sample = obj.get('sample', obj)
        print(json.dumps(sample, ensure_ascii=False))
" > "${LEAK_PASS_SAMPLES}"
LEAK_COUNT=$(wc -l < "${LEAK_PASS_SAMPLES}" | tr -d ' ')
echo "[INFO] Leak pass: ${LEAK_COUNT} samples → hard filter"

# ── Step 1: Hard rules ───────────────────────────────────────────────────
echo ""
echo "══ Step 1: Hard rules ═════════════════════════════════════════════"
python3 "${SCRIPT_DIR}/04_filter/self_curated_04_filter.py" \
  --input_jsonl "${LEAK_PASS_SAMPLES}" \
  --output_dir "${OUTPUT_DIR}" \
  ${MAX_SAMPLES:+--max_samples "${MAX_SAMPLES}"}

HARD_PASS="${OUTPUT_DIR}/hard/hard_pass.ndjson"
HARD_REJECT="${OUTPUT_DIR}/hard/hard_reject.ndjson"

if [[ ! -f "${HARD_PASS}" ]]; then
  echo "[WARN] hard_pass.ndjson not found; creating empty"
  mkdir -p "${OUTPUT_DIR}/hard"
  touch "${HARD_PASS}"
fi
if [[ ! -f "${HARD_REJECT}" ]]; then
  mkdir -p "${OUTPUT_DIR}/hard"
  touch "${HARD_REJECT}"
fi

HARD_PASS_COUNT=$(wc -l < "${HARD_PASS}" | tr -d ' ')
echo "[INFO] Hard pass: ${HARD_PASS_COUNT} samples → judge"

# ── Step 2: Judge ────────────────────────────────────────────────────────
JUDGE_CACHE="${OUTPUT_DIR}/05_judge/judge_cache.ndjson"
if [[ "${SKIP_JUDGE}" == "true" ]]; then
  echo ""
  echo "══ Step 2: Judge — SKIPPED ══════════════════════════════════════"
  mkdir -p "${OUTPUT_DIR}/judge"
  [[ -f "${JUDGE_CACHE}" ]] || touch "${JUDGE_CACHE}"
else
  echo ""
  echo "══ Step 2: Judge ══════════════════════════════════════════════════"
  JUDGE_ARGS=""
  if [[ "${JUDGE_MOCK}" == "true" ]]; then
    JUDGE_ARGS="--mock_mode"
  fi
  python3 "${SCRIPT_DIR}/05_judge/self_curated_05_judge.py" \
    --input_hard_pass_jsonl "${HARD_PASS}" \
    --output_dir "${OUTPUT_DIR}" \
    --concurrency "${JUDGE_CONCURRENCY}" \
    ${JUDGE_API_KEY:+--api_key "${JUDGE_API_KEY}"} \
    ${JUDGE_BASE_URL:+--base_url "${JUDGE_BASE_URL}"} \
    ${JUDGE_ARGS} \
    --resume
fi

# ── Step 3: Fuse ─────────────────────────────────────────────────────────
echo ""
echo "══ Step 3: Fuse ═══════════════════════════════════════════════════"

python3 "${SCRIPT_DIR}/06_fuse/self_curated_06_fuse.py" \
  --input_jsonl "${INPUT_JSONL}" \
  --hard_reject_jsonl "${HARD_REJECT}" \
  --hard_pass_jsonl "${HARD_PASS}" \
  --judge_cache_jsonl "${JUDGE_CACHE}" \
  --output_dir "${OUTPUT_DIR}"

echo ""
echo "═══════════════════════════════════════════════════════════════════"
echo "[DONE] self_curated filter chain complete → ${OUTPUT_DIR}/fused/"
echo "═══════════════════════════════════════════════════════════════════"
