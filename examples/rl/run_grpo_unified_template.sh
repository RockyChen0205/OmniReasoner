#!/usr/bin/env bash
set -euo pipefail

# Minimal example wrapper for the canonical single-node launcher.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
exec bash "${REPO_ROOT}/src/r1-v/scripts/run_grpo_unified_single_node.sh" "$@"
