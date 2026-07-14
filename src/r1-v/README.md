# OmniReasoner RL

This package contains the OmniReasoner GRPO/RL training code. It is adapted
from the open-source R1-V project and extended with OmniReasoner unified data,
two-stage long-video rollout, and two-stage inference support.

The public entry point is:

```bash
python -m open_r1.grpo --help
```

## Main Modules

- `open_r1/grpo.py`: GRPO training entry point for the unified RL dataset.
- `open_r1/unified_dataset.py`: JSON/JSONL loader for the unified dataset.
- `open_r1/dataset_schema.py`: schema validation for RL records.
- `open_r1/dataset_protocol.py`: problem-type and label normalization.
- `open_r1/trainer/grpo_trainer.py`: OmniReasoner GRPO trainer with two-stage rollout.
- `open_r1/trainer/format_utils.py`: strict `<think>`, `<interval>`, and `<answer>` parsing.
- `open_r1/trainer/reward_utils.py`: MCQ, open-ended, and temporal rewards.
- `open_r1/two_stage/constants.py`: shared prompt and fast/slow video defaults.
- `omnireasoner_infer/`: public two-stage inference API used by evalkit and data mining.

## Dataset Contract

Training expects the unified RL schema documented in `../../docs/schemas.md`.
Pass the dataset with:

```bash
python -m open_r1.grpo \
  --model_name_or_path /path/to/model \
  --unified_dataset_path /path/to/train.jsonl \
  --output_dir /path/to/output
```

Public launch scripts live under `scripts/`.

Recommended entry points:

```bash
# Single-node training.
MODEL_PATH=/path/to/model \
UNIFIED_DATASET_PATH=/path/to/train.jsonl \
bash src/r1-v/scripts/run_grpo_unified_single_node.sh

# Multi-node training, using scheduler-provided WORLD_SIZE/RANK/MASTER_ADDR.
MODEL_PATH=/path/to/model \
UNIFIED_DATASET_PATH=/path/to/train.jsonl \
bash src/r1-v/scripts/run_grpo_unified_multinode.sh
```

The launchers are canonical public recipes. They intentionally replace the
private experiment-script history with configurable environment variables for
reward functions, generation count, DeepSpeed, judge settings, logging, and
distributed setup.

## Tests

The tests in `tests/` are lightweight public contract tests. They do not run
full model training and do not require model checkpoints. They cover:

- unified RL dataset schema and migration helpers
- two-stage prompt, format, and sampling constants
- reward utilities and protocol-health checks
- GRPO entry-point arguments and launcher contracts
- the public `omnireasoner_infer` API

Run them from the repository root with:

```bash
PYTHONPATH=src/r1-v/src:. python -m unittest discover src/r1-v/tests
```

Full GRPO training, model loading, and distributed rollout checks require the
runtime dependencies and are exercised through the launch scripts under
`scripts/`.
