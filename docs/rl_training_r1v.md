# RL Training with src/r1-v

OmniReasoner RL training uses `src/r1-v/src/open_r1/grpo.py`.

Important areas:

- `dataset_schema.py`: unified RL schema validation.
- `dataset_protocol.py`: problem type normalization and label flattening.
- `unified_dataset.py`: JSON/JSONL dataset loader.
- `trainer/grpo_trainer.py`: GRPO trainer and two-stage rollout.
- `trainer/format_utils.py`: tag parser and strict format checks.
- `trainer/reward_utils.py`: MCQ and time IoU rewards.
- `trainer/open_ended_judge.py`: open-ended judge reward.
- `trainer/two_stage_policy.py`: stage transition and reward policy.

Use the public single-node template:

```bash
MODEL_PATH=/path/to/model \
UNIFIED_DATASET_PATH=/path/to/train.jsonl \
bash src/r1-v/scripts/run_grpo_unified_single_node.sh
```

Required variables:

```bash
MODEL_PATH=""
UNIFIED_DATASET_PATH=""
```

Optional variables cover the public training recipe without exposing internal
experiment scripts:

- `REWARD_FUNCS`: defaults to `accuracy format tool time`.
- `NUM_GENERATIONS`, `GRADIENT_ACCUMULATION_STEPS`, `MAX_PROMPT_LENGTH`, and
  `MAX_COMPLETION_LENGTH`: main GRPO rollout and memory knobs.
- `DEEPSPEED_CONFIG`: defaults to `local_scripts/zero3_offload.json`.
- `OPEN_ENDED_JUDGE_*`: OpenAI-compatible judge settings for open-ended
  samples. Set `OPEN_ENDED_JUDGE_MODEL` and an API key when your dataset uses
  open-ended judging.
- `PROTOCOL_HEALTH_*`: optional protocol-health reward gate settings.
  Set `PROTOCOL_HEALTH_JUDGE_MODEL` and an API key when enabling LLM-based
  protocol-health checks.
- `WANDB_MODE`, `WANDB_PROJECT`, and `RUN_NAME`: logging settings.

For scheduler or cluster launches, use:

```bash
MODEL_PATH=/path/to/model \
UNIFIED_DATASET_PATH=/path/to/train.jsonl \
WORLD_SIZE=2 RANK=0 MASTER_ADDR=host0 MASTER_PORT=29504 \
bash src/r1-v/scripts/run_grpo_unified_multinode.sh
```

`examples/rl/run_grpo_unified_template.sh` is only a minimal example wrapper
around the canonical single-node launcher.

The RL dataset must use the unified schema documented in `docs/schemas.md`.
