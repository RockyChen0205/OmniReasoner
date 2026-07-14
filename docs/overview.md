# OmniReasoner Overview

OmniReasoner is organized as the research system actually runs:

```text
raw video / QA assets
        |
        v
data_factory
        |
        +--> SFT JSONL
        |         |
        |         v
        |    lmms-engine SFT
        |
        +--> unified RL JSONL
                  |
                  v
             src/r1-v GRPO
                  |
                  v
             lmms-eval / evalkit
```

The central model behavior is two-stage reasoning. Stage 1 scans the full
video and either answers directly or requests a zoom interval. Stage 2 receives
the full video plus a zoom clip and emits the final answer.

## Public Components

- `data_factory`: all dataset construction logic, including `sft-cot`.
- `lmms-engine`: SFT training framework with OmniReasoner SFT dataset support.
- `src/r1-v`: GRPO/RL training code and unified RL schema.
- `lmms-eval`: main benchmark evaluation framework with Qwen2.5-Omni two-stage support.
- `evalkit`: additional benchmark runner scripts for OmniReasoner checkpoints.

## Non-goals

- This open-source layout does not vendor private datasets or checkpoints.
- It does not merge lmms-engine, lmms-eval, and RL code into one CLI.
- It does not include generated JSONL datasets or benchmark prediction outputs.
