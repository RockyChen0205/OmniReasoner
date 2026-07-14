# Evaluation with lmms-eval

The main OmniReasoner evaluation path uses the modified `lmms-eval/` framework.

Important areas:

- `lmms_eval/models/simple/qwen2_5_omni_two_stage.py`
- `lmms_eval/two_stage/`
- `custom_tasks/*.example.yaml`

Use the public template:

```bash
bash examples/eval_lmms_eval/run_qwen2_5_omni_two_stage_template.sh
```

Required variables:

```bash
MODEL_PATH=""
TASK_NAME=""
INCLUDE_PATH=""
OUTPUT_PATH=""
```

`evalkit/` is kept as an additional benchmark runner for OmniReasoner-specific
reports and checkpointed prediction JSONL outputs.
