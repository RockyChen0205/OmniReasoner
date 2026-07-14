# SFT Training with lmms-engine

OmniReasoner SFT training uses the modified `lmms-engine/` framework.

Important areas:

- `lmms_engine/datasets/iterable/coldstart_sft_dataset.py`
- `lmms_engine/datasets/iterable/coldstart_two_stage_constants.py`
- `lmms_engine/datasets/processor/qwen2_5_omni_processor.py`
- `lmms_engine/models/qwen2_5_omni/`
- `lmms-engine/examples/omnireasoner_sft/`

Use the public template:

```bash
bash examples/sft_lmms_engine/run_omnireasoner_sft_template.sh
```

Required variables:

```bash
MODEL_PATH=""
DATASET_PATH=""
OUTPUT_DIR=""
```

The SFT input is an lmms-engine compatible JSONL exported from
`data_factory/sft-cot/scripts/50_*.py` (SFT merge and lmms-engine export).
