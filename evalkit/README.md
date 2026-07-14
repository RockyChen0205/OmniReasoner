# OmniReasoner Evalkit

`evalkit/` contains project-level evaluation runners and paper-figure helpers
that do not fit cleanly into `lmms-eval` task YAMLs.

Use `lmms-eval/` as the primary benchmark runner when a benchmark is already
supported there. Use `evalkit/` for OmniReasoner-specific benchmark reports,
checkpointed prediction JSONL files, Charades-STA temporal grounding, and
attention-rollout assets shown in the paper.

## Main Entry Points

- `eval_omnireasoner_benchmarks.py`: evaluates OmniBench, OmniVideoBench,
  Daily-Omni, LVOmniBench, and TraceAV-Bench with `omnireasoner_infer`.
- `eval_charades_sta_grounding.py`: evaluates Charades-STA temporal grounding
  and reports R@1 at temporal IoU thresholds plus mIoU.
- `visualize_zoom_attention_rollout.py`: runs attention rollout on selected
  prediction records and exports paper-facing PNG heatmaps plus per-case JSON
  metadata.

## Inference Dependency

Evalkit uses the public inference API in:

```text
src/r1-v/src/omnireasoner_infer/
```

Set `PYTHONPATH` so both the repo root and `src/r1-v/src` are importable:

```bash
export PYTHONPATH="$(pwd):$(pwd)/src/r1-v/src:${PYTHONPATH:-}"
```

## Example

```bash
python evalkit/eval_omnireasoner_benchmarks.py \
  --benchmark omnivideobench \
  --input_file /path/to/OmniVideoBench/data.parquet \
  --video_dir /path/to/OmniVideoBench/videos \
  --model_path /path/to/OmniReasoner-checkpoint \
  --output_dir evalkit/output/omnivideobench
```

Generated outputs such as `predictions.jsonl`, `report.json`, and logs belong
under `evalkit/output/` and are not part of the source release.

## Tests

Evalkit tests live under `evalkit/tests/`. They are no-model contract tests for
the benchmark loaders, output writers, and scoring helpers.

Run them from the repository root with:

```bash
PYTHONPATH=src/r1-v/src:. python -m unittest discover evalkit/tests
```
