# `data_factory/rl_mcq/`

MCQ (multiple-choice) RL data-mining pipeline. Produces the unified training
mix that `lmms-engine` consumes for RL/GRPO.

## Pipeline overview

The pipeline is **three independent sub-pipelines**, not a single linear
sequence. Each sub-pipeline answers a different question about whether a
training sample is worth keeping for RL:

| Sub-pipeline | Selection criterion | Output |
|---|---|---|
| `pipeline_passk/` | **pass@k hits but pass@1 misses** — the model *can* answer correctly, but its single-shot rate is low. These samples have a learnable reward signal. | `filtered.jsonl` of CG-Bench / FineVideo samples |
| `pipeline_rejection_sample/` | **Rejection sampling** on composition open-ended MCQ — keep samples where the model is sometimes correct and sometimes not (i.e. has a non-zero reward variance). Optionally reviewed by a CoT-quality judge. | After merging with passk outputs, the final mixed RL JSONL |
| `pipeline_tool_advantage/` | **Tool advantage mining** — compare direct-only / forced-tool / free-mode rollouts; keep samples where the tool (zoom-in) trajectory has a clear advantage over direct answer. Optionally reviewed by an evidence-quality judge. | A standalone v1-schema JSONL of `tool_necessary` / `tool_helpful` samples |

The first two are joined in `pipeline_rejection_sample/` (stage 3 / 4 merge).
The third is independent and runs in parallel.

```
pipeline_passk/            ┐
                            ├─→ pipeline_rejection_sample/03_merge_with_cgbench.py
                            │       → pipeline_rejection_sample/04_merge_with_finevideo.py
                            │           → final mixed RL JSONL
                            │
pipeline_rejection_sample/  ┘
                            (01_mine feeds both the judge and the final mix)

pipeline_tool_advantage/    ──→ standalone tool_necessary/tool_helpful JSONL
        (independent;
         01_mine → 02_judge → 03_export)
```

## Layout

```
scripts/
├── README.md                       (this file)
├── prompts/
│   └── protocol.py                 single source of truth for MCQ_SUFFIX / OPEN_ENDED_SUFFIX / ANSWER_RE
│
├── pipeline_passk/                 pass@k ∖ pass@1 mining
│   ├── 01_mine_cgbench.py          CG-Bench MCQ, A-Z letter scoring, early-stop
│   ├── 01_mine_finevideo.py        FineVideo open-ended, DeepSeek semantic judge, early-stop
│   └── passk_common.py             shared pass@k logic + DeepSeek open-ended judge
│
├── pipeline_rejection_sample/      composition open-ended rejection sampling
│   ├── 01_mine_composition.py      multi-sample rollout; keep samples with non-zero reward variance
│   ├── 02_judge_cot_quality.py     DeepSeek LLM-as-judge on correct trajectories (quality / grounding / tool-use)
│   ├── 03_merge_with_cgbench.py    merge composition keep + pipeline_passk CG-Bench candidates
│   └── 04_merge_with_finevideo.py  merge above + pipeline_passk FineVideo candidates → final mix
│
└── pipeline_tool_advantage/        MCQ tool-vs-direct advantage mining
    ├── 01_mine_mcq_tool_advantage.py  three-mode rollout (direct / forced_tool / free); stratify
    ├── 02_judge_evidence.py           DeepSeek: did the kept trajectory actually use zoom evidence?
    └── 03_export.py                   write v1-schema JSONL of tool_necessary / tool_helpful samples
```

## Input data (gitignored)

All inputs are produced by upstream stages and live in their `output/`
directories at runtime; they are **not** committed to the repository.

| Sub-pipeline | Reads | Source |
|---|---|---|
| `pipeline_passk/01_mine_cgbench` | Unified SFT JSONL | `data_factory/sft-cot/output/sft_unified.jsonl` (filter `dataset_type=cgbench`) |
| `pipeline_passk/01_mine_finevideo` | Same | Same (filter `dataset_type=finevideo_online_tooluse`) |
| `pipeline_rejection_sample/01_mine_composition` | Unified MCQ JSONL | `data_factory/sft-cot/output/composition_open_ended_mcq_rl_unified.jsonl` |
| `pipeline_rejection_sample/02_judge_cot_quality` | `pipeline_rejection_sample/01_mine_composition/judge.jsonl` + `filtered.jsonl` | as produced |
| `pipeline_rejection_sample/03_merge_with_cgbench` | composition keep + CG-Bench passk | from prior stages |
| `pipeline_rejection_sample/04_merge_with_finevideo` | above + FineVideo passk | from prior stages |
| `pipeline_tool_advantage/01_mine_mcq_tool_advantage` | Unified MCQ JSONL | `data_factory/sft-cot/output/composition_open_ended_mcq_rl_unified.jsonl` |
| `pipeline_tool_advantage/02_judge_evidence` | `01_mine` judge.jsonl | as produced |
| `pipeline_tool_advantage/03_export` | `01_mine` classified.jsonl + `02_judge` evidence_judged.jsonl | as produced |

The composition MCQ artifacts themselves are produced by
`data_factory/video_construction/composition/qa_to_mcq/qa_to_mcq_text_converter_async.py`
from `data_factory/miscs/metadata.json` (FineVideo scene annotations).

## Output data (gitignored)

Each script writes to `data_factory/rl_mcq/output/<sub_pipeline>_<stage>/`.
The final unified RL mix is the output of `pipeline_rejection_sample/04_merge_with_finevideo`.
The standalone tool-advantage set is the output of `pipeline_tool_advantage/03_export`.

All output records use the unified v1 schema (see `prompts/protocol.py` and
the canonical field layout in `pipeline_tool_advantage/03_export.py`).

## Conventions

- All scripts are CLI-driven with `argparse`. No module-level constants override
  user config silently.
- All paths are repo-relative. Pass `--input_path` / `--output_dir` explicitly
  when deviating from defaults.
- API keys come from environment variables: `DEEPSEEK_API_KEY` for LLM judging.
- Prompt-protocol constants (MCQ suffix, open-ended suffix, answer regex) are
  in `prompts/protocol.py`. Do not duplicate them per-script.

## Running the pipeline

The two main sub-pipelines can run independently. `pipeline_passk/` produces
candidates that `pipeline_rejection_sample/` consumes in stages 3 and 4, so
run `pipeline_passk/` first if you need the merged final mix.

```bash
# --- pipeline_passk/ ---
python -m rl_mcq.scripts.pipeline_passk.01_mine_cgbench \
    --model_path /path/to/omnireasoner_checkpoint \
    --output_dir data_factory/rl_mcq/output/cgbench_passk

python -m rl_mcq.scripts.pipeline_passk.01_mine_finevideo \
    --model_path /path/to/omnireasoner_checkpoint \
    --output_dir data_factory/rl_mcq/output/finevideo_passk

# --- pipeline_rejection_sample/ ---
python -m rl_mcq.scripts.pipeline_rejection_sample.01_mine_composition \
    --model_path /path/to/omnireasoner_checkpoint \
    --output_dir data_factory/rl_mcq/output/composition_rejection

# Optional: review CoT quality of correct trajectories
python -m rl_mcq.scripts.pipeline_rejection_sample.02_judge_cot_quality \
    --input_roots data_factory/rl_mcq/output/composition_rejection \
    --output_dir data_factory/rl_mcq/output/composition_cot_quality

# Merge with passk outputs
python -m rl_mcq.scripts.pipeline_rejection_sample.03_merge_with_cgbench \
    --composition_path data_factory/rl_mcq/output/composition_rejection/filtered.jsonl \
    --cgbench_output_dir data_factory/rl_mcq/output/cgbench_passk \
    --output_path data_factory/rl_mcq/output/rl_mix_composition_plus_cgbench.jsonl

python -m rl_mcq.scripts.pipeline_rejection_sample.04_merge_with_finevideo \
    --base_mix_path data_factory/rl_mcq/output/rl_mix_composition_plus_cgbench.jsonl \
    --finevideo_path data_factory/rl_mcq/output/finevideo_passk/filtered.jsonl \
    --output_path data_factory/rl_mcq/output/rl_mix_main.jsonl

# --- pipeline_tool_advantage/ (independent) ---
python -m rl_mcq.scripts.pipeline_tool_advantage.01_mine_mcq_tool_advantage \
    --input_path data_factory/sft-cot/output/composition_open_ended_mcq_rl_unified.jsonl \
    --model_path /path/to/omnireasoner_checkpoint \
    --output_dir data_factory/rl_mcq/output/mcq_tool_advantage

python -m rl_mcq.scripts.pipeline_tool_advantage.02_judge_evidence \
    --input_path data_factory/rl_mcq/output/mcq_tool_advantage/judge.jsonl \
    --output_dir data_factory/rl_mcq/output/mcq_tool_advantage_evidence

python -m rl_mcq.scripts.pipeline_tool_advantage.03_export \
    --input_dir data_factory/rl_mcq/output/mcq_tool_advantage_evidence \
    --output_path data_factory/rl_mcq/output/rl_export.jsonl
```
