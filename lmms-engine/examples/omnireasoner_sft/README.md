# OmniReasoner SFT Examples

This directory provides the OmniReasoner cold-start SFT launcher for
`lmms-engine`. The launcher targets a single 8-GPU node and runs 2 epochs
under the standard OmniReasoner cold-start recipe.

## Files

- `run_omnireasoner_sft.sh` — torchrun launcher. Reads `MODEL_PATH`,
  `DATASET_PATH`, `OUTPUT_DIR` from the environment and starts training.
- `omnireasoner_sft_config.yaml` — training config. The three path-like
  fields use `/path/to/...` placeholders that the launcher overrides via
  the environment variables above (see the comments at the top of each
  file).

## Usage

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-Thinker-7B \
DATASET_PATH=/path/to/coldstart_sft.jsonl \
OUTPUT_DIR=/path/to/output/omnireasoner_sft \
bash examples/omnireasoner_sft/run_omnireasoner_sft.sh
```

## Optional knobs

| Variable          | Default                            | Purpose                                            |
| ----------------- | ---------------------------------- | -------------------------------------------------- |
| `NUM_GPUS`        | `8`                                | GPUs per node (`torchrun --nproc_per_node`).       |
| `CUDA_VISIBLE_DEVICES` | unset (all node GPUs)         | Restrict which physical GPUs are visible.          |
| `MASTER_PORT`     | `29500`                            | torchrun master port.                              |
| `WANDB_PROJECT`   | `omnireasoner_sft`                 | wandb project name.                                |
| `WANDB_NAME`      | `omnireasoner_sft_8gpu_e2`         | wandb run name.                                    |
| `WANDB_MODE`      | `disabled`                         | Set to `online` (and export `WANDB_API_KEY`) to enable. |
| `WANDB_API_KEY`   | unset                              | Required only when `WANDB_MODE=online`. Read by wandb directly, never by this script. |

## Dataset format

The launcher expects an SFT jsonl in the OmniReasoner-SFT schema (one record
per line). Each record contains `messages` (multi-turn conversation with
Stage-1 interval selection and Stage-2 zoomed-in re-read), `video_path`,
`audio_path`, `zoomin_interval`, `gt_intervals`, `correct_answer`, etc.

A reference dataset in this format is published at
[`Rocky131/OmniReasoner-SFT`](https://huggingface.co/datasets/Rocky131/OmniReasoner-SFT)
on Hugging Face. After downloading that repository, the
`configs/` directory inside it ships a launcher that is data-pinned to the
released media layout, including the `materialize_lmms_jsonl.py` helper that
rewrites repo-relative `media/...` paths into local absolute `file://` paths.

## Recipe

| Knob | Value | Notes |
| --- | --- | --- |
| GPUs | 8 × A100/H100 (80GB) | Single node. |
| `per_device_train_batch_size` | 2 | |
| `gradient_accumulation_steps` | 8 | |
| `global_batch_size` | 128 | = 2 × 8 × 8. |
| `num_train_epochs` | 2 | |
| `learning_rate` | 5e-6 | Cosine, warmup_ratio 0.03. |
| Optimizer | `adamw_torch_fused` | |
| Precision | bf16 | |
| Distributed | FSDP2, wrap `Qwen2_5OmniDecoderLayer` | `reshard_after_forward=false`. |
| Optim flags | `gradient_checkpointing`, `use_liger_kernel`, `use_rmpad` | |
| Visual encoder | Frozen (`freeze_modules: ["visual"]`) | |
| Stage-1 (fast) | `fps=1`, `max_frames=512`, `pixels=50176` | Global video overview. |
| Stage-2 (slow) | `fps=2`, `max_frames=60`, `pixels=100352` | Zoomed-in re-read on selected interval. |
| `force_two_stage_video_params` | `true` | Required so the per-stage params above are applied even when sample-level fields are missing. |
| Stage-2 short-circuit | `stage2_short_threshold_sec=60` | Skip slow re-read when selected interval is short. |
| Stage-2 audio | `stage2_audio_max_sec=60` | Cap on per-stage audio. |
| `use_audio_in_video` | `true` | Audio is extracted from the source video. |
| `enable_time_anchors` | `true` | Inject 2-second chunk timestamps. |