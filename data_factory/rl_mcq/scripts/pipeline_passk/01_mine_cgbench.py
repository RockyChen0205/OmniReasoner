#!/usr/bin/env python3
"""
Purpose: Filter RL candidates from SFT CG-Bench samples that pass@k but fail pass@1.

Main logic:
- Read the SFT JSONL and only process dataset_type=cgbench
- Serially call omnireasoner_infer to generate up to num_generations completions
- Use A-Z single-letter exact match to judge correctness, with early-stop to reduce inference cost

Input:
- --input_path: SFT JSONL
- --model_path: OmniReasoner checkpoint
- --output_dir: Output directory

Output:
- filtered.jsonl: CG-Bench RL candidate samples
- judge.jsonl: pass@k/pass@1 inference trajectory per sample
- checkpoint.json: Resume state
- report.json: Summary statistics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rl_mcq.scripts.pipeline_passk.passk_common import (
    filter_sft_source,
    judge_mcq_letter,
)


DEFAULT_INPUT = Path(
    "data_factory/sft-cot/output/sft_unified.jsonl"
)


def build_inferencer(model_path: str, args: argparse.Namespace) -> Any:
    from omnireasoner_infer import OmniReasonerInfer

    return OmniReasonerInfer.from_pretrained(
        pretrained=model_path,
        device=args.device,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        max_new_tokens=args.max_new_tokens,
        use_audio_in_video=not args.no_audio_in_video,
        enable_timeanchor_patch=not args.disable_timeanchor_patch,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter SFT CG-Bench samples where pass@k succeeds but pass@1 fails."
    )
    parser.add_argument("--input_path", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model_path", required=True)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data_factory/rl_mcq/output/sft_cgbench_passk_not_pass1"),
    )
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=10240)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--disable_early_stop", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--disable_timeanchor_patch", action="store_true")
    parser.add_argument("--no_audio_in_video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inferencer = build_inferencer(args.model_path, args)
    report = filter_sft_source(
        input_path=args.input_path,
        output_dir=args.output_dir,
        dataset_type="cgbench",
        inferencer=inferencer,
        correctness_fn=judge_mcq_letter,
        num_generations=args.num_generations,
        generation_kwargs={
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
        },
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        early_stop=not args.disable_early_stop,
        max_retries=args.max_retries,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
