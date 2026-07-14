"""
Purpose: Perform rejection-sampling filtering on composition open-ended MCQ unified data using omnireasoner_infer.

Main logic:
- Read the unified JSONL one by one and call the OmniReasoner two-stage inference interface for multiple samples
- Score group difficulty by multiple-choice correctness, retaining samples with reward signal
- Incrementally write filtered JSONL, judge JSONL, checkpoint/report metadata

Input:
- --input_path: Unified JSONL dataset
- --model_path: OmniReasoner SFT/RL checkpoint
- --output_dir: Output directory
- --num_generations: Number of samples per data point

Output:
- filtered.jsonl: Training sample bodies only
- judge.jsonl: Inference and judge metadata per sample
- checkpoint.json: Resume state
- report.json: Summary statistics
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional


DEFAULT_INPUT_PATH = Path(
    "data_factory/rl_mcq/output/composition_open_ended_mcq_rl_unified.jsonl"
)

TYPE_TEMPLATE = {
    "multiple_choice": (
        "\n\nAnswer format requirement (STRICT):\n"
        "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
        "- Use either: <think>...</think><answer>A</answer> OR <think>...</think><interval>[start, end]</interval>.\n"
        "- Final answer must be a single uppercase letter in <answer>.\n"
    ),
    "anomaly_detection": (
        "\n\nTask: Detect anomaly type and localize time range.\n"
        "Anomaly type MUST be one of: audio_only, video_only, both.\n"
        "Answer format (STRICT):\n"
        "- <think>...</think><answer>type=<audio_only|video_only|both>; interval=[<start>, <end>]</answer>\n"
        "- or <think>...</think><interval>[start, end]</interval> for zoom request.\n"
    ),
    "open_ended": (
        "\n\nAnswer format requirement (STRICT):\n"
        "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
        "- Use <think>...</think><answer>...</answer> for final answer.\n"
    ),
}


def make_infer_prompt(sample: Dict[str, Any]) -> str:
    problem = str(sample.get("problem", ""))
    problem_type = str(sample.get("problem_type", ""))
    return f"{problem}{TYPE_TEMPLATE.get(problem_type, '')}"


def _read_jsonl(path: Path) -> Iterable[tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            yield idx, json.loads(line)


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def extract_answer_text(output: str) -> str:
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", str(output), re.DOTALL)
    return matches[-1].strip() if matches else ""


def extract_mcq_letter(output: str) -> str:
    answer_text = extract_answer_text(output)
    if not answer_text:
        return ""
    answer = answer_text.strip().upper()
    return answer if re.fullmatch(r"[A-Z]", answer) else ""


def build_logged_trajectory(
    stage1_text: str,
    stage2_text: Optional[str] = None,
    include_stage2: bool = False,
) -> str:
    stage1_text = str(stage1_text or "")
    if not include_stage2:
        return stage1_text
    stage2_text = str(stage2_text or "")
    return f"{stage1_text}\n<STAGE2>\n{stage2_text}"


def judge_mcq(output: Any, correct_answer: str) -> Dict[str, Any]:
    if hasattr(output, "final_output"):
        text = str(output.final_output)
        metadata = dict(getattr(output, "metadata", {}) or {})
        requested_zoom = bool(getattr(output, "requested_zoom", False))
        interval = getattr(output, "interval", None)
        stage2_mode = str(getattr(output, "stage2_mode", "none"))
        stage1_output = str(getattr(output, "stage1_output", "") or "")
        stage2_raw = getattr(output, "stage2_output", None)
        stage2_output = None if stage2_raw is None else str(stage2_raw)
        has_stage2 = bool(requested_zoom and stage2_output is not None)
        trajectory = build_logged_trajectory(
            stage1_output or text,
            stage2_output,
            include_stage2=has_stage2,
        )
    else:
        text = str(output)
        metadata = {}
        requested_zoom = "<interval>" in text or "<|stage_sep|>" in text
        interval = None
        stage2_mode = "unknown"
        stage1_output = text
        stage2_output = None
        has_stage2 = False
        trajectory = text

    pred = extract_mcq_letter(text)
    gt = str(correct_answer or "").strip().upper()
    return {
        "pred_answer": pred,
        "correct_answer": gt,
        "correct": bool(pred and pred == gt),
        "has_answer": bool(pred),
        "requested_zoom": requested_zoom,
        "interval": interval,
        "stage2_mode": stage2_mode,
        "metadata": metadata,
        "trajectory": trajectory,
        "stage1_output": stage1_output,
        "stage2_output": stage2_output,
        "has_stage2": has_stage2,
        "raw_output": text,
    }


def _call_with_retry(
    inferencer: Any,
    sample: Dict[str, Any],
    generation_kwargs: Dict[str, Any],
    max_retries: int,
) -> Any:
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return inferencer.generate(
                video_path=sample["path"],
                prompt=sample["problem"],
                generation_kwargs=generation_kwargs,
            )
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            time.sleep(min(2.0 ** attempt, 8.0))
    raise RuntimeError(f"inference failed after {max_retries + 1} attempts") from last_error


def judge_sample(
    sample: Dict[str, Any],
    inferencer: Any,
    num_generations: int,
    generation_kwargs: Dict[str, Any],
    max_retries: int = 2,
) -> Dict[str, Any]:
    attempts: List[Dict[str, Any]] = []
    if hasattr(inferencer, "generate_group"):
        outputs = None
        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                infer_prompt = make_infer_prompt(sample)
                outputs = inferencer.generate_group(
                    video_path=sample["path"],
                    prompt=infer_prompt,
                    num_generations=num_generations,
                    generation_kwargs=generation_kwargs,
                )
                break
            except Exception as exc:
                last_error = exc
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"group inference failed after {max_retries + 1} attempts"
                    ) from last_error
                time.sleep(min(2.0 ** attempt, 8.0))
        iterable_outputs = list(outputs or [])
    else:
        iterable_outputs = [
            _call_with_retry(
                inferencer,
                {**sample, "problem": make_infer_prompt(sample)},
                generation_kwargs,
                max_retries,
            )
            for _ in range(int(num_generations))
        ]

    for generation_idx, output in enumerate(iterable_outputs):
        judged = judge_mcq(output, sample.get("correct_answer"))
        judged["generation_idx"] = generation_idx
        attempts.append(judged)

    correct_count = sum(1 for item in attempts if item["correct"])
    format_ok_count = sum(1 for item in attempts if item["has_answer"])
    zoom_count = sum(1 for item in attempts if item["requested_zoom"])
    return {
        "path": sample.get("path"),
        "problem": sample.get("problem"),
        "infer_prompt": make_infer_prompt(sample),
        "problem_type": sample.get("problem_type"),
        "correct_answer": str(sample.get("correct_answer", "")).strip().upper(),
        "num_generations": int(num_generations),
        "correct_count": int(correct_count),
        "pass_rate": float(correct_count / max(int(num_generations), 1)),
        "format_ok_rate": float(format_ok_count / max(int(num_generations), 1)),
        "zoom_rate": float(zoom_count / max(int(num_generations), 1)),
        "attempts": attempts,
    }


def should_keep_judge(
    judge: Dict[str, Any],
    min_correct: int,
    max_correct: Optional[int],
) -> bool:
    correct_count = int(judge["correct_count"])
    if correct_count < int(min_correct):
        return False
    if max_correct is not None and correct_count > int(max_correct):
        return False
    return True


def make_sample_id(sample_index: int) -> str:
    return f"composition_rl_{int(sample_index):08d}"


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"next_index": 0}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _reset_outputs(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def filter_jsonl(
    *,
    input_path: Path,
    output_path: Path,
    judge_path: Path,
    report_path: Path,
    checkpoint_path: Path,
    inferencer: Any,
    num_generations: int = 8,
    min_correct: int = 1,
    max_correct: Optional[int] = None,
    generation_kwargs: Optional[Dict[str, Any]] = None,
    max_retries: int = 2,
    num_shards: int = 1,
    shard_index: int = 0,
    overwrite: bool = False,
) -> Dict[str, Any]:
    input_path = Path(input_path)
    output_path = Path(output_path)
    judge_path = Path(judge_path)
    report_path = Path(report_path)
    checkpoint_path = Path(checkpoint_path)
    num_shards = int(num_shards)
    shard_index = int(shard_index)
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard_index must satisfy 0 <= shard_index < num_shards")

    if max_correct is None:
        max_correct = int(num_generations) - 1
    if overwrite:
        _reset_outputs([output_path, judge_path, report_path, checkpoint_path])

    checkpoint = _load_checkpoint(checkpoint_path)
    start_index = int(checkpoint.get("next_index", 0))
    report = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "judge_path": str(judge_path),
        "num_generations": int(num_generations),
        "min_correct": int(min_correct),
        "max_correct": int(max_correct),
        "num_shards": num_shards,
        "shard_index": shard_index,
        "start_index": start_index,
        "total": int(checkpoint.get("total", 0)),
        "kept": int(checkpoint.get("kept", 0)),
        "rejected": int(checkpoint.get("rejected", 0)),
        "errors": int(checkpoint.get("errors", 0)),
    }
    generation_kwargs = dict(generation_kwargs or {})

    for idx, sample in _read_jsonl(input_path):
        if idx < start_index:
            continue
        if idx % num_shards != shard_index:
            continue

        try:
            sample_id = make_sample_id(idx)
            judge = judge_sample(
                sample=sample,
                inferencer=inferencer,
                num_generations=num_generations,
                generation_kwargs=generation_kwargs,
                max_retries=max_retries,
            )
            keep = should_keep_judge(judge, min_correct, max_correct)
            judge["sample_index"] = idx
            judge["sample_id"] = sample_id
            judge["keep"] = keep
            _append_jsonl(judge_path, judge)
            if keep:
                output_sample = dict(sample)
                output_sample["sample_id"] = sample_id
                _append_jsonl(output_path, output_sample)
                report["kept"] += 1
            else:
                report["rejected"] += 1
        except Exception as exc:
            error_payload = {
                "sample_index": idx,
                "path": sample.get("path"),
                "problem": sample.get("problem"),
                "error": repr(exc),
                "keep": False,
            }
            _append_jsonl(judge_path, error_payload)
            report["errors"] += 1

        report["total"] += 1
        checkpoint_payload = dict(report)
        checkpoint_payload["next_index"] = idx + 1
        _write_json(checkpoint_path, checkpoint_payload)
        _write_json(report_path, report)

    return report


def build_inferencer(model_path: str, args: argparse.Namespace):
    from omnireasoner_infer import OmniReasonerInfer

    return OmniReasonerInfer.from_pretrained(
        pretrained=model_path,
        device=args.device,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        fast_fps=args.fast_fps,
        fast_max_frames=args.fast_max_frames,
        fast_max_pixels=args.fast_max_pixels,
        slow_fps=args.slow_fps,
        slow_max_frames=args.slow_max_frames,
        slow_max_pixels=args.slow_max_pixels,
        max_new_tokens=args.max_new_tokens,
        use_audio_in_video=not args.no_audio_in_video,
        enable_timeanchor_patch=not args.disable_timeanchor_patch,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter composition open-ended MCQ RL unified JSONL with omnireasoner_infer rejection sampling.",
    )
    parser.add_argument("--input_path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--min_correct", type=int, default=1)
    parser.add_argument("--max_correct", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=10240)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--disable_timeanchor_patch", action="store_true")
    parser.add_argument("--fast_fps", type=float, default=1)
    parser.add_argument("--fast_max_frames", type=int, default=512)
    parser.add_argument("--fast_max_pixels", type=int, default=50176)
    parser.add_argument("--slow_fps", type=float, default=2)
    parser.add_argument("--slow_max_frames", type=int, default=60)
    parser.add_argument("--slow_max_pixels", type=int, default=100352)
    parser.add_argument("--no_audio_in_video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inferencer = build_inferencer(args.model_path, args)
    generation_kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
    }
    report = filter_jsonl(
        input_path=args.input_path,
        output_path=args.output_dir / "filtered.jsonl",
        judge_path=args.output_dir / "judge.jsonl",
        report_path=args.output_dir / "report.json",
        checkpoint_path=args.output_dir / "checkpoint.json",
        inferencer=inferencer,
        num_generations=args.num_generations,
        min_correct=args.min_correct,
        max_correct=args.max_correct,
        generation_kwargs=generation_kwargs,
        max_retries=args.max_retries,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
