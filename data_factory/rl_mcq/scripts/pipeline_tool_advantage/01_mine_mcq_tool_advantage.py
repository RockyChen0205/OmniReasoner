#!/usr/bin/env python3
"""
Purpose: Mine MCQ samples where the tool path has advantage over direct answer as RL candidates.

Main logic:
- Run three types of OmniReasoner rollouts per sample: direct-only, forced-tool, free
- Compute direct_pass, forced_tool_pass, tool_valid_rate, free_tool_rate, and tool_advantage
- Stratify by default thresholds into tool_necessary/tool_helpful/direct_sufficient/tool_harmful/unresolved
- Incrementally write judge.jsonl, classified.jsonl, tool_needed.jsonl, checkpoint.json, report.json

Input:
- --input_path: unified MCQ JSONL
- --model_path: OmniReasoner checkpoint
- --output_dir: Output directory

Output:
- judge.jsonl: Three-type rollout trajectories and statistics per sample
- classified.jsonl: All samples with stratification labels
- tool_needed.jsonl: tool_necessary/tool_helpful subset
- checkpoint.json/report.json: Resume state and summary statistics
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from open_r1.two_stage.constants import FIRST_STAGE_PREFIX

from rl_mcq.scripts.prompts.protocol import ANSWER_RE, MCQ_SUFFIX


DIRECT_MODE = "direct"
FORCED_TOOL_MODE = "forced_tool"
FREE_MODE = "free"
TOOL_NEEDED_CLASSES = {"tool_necessary", "tool_helpful"}


DIRECT_CONSTRAINT = (
    "\n\nDiagnostic routing constraint:\n"
    "- You MUST answer directly in this turn.\n"
    "- Do NOT output <interval>.\n"
    "- Output <think>...</think><answer>X</answer> only.\n"
)

FORCED_TOOL_CONSTRAINT = (
    "\n\nDiagnostic routing constraint:\n"
    "- You MUST request one zoom interval in this turn.\n"
    "- Do NOT output the final <answer> in the first turn.\n"
    "- Output <think>...</think><interval>[start, end]</interval> only.\n"
)

TAG_RE = re.compile(r"</?(?:think|answer|interval)\b", re.IGNORECASE)


def read_jsonl(path: Path) -> Iterable[tuple[int, Dict[str, Any]]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if line:
                yield idx, json.loads(line)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"next_index": 0}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def reset_outputs(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def extract_answer_text(output: str) -> str:
    matches = ANSWER_RE.findall(str(output or ""))
    return matches[-1].strip() if matches else ""


def extract_single_letter_answer(output: str) -> str:
    answer = extract_answer_text(output).strip().upper()
    return answer if re.fullmatch(r"[A-Z]", answer) else ""


def tag_repetition_count(text: str) -> int:
    return len(TAG_RE.findall(str(text or "")))


def build_logged_trajectory(stage1_text: str, stage2_text: Optional[str], has_stage2: bool) -> str:
    if not has_stage2:
        return str(stage1_text or "")
    return f"{str(stage1_text or '')}\n<STAGE2>\n{str(stage2_text or '')}"


def make_mode_prompt(sample: Dict[str, Any], mode: str) -> str:
    problem = str(sample.get("problem") or "").strip()
    if mode == DIRECT_MODE:
        body = f"{DIRECT_CONSTRAINT}\n{problem}{MCQ_SUFFIX}"
    elif mode == FORCED_TOOL_MODE:
        body = f"{FORCED_TOOL_CONSTRAINT}\n{problem}{MCQ_SUFFIX}"
    elif mode == FREE_MODE:
        body = f"\n\n{problem}{MCQ_SUFFIX}"
    else:
        raise ValueError(f"unknown mode: {mode}")
    return f"{FIRST_STAGE_PREFIX}{body}"


def result_to_meta(output: Any) -> Dict[str, Any]:
    if hasattr(output, "final_output"):
        final_output = str(getattr(output, "final_output", "") or "")
        stage1_output = str(getattr(output, "stage1_output", "") or "")
        raw_stage2 = getattr(output, "stage2_output", None)
        stage2_output = None if raw_stage2 is None else str(raw_stage2)
        requested_zoom = bool(getattr(output, "requested_zoom", False))
        has_stage2 = bool(requested_zoom and stage2_output is not None)
        return {
            "final_output": final_output,
            "stage1_output": stage1_output,
            "stage2_output": stage2_output,
            "trajectory": build_logged_trajectory(stage1_output or final_output, stage2_output, has_stage2),
            "requested_zoom": requested_zoom,
            "has_stage2": has_stage2,
            "interval": getattr(output, "interval", None),
            "stage2_mode": str(getattr(output, "stage2_mode", "none")),
            "metadata": dict(getattr(output, "metadata", {}) or {}),
        }
    text = str(output or "")
    return {
        "final_output": text,
        "stage1_output": text,
        "stage2_output": None,
        "trajectory": text,
        "requested_zoom": "<interval>" in text,
        "has_stage2": False,
        "interval": None,
        "stage2_mode": "unknown",
        "metadata": {},
    }


def judge_attempt(output: Any, sample: Dict[str, Any], mode: str, generation_idx: int) -> Dict[str, Any]:
    meta = result_to_meta(output)
    pred = extract_single_letter_answer(meta["final_output"])
    gt = str(sample.get("correct_answer") or "").strip().upper()
    direct_interval_violation = bool(
        mode == DIRECT_MODE
        and (meta["requested_zoom"] or "<interval>" in meta["stage1_output"])
    )
    tool_valid = bool(
        mode in {FORCED_TOOL_MODE, FREE_MODE}
        and meta["requested_zoom"]
        and meta["has_stage2"]
        and bool(pred)
    )
    correct = bool(pred and pred == gt and not direct_interval_violation)
    meta.update(
        {
            "mode": mode,
            "generation_idx": int(generation_idx),
            "pred_answer": pred,
            "correct_answer": gt,
            "correct": correct,
            "has_answer": bool(pred),
            "direct_interval_violation": direct_interval_violation,
            "tool_valid": tool_valid,
            "tag_repetition": tag_repetition_count(meta["trajectory"]),
        }
    )
    return meta


def _call_with_retry(
    *,
    inferencer: Any,
    video_path: str,
    prompt: str,
    mode: str,
    generation_kwargs: Dict[str, Any],
    stage1_cache: Any,
    max_retries: int,
) -> Any:
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            if mode == DIRECT_MODE and hasattr(inferencer, "generate_stage1_only_result"):
                return inferencer.generate_stage1_only_result(
                    video_path=video_path,
                    prompt=prompt,
                    generation_kwargs=generation_kwargs,
                    stage1_cache=stage1_cache,
                )
            if hasattr(inferencer, "generate_result"):
                return inferencer.generate_result(
                    video_path=video_path,
                    prompt=prompt,
                    generation_kwargs=generation_kwargs,
                    stage1_cache=stage1_cache,
                )
            return inferencer.generate(
                video_path=video_path,
                prompt=prompt,
                generation_kwargs=generation_kwargs,
            )
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2.0 ** attempt, 8.0))
    raise RuntimeError(f"{mode} inference failed after {max_retries + 1} attempts") from last_error


def run_mode_attempts(
    *,
    sample: Dict[str, Any],
    inferencer: Any,
    mode: str,
    num_generations: int,
    generation_kwargs: Dict[str, Any],
    max_retries: int = 2,
) -> Dict[str, Any]:
    prompt = make_mode_prompt(sample, mode)
    stage1_cache = (
        inferencer.prepare_stage1_media(sample["path"], prompt)
        if hasattr(inferencer, "prepare_stage1_media")
        else None
    )
    attempts: List[Dict[str, Any]] = []
    for generation_idx in range(int(num_generations)):
        output = _call_with_retry(
            inferencer=inferencer,
            video_path=sample["path"],
            prompt=prompt,
            mode=mode,
            generation_kwargs=generation_kwargs,
            stage1_cache=stage1_cache,
            max_retries=max_retries,
        )
        attempts.append(judge_attempt(output, sample, mode, generation_idx))

    total = max(len(attempts), 1)
    correct_count = sum(1 for item in attempts if item["correct"])
    answer_count = sum(1 for item in attempts if item["has_answer"])
    tool_count = sum(1 for item in attempts if item["requested_zoom"])
    tool_valid_count = sum(1 for item in attempts if item["tool_valid"])
    violation_count = sum(1 for item in attempts if item["direct_interval_violation"])
    return {
        "mode": mode,
        "prompt": prompt,
        "num_generations": int(num_generations),
        "actual_generations": len(attempts),
        "correct_count": int(correct_count),
        "pass_rate": float(correct_count / total),
        "format_ok_rate": float(answer_count / total),
        "tool_rate": float(tool_count / total),
        "tool_valid_rate": float(tool_valid_count / total),
        "interval_violation_count": int(violation_count),
        "tag_repetition_mean": float(
            sum(int(item["tag_repetition"]) for item in attempts) / total
        ),
        "attempts": attempts,
    }


def classify_tool_advantage(
    *,
    direct_pass_rate: float,
    forced_tool_pass_rate: float,
    forced_tool_valid_rate: float,
    tool_advantage: float,
) -> str:
    if (
        direct_pass_rate <= 0.25
        and forced_tool_pass_rate >= 0.50
        and tool_advantage >= 0.25
        and forced_tool_valid_rate >= 0.50
    ):
        return "tool_necessary"
    if forced_tool_pass_rate >= direct_pass_rate + 0.25 and forced_tool_valid_rate >= 0.50:
        return "tool_helpful"
    if forced_tool_pass_rate + 0.125 < direct_pass_rate:
        return "tool_harmful"
    if direct_pass_rate >= 0.50 and tool_advantage < 0.25:
        return "direct_sufficient"
    return "unresolved"


def filter_sample_tool_advantage(
    *,
    sample: Dict[str, Any],
    inferencer: Any,
    direct_generations: int,
    forced_tool_generations: int,
    free_generations: int,
    generation_kwargs: Dict[str, Any],
    max_retries: int = 2,
) -> Dict[str, Any]:
    direct = run_mode_attempts(
        sample=sample,
        inferencer=inferencer,
        mode=DIRECT_MODE,
        num_generations=direct_generations,
        generation_kwargs=generation_kwargs,
        max_retries=max_retries,
    )
    forced_tool = run_mode_attempts(
        sample=sample,
        inferencer=inferencer,
        mode=FORCED_TOOL_MODE,
        num_generations=forced_tool_generations,
        generation_kwargs=generation_kwargs,
        max_retries=max_retries,
    )
    free = run_mode_attempts(
        sample=sample,
        inferencer=inferencer,
        mode=FREE_MODE,
        num_generations=free_generations,
        generation_kwargs=generation_kwargs,
        max_retries=max_retries,
    )
    tool_advantage = float(forced_tool["pass_rate"] - direct["pass_rate"])
    classification = classify_tool_advantage(
        direct_pass_rate=float(direct["pass_rate"]),
        forced_tool_pass_rate=float(forced_tool["pass_rate"]),
        forced_tool_valid_rate=float(forced_tool["tool_valid_rate"]),
        tool_advantage=tool_advantage,
    )
    return {
        "sample_id": sample.get("sample_id"),
        "path": sample.get("path"),
        "problem": sample.get("problem"),
        "problem_type": sample.get("problem_type"),
        "correct_answer": str(sample.get("correct_answer") or "").strip().upper(),
        "classification": classification,
        "metrics": {
            "direct_pass_rate": direct["pass_rate"],
            "forced_tool_pass_rate": forced_tool["pass_rate"],
            "forced_tool_valid_rate": forced_tool["tool_valid_rate"],
            "free_tool_rate": free["tool_rate"],
            "free_pass_rate": free["pass_rate"],
            "tool_advantage": tool_advantage,
        },
        "direct": direct,
        "forced_tool": forced_tool,
        "free": free,
    }


def make_classified_sample(sample: Dict[str, Any], judge: Dict[str, Any], judge_path: Path) -> Dict[str, Any]:
    out = dict(sample)
    out["tool_advantage_class"] = judge["classification"]
    out["tool_advantage_metrics"] = judge["metrics"]
    out["tool_advantage_judge_path"] = str(judge_path)
    return out


def filter_jsonl(
    *,
    input_path: Path,
    output_dir: Path,
    inferencer: Any,
    direct_generations: int = 8,
    forced_tool_generations: int = 8,
    free_generations: int = 4,
    generation_kwargs: Optional[Dict[str, Any]] = None,
    max_retries: int = 2,
    num_shards: int = 1,
    shard_index: int = 0,
    overwrite: bool = False,
) -> Dict[str, Any]:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    judge_path = output_dir / "judge.jsonl"
    classified_path = output_dir / "classified.jsonl"
    tool_needed_path = output_dir / "tool_needed.jsonl"
    report_path = output_dir / "report.json"
    checkpoint_path = output_dir / "checkpoint.json"
    if overwrite:
        reset_outputs([judge_path, classified_path, tool_needed_path, report_path, checkpoint_path])

    checkpoint = load_checkpoint(checkpoint_path)
    start_index = int(checkpoint.get("next_index", 0))
    generation_kwargs = dict(generation_kwargs or {})
    class_counts = Counter(checkpoint.get("classification_counts", {}))
    report = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "direct_generations": int(direct_generations),
        "forced_tool_generations": int(forced_tool_generations),
        "free_generations": int(free_generations),
        "num_shards": int(num_shards),
        "shard_index": int(shard_index),
        "start_index": start_index,
        "total": int(checkpoint.get("total", 0)),
        "errors": int(checkpoint.get("errors", 0)),
        "classification_counts": dict(class_counts),
    }

    for idx, sample in read_jsonl(input_path):
        if idx < start_index or idx % int(num_shards) != int(shard_index):
            continue
        try:
            judge = filter_sample_tool_advantage(
                sample=sample,
                inferencer=inferencer,
                direct_generations=direct_generations,
                forced_tool_generations=forced_tool_generations,
                free_generations=free_generations,
                generation_kwargs=generation_kwargs,
                max_retries=max_retries,
            )
            judge["sample_index"] = idx
            append_jsonl(judge_path, judge)
            class_counts[judge["classification"]] += 1
            classified = make_classified_sample(sample, judge, judge_path)
            append_jsonl(classified_path, classified)
            if judge["classification"] in TOOL_NEEDED_CLASSES:
                append_jsonl(tool_needed_path, classified)
        except Exception as exc:
            append_jsonl(
                judge_path,
                {
                    "sample_index": idx,
                    "sample_id": sample.get("sample_id"),
                    "path": sample.get("path"),
                    "problem": sample.get("problem"),
                    "error": repr(exc),
                    "classification": "error",
                },
            )
            report["errors"] += 1
            class_counts["error"] += 1

        report["total"] += 1
        report["classification_counts"] = dict(class_counts)
        checkpoint_payload = dict(report)
        checkpoint_payload["next_index"] = idx + 1
        write_json(checkpoint_path, checkpoint_payload)
        write_json(report_path, report)

    return report


def build_inferencer(model_path: str, args: argparse.Namespace) -> Any:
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
        description="Filter MCQ samples by direct vs forced-tool OmniReasoner advantage."
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--direct_generations", type=int, default=8)
    parser.add_argument("--forced_tool_generations", type=int, default=8)
    parser.add_argument("--free_generations", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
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
    generation_kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
    }
    report = filter_jsonl(
        input_path=args.input_path,
        output_dir=args.output_dir,
        inferencer=build_inferencer(args.model_path, args),
        direct_generations=args.direct_generations,
        forced_tool_generations=args.forced_tool_generations,
        free_generations=args.free_generations,
        generation_kwargs=generation_kwargs,
        max_retries=args.max_retries,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
