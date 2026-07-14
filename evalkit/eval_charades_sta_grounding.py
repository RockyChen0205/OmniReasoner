#!/usr/bin/env python3
"""
Evaluate OmniReasonerInfer on Charades-STA temporal grounding.

The evaluator uses the same public inference interface as the existing evalkit
benchmarks: OmniReasonerInfer.from_pretrained(...).generate_result(video_path,
prompt, generation_kwargs). It scores the predicted temporal interval against
Charades-STA ground truth using R@1 at temporal IoU thresholds and mIoU.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_DATASET_DIR = Path("/path/to/CharadesSTA-test")
DEFAULT_MODEL_PATH = Path("/path/to/OmniReasoner-checkpoint")
STAGE_SEPARATOR = "\n<|stage_sep|>\n"


@dataclass
class CharadesSTAItem:
    sample_id: str
    item_index: int
    video_id: str
    video_path: str
    query: str
    gt_start: float
    gt_end: float
    duration: Optional[float]
    metadata: Dict[str, Any]


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _reset_outputs(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return _read_json(path)
    except Exception:
        return {}


def _resolve_annotation_file(dataset_dir: Path, input_file: Optional[Path]) -> Path:
    if input_file is not None:
        return Path(input_file)
    candidates = [
        dataset_dir / "charades_sta_test.txt",
        dataset_dir / "Charades_sta_test.txt",
        dataset_dir / "annotations" / "charades_sta_test.txt",
        dataset_dir / "annotations" / "Charades_sta_test.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _resolve_duration_file(dataset_dir: Path, duration_file: Optional[Path]) -> Optional[Path]:
    if duration_file is not None:
        return Path(duration_file)
    candidates = [
        dataset_dir / "Charades_duration.json",
        dataset_dir / "charades_duration.json",
        dataset_dir / "annotations" / "Charades_duration.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _duration_map(path: Optional[Path]) -> Dict[str, float]:
    if path is None or not path.exists():
        return {}
    data = _read_json(path)
    return {str(key): float(value) for key, value in dict(data).items()}


def _locate_video(video_dir: Path, dataset_dir: Path, video_id: str) -> Path:
    candidates = [
        video_dir / f"{video_id}.mp4",
        video_dir / "videos" / f"{video_id}.mp4",
        dataset_dir / "videos" / f"{video_id}.mp4",
        dataset_dir / f"{video_id}.mp4",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_charades_sta_items(
    dataset_dir: Path,
    input_file: Optional[Path],
    video_dir: Optional[Path],
    duration_file: Optional[Path],
) -> List[CharadesSTAItem]:
    dataset_dir = Path(dataset_dir)
    video_dir = Path(video_dir) if video_dir is not None else dataset_dir / "videos"
    annotation_file = _resolve_annotation_file(dataset_dir, input_file)
    durations = _duration_map(_resolve_duration_file(dataset_dir, duration_file))
    if not annotation_file.exists():
        raise FileNotFoundError(f"Charades-STA annotation file not found: {annotation_file}")

    items: List[CharadesSTAItem] = []
    with annotation_file.open("r", encoding="utf-8") as f:
        for raw_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if "##" not in line:
                raise ValueError(f"Malformed Charades-STA line {raw_index + 1}: {line}")
            left, query = line.split("##", 1)
            parts = left.split()
            if len(parts) < 3:
                raise ValueError(f"Malformed Charades-STA line {raw_index + 1}: {line}")
            video_id = parts[0]
            gt_start = float(parts[1])
            gt_end = float(parts[2])
            duration = durations.get(video_id)
            sample_id = f"charades_sta:{video_id}:{raw_index}"
            items.append(
                CharadesSTAItem(
                    sample_id=sample_id,
                    item_index=len(items),
                    video_id=video_id,
                    video_path=str(_locate_video(video_dir, dataset_dir, video_id)),
                    query=query.strip(),
                    gt_start=gt_start,
                    gt_end=gt_end,
                    duration=duration,
                    metadata={
                        "annotation_file": str(annotation_file),
                        "raw_line_index": raw_index,
                        "gt_length": max(0.0, gt_end - gt_start),
                    },
                )
            )
    return items


def build_prompt(item: CharadesSTAItem) -> str:
    duration_text = (
        f"The video duration is {item.duration:.2f} seconds.\n"
        if item.duration is not None
        else ""
    )
    return (
        "You are given a video with audio. Locate the temporal segment that best "
        "matches the sentence.\n\n"
        f"{duration_text}"
        f"Sentence:\n{item.query}\n\n"
        "Answer format requirement (STRICT):\n"
        "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
        "- Use exactly: <think>...</think><interval>[start, end]</interval>.\n"
        "- The interval start and end must be in seconds from the beginning of the video.\n"
    )


def _extract_intervals(text: Any) -> List[List[float]]:
    intervals: List[List[float]] = []
    for match in re.finditer(r"<interval>\s*(.*?)\s*</interval>", str(text or ""), re.DOTALL):
        numbers = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", match.group(1))
        if len(numbers) < 2:
            continue
        try:
            start, end = float(numbers[0]), float(numbers[1])
        except ValueError:
            continue
        intervals.append([start, end])
    return intervals


def _valid_interval(interval: Any) -> Optional[List[float]]:
    if not isinstance(interval, (list, tuple)) or len(interval) < 2:
        return None
    try:
        start, end = float(interval[0]), float(interval[1])
    except (TypeError, ValueError):
        return None
    if start > end:
        start, end = end, start
    if end <= start:
        return None
    return [start, end]


def extract_prediction_interval(output: Any) -> Tuple[Optional[List[float]], str, Dict[str, Any]]:
    if hasattr(output, "final_output"):
        final_output = str(getattr(output, "final_output", "") or "")
        stage1_output = str(getattr(output, "stage1_output", "") or "")
        stage2_raw = getattr(output, "stage2_output", None)
        stage2_output = None if stage2_raw is None else str(stage2_raw)
        metadata = dict(getattr(output, "metadata", {}) or {})
        declared_interval = _valid_interval(getattr(output, "interval", None))
        payload = {
            "raw_output": final_output,
            "stage1_output": stage1_output,
            "stage2_output": stage2_output,
            "requested_zoom": bool(getattr(output, "requested_zoom", False)),
            "stage2_mode": str(getattr(output, "stage2_mode", "none")),
            "infer_metadata": metadata,
        }
        if declared_interval is not None:
            return declared_interval, "result.interval", payload
        for source_name, source_text in (
            ("stage1_output", stage1_output),
            ("stage2_output", stage2_output or ""),
            ("final_output", final_output),
        ):
            intervals = _extract_intervals(source_text)
            if intervals:
                return _valid_interval(intervals[0]), source_name, payload
        return None, "none", payload

    raw_output = str(output)
    intervals = _extract_intervals(raw_output)
    return (
        _valid_interval(intervals[0]) if intervals else None,
        "raw_output" if intervals else "none",
        {
            "raw_output": raw_output,
            "stage1_output": raw_output,
            "stage2_output": None,
            "requested_zoom": bool(intervals),
            "stage2_mode": "unknown",
            "infer_metadata": {},
        },
    )


def temporal_iou(pred: Optional[Sequence[float]], gt: Sequence[float]) -> float:
    pred_interval = _valid_interval(pred)
    gt_interval = _valid_interval(gt)
    if pred_interval is None or gt_interval is None:
        return 0.0
    pred_start, pred_end = pred_interval
    gt_start, gt_end = gt_interval
    intersection = max(0.0, min(pred_end, gt_end) - max(pred_start, gt_start))
    union = max(pred_end, gt_end) - min(pred_start, gt_start)
    if union <= 0:
        return 0.0
    return float(intersection / union)


def _call_with_retry(
    inferencer: Any,
    item: CharadesSTAItem,
    prompt: str,
    generation_kwargs: Dict[str, Any],
    max_retries: int,
    stage1_only: bool = False,
) -> Any:
    last_error: Optional[Exception] = None
    for attempt in range(int(max_retries) + 1):
        try:
            if stage1_only and hasattr(inferencer, "generate_stage1_only_result"):
                return inferencer.generate_stage1_only_result(
                    video_path=item.video_path,
                    prompt=prompt,
                    generation_kwargs=generation_kwargs,
                )
            if hasattr(inferencer, "generate_result"):
                return inferencer.generate_result(
                    video_path=item.video_path,
                    prompt=prompt,
                    generation_kwargs=generation_kwargs,
                )
            return inferencer.generate(
                video_path=item.video_path,
                prompt=prompt,
                generation_kwargs=generation_kwargs,
            )
        except Exception as exc:
            last_error = exc
            if attempt >= int(max_retries):
                break
            time.sleep(min(2.0**attempt, 8.0))
    raise RuntimeError(f"inference failed after {int(max_retries) + 1} attempts") from last_error


def make_error_record(item: CharadesSTAItem, prompt: str, error: str) -> Dict[str, Any]:
    record = asdict(item)
    record.update(
        {
            "prompt": prompt,
            "video_exists": Path(item.video_path).exists(),
            "pred_interval": None,
            "pred_interval_source": "none",
            "gt_interval": [item.gt_start, item.gt_end],
            "iou": 0.0,
            "has_prediction": False,
            "error": error,
        }
    )
    return record


def judge_output(output: Any, item: CharadesSTAItem, prompt: str) -> Dict[str, Any]:
    pred_interval, source, payload = extract_prediction_interval(output)
    iou = temporal_iou(pred_interval, [item.gt_start, item.gt_end])
    record = asdict(item)
    record.update(payload)
    record.update(
        {
            "prompt": prompt,
            "video_exists": Path(item.video_path).exists(),
            "pred_interval": pred_interval,
            "pred_interval_source": source,
            "gt_interval": [item.gt_start, item.gt_end],
            "iou": iou,
            "has_prediction": pred_interval is not None,
            "error": None,
        }
    )
    return record


def summarize_predictions(
    records: List[Dict[str, Any]],
    thresholds: Sequence[float],
) -> Dict[str, Any]:
    total = len(records)
    failed = sum(1 for record in records if record.get("error"))
    predicted = sum(1 for record in records if record.get("has_prediction"))
    ious = [float(record.get("iou") or 0.0) for record in records]
    valid_ious = [
        float(record.get("iou") or 0.0)
        for record in records
        if record.get("has_prediction") and not record.get("error")
    ]
    metrics: Dict[str, Any] = {
        "total": total,
        "failed": failed,
        "valid_total": max(total - failed, 0),
        "predicted": predicted,
        "missing_prediction": max(total - predicted - failed, 0),
        "mIoU": float(sum(ious) / max(total, 1)),
        "valid_mIoU": float(sum(valid_ious) / max(len(valid_ious), 1)),
    }
    for threshold in thresholds:
        key = f"R@1_IoU_{threshold:g}"
        hits = sum(1 for iou in ious if iou >= float(threshold))
        valid_hits = sum(1 for iou in valid_ious if iou >= float(threshold))
        metrics[key] = float(hits / max(total, 1))
        metrics[f"valid_{key}"] = float(valid_hits / max(len(valid_ious), 1))
        metrics[f"{key}_hits"] = hits
    return metrics


def evaluate_items(
    *,
    items: List[CharadesSTAItem],
    inferencer: Any,
    output_path: Path,
    report_path: Path,
    checkpoint_path: Path,
    thresholds: Sequence[float],
    generation_kwargs: Optional[Dict[str, Any]] = None,
    max_items: Optional[int] = None,
    max_retries: int = 2,
    num_shards: int = 1,
    shard_index: int = 0,
    overwrite: bool = False,
    allow_missing_video: bool = False,
    stage1_only: bool = False,
) -> Dict[str, Any]:
    output_path = Path(output_path)
    report_path = Path(report_path)
    checkpoint_path = Path(checkpoint_path)
    if overwrite:
        _reset_outputs([output_path, report_path, checkpoint_path])

    num_shards = int(num_shards)
    shard_index = int(shard_index)
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard_index must satisfy 0 <= shard_index < num_shards")

    checkpoint = _load_checkpoint(checkpoint_path)
    start_index = int(checkpoint.get("next_index", 0))
    records = _read_jsonl(output_path)
    generation_kwargs = dict(generation_kwargs or {})
    processed_this_run = 0
    next_index = start_index

    for idx, item in enumerate(items):
        if idx < start_index:
            continue
        if idx % num_shards != shard_index:
            continue
        if max_items is not None and processed_this_run >= int(max_items):
            break

        prompt = build_prompt(item)
        try:
            if not allow_missing_video and not Path(item.video_path).exists():
                raise FileNotFoundError(f"video not found: {item.video_path}")
            output = _call_with_retry(
                inferencer=inferencer,
                item=item,
                prompt=prompt,
                generation_kwargs=generation_kwargs,
                max_retries=max_retries,
                stage1_only=stage1_only,
            )
            record = judge_output(output, item, prompt)
        except Exception as exc:
            record = make_error_record(item, prompt, repr(exc))

        _append_jsonl(output_path, record)
        records.append(record)
        processed_this_run += 1
        next_index = idx + 1
        report = {
            "output_path": str(output_path),
            "processed_this_run": processed_this_run,
            "num_shards": num_shards,
            "shard_index": shard_index,
            "next_index": next_index,
            **summarize_predictions(records, thresholds),
        }
        _write_json(report_path, report)
        _write_json(checkpoint_path, report)

    final_report = {
        "output_path": str(output_path),
        "processed_this_run": processed_this_run,
        "num_shards": num_shards,
        "shard_index": shard_index,
        "next_index": next_index,
        **summarize_predictions(records, thresholds),
    }
    _write_json(report_path, final_report)
    _write_json(checkpoint_path, final_report)
    return final_report


def merge_shard_outputs(output_dir: Path, thresholds: Sequence[float]) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    shard_dirs = sorted(
        path
        for path in output_dir.glob("shard_*")
        if path.is_dir() and (path / "predictions.jsonl").exists()
    )
    records: List[Dict[str, Any]] = []
    for shard_dir in shard_dirs:
        records.extend(_read_jsonl(shard_dir / "predictions.jsonl"))
    records.sort(key=lambda record: int(record.get("item_index", 10**12)))

    merged_path = output_dir / "predictions.jsonl"
    if merged_path.exists():
        merged_path.unlink()
    for record in records:
        _append_jsonl(merged_path, record)

    report = {
        "output_path": str(merged_path),
        "shard_count": len(shard_dirs),
        "shards": [str(path) for path in shard_dirs],
        **summarize_predictions(records, thresholds),
    }
    _write_json(output_dir / "report.json", report)
    return report


def build_inferencer(model_path: str, args: argparse.Namespace) -> Any:
    from omnireasoner_infer import OmniReasonerInfer

    return OmniReasonerInfer.from_pretrained(
        pretrained=model_path,
        device=args.device,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        use_two_stage=not args.disable_two_stage,
        fast_fps=args.fast_fps,
        fast_max_frames=args.fast_max_frames,
        fast_max_pixels=args.fast_max_pixels,
        slow_fps=args.slow_fps,
        slow_max_frames=args.slow_max_frames,
        slow_max_pixels=args.slow_max_pixels,
        max_new_tokens=args.max_new_tokens,
        use_audio_in_video=not args.no_audio_in_video,
        enable_timeanchor_patch=not args.disable_timeanchor_patch,
        drop_tool_return_media=args.drop_tool_return_media,
    )


def parse_thresholds(value: str) -> List[float]:
    thresholds = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        thresholds.append(float(part))
    if not thresholds:
        raise ValueError("At least one IoU threshold is required")
    return thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate OmniReasonerInfer on Charades-STA temporal grounding."
    )
    parser.add_argument("--dataset_dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--input_file", type=Path, default=None)
    parser.add_argument("--video_dir", type=Path, default=None)
    parser.add_argument("--duration_file", type=Path, default=None)
    parser.add_argument("--model_path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--thresholds", default="0.3,0.5,0.7")
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=10240)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--disable_two_stage", action="store_true")
    parser.add_argument("--stage1_only", action="store_true")
    parser.add_argument("--disable_timeanchor_patch", action="store_true")
    parser.add_argument("--fast_fps", type=float, default=1)
    parser.add_argument("--fast_max_frames", type=int, default=512)
    parser.add_argument("--fast_max_pixels", type=int, default=50176)
    parser.add_argument("--slow_fps", type=float, default=2)
    parser.add_argument("--slow_max_frames", type=int, default=60)
    parser.add_argument("--slow_max_pixels", type=int, default=100352)
    parser.add_argument("--no_audio_in_video", action="store_true")
    parser.add_argument(
        "--drop_tool_return_media",
        action="store_true",
        default=str(os.environ.get("DROP_TOOL_RETURN_MEDIA", "")).lower()
        in {"1", "true", "yes", "y", "on"},
    )
    parser.add_argument("--allow_missing_video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--merge_shards", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    thresholds = parse_thresholds(args.thresholds)
    if args.merge_shards:
        report = merge_shard_outputs(args.output_dir, thresholds)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = load_charades_sta_items(
        dataset_dir=args.dataset_dir,
        input_file=args.input_file,
        video_dir=args.video_dir,
        duration_file=args.duration_file,
    )

    if args.dry_run:
        missing = sum(1 for item in items if not Path(item.video_path).exists())
        report = {
            "dataset_dir": str(args.dataset_dir),
            "total": len(items),
            "unique_videos": len({item.video_id for item in items}),
            "missing_videos": missing,
            "first_item": asdict(items[0]) if items else None,
        }
        _write_json(args.output_dir / "dry_run_report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    inferencer = build_inferencer(args.model_path, args)
    generation_kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
    }
    report = evaluate_items(
        items=items,
        inferencer=inferencer,
        output_path=args.output_dir / "predictions.jsonl",
        report_path=args.output_dir / "report.json",
        checkpoint_path=args.output_dir / "checkpoint.json",
        thresholds=thresholds,
        generation_kwargs=generation_kwargs,
        max_items=args.max_items,
        max_retries=args.max_retries,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        overwrite=args.overwrite,
        allow_missing_video=args.allow_missing_video,
        stage1_only=args.stage1_only,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
