#!/usr/bin/env python3
"""
Purpose: Preprocess the dataset produced by video_construction/composition.

Main logic:
- Read long_video_dataset.json and resolve the composed long video paths
- Verify video existence, duration, audio track, and frame readability
- Generate speed-up versions for videos exceeding the threshold
- Support concurrency, heartbeat logging, retries, and checkpoint resume

Input:
- --input_dataset: path to long_video_dataset.json
- --output_dir: output directory for filtered data, speed-up videos, and checkpoints
- --speed_factor: speed factor for overlong videos

Output:
- long_video_dataset_filtered.json: filtered composition data
- composition_removal_report.json: report of removed or failed samples
"""

import os
import json
import argparse
import subprocess
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from datetime import datetime
import sys
import time

# Add project root to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from utils.video_utils import (
        VideoInfo,
        get_video_info_ffprobe,
        verify_video_decord,
        verify_video_complete,
        create_speed_video_ffmpeg,
    )
except ImportError:
    from video_utils import (
        VideoInfo,
        get_video_info_ffprobe,
        verify_video_decord,
        verify_video_complete,
        create_speed_video_ffmpeg,
    )

# Constants
DURATION_THRESHOLD = 1800  # 30 minutes in seconds


@dataclass
class PreprocessingResult:
    """Result of preprocessing a single sample"""

    sample_id: str
    original_path: str
    speed_video_path: Optional[str] = None
    final_path: Optional[str] = None
    success: bool = False
    duration: float = 0.0
    needs_speed_processing: bool = False
    removed: bool = False
    removal_reason: Optional[str] = None
    retries: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class Checkpoint:
    """Checkpoint state for resuming processing"""

    processed_sample_ids: Dict[str, bool] = field(default_factory=dict)
    completed: bool = False
    total_samples: int = 0
    timestamp: str = ""


def get_checkpoint_path(args) -> str:
    """Get checkpoint file path"""
    if args.checkpoint_path:
        return args.checkpoint_path
    # Use output_dir or current directory
    base_dir = args.output_dir or "."
    return os.path.join(base_dir, "preprocess_checkpoint.json")


def load_checkpoint(checkpoint_path: str) -> Checkpoint:
    """Load checkpoint from file"""
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r") as f:
            data = json.load(f)
            checkpoint = Checkpoint(
                processed_sample_ids=data.get("processed_sample_ids", {}),
                completed=data.get("completed", False),
                total_samples=data.get("total_samples", 0),
                timestamp=data.get("timestamp", ""),
            )
        print(
            f"  Loaded checkpoint: {len(checkpoint.processed_sample_ids)} samples already processed"
        )
        return checkpoint
    return Checkpoint()


def save_checkpoint(checkpoint_path: str, checkpoint: Checkpoint) -> None:
    """Save checkpoint to file"""
    data = {
        "processed_sample_ids": checkpoint.processed_sample_ids,
        "completed": checkpoint.completed,
        "total_samples": checkpoint.total_samples,
        "timestamp": checkpoint.timestamp or datetime.now().isoformat(),
    }
    with open(checkpoint_path, "w") as f:
        json.dump(data, f, indent=2)


def process_single_sample(
    sample: Dict,
    speed_factor: float,
    speed_video_dir: str,
    num_retries: int,
    require_audio: bool,
    skip_speed_processing: bool,
) -> PreprocessingResult:
    """
    Process a single sample from the composition dataset.

    Remove logic:
    - Only remove if original video fails verification (not found, invalid, no audio, etc.)
    - If speed video fails verification, do NOT remove (just mark as failed)

    Args:
        sample: Sample dictionary from the dataset
        speed_factor: Speed factor for long videos
        speed_video_dir: Directory for speed videos
        num_retries: Number of retries on failure
        require_audio: Whether audio is required

    Returns:
        PreprocessingResult object
    """
    # Get sample ID
    sample_id = str(sample.get("id", "unknown"))

    # Resolve video path:
    # - 优先使用 load_composition_dataset 预先计算好的 sample["path"]
    # - 兼容直接传入原始 dataset sample 的情况（merged_video_* 字段）
    # - 当是相对路径时，尝试用 dataset_dir/videos_dir 自动补全
    video_path = (
        sample.get("path")
        or sample.get("merged_video_full_path")
        or sample.get("merged_video_path")
        or (sample.get("original_sample", {}) or {}).get("merged_video_full_path")
        or (sample.get("original_sample", {}) or {}).get("merged_video_path")
    )

    if not video_path:
        # Fallback: best-effort default naming
        try:
            video_path = f"long_video_{int(sample_id):04d}.mp4"
        except (ValueError, TypeError):
            video_path = f"long_video_{sample_id}.mp4"

    # If relative path, try to resolve against common roots
    tried_paths: List[str] = []
    if not os.path.isabs(video_path):
        candidates: List[str] = []
        # 1) current working directory (original behavior)
        candidates.append(os.path.abspath(video_path))
        # 2) videos_dir inferred by loader
        videos_dir = sample.get("videos_dir")
        if videos_dir:
            candidates.append(os.path.join(videos_dir, video_path))
        # 3) dataset_dir inferred by loader
        dataset_dir = sample.get("dataset_dir")
        if dataset_dir:
            candidates.append(os.path.join(dataset_dir, video_path))

        for p in candidates:
            tried_paths.append(p)
            if os.path.exists(p):
                video_path = p
                break

    result = PreprocessingResult(
        sample_id=sample_id, original_path=video_path, duration=0.0
    )

    # Check if original video exists
    if not os.path.exists(result.original_path):
        if tried_paths:
            result.errors.append(
                "Original video not found. Tried paths:\n  - "
                + "\n  - ".join(tried_paths)
            )
        else:
            result.errors.append(f"Original video not found: {result.original_path}")
        result.removed = True
        result.removal_reason = "Original video not found"
        return result

    # Get video info for original
    original_info = get_video_info_ffprobe(result.original_path)
    result.duration = original_info.duration

    if not original_info.is_valid:
        result.errors.append(
            f"Failed to get original video info: {original_info.error}"
        )
        result.removed = True
        result.removal_reason = f"Original video invalid: {original_info.error}"
        return result

    # Check if original has required audio
    if require_audio and not original_info.has_audio:
        result.errors.append("Original video has no audio track")
        result.removed = True
        result.removal_reason = "Original video missing audio track"
        return result

    # Check if needs speed processing
    needs_speed = result.duration > DURATION_THRESHOLD
    result.needs_speed_processing = needs_speed

    if needs_speed and not skip_speed_processing:
        print(
            f"  [LONG] {sample_id}: {result.duration / 60:.2f} min - needs {speed_factor}x speed"
        )

        # Create speed video (strict: must have both video and audio)
        speed_video_path = create_speed_video_ffmpeg(
            video_path=result.original_path,
            speed_factor=speed_factor,
            output_dir=speed_video_dir,
            video_start=0.0,
            video_end=result.duration,
        )

        if speed_video_path is None:
            result.errors.append("Failed to create strict audio+video speed video")
            result.final_path = result.original_path
            # Speed video creation failed, mark as failed but NOT removed
        else:
            result.speed_video_path = speed_video_path
            result.final_path = speed_video_path
    else:
        result.final_path = result.original_path

    # Verify the final video
    success = False
    for retry in range(num_retries):
        result.retries = retry + 1

        if result.final_path is None:
            result.errors.append(f"Retry {retry + 1}: No video path available")
            continue

        is_valid, error = verify_video_complete(
            result.final_path, min_frames=4, require_audio=require_audio
        )

        if is_valid:
            success = True
            break
        else:
            result.errors.append(f"Retry {retry + 1}: {error}")

            # If speed video failed verification, do NOT fallback to original
            if (
                result.speed_video_path is not None
                and result.final_path != result.original_path
            ):
                result.errors.append(
                    "  Speed video verification failed, not using original (strict mode)"
                )
                break

    result.success = success

    # Only mark as removed if original video was invalid
    if not success and not result.removed:
        result.removed = False  # Don't remove
        result.removal_reason = (
            "Speed video verification failed (original was valid, not removed)"
        )

    return result


def load_composition_dataset(dataset_path: str) -> Tuple[List[Dict], List[Dict]]:
    """
    Load composition dataset from long_video_dataset.json.

    Args:
        dataset_path: Path to long_video_dataset.json

    Returns:
        Tuple of (samples list for processing, original dataset list)
    """
    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    samples = []
    dataset_dir = os.path.dirname(dataset_path)
    videos_dir = os.path.join(dataset_dir, "videos")
    for sample in dataset:
        # 获取视频路径
        if "merged_video_full_path" in sample and sample["merged_video_full_path"]:
            video_path = sample["merged_video_full_path"]
        elif "merged_video_path" in sample and sample["merged_video_path"]:
            video_path = sample["merged_video_path"]
            # 如果是相对路径，尝试拼接
            if not os.path.isabs(video_path):
                video_path = os.path.join(videos_dir, video_path)
        else:
            # 使用默认路径
            video_path = os.path.join(videos_dir, f"long_video_{sample['id']:04d}.mp4")

        sample_data = {
            "id": sample["id"],
            "path": video_path,
            "dataset_dir": dataset_dir,
            "videos_dir": videos_dir,
            "original_sample": sample,  # 保留原始数据
        }
        samples.append(sample_data)

    return samples, dataset


def save_filtered_composition_dataset(
    original_dataset: List[Dict],
    valid_results: List[PreprocessingResult],
    output_path: str,
) -> None:
    """
    Save filtered composition dataset.

    Args:
        original_dataset: Original dataset list
        valid_results: List of valid PreprocessingResult objects
        output_path: Output path for filtered long_video_dataset.json
    """
    # Build set of valid sample IDs
    valid_sample_ids = set()
    for result in valid_results:
        try:
            sample_id = int(result.sample_id)
            valid_sample_ids.add(sample_id)
        except (ValueError, TypeError):
            pass

    # Filter dataset
    filtered_dataset = []
    for sample in original_dataset:
        sample_id = sample.get("id", 0)
        if sample_id in valid_sample_ids:
            # 保留原始样本的所有字段
            filtered_dataset.append(sample)

    with open(output_path, "w") as f:
        json.dump(filtered_dataset, f, indent=2, ensure_ascii=False)

    print(f"  Saved filtered composition dataset to: {output_path}")
    print(f"  Original samples: {len(original_dataset)}")
    print(f"  Filtered samples: {len(filtered_dataset)}")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess composition dataset for GRPO training"
    )
    parser.add_argument(
        "--input_dataset",
        type=str,
        required=True,
        help="Path to input long_video_dataset.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for filtered dataset and speed videos",
    )
    parser.add_argument(
        "--speed_factor",
        type=float,
        required=True,
        help="Speed factor for long videos",
    )
    parser.add_argument(
        "--num_retries",
        type=int,
        required=True,
        help="Number of verification retries",
    )
    parser.add_argument(
        "--require_audio", action="store_true", help="Require audio track in videos"
    )
    parser.add_argument(
        "--parallel",
        type=int,
        required=True,
        help="Number of parallel workers",
    )
    parser.add_argument(
        "--skip_speed_processing",
        action="store_true",
        help="Skip speed video creation (only verify)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previous checkpoint",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to checkpoint file (default: output_dir/preprocess_checkpoint.json)",
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        required=True,
        help="Save checkpoint every N samples (0 to disable)",
    )
    parser.add_argument(
        "--clear_checkpoint",
        action="store_true",
        help="Clear existing checkpoint before starting",
    )

    args = parser.parse_args()

    # Load dataset
    print("\n" + "=" * 60)
    print("Loading composition dataset...")
    print("=" * 60)

    if not os.path.exists(args.input_dataset):
        print(f"Error: Input dataset not found: {args.input_dataset}")
        return

    samples, original_dataset = load_composition_dataset(args.input_dataset)
    print(f"Loaded {len(samples)} samples")

    if not samples:
        print("No samples loaded, exiting")
        return

    # Create output directory and speed video directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    speed_video_dir = os.path.join(output_dir, "speed_videos")
    os.makedirs(speed_video_dir, exist_ok=True)

    # Checkpoint handling
    checkpoint_path = get_checkpoint_path(args)
    checkpoint = Checkpoint(total_samples=len(samples))

    # Clear checkpoint if requested
    if args.clear_checkpoint and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"  Cleared existing checkpoint")

    # Load checkpoint if resuming
    if args.resume and os.path.exists(checkpoint_path):
        checkpoint = load_checkpoint(checkpoint_path)
        # Filter out already processed samples
        remaining_samples = []
        skipped_samples = []

        for sample in samples:
            sample_id = str(sample["id"])
            if sample_id in checkpoint.processed_sample_ids:
                skipped_samples.append(sample)
            else:
                remaining_samples.append(sample)

        print(f"  Skipping {len(skipped_samples)} already processed samples")
        samples = remaining_samples
    else:
        if os.path.exists(checkpoint_path):
            print(f"  Warning: Incomplete checkpoint found at {checkpoint_path}")
            print(
                f"  Use --resume to continue from checkpoint, or --clear_checkpoint to start fresh"
            )
            if not args.resume:
                print("  Starting fresh (checkpoint will be overwritten on completion)")

    if not samples:
        print("No samples to process, exiting")
        return

    print(f"  Remaining samples to process: {len(samples)}")

    # Process samples
    print("\n" + "=" * 60)
    print("Processing samples...")
    print("=" * 60)

    all_results: List[PreprocessingResult] = []
    processed_count = 0
    checkpoint_interval = (
        args.checkpoint_interval if args.checkpoint_interval > 0 else 0
    )

    def process_sample(sample):
        return process_single_sample(
            sample=sample,
            speed_factor=args.speed_factor,
            speed_video_dir=speed_video_dir,
            num_retries=args.num_retries,
            require_audio=args.require_audio,
            skip_speed_processing=args.skip_speed_processing,
        )

    if args.parallel > 1:
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = {executor.submit(process_sample, sample): sample for sample in samples}
            pending = set(futures.keys())

            # 心跳：避免“看起来卡死”，即使所有任务都很慢也会定期打印进度
            heartbeat_sec = 60
            last_heartbeat = time.time()

            while pending:
                done, pending = wait(
                    pending, timeout=heartbeat_sec, return_when=FIRST_COMPLETED
                )

                # 超时但没有任何任务完成：打印心跳
                if not done:
                    now = time.time()
                    if now - last_heartbeat >= heartbeat_sec:
                        print(
                            f"  [HEARTBEAT] completed {processed_count}/{len(samples)}, "
                            f"running {len(pending)} ...",
                            flush=True,
                        )
                        last_heartbeat = now
                    continue

                for future in done:
                    result = future.result()
                    all_results.append(result)
                    processed_count += 1

                    # Update checkpoint
                    checkpoint.processed_sample_ids[result.sample_id] = True

                    # Save checkpoint periodically
                    if (
                        checkpoint_interval > 0
                        and processed_count % checkpoint_interval == 0
                    ):
                        save_checkpoint(checkpoint_path, checkpoint)
                        print(
                            f"  [CHECKPOINT] Saved at {processed_count}/{len(samples)}",
                            flush=True,
                        )

                    if result.removed:
                        print(
                            f"  [REMOVED] {result.sample_id}: {result.removal_reason}",
                            flush=True,
                        )
                    elif not result.success:
                        print(f"  [FAILED] {result.sample_id}", flush=True)
                    elif result.needs_speed_processing and not args.skip_speed_processing:
                        print(
                            f"  [OK] {result.sample_id}: speed video created",
                            flush=True,
                        )
                    else:
                        print(f"  [OK] {result.sample_id}", flush=True)
    else:
        for i, sample in enumerate(samples):
            result = process_sample(sample)
            all_results.append(result)
            processed_count += 1

            # Update checkpoint
            checkpoint.processed_sample_ids[result.sample_id] = True

            # Save checkpoint periodically
            if checkpoint_interval > 0 and processed_count % checkpoint_interval == 0:
                save_checkpoint(checkpoint_path, checkpoint)
                print(f"  [CHECKPOINT] Saved at {processed_count}/{len(samples)}")

            if i % 50 == 0:
                print(f"  Progress: {processed_count}/{len(samples)}")

            if result.removed:
                print(f"  [REMOVED] {result.sample_id}: {result.removal_reason}")
            elif not result.success:
                print(f"  [FAILED] {result.sample_id}")
            elif result.needs_speed_processing:
                print(f"  [OK] {result.sample_id}: speed video created")
            else:
                print(f"  [OK] {result.sample_id}")

    # Final checkpoint save
    if checkpoint_interval > 0 or len(samples) > 0:
        checkpoint.completed = True
        save_checkpoint(checkpoint_path, checkpoint)
        print(
            f"  [CHECKPOINT] Final checkpoint saved (completed: {checkpoint.completed})"
        )

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    total = len(all_results)
    removed = sum(1 for r in all_results if r.removed)
    success = sum(1 for r in all_results if r.success)
    needs_speed = sum(1 for r in all_results if r.needs_speed_processing)

    print(f"Total samples: {total}")
    print(f"Successful: {success} ({100 * success / total:.1f}%)")
    print(f"Removed: {removed} ({100 * removed / total:.1f}%)")
    print(f"Needed speed processing: {needs_speed}")

    # Save filtered dataset
    print("\n" + "=" * 60)
    print("Saving filtered dataset...")
    print("=" * 60)

    valid_results = [r for r in all_results if not r.removed]
    if valid_results:
        output_path = os.path.join(output_dir, "long_video_dataset_filtered.json")
        save_filtered_composition_dataset(original_dataset, valid_results, output_path)
    else:
        print("  No valid samples remaining!")

    # Save removal report
    removal_report = {
        "total_samples": total,
        "successful": success,
        "removed": removed,
        "removed_samples": [
            {
                "sample_id": r.sample_id,
                "original_path": r.original_path,
                "reason": r.removal_reason,
                "errors": r.errors,
            }
            for r in all_results
            if r.removed
        ],
    }

    script_dir = os.path.dirname(os.path.abspath(__file__))
    report_path = os.path.join(script_dir, "composition_removal_report.json")
    with open(report_path, "w") as f:
        json.dump(removal_report, f, indent=2)
    print(f"\nRemoval report saved to: {report_path}")

    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)

    # Print checkpoint info
    print(f"\nCheckpoint file: {checkpoint_path}")
    print(f"Use --resume to continue from this checkpoint if interrupted")
    print(f"Use --clear_checkpoint to start fresh")


if __name__ == "__main__":
    main()
