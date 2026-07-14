#!/usr/bin/env python3
"""
Purpose: Preprocess the dataset produced by video_construction/anomaly.

Main logic:
- Read anomaly metadata.json and locate the generated videos
- Verify video existence, duration, audio track, and frame readability
- Generate speed-up versions for overlong videos
- Support concurrency, retries, and checkpoint resume

Input:
- --anomaly_dataset: path to anomaly metadata.json
- --output_json: path for the filtered metadata output
- --output_dir: output directory for speed-up videos

Output:
- metadata_filtered.json: filtered anomaly data
- anomaly_removal_report.json: report of removed or failed samples
"""

import os
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import sys

# Add project root to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from utils.video_utils import (
        VideoInfo,
        get_video_info_ffprobe,
        verify_video_complete,
        create_speed_video_ffmpeg,
    )
except ImportError:
    from video_utils import (
        VideoInfo,
        get_video_info_ffprobe,
        verify_video_complete,
        create_speed_video_ffmpeg,
    )

# Constants
DURATION_THRESHOLD = 600  # 10 minutes in seconds
DEFAULT_SPEED_FACTOR = 1.5
DEFAULT_NUM_RETRIES = 3
DEFAULT_TEMP_DIR = "./tmp/anomaly_speed_videos"


@dataclass
class PreprocessingResult:
    """Result of preprocessing a single sample"""

    sample_id: str
    original_path: str
    anomaly_type: str = ""
    speed_video_path: Optional[str] = None
    final_path: Optional[str] = None
    success: bool = False
    duration: float = 0.0
    needs_speed_processing: bool = False
    removed: bool = False
    removal_reason: Optional[str] = None
    retries: int = 0
    errors: List[str] = field(default_factory=list)


def process_single_sample(
    sample: Dict,
    speed_factor: float,
    temp_dir: str,
    num_retries: int,
    require_audio: bool,
) -> PreprocessingResult:
    """
    Process a single sample from the anomaly dataset.

    Remove logic:
    - Only remove if original video fails verification (not found, invalid, no audio, etc.)
    - If speed video fails verification, do NOT remove (just mark as failed)

    Args:
        sample: Sample dictionary from the NDJSON dataset
        speed_factor: Speed factor for long videos
        temp_dir: Temporary directory for speed videos
        num_retries: Number of retries on failure
        require_audio: Whether audio is required

    Returns:
        PreprocessingResult object
    """
    sample_id = str(sample.get("sample_id", "unknown"))
    # Use output_video as the primary path (the generated video with anomaly)
    original_path = sample.get("output_video", sample.get("main_video", ""))
    anomaly_type = sample.get("anomaly_type", "")

    result = PreprocessingResult(
        sample_id=sample_id,
        original_path=original_path,
        anomaly_type=anomaly_type,
        duration=0.0,
    )

    # Check if original video exists
    if not os.path.exists(result.original_path):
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

    if needs_speed:
        print(
            f"  [LONG] {sample_id} ({anomaly_type}): {result.duration / 60:.2f} min - needs {speed_factor}x speed"
        )

        # Create speed video (strict: must have both video and audio)
        speed_video_path = create_speed_video_ffmpeg(
            video_path=result.original_path,
            speed_factor=speed_factor,
            output_dir=temp_dir,
            video_start=0.0,
            video_end=result.duration,
        )

        if speed_video_path is None:
            result.errors.append("Failed to create strict audio+video speed video")
            result.final_path = result.original_path
            # Speed video creation failed, mark as failed but NOT removed
            # (original video was valid, just couldn't be sped up properly)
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
            # Just mark as failed - we want strict speed compliance
            if (
                result.speed_video_path is not None
                and result.final_path != result.original_path
            ):
                result.errors.append(
                    "  Speed video verification failed, not using original (strict mode)"
                )
                # Keep speed_video_path as final_path but don't retry with original
                break

    result.success = success

    # Only mark as removed if original video was invalid
    # If speed video failed, just mark as failed without removal
    if not success and not result.removed:
        result.removed = False  # Explicitly: don't remove
        result.removal_reason = (
            "Speed video verification failed (original was valid, not removed)"
        )

    return result


def load_anomaly_dataset(metadata_path: str):
    """
    Load anomaly dataset from metadata.json.

    Expected format (from video_construction/anomaly):
    {
        "samples": [
            {
                "sample_id": 0,
                "anomaly_type": "audio_only",
                "anomaly_start_time": 10.0,
                "anomaly_end_time": 15.0,
                ...
            },
            ...
        ]
    }

    Args:
        metadata_path: Path to metadata.json

    Returns:
        Tuple of (samples list, original metadata dict)
    """
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    samples = []
    for sample in metadata.get("samples", []):
        # Build video path from sample info
        video_filename = (
            f"sample_{sample['sample_id']:06d}_{sample['anomaly_type']}.mp4"
        )
        video_path = os.path.join(os.path.dirname(metadata_path), video_filename)

        sample_data = {
            "sample_id": sample["sample_id"],
            "path": video_path,
            "anomaly_type": sample["anomaly_type"],
            "anomaly_start_time": sample["anomaly_start_time"],
            "anomaly_end_time": sample["anomaly_end_time"],
            "metadata_path": metadata_path,
        }
        samples.append(sample_data)

    return samples, metadata


def save_filtered_anomaly_dataset(
    original_metadata: Dict,
    valid_results: List["PreprocessingResult"],
    output_path: str,
) -> None:
    """
    Save filtered anomaly dataset.

    Args:
        original_metadata: Original metadata dict with "samples" key
        valid_results: List of valid PreprocessingResult objects
        output_path: Output path for filtered metadata.json
    """
    # Build set of valid sample_ids
    valid_sample_ids = set()
    for result in valid_results:
        if not result.removed and result.success:
            try:
                sample_id = int(result.sample_id)
                valid_sample_ids.add(sample_id)
            except (ValueError, TypeError):
                pass

    # Filter samples
    filtered_samples = [
        sample
        for sample in original_metadata.get("samples", [])
        if sample.get("sample_id") in valid_sample_ids
    ]

    # Save as JSON
    filtered_metadata = {**original_metadata, "samples": filtered_samples}
    with open(output_path, "w") as f:
        json.dump(filtered_metadata, f, indent=2)

    print(f"  Saved filtered anomaly dataset to: {output_path}")
    print(f"  Original samples: {len(original_metadata.get('samples', []))}")
    print(f"  Filtered samples: {len(filtered_samples)}")


@dataclass
class Checkpoint:
    """Checkpoint state for resuming processing"""

    processed_sample_ids: Dict[str, bool] = field(default_factory=dict)
    completed: bool = False
    total_samples: int = 0
    timestamp: str = ""


def get_checkpoint_path(args, default_dir: str = None) -> str:
    """Get checkpoint file path"""
    if args.checkpoint_path:
        return args.checkpoint_path
    base_dir = args.output_dir or args.input_dir or default_dir or "."
    return os.path.join(base_dir, "preprocess_anomaly_checkpoint.json")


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


def filter_samples_by_checkpoint(
    samples: List[Dict],
    checkpoint: Checkpoint,
) -> tuple[List[Dict], List[Dict]]:
    """Filter samples that need processing (not in checkpoint)"""
    remaining_samples = []
    skipped_samples = []

    for sample in samples:
        sample_id = str(sample.get("sample_id", ""))

        if sample_id in checkpoint.processed_sample_ids:
            skipped_samples.append(sample)
        else:
            remaining_samples.append(sample)

    return remaining_samples, skipped_samples


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess anomaly dataset for GRPO training"
    )
    parser.add_argument(
        "--anomaly_dataset",
        type=str,
        required=True,
        help="Path to anomaly dataset metadata.json",
    )
    parser.add_argument(
        "--speed_factor",
        type=float,
        default=DEFAULT_SPEED_FACTOR,
        help="Speed factor for long videos (default: 1.5)",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        required=False,
        help="Path for output JSON file (default: <input_dir>/metadata_filtered.json)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_TEMP_DIR,
        help="Directory for speed videos",
    )
    parser.add_argument(
        "--num_retries",
        type=int,
        default=DEFAULT_NUM_RETRIES,
        help="Number of verification retries (default: 3)",
    )
    parser.add_argument(
        "--require_audio", action="store_true", help="Require audio track in videos"
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1)",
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
        help="Path to checkpoint file (default: ./preprocess_anomaly_checkpoint.json)",
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=10,
        help="Save checkpoint every N samples (default: 10, 0 to disable)",
    )
    parser.add_argument(
        "--clear_checkpoint",
        action="store_true",
        help="Clear existing checkpoint before starting",
    )

    args = parser.parse_args()

    all_results: List[PreprocessingResult] = []

    # Determine directories
    anomaly_dir = os.path.dirname(args.anomaly_dataset)
    output_json = args.output_json or os.path.join(anomaly_dir, "metadata_filtered.json")

    # Load dataset
    print("\n" + "=" * 60)
    print("Loading anomaly dataset...")
    print("=" * 60)

    if not os.path.exists(args.anomaly_dataset):
        print(f"Error: File not found: {args.anomaly_dataset}")
        return

    all_samples, anomaly_metadata = load_anomaly_dataset(args.anomaly_dataset)
    print(f"Loaded {len(all_samples)} samples from {args.anomaly_dataset}")

    if not all_samples:
        print("No samples loaded, exiting")
        return

    # Checkpoint handling
    checkpoint_path = get_checkpoint_path(args, anomaly_dir)
    checkpoint = Checkpoint(total_samples=len(all_samples))

    # Clear checkpoint if requested
    if args.clear_checkpoint and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"  Cleared existing checkpoint")

    # Load checkpoint if resuming
    if args.resume and os.path.exists(checkpoint_path):
        checkpoint = load_checkpoint(checkpoint_path)
        remaining_samples, skipped_samples = filter_samples_by_checkpoint(
            all_samples, checkpoint
        )
        print(f"  Skipping {len(skipped_samples)} already processed samples")
        all_samples = remaining_samples
        if not all_samples:
            print("  All samples already processed! Loading previous results...")
            all_results = []
    else:
        if os.path.exists(checkpoint_path):
            print(f"  Warning: Incomplete checkpoint found at {checkpoint_path}")
            print(
                f"  Use --resume to continue from checkpoint, or --clear_checkpoint to start fresh"
            )
            if not args.resume:
                print("  Starting fresh (checkpoint will be overwritten on completion)")
        all_results = []

    if not all_samples:
        print("No samples to process, exiting")
        return

    print(f"  Remaining samples to process: {len(all_samples)}")

    # Process samples
    print("\n" + "=" * 60)
    print("Processing samples...")
    print("=" * 60)

    def process_sample(sample):
        return process_single_sample(
            sample=sample,
            speed_factor=args.speed_factor,
            temp_dir=args.output_dir,
            num_retries=args.num_retries,
            require_audio=args.require_audio,
        )

    # Track processed count for checkpoint
    processed_count = 0
    checkpoint_interval = (
        args.checkpoint_interval if args.checkpoint_interval > 0 else 0
    )

    if args.parallel > 1:
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = {
                executor.submit(process_sample, sample): sample
                for sample in all_samples
            }
            for future in as_completed(futures):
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
                        f"  [CHECKPOINT] Saved at {processed_count}/{len(all_samples)}"
                    )

                if result.removed:
                    print(
                        f"  [REMOVED] {result.sample_id} ({result.anomaly_type}): {result.removal_reason}"
                    )
                elif not result.success:
                    print(f"  [FAILED] {result.sample_id} ({result.anomaly_type})")
                elif result.needs_speed_processing:
                    print(
                        f"  [OK] {result.sample_id} ({result.anomaly_type}): speed video created"
                    )
                else:
                    print(f"  [OK] {result.sample_id} ({result.anomaly_type})")
    else:
        for i, sample in enumerate(all_samples):
            result = process_sample(sample)
            all_results.append(result)
            processed_count += 1

            # Update checkpoint
            checkpoint.processed_sample_ids[result.sample_id] = True

            # Save checkpoint periodically
            if checkpoint_interval > 0 and processed_count % checkpoint_interval == 0:
                save_checkpoint(checkpoint_path, checkpoint)
                print(f"  [CHECKPOINT] Saved at {processed_count}/{len(all_samples)}")

            if i % 50 == 0:
                print(f"  Progress: {processed_count}/{len(all_samples)}")

            if result.removed:
                print(
                    f"  [REMOVED] {result.sample_id} ({result.anomaly_type}): {result.removal_reason}"
                )
            elif not result.success:
                print(f"  [FAILED] {result.sample_id} ({result.anomaly_type})")
            elif result.needs_speed_processing:
                print(
                    f"  [OK] {result.sample_id} ({result.anomaly_type}): speed video created"
                )
            else:
                print(f"  [OK] {result.sample_id} ({result.anomaly_type})")

    # Final checkpoint save (mark as completed)
    if checkpoint_interval > 0 or len(all_samples) > 0:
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

    valid_results = [r for r in all_results if not r.removed and r.success]
    if valid_results:
        save_filtered_anomaly_dataset(anomaly_metadata, valid_results, output_json)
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
                "anomaly_type": r.anomaly_type,
                "reason": r.removal_reason,
                "errors": r.errors,
            }
            for r in all_results
            if r.removed
        ],
    }

    script_dir = os.path.dirname(os.path.abspath(__file__))
    report_path = os.path.join(script_dir, "anomaly_removal_report.json")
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
