#!/usr/bin/env python3
"""
Purpose: Unified preprocessing of anomaly and composition dataset videos.

Main logic:
- Check video duration, audio track, and frame readability
- Generate speed-up versions for overlong videos that strictly preserve both audio and video tracks
- Support concurrency, retries, and checkpoint resume
- Output filtered JSON data and a removal report

Input:
- --anomaly_dataset: path to anomaly metadata.json
- --composition_dataset: path to composition long_video_dataset.json
- --output_dir: output directory for filtered data and reports
- --temp_dir: temporary directory for speed-up videos

Output:
- metadata_filtered.json: filtered anomaly data
- long_video_dataset_filtered.json: filtered composition data
- removal_report.json: report of removed or failed samples
"""

import os
import json
import argparse
import subprocess
from pathlib import Path
from typing import Optional, Dict, List, Tuple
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
DURATION_THRESHOLD = 600  # 10 minutes in seconds
DEFAULT_SPEED_FACTOR = 1.5
DEFAULT_NUM_RETRIES = 3
DEFAULT_TEMP_DIR = "./tmp/speed_videos"


@dataclass
class PreprocessingResult:
    """Result of preprocessing a single sample"""

    sample_id: str
    original_path: str
    dataset_type: str = ""  # "anomaly" or "composition"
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
    Process a single sample from the dataset.

    Remove logic:
    - Only remove if original video fails verification (not found, invalid, no audio, etc.)
    - If speed video fails verification, do NOT remove (just mark as failed)

    Args:
        sample: Sample dictionary from the dataset
        speed_factor: Speed factor for long videos
        temp_dir: Temporary directory for speed videos
        num_retries: Number of retries on failure
        require_audio: Whether audio is required

    Returns:
        PreprocessingResult object
    """
    # Get sample ID and dataset type
    if "sample_id" in sample:
        sample_id = f"anomaly_{sample['sample_id']:06d}"
        dataset_type = "anomaly"
    elif "question_id" in sample:
        sample_id = sample["question_id"]
        dataset_type = "composition"
    else:
        sample_id = Path(sample.get("path", "unknown")).stem
        dataset_type = sample.get("dataset_type", "")

    result = PreprocessingResult(
        sample_id=sample_id,
        original_path=sample["path"],
        dataset_type=dataset_type,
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
            f"  [LONG] {sample_id}: {result.duration / 60:.2f} min - needs {speed_factor}x speed"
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


def load_anomaly_dataset(metadata_path: str) -> Tuple[List[Dict], Dict]:
    """
    Load anomaly dataset from metadata.json.

    Args:
        metadata_path: Path to metadata.json

    Returns:
        Tuple of (samples list, original metadata dict)
    """
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    samples = []
    for sample in metadata.get("samples", []):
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
            "dataset_type": "anomaly",
            "metadata_path": metadata_path,
        }
        samples.append(sample_data)

    return samples, metadata


def load_composition_dataset(dataset_path: str) -> Tuple[List[Dict], Dict]:
    """
    Load composition dataset from long_video_dataset.json.

    Args:
        dataset_path: Path to long_video_dataset.json

    Returns:
        Tuple of (samples list, original dataset list)
    """
    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    samples = []
    for sample in dataset:
        for i, _ in enumerate(sample.get("questions", [])):
            # Get video path - 优先使用保存的完整路径，否则拼接
            if "merged_video_full_path" in sample and sample["merged_video_full_path"]:
                video_path = sample["merged_video_full_path"]
            else:
                videos_dir = os.path.join(os.path.dirname(dataset_path), "videos")
                video_filename = sample.get(
                    "merged_video_path", f"long_video_{sample['id']:04d}.mp4"
                )
                video_path = os.path.join(videos_dir, video_filename)

            sample_data = {
                "sample_id": sample["id"],
                "question_id": f"{sample['id']}_{i}",
                "path": video_path,
                "dataset_type": "composition",
                "dataset_path": dataset_path,
            }
            samples.append(sample_data)

    return samples, dataset


def save_filtered_anomaly_dataset(
    original_metadata: Dict,
    valid_samples: List["PreprocessingResult"],
    output_path: str,
) -> None:
    """
    Save filtered anomaly dataset.

    Args:
        original_metadata: Original metadata dict
        valid_samples: List of valid PreprocessingResult objects
        output_path: Output path for filtered metadata.json
    """
    # Extract sample_id from PreprocessingResult (format: "anomaly_XXXXXX")
    valid_sample_ids = set()
    for result in valid_samples:
        if result.sample_id.startswith("anomaly_"):
            try:
                sample_id = int(result.sample_id.split("_")[1])
                valid_sample_ids.add(sample_id)
            except (ValueError, IndexError):
                pass

    filtered_samples = [
        sample
        for sample in original_metadata.get("samples", [])
        if sample["sample_id"] in valid_sample_ids
    ]

    filtered_metadata = {**original_metadata, "samples": filtered_samples}

    with open(output_path, "w") as f:
        json.dump(filtered_metadata, f, indent=2)

    print(f"  Saved filtered anomaly dataset to: {output_path}")
    print(f"  Original samples: {len(original_metadata.get('samples', []))}")
    print(f"  Filtered samples: {len(filtered_samples)}")


def save_filtered_composition_dataset(
    original_dataset: List[Dict],
    valid_samples: List["PreprocessingResult"],
    output_path: str,
) -> None:
    """
    Save filtered composition dataset.

    Args:
        original_dataset: Original dataset list
        valid_samples: List of valid PreprocessingResult objects
        output_path: Output path for filtered long_video_dataset.json
    """
    # Build set of valid (sample_id, question_id) tuples from PreprocessingResult
    valid_question_ids = set()
    for result in valid_samples:
        parts = result.sample_id.split("_")
        if len(parts) >= 2:
            try:
                sample_id = int(parts[0])
                question_idx = int(parts[1])
                valid_question_ids.add((sample_id, question_idx))
            except (ValueError, IndexError):
                pass

    # Filter dataset
    filtered_dataset = []
    for sample in original_dataset:
        sample_id = sample.get("id", 0)
        filtered_questions = []
        for i, question in enumerate(sample.get("questions", [])):
            if (sample_id, i) in valid_question_ids:
                filtered_questions.append(question)

        if filtered_questions:
            filtered_sample = {**sample, "questions": filtered_questions}
            filtered_dataset.append(filtered_sample)

    with open(output_path, "w") as f:
        json.dump(filtered_dataset, f, indent=2)

    print(f"  Saved filtered composition dataset to: {output_path}")
    print(f"  Original samples: {len(original_dataset)}")
    print(f"  Filtered samples: {len(filtered_dataset)}")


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
    # Use specified output_dir or default_dir or current directory
    base_dir = args.output_dir or default_dir or "."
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
        print(f"  Loaded checkpoint: {len(checkpoint.processed_sample_ids)} samples already processed")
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
    all_samples: List[Tuple[str, Dict]],
    checkpoint: Checkpoint,
) -> Tuple[List[Tuple[str, Dict]], List[Tuple[str, Dict]]]:
    """Filter samples that need processing (not in checkpoint)"""
    remaining_samples = []
    skipped_samples = []

    for item in all_samples:
        _, sample = item
        # Get sample_id
        if "sample_id" in sample:
            sample_id = f"anomaly_{sample['sample_id']:06d}"
        elif "question_id" in sample:
            sample_id = sample["question_id"]
        else:
            sample_id = Path(sample.get("path", "unknown")).stem

        if sample_id in checkpoint.processed_sample_ids:
            skipped_samples.append(item)
        else:
            remaining_samples.append(item)

    return remaining_samples, skipped_samples


def main():
    parser = argparse.ArgumentParser(description="Preprocess dataset for GRPO training")
    parser.add_argument(
        "--anomaly_dataset",
        type=str,
        required=False,
        help="Path to anomaly dataset metadata.json",
    )
    parser.add_argument(
        "--composition_dataset",
        type=str,
        required=False,
        help="Path to composition dataset long_video_dataset.json",
    )
    parser.add_argument(
        "--speed_factor",
        type=float,
        default=DEFAULT_SPEED_FACTOR,
        help="Speed factor for long videos (default: 1.5)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=False,
        help="Output directory for filtered datasets (default: same as input)",
    )
    parser.add_argument(
        "--temp_dir",
        type=str,
        default=DEFAULT_TEMP_DIR,
        help="Temporary directory for speed videos",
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
        help="Path to checkpoint file (default: ./checkpoint.json)",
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

    # Determine output directory (same as input if not specified)
    anomaly_dir = None
    composition_dir = None
    if args.anomaly_dataset:
        anomaly_dir = os.path.dirname(args.anomaly_dataset)
    if args.composition_dataset:
        composition_dir = os.path.dirname(args.composition_dataset)

    # Use specified output_dir or default to input directories
    output_dir = args.output_dir

    all_samples: List[Tuple[str, Dict]] = []  # (dataset_type, sample)

    # Load datasets
    print("\n" + "=" * 60)
    print("Loading datasets...")
    print("=" * 60)

    if args.anomaly_dataset and os.path.exists(args.anomaly_dataset):
        anomaly_samples, anomaly_metadata = load_anomaly_dataset(args.anomaly_dataset)
        all_samples.extend([("anomaly", s) for s in anomaly_samples])
        print(f"Loaded {len(anomaly_samples)} anomaly samples")
    else:
        anomaly_metadata = None

    if args.composition_dataset and os.path.exists(args.composition_dataset):
        composition_samples, composition_dataset = load_composition_dataset(
            args.composition_dataset
        )
        all_samples.extend([("composition", s) for s in composition_samples])
        print(f"Loaded {len(composition_samples)} composition samples")
    else:
        composition_dataset = None

    if not all_samples:
        print("No samples loaded, exiting")
        return

    print(f"\nTotal samples to process: {len(all_samples)}")

    # Checkpoint handling
    checkpoint_path = get_checkpoint_path(args, output_dir or anomaly_dir or composition_dir or ".")
    checkpoint = Checkpoint(total_samples=len(all_samples))

    # Clear checkpoint if requested
    if args.clear_checkpoint and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"  Cleared existing checkpoint")

    # Load checkpoint if resuming
    if args.resume and os.path.exists(checkpoint_path):
        checkpoint = load_checkpoint(checkpoint_path)
        # Filter out already processed samples
        remaining_samples, skipped_samples = filter_samples_by_checkpoint(all_samples, checkpoint)
        print(f"  Skipping {len(skipped_samples)} already processed samples")
        all_samples = remaining_samples
        if not all_samples:
            print("  All samples already processed! Loading previous results...")
            # Load previous results from checkpoint if needed
            all_results = []
    else:
        # Not resuming, check if there's an incomplete checkpoint
        if os.path.exists(checkpoint_path):
            print(f"  Warning: Incomplete checkpoint found at {checkpoint_path}")
            print(f"  Use --resume to continue from checkpoint, or --clear_checkpoint to start fresh")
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

    def process_sample(item):
        _, sample = item
        return process_single_sample(
            sample=sample,
            speed_factor=args.speed_factor,
            temp_dir=args.temp_dir,
            num_retries=args.num_retries,
            require_audio=args.require_audio,
        )

    def get_sample_id_from_item(item):
        """Extract sample_id from item tuple"""
        _, sample = item
        if "sample_id" in sample:
            return f"anomaly_{sample['sample_id']:06d}"
        elif "question_id" in sample:
            return sample["question_id"]
        else:
            return Path(sample.get("path", "unknown")).stem

    # Track processed count for checkpoint
    processed_count = 0
    checkpoint_interval = args.checkpoint_interval if args.checkpoint_interval > 0 else 0

    if args.parallel > 1:
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = {
                executor.submit(process_sample, item): item for item in all_samples
            }
            for future in as_completed(futures):
                result = future.result()
                all_results.append(result)
                processed_count += 1

                # Update checkpoint
                checkpoint.processed_sample_ids[result.sample_id] = True

                # Save checkpoint periodically
                if checkpoint_interval > 0 and processed_count % checkpoint_interval == 0:
                    save_checkpoint(checkpoint_path, checkpoint)
                    print(f"  [CHECKPOINT] Saved at {processed_count}/{len(all_samples)}")

                if result.removed:
                    print(f"  [REMOVED] {result.sample_id}: {result.removal_reason}")
                elif not result.success:
                    print(f"  [FAILED] {result.sample_id}")
                elif result.needs_speed_processing:
                    print(f"  [OK] {result.sample_id}: speed video created")
                else:
                    print(f"  [OK] {result.sample_id}")
    else:
        for i, item in enumerate(all_samples):
            result = process_sample(item)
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
                print(f"  [REMOVED] {result.sample_id}: {result.removal_reason}")
            elif not result.success:
                print(f"  [FAILED] {result.sample_id}")
            elif result.needs_speed_processing:
                print(f"  [OK] {result.sample_id}: speed video created")
            else:
                print(f"  [OK] {result.sample_id}")

    # Final checkpoint save (mark as completed)
    if checkpoint_interval > 0 or len(all_samples) > 0:
        # Save final checkpoint state
        checkpoint.completed = True
        save_checkpoint(checkpoint_path, checkpoint)
        print(f"  [CHECKPOINT] Final checkpoint saved (completed: {checkpoint.completed})")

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

    # Separate results by dataset type (use dataset_type field for accuracy)
    anomaly_results = [r for r in all_results if r.dataset_type == "anomaly"]
    composition_results = [r for r in all_results if r.dataset_type == "composition"]

    # Save filtered datasets
    print("\n" + "=" * 60)
    print("Saving filtered datasets...")
    print("=" * 60)

    if anomaly_metadata and anomaly_results:
        valid_anomaly = [r for r in anomaly_results if not r.removed]
        if valid_anomaly:
            if output_dir:
                output_path = os.path.join(output_dir, "metadata_filtered.json")
            else:
                output_path = os.path.join(anomaly_dir, "metadata_filtered.json")
            save_filtered_anomaly_dataset(anomaly_metadata, valid_anomaly, output_path)
        else:
            print("  No valid anomaly samples remaining!")

    if composition_dataset and composition_results:
        valid_composition = [r for r in composition_results if not r.removed]
        if valid_composition:
            if output_dir:
                output_path = os.path.join(
                    output_dir, "long_video_dataset_filtered.json"
                )
            else:
                output_path = os.path.join(
                    composition_dir, "long_video_dataset_filtered.json"
                )
            save_filtered_composition_dataset(
                composition_dataset, valid_composition, output_path
            )
        else:
            print("  No valid composition samples remaining!")

    # Save removal report to utils/ directory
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
    report_path = os.path.join(script_dir, "removal_report.json")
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
