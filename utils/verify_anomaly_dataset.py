#!/usr/bin/env python3
"""
Purpose: Verify the video_construction/anomaly dataset videos without speed-up processing.

Main logic:
- Support both JSON metadata.json and NDJSON meta.json
- Verify video existence, audio track, and frame readability
- Support concurrency, retries, and checkpoint resume
- Output filtered JSON or NDJSON matching the input format

Input:
- --anomaly_dataset: path to anomaly metadata.json or meta.json
- --output_json: path for the filtered output
- --require_audio: whether an audio track is required

Output:
- metadata_verified.json: filtered anomaly data
- anomaly_verification_report.json: report of removed samples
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
    )
except ImportError:
    from video_utils import (
        VideoInfo,
        get_video_info_ffprobe,
        verify_video_complete,
    )

# Constants
DEFAULT_NUM_RETRIES = 3


@dataclass
class VerificationResult:
    """Result of verifying a single sample"""

    sample_id: str
    video_path: str
    anomaly_type: str = ""
    success: bool = False
    duration: float = 0.0
    has_audio: bool = False
    removed: bool = False
    removal_reason: Optional[str] = None
    retries: int = 0
    errors: List[str] = field(default_factory=list)


def verify_single_sample(
    sample: Dict,
    num_retries: int,
    require_audio: bool,
) -> VerificationResult:
    """
    Verify a single sample from the anomaly dataset.

    Args:
        sample: Sample dictionary from the JSON dataset
        num_retries: Number of retries on failure
        require_audio: Whether audio is required

    Returns:
        VerificationResult object
    """
    sample_id = str(sample.get("sample_id", "unknown"))
    # Use output_video as the primary path (the generated video with anomaly)
    video_path = sample.get("output_video", sample.get("main_video", ""))
    anomaly_type = sample.get("anomaly_type", "")

    result = VerificationResult(
        sample_id=sample_id,
        video_path=video_path,
        anomaly_type=anomaly_type,
    )

    # Check if video exists
    if not os.path.exists(result.video_path):
        result.errors.append(f"Video not found: {result.video_path}")
        result.removed = True
        result.removal_reason = "Video file not found"
        return result

    # Get video info
    video_info = get_video_info_ffprobe(result.video_path)
    result.duration = video_info.duration
    result.has_audio = video_info.has_audio

    if not video_info.is_valid:
        result.errors.append(f"Failed to get video info: {video_info.error}")
        result.removed = True
        result.removal_reason = f"Video invalid: {video_info.error}"
        return result

    # Check if has required audio
    if require_audio and not video_info.has_audio:
        result.errors.append("Video has no audio track")
        result.removed = True
        result.removal_reason = "Video missing audio track"
        return result

    # Verify the video with retries
    success = False
    for retry in range(num_retries):
        result.retries = retry + 1

        is_valid, error = verify_video_complete(
            result.video_path, min_frames=4, require_audio=require_audio
        )

        if is_valid:
            success = True
            break
        else:
            result.errors.append(f"Retry {retry + 1}: {error}")

    result.success = success

    if not success:
        result.removed = True
        result.removal_reason = "Video verification failed"

    return result


def load_anomaly_dataset(metadata_path: str):
    """
    Load anomaly dataset from metadata file (supports both JSON and NDJSON formats).

    Expected formats:
    1. NDJSON (one JSON object per line):
       {"sample_id": 0, "output_video": "path.mp4", ...}
       {"sample_id": 1, "output_video": "path.mp4", ...}

    2. Standard JSON:
       {
           "samples": [
               {"sample_id": 0, ...},
               ...
           ]
       }

    Args:
        metadata_path: Path to metadata.json or meta.json

    Returns:
        Tuple of (samples list for processing, original samples dict for saving)
    """
    samples = []
    metadata_dir = os.path.dirname(metadata_path)
    original_samples = []  # Keep original sample dicts

    with open(metadata_path, "r") as f:
        first_line = f.readline()
        f.seek(0)

        # Try to detect format
        try:
            # Try NDJSON format (one JSON per line)
            first_obj = json.loads(first_line.strip())

            # If first line is a dict with sample_id, it's NDJSON
            if isinstance(first_obj, dict) and "sample_id" in first_obj:
                print("  Detected NDJSON format")
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    sample = json.loads(line)
                    original_samples.append(sample)  # Keep original

                    # Use output_video path directly from the sample
                    video_path = sample.get("output_video", "")

                    # If output_video is relative, make it absolute
                    if video_path and not os.path.isabs(video_path):
                        video_path = os.path.join(metadata_dir, video_path)

                    sample_data = {
                        "sample_id": sample["sample_id"],
                        "output_video": video_path,
                        "anomaly_type": sample.get("anomaly_type", ""),
                        "anomaly_start_time": sample.get("anomaly_start_time", 0.0),
                        "anomaly_end_time": sample.get("anomaly_end_time", 0.0),
                        "metadata_path": metadata_path,
                    }
                    samples.append(sample_data)

                # For NDJSON, return original samples in a dict
                return samples, {"samples": original_samples, "is_ndjson": True}
            else:
                # Standard JSON format
                f.seek(0)
                metadata = json.load(f)

        except json.JSONDecodeError:
            # Fall back to standard JSON
            f.seek(0)
            metadata = json.load(f)

    # Handle standard JSON format
    print("  Detected standard JSON format")
    for sample in metadata.get("samples", []):
        # Build video path from sample info
        video_filename = (
            f"sample_{sample['sample_id']:06d}_{sample['anomaly_type']}.mp4"
        )
        video_path = os.path.join(metadata_dir, video_filename)

        sample_data = {
            "sample_id": sample["sample_id"],
            "output_video": video_path,
            "anomaly_type": sample["anomaly_type"],
            "anomaly_start_time": sample["anomaly_start_time"],
            "anomaly_end_time": sample["anomaly_end_time"],
            "metadata_path": metadata_path,
        }
        samples.append(sample_data)

    return samples, metadata


def save_filtered_anomaly_dataset(
    original_metadata: Dict,
    valid_results: List["VerificationResult"],
    output_path: str,
    is_ndjson: bool = False,
) -> None:
    """
    Save filtered anomaly dataset.

    Args:
        original_metadata: Original metadata dict with "samples" key
        valid_results: List of valid VerificationResult objects
        output_path: Output path for filtered metadata file
        is_ndjson: Whether to save in NDJSON format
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
    original_samples = original_metadata.get("samples", [])
    filtered_samples = [
        sample
        for sample in original_samples
        if sample.get("sample_id") in valid_sample_ids
    ]

    # Save in appropriate format
    if is_ndjson:
        # Save as NDJSON (one JSON object per line)
        with open(output_path, "w") as f:
            for sample in filtered_samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        print(f"  Saved filtered anomaly dataset (NDJSON) to: {output_path}")
    else:
        # Save as standard JSON (keep original structure)
        filtered_metadata = {**original_metadata, "samples": filtered_samples}
        with open(output_path, "w") as f:
            json.dump(filtered_metadata, f, indent=2, ensure_ascii=False)
        print(f"  Saved filtered anomaly dataset (JSON) to: {output_path}")

    print(f"  Original samples: {len(original_samples)}")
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
    base_dir = os.path.dirname(args.anomaly_dataset) or default_dir or "."
    return os.path.join(base_dir, "verify_anomaly_checkpoint.json")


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
        description="Verify anomaly dataset videos (no speed processing)"
    )
    parser.add_argument(
        "--anomaly_dataset",
        type=str,
        required=True,
        help="Path to anomaly dataset metadata.json",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        required=False,
        help="Path for output JSON file (default: <input_dir>/metadata_verified.json)",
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
        "--resume",
        action="store_true",
        help="Resume from previous checkpoint",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to checkpoint file (default: <input_dir>/verify_anomaly_checkpoint.json)",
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

    all_results: List[VerificationResult] = []

    # Determine directories
    anomaly_dir = os.path.dirname(args.anomaly_dataset)
    output_json = args.output_json or os.path.join(anomaly_dir, "metadata_verified.json")

    # Load dataset
    print("\n" + "=" * 60)
    print("Loading anomaly dataset...")
    print("=" * 60)

    if not os.path.exists(args.anomaly_dataset):
        print(f"Error: File not found: {args.anomaly_dataset}")
        return

    all_samples, anomaly_metadata = load_anomaly_dataset(args.anomaly_dataset)
    print(f"Loaded {len(all_samples)} samples from {args.anomaly_dataset}")

    # Detect if input is NDJSON format
    is_ndjson = anomaly_metadata.get("is_ndjson", False)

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
            print("  All samples already processed!")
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

    # Verify samples
    print("\n" + "=" * 60)
    print("Verifying samples...")
    print("=" * 60)

    def verify_sample(sample):
        return verify_single_sample(
            sample=sample,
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
                executor.submit(verify_sample, sample): sample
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
                else:
                    print(
                        f"  [OK] {result.sample_id} ({result.anomaly_type}): {result.duration:.1f}s"
                    )
    else:
        for i, sample in enumerate(all_samples):
            result = verify_sample(sample)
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
            else:
                print(
                    f"  [OK] {result.sample_id} ({result.anomaly_type}): {result.duration:.1f}s"
                )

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

    print(f"Total samples: {total}")
    print(f"Valid: {success} ({100 * success / total:.1f}%)")
    print(f"Removed: {removed} ({100 * removed / total:.1f}%)")

    # Save filtered dataset
    print("\n" + "=" * 60)
    print("Saving filtered dataset...")
    print("=" * 60)

    valid_results = [r for r in all_results if not r.removed and r.success]
    if valid_results:
        save_filtered_anomaly_dataset(anomaly_metadata, valid_results, output_json, is_ndjson=is_ndjson)
    else:
        print("  No valid samples remaining!")

    # Save removal report
    removal_report = {
        "total_samples": total,
        "valid": success,
        "removed": removed,
        "removed_samples": [
            {
                "sample_id": r.sample_id,
                "video_path": r.video_path,
                "anomaly_type": r.anomaly_type,
                "reason": r.removal_reason,
                "errors": r.errors,
            }
            for r in all_results
            if r.removed
        ],
    }

    script_dir = os.path.dirname(os.path.abspath(__file__))
    report_path = os.path.join(script_dir, "anomaly_verification_report.json")
    with open(report_path, "w") as f:
        json.dump(removal_report, f, indent=2)
    print(f"\nVerification report saved to: {report_path}")

    print("\n" + "=" * 60)
    print("Verification complete!")
    print("=" * 60)

    # Print checkpoint info
    print(f"\nCheckpoint file: {checkpoint_path}")
    print(f"Use --resume to continue from this checkpoint if interrupted")
    print(f"Use --clear_checkpoint to start fresh")


if __name__ == "__main__":
    main()
