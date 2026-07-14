#!/usr/bin/env python3
"""
Long Video Anomaly Dataset Generator

Main script for generating long video datasets with inserted anomalies.
This creates videos where random segments are replaced with content from other videos,
allowing models to practice long video reasoning and anomaly localization.

Supports:
- CG-Bench dataset as main videos (long videos)
- LLaVA-Video-178K dataset as anomaly videos (short clips to insert)
"""

import argparse
from pathlib import Path
from typing import List, Optional

from video_processor import VideoProcessor
from anomaly_generator import LongVideoAnomalyGenerator, AnomalyConfig
from data_loader import load_cgbench_videos, load_llavavideo178k_videos_with_duration


def find_video_files(directory: str, extensions: List[str] = None) -> List[str]:
    """
    Find all video files in directory

    Args:
        directory: Directory to search
        extensions: List of video extensions (default: ['.mp4', '.avi', '.mov', '.mkv'])

    Returns:
        List of video file paths
    """
    if extensions is None:
        extensions = [".mp4", ".avi", ".mov", ".mkv"]

    video_files = []
    directory_path = Path(directory)

    if not directory_path.exists():
        print(f"Warning: Directory {directory} does not exist")
        return video_files

    for ext in extensions:
        video_files.extend(directory_path.rglob(f"*{ext}"))
        video_files.extend(directory_path.rglob(f"*{ext.upper()}"))

    return [str(f) for f in video_files]


def generate_cgbench_llava_dataset(
    cgbench_dir: str,
    llava_dir: str,
    output_dir: str,
    config: AnomalyConfig,
    check_exists: bool = True,
    all_types: bool = True,
    num_main_videos: Optional[int] = None,
    parallel: bool = False,
    num_workers: int = 4,
):
    """
    Generate dataset using CG-Bench videos as main videos and LLaVA-Video-178K as anomaly sources.
    Each main video will have all three anomaly types generated.

    Args:
        cgbench_dir: Directory containing CG-Bench dataset
        llava_dir: Directory containing LLaVA-Video-178K dataset
        output_dir: Output directory for generated dataset
        config: Anomaly configuration
        check_exists: Whether to check if video files exist
        all_types: If True, generate all anomaly types for each main video
        num_main_videos: Number of main videos to process (None = all)
        parallel: If True, use multiprocessing for parallel generation
        num_workers: Number of parallel workers (only used if parallel=True)
    """
    print("=== Generating CG-Bench + LLaVA-Video-178K Anomaly Dataset ===")
    print(f"CG-Bench directory: {cgbench_dir}")
    print(f"LLaVA-Video-178K directory: {llava_dir}")
    print(f"Output directory: {output_dir}")
    print(
        f"Max overall duration: {config.max_overall_duration:.1f}s ({config.max_overall_duration / 60:.1f} minutes)"
    )
    print(f"Generation mode: {'All types per video' if all_types else 'Random types'}")
    print(f"Variants per type: {config.variants_per_type}")
    print(f"Max retries per variant: {config.max_retries_per_variant}")
    if parallel:
        print(f"Parallel mode: enabled with {num_workers} workers")

    # Load CG-Bench videos (main/long videos)
    print("\nLoading CG-Bench videos...")
    try:
        main_videos = load_cgbench_videos(
            cgbench_dir,
            json_file="cgbench.json",
            video_subdir="video",
            check_exists=check_exists,
        )
    except FileNotFoundError as e:
        print(f"Error loading CG-Bench: {e}")
        return

    # Load LLaVA-Video-178K videos with duration info (anomaly/short videos)
    print("\nLoading LLaVA-Video-178K videos with duration info...")
    try:
        anomaly_videos, anomaly_duration_map = load_llavavideo178k_videos_with_duration(
            llava_dir, json_file="llava_video_178k.json", check_exists=check_exists
        )
    except FileNotFoundError as e:
        print(f"Error loading LLaVA-Video-178K: {e}")
        return

    if not main_videos:
        print("Error: No main videos found in CG-Bench")
        return

    if not anomaly_videos:
        print("Error: No anomaly videos found in LLaVA-Video-178K")
        return

    print(f"\nFound {len(main_videos)} main videos (CG-Bench)")
    print(f"Found {len(anomaly_videos)} anomaly videos (LLaVA-Video-178K)")

    # Initialize video processor
    video_processor = VideoProcessor()

    # Initialize generator with pre-loaded duration map
    generator = LongVideoAnomalyGenerator(video_processor, config, anomaly_duration_map)

    # Generate dataset
    if all_types:
        if parallel:
            # Parallel generation mode
            samples = generator.generate_dataset_all_types_parallel(
                main_videos=main_videos,
                anomaly_videos=anomaly_videos,
                output_dir=output_dir,
                num_main_videos=num_main_videos,
                num_workers=num_workers,
            )
        else:
            # Sequential generation mode
            samples = generator.generate_dataset_all_types(
                main_videos=main_videos,
                anomaly_videos=anomaly_videos,
                output_dir=output_dir,
                num_main_videos=num_main_videos,
            )
    else:
        # Random generation mode (not parallelized)
        if parallel:
            print(
                "Warning: --parallel is only supported with all_types mode, falling back to sequential"
            )
        total_samples = (
            num_main_videos * len(config.anomaly_types)
            if num_main_videos
            else len(main_videos) * len(config.anomaly_types)
        )
        samples = generator.generate_dataset(
            main_videos=main_videos,
            anomaly_videos=anomaly_videos,
            output_dir=output_dir,
            num_samples=total_samples,
        )

    if samples:
        # Metadata is already saved incrementally during generation
        generator.print_statistics(samples)
        print(f"\nDataset created successfully in {output_dir}!")
        print(f"Total new samples: {len(samples)}")
    else:
        # Check if there are existing samples from previous runs
        metadata_file = Path(output_dir) / "metadata.json"
        if metadata_file.exists():
            print(
                f"No new samples generated, but existing metadata found at {metadata_file}"
            )
        else:
            print(
                "Failed to generate any samples. Please check your video files and configuration."
            )


def generate_custom_dataset(
    main_videos_dir: str,
    anomaly_videos_dir: str,
    output_dir: str,
    config: AnomalyConfig,
    all_types: bool = True,
    num_main_videos: Optional[int] = None,
    parallel: bool = False,
    num_workers: int = 4,
):
    """
    Generate custom dataset with user-provided video directories

    Args:
        main_videos_dir: Directory containing main videos
        anomaly_videos_dir: Directory containing anomaly videos
        output_dir: Output directory for generated dataset
        config: Anomaly configuration
        all_types: If True, generate all anomaly types for each main video
        num_main_videos: Number of main videos to process (None = all)
        parallel: If True, use multiprocessing for parallel generation
        num_workers: Number of parallel workers (only used if parallel=True)
    """
    print("=== Generating Custom Dataset ===")
    print(
        f"Max overall duration: {config.max_overall_duration:.1f}s ({config.max_overall_duration / 60:.1f} minutes)"
    )
    print(f"Generation mode: {'All types per video' if all_types else 'Random types'}")
    print(f"Variants per type: {config.variants_per_type}")
    print(f"Max retries per variant: {config.max_retries_per_variant}")
    if parallel:
        print(f"Parallel mode: enabled with {num_workers} workers")

    # Find video files
    main_videos = find_video_files(main_videos_dir)
    anomaly_videos = find_video_files(anomaly_videos_dir)

    if not main_videos:
        print(f"Error: No main videos found in {main_videos_dir}")
        return

    if not anomaly_videos:
        print(f"Error: No anomaly videos found in {anomaly_videos_dir}")
        return

    print(f"Found {len(main_videos)} main videos")
    print(f"Found {len(anomaly_videos)} anomaly videos")

    # Initialize video processor
    video_processor = VideoProcessor()

    # Initialize generator
    generator = LongVideoAnomalyGenerator(video_processor, config)

    # Generate dataset
    if all_types:
        if parallel:
            # Parallel generation mode
            samples = generator.generate_dataset_all_types_parallel(
                main_videos=main_videos,
                anomaly_videos=anomaly_videos,
                output_dir=output_dir,
                num_main_videos=num_main_videos,
                num_workers=num_workers,
            )
        else:
            # Sequential generation mode
            samples = generator.generate_dataset_all_types(
                main_videos=main_videos,
                anomaly_videos=anomaly_videos,
                output_dir=output_dir,
                num_main_videos=num_main_videos,
            )
    else:
        # Random generation mode (not parallelized)
        if parallel:
            print(
                "Warning: --parallel is only supported with all_types mode, falling back to sequential"
            )
        total_samples = (
            num_main_videos * len(config.anomaly_types)
            if num_main_videos
            else len(main_videos) * len(config.anomaly_types)
        )
        samples = generator.generate_dataset(
            main_videos=main_videos,
            anomaly_videos=anomaly_videos,
            output_dir=output_dir,
            num_samples=total_samples,
        )

    if samples:
        # Metadata is already saved incrementally during generation
        generator.print_statistics(samples)
        print(f"\nCustom dataset created successfully in {output_dir}!")
        print(f"Total new samples: {len(samples)}")
    else:
        # Check if there are existing samples from previous runs
        metadata_file = Path(output_dir) / "metadata.json"
        if metadata_file.exists():
            print(
                f"No new samples generated, but existing metadata found at {metadata_file}"
            )
        else:
            print(
                "Failed to generate any samples. Please check your video files and configuration."
            )


def create_sample_dataset():
    """
    Create a small sample dataset for testing
    """
    print("=== Creating Sample Dataset ===")

    # Configuration
    config = AnomalyConfig(
        anomaly_types=["audio_only", "video_only", "both"],
        anomaly_ratios=[0.125, 0.25, 0.5],
        min_anomaly_duration=2.0,
        max_anomaly_duration=8.0,
        max_overall_duration=1800.0,  # 30 minutes
        random_seed=42,
    )

    # Initialize video processor
    video_processor = VideoProcessor()

    # Initialize generator
    generator = LongVideoAnomalyGenerator(video_processor, config)

    # Create sample videos directory
    sample_dir = Path("sample_videos")
    sample_dir.mkdir(exist_ok=True)

    # Create sample data with all types
    samples = generator.generate_dataset_all_types(
        main_videos=[
            "sample_videos/main_video_1.mp4",
            "sample_videos/main_video_2.mp4",
        ],
        anomaly_videos=[
            "sample_videos/anomaly_video_1.mp4",
            "sample_videos/anomaly_video_2.mp4",
        ],
        output_dir="output/sample_dataset",
    )

    if samples:
        # Metadata is already saved incrementally during generation
        generator.print_statistics(samples)
        print("\nSample dataset created successfully!")
    else:
        print("Failed to create sample dataset. Please check if sample videos exist.")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Generate long video anomaly dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate using CG-Bench and LLaVA-Video-178K datasets (all types per video)
  # Default: 2 variants per type, 5 retries on failure
  python main.py --mode cgbench_llava \\
    --cgbench_dir /path/to/CG-Bench \\
    --llava_dir /path/to/LLaVA-Video-178K \\
    --output_dir output/dataset

  # Parallel generation with 8 workers (recommended for large datasets)
  python main.py --mode cgbench_llava \\
    --parallel --num_workers 8 \\
    --variants_per_type 2 \\
    --output_dir output/dataset

  # Generate with 3 variants per type (9 videos per main video = 3 types x 3 variants)
  python main.py --mode cgbench_llava \\
    --variants_per_type 3 \\
    --max_retries 10 \\
    --output_dir output/dataset

  # Generate with limited main videos (100 videos)
  python main.py --mode cgbench_llava \\
    --num_main_videos 100 \\
    --output_dir output/dataset

  # Generate using custom video directories
  python main.py --mode custom \\
    --main_dir videos/main \\
    --anomaly_dir videos/anomaly \\
    --output_dir output/dataset

  # Test with sample dataset
  python main.py --mode sample
        """,
    )

    parser.add_argument(
        "--mode",
        choices=["sample", "custom", "cgbench_llava"],
        default="cgbench_llava",
        help="Generation mode: sample (test), custom (directory scan), cgbench_llava (use datasets)",
    )

    # CG-Bench + LLaVA-Video-178K mode options
    parser.add_argument(
        "--cgbench_dir",
        type=str,
        default="",
        help="Directory containing CG-Bench dataset",
    )
    parser.add_argument(
        "--llava_dir",
        type=str,
        default="",
        help="Directory containing LLaVA-Video-178K dataset",
    )

    # Custom mode options
    parser.add_argument(
        "--main_dir",
        type=str,
        default="videos/main",
        help="Directory containing main videos (for custom mode)",
    )
    parser.add_argument(
        "--anomaly_dir",
        type=str,
        default="videos/anomaly",
        help="Directory containing anomaly videos (for custom mode)",
    )

    # Common options
    # Common options
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output/dataset",
        help="Output directory for generated dataset",
    )
    parser.add_argument(
        "--num_main_videos",
        type=int,
        default=None,
        help="Number of main videos to process (default: all)",
    )
    parser.add_argument(
        "--no_all_types",
        action="store_true",
        help="Disable generating all anomaly types for each video (use random instead)",
    )
    parser.add_argument(
        "--anomaly_types",
        nargs="+",
        default=["audio_only", "video_only", "both"],
        help="Types of anomalies to generate",
    )
    parser.add_argument(
        "--anomaly_ratios",
        nargs="+",
        type=float,
        default=[0.2, 0.25, 0.5],
        help="Ratios of video duration for anomalies",
    )
    parser.add_argument(
        "--min_duration",
        type=float,
        default=60,
        help="Minimum anomaly duration in seconds",
    )
    parser.add_argument(
        "--max_duration",
        type=float,
        default=900,
        help="Maximum anomaly duration in seconds",
    )
    parser.add_argument(
        "--max_overall_duration",
        type=float,
        default=1800.0,
        help="Maximum overall output video duration in seconds (default: 1800 = 30 minutes)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--no_check_exists",
        action="store_true",
        help="Skip checking if video files exist (for dry run)",
    )
    parser.add_argument(
        "--variants_per_type",
        type=int,
        default=2,
        help="Number of variants to generate per anomaly type (default: 2, for higher data utilization)",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=5,
        help="Max retries when anomaly insertion fails (try different anomaly videos, default: 5)",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Enable parallel generation using multiprocessing",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of parallel workers for generation (default: 4, only used with --parallel)",
    )

    args = parser.parse_args()

    # Create configuration
    config = AnomalyConfig(
        anomaly_types=args.anomaly_types,
        anomaly_ratios=args.anomaly_ratios,
        min_anomaly_duration=args.min_duration,
        max_anomaly_duration=args.max_duration,
        max_overall_duration=args.max_overall_duration,
        random_seed=args.seed,
        variants_per_type=args.variants_per_type,
        max_retries_per_variant=args.max_retries,
    )

    all_types = not args.no_all_types

    if args.mode == "sample":
        create_sample_dataset()
    elif args.mode == "cgbench_llava":
        generate_cgbench_llava_dataset(
            cgbench_dir=args.cgbench_dir,
            llava_dir=args.llava_dir,
            output_dir=args.output_dir,
            config=config,
            check_exists=not args.no_check_exists,
            all_types=all_types,
            num_main_videos=args.num_main_videos,
            parallel=args.parallel,
            num_workers=args.num_workers,
        )
    else:  # custom
        generate_custom_dataset(
            main_videos_dir=args.main_dir,
            anomaly_videos_dir=args.anomaly_dir,
            output_dir=args.output_dir,
            config=config,
            all_types=all_types,
            num_main_videos=args.num_main_videos,
            parallel=args.parallel,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
