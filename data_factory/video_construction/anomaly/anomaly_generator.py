#!/usr/bin/env python3
"""
Anomaly Generator for Long Video Dataset

This module generates anomalies in long videos by inserting segments from other videos.
The anomalies can be:
- Audio only: Replace audio with different audio
- Video only: Replace video frames with different video
- Both: Replace both audio and video
"""

import random
import json
from typing import List, Dict, Any, Optional, Tuple, Set
from pathlib import Path
from dataclasses import dataclass, asdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from video_processor import VideoProcessor, AnomalySegment

# Try to import tqdm for progress bar, fallback to simple print if not available
try:
    from tqdm import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def _process_single_main_video(args: Tuple) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    Process a single main video and generate all its variants (runs in subprocess).

    Args:
        args: Tuple containing:
            - main_video: Path to main video
            - anomaly_videos: List of anomaly video paths
            - output_dir: Output directory
            - config_dict: AnomalyConfig as dict (for pickling)
            - duration_cache: Pre-loaded duration cache
            - start_sample_id: Starting sample ID for this video
            - existing_processed_keys: Set of already processed keys
            - video_idx: Index of this video (for logging)
            - total_videos: Total number of videos (for logging)

    Returns:
        Tuple of (list of generated sample metadata, set of processed keys)
    """
    (
        main_video,
        anomaly_videos,
        output_dir,
        config_dict,
        duration_cache,
        start_sample_id,
        existing_processed_keys,
        video_idx,
        total_videos,
    ) = args

    # Reconstruct config from dict
    config = AnomalyConfig(**config_dict)

    # Initialize video processor and generator in this process
    video_processor = VideoProcessor()

    # Set random seed based on video index for reproducibility but different per video
    random.seed(config.random_seed + video_idx)

    main_video_name = Path(main_video).stem
    print(
        f"\n[Worker] Processing main video {video_idx + 1}/{total_videos}: {main_video_name}"
    )

    generated_metadata = []
    processed_keys = set()
    sample_id = start_sample_id
    variants_per_type = config.variants_per_type

    # Helper function to get video duration (use cache or probe)
    def get_duration(video_path: str) -> float:
        if video_path in duration_cache:
            return duration_cache[video_path]
        try:
            info = video_processor.get_video_info(video_path)
            return info.duration
        except Exception:
            return 0.0

    # Helper function to select suitable anomaly video
    def select_anomaly_video(exclude_videos: List[str]) -> Optional[str]:
        exclude_set = {main_video}
        exclude_set.update(exclude_videos)
        valid_videos = [v for v in anomaly_videos if v not in exclude_set]
        if not valid_videos:
            return None
        candidates = random.sample(valid_videos, min(len(valid_videos), 20))
        for video in candidates:
            duration = get_duration(video)
            if duration >= config.min_anomaly_duration:
                return video
        return None

    # Process each anomaly type and variant
    for anomaly_type in config.anomaly_types:
        for variant_idx in range(variants_per_type):
            process_key = f"{main_video}_{anomaly_type}_{variant_idx}"

            # Skip if already processed
            if process_key in existing_processed_keys:
                print(
                    f"  [Worker] Skipping {anomaly_type} variant {variant_idx + 1} (already exists)"
                )
                continue

            sample_id += 1
            success = False

            # Retry logic
            tried_videos = []
            for attempt in range(config.max_retries_per_variant):
                anomaly_video = select_anomaly_video(tried_videos)
                if not anomaly_video:
                    print(
                        f"  [Worker] No more suitable anomaly videos after {attempt} attempts"
                    )
                    break

                tried_videos.append(anomaly_video)

                try:
                    # Get video info
                    main_info = video_processor.get_video_info(main_video)
                    anomaly_info = video_processor.get_video_info(anomaly_video)

                    # Calculate effective duration
                    effective_duration = min(
                        main_info.duration, config.max_overall_duration
                    )

                    # Select anomaly duration
                    ratio = random.choice(config.anomaly_ratios)
                    anomaly_duration = effective_duration * ratio
                    anomaly_duration = max(
                        config.min_anomaly_duration, anomaly_duration
                    )
                    anomaly_duration = min(
                        config.max_anomaly_duration, anomaly_duration
                    )

                    # Limit to anomaly video duration
                    if anomaly_duration > anomaly_info.duration:
                        anomaly_duration = anomaly_info.duration

                    # Check minimum duration
                    if anomaly_duration < config.min_anomaly_duration:
                        continue

                    # Select position
                    max_start = effective_duration - anomaly_duration
                    anomaly_start = random.uniform(0.0, max(0.0, max_start))
                    anomaly_end = anomaly_start + anomaly_duration

                    # Create anomaly segment
                    anomaly_segment = AnomalySegment(
                        start_time=anomaly_start,
                        end_time=anomaly_end,
                        anomaly_type=anomaly_type,
                        source_video=anomaly_video,
                        description=f"{anomaly_type} from {Path(anomaly_video).name} for {anomaly_duration:.1f}s",
                    )

                    # Output path
                    output_filename = f"sample_{sample_id:06d}_{anomaly_type}.mp4"
                    output_path = Path(output_dir) / output_filename

                    # Create video with anomaly
                    result = video_processor.create_video_with_anomaly(
                        main_video,
                        anomaly_video,
                        str(output_path),
                        anomaly_segment,
                        max_duration=config.max_overall_duration,
                    )

                    if result:
                        metadata = {
                            "sample_id": sample_id,
                            "main_video": main_video,
                            "anomaly_video": anomaly_video,
                            "anomaly_type": anomaly_type,
                            "anomaly_start_time": round(anomaly_start, 2),
                            "anomaly_end_time": round(anomaly_end, 2),
                            "anomaly_duration": round(anomaly_duration, 2),
                            "variant_idx": variant_idx,
                            "output_video": str(output_path),
                        }
                        generated_metadata.append(metadata)
                        processed_keys.add(process_key)
                        success = True
                        variant_label = (
                            f"v{variant_idx + 1}" if variants_per_type > 1 else ""
                        )
                        print(f"  [Worker] Generated {anomaly_type} {variant_label}")
                        break

                except Exception as e:
                    print(f"  [Worker] Attempt {attempt + 1} failed: {e}")
                    continue

            if not success:
                print(
                    f"  [Worker] Failed {anomaly_type} variant {variant_idx + 1} after all retries"
                )

    return generated_metadata, processed_keys


@dataclass
class AnomalyConfig:
    """Configuration for anomaly generation"""

    anomaly_types: List[str]  # ['audio_only', 'video_only', 'both']
    anomaly_ratios: List[float]  # [0.125, 0.25, 0.5] - ratios of video duration
    min_anomaly_duration: float = 2.0  # minimum duration in seconds
    max_anomaly_duration: float = 10.0  # maximum duration in seconds
    max_overall_duration: float = (
        1800.0  # maximum overall output video duration (default: 30 minutes)
    )
    random_seed: int = 42
    variants_per_type: int = 1  # number of variants to generate per anomaly type (e.g., 2-3 for higher data utilization)
    max_retries_per_variant: int = (
        5  # max retries when anomaly insertion fails (try different anomaly videos)
    )


@dataclass
class GeneratedSample:
    """Generated sample with anomaly"""

    main_video: str
    output_video: str
    anomaly_segment: AnomalySegment
    metadata: Dict[str, Any]


class LongVideoAnomalyGenerator:
    """Generator for long videos with inserted anomalies"""

    def __init__(
        self,
        video_processor: VideoProcessor,
        config: AnomalyConfig,
        preloaded_duration_map: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize anomaly generator

        Args:
            video_processor: VideoProcessor instance
            config: Anomaly configuration
            preloaded_duration_map: Pre-loaded duration map (video_path -> duration in seconds)
        """
        self.video_processor = video_processor
        self.config = config
        random.seed(config.random_seed)

        # Use pre-loaded duration map if provided, otherwise empty cache
        self._duration_cache: Dict[str, float] = (
            preloaded_duration_map.copy() if preloaded_duration_map else {}
        )
        if preloaded_duration_map:
            print(
                f"Using pre-loaded duration map with {len(self._duration_cache)} entries"
            )

    def select_anomaly_position(
        self, video_duration: float, anomaly_duration: float
    ) -> float:
        """
        Select random position for anomaly insertion

        Args:
            video_duration: Total duration of main video
            anomaly_duration: Duration of anomaly segment

        Returns:
            Start time for anomaly
        """
        # Ensure anomaly fits within video
        max_start_time = video_duration - anomaly_duration
        if max_start_time <= 0:
            return 0.0

        return random.uniform(0.0, max_start_time)

    def select_anomaly_duration(self, video_duration: float) -> float:
        """
        Select anomaly duration based on configuration

        Args:
            video_duration: Total duration of main video

        Returns:
            Anomaly duration in seconds
        """
        # Choose from configured ratios
        ratio = random.choice(self.config.anomaly_ratios)
        duration = video_duration * ratio

        # Clamp to min/max duration
        duration = max(self.config.min_anomaly_duration, duration)
        duration = min(self.config.max_anomaly_duration, duration)

        return duration

    def select_anomaly_type(self) -> str:
        """
        Select random anomaly type

        Returns:
            Anomaly type string
        """
        return random.choice(self.config.anomaly_types)

    def get_video_duration_cached(self, video_path: str) -> float:
        """
        Get video duration with caching to avoid repeated ffprobe calls.

        Args:
            video_path: Path to video file

        Returns:
            Duration in seconds
        """
        if video_path not in self._duration_cache:
            try:
                info = self.video_processor.get_video_info(video_path)
                self._duration_cache[video_path] = info.duration
            except Exception:
                self._duration_cache[video_path] = 0.0
        return self._duration_cache[video_path]

    def select_suitable_anomaly_video(
        self,
        anomaly_videos: List[str],
        main_video: str,
        exclude_videos: Optional[List[str]] = None,
        max_retries: int = 10,
    ) -> Optional[str]:
        """
        Select an anomaly video that meets the minimum duration requirement.

        Args:
            anomaly_videos: List of available anomaly videos
            main_video: Main video path (to exclude)
            exclude_videos: Additional videos to exclude (e.g., already tried videos)
            max_retries: Maximum number of retries

        Returns:
            Path to suitable anomaly video, or None if not found
        """
        exclude_set = {main_video}
        if exclude_videos:
            exclude_set.update(exclude_videos)

        valid_videos = [v for v in anomaly_videos if v not in exclude_set]
        if not valid_videos:
            return None

        # Shuffle to randomize selection
        candidates = random.sample(
            valid_videos, min(len(valid_videos), max_retries * 2)
        )

        for video in candidates:
            duration = self.get_video_duration_cached(video)
            if duration >= self.config.min_anomaly_duration:
                return video

        return None

    def generate_anomaly_description(
        self, anomaly_type: str, duration: float, position: float, source_video: str
    ) -> str:
        """
        Generate description for the anomaly

        Args:
            anomaly_type: Type of anomaly
            duration: Duration of anomaly
            position: Start position in main video
            source_video: Source video for anomaly

        Returns:
            Description string
        """
        descriptions = {
            "audio_only": f"Audio replaced with different content from {Path(source_video).name} for {duration:.1f}s",
            "video_only": f"Video frames replaced with content from {Path(source_video).name} for {duration:.1f}s",
            "both": f"Both audio and video replaced with content from {Path(source_video).name} for {duration:.1f}s",
        }

        return descriptions.get(anomaly_type, f"Unknown anomaly type: {anomaly_type}")

    def create_single_anomaly(
        self,
        main_video: str,
        anomaly_video: str,
        output_dir: str,
        sample_id: int,
        anomaly_type: Optional[str] = None,
        variant_idx: Optional[int] = None,
    ) -> Optional[GeneratedSample]:
        """
        Create a single video with inserted anomaly

        Args:
            main_video: Path to main video
            anomaly_video: Path to video for anomaly content
            output_dir: Output directory
            sample_id: Sample identifier
            anomaly_type: Specific anomaly type to use (if None, randomly select)
            variant_idx: Variant index for multiple variants per type (optional, for filename)

        Returns:
            GeneratedSample if successful, None otherwise
        """
        try:
            # Get video information
            main_info = self.video_processor.get_video_info(main_video)
            anomaly_info = self.video_processor.get_video_info(anomaly_video)

            # Check max overall duration and truncate if necessary
            effective_duration = min(
                main_info.duration, self.config.max_overall_duration
            )
            if main_info.duration > self.config.max_overall_duration:
                print(
                    f"Video {main_video} duration ({main_info.duration:.1f}s) exceeds max ({self.config.max_overall_duration:.1f}s), will be truncated"
                )

            # Select anomaly parameters based on effective duration
            anomaly_duration = self.select_anomaly_duration(effective_duration)

            # IMPORTANT: anomaly_duration cannot exceed anomaly video's actual duration
            if anomaly_duration > anomaly_info.duration:
                print(
                    f"  Limiting anomaly duration from {anomaly_duration:.1f}s to {anomaly_info.duration:.1f}s (anomaly video limit)"
                )
                anomaly_duration = anomaly_info.duration

            # Check minimum duration requirement
            if anomaly_duration < self.config.min_anomaly_duration:
                print(
                    f"  Anomaly video too short ({anomaly_info.duration:.1f}s < min {self.config.min_anomaly_duration:.1f}s), skipping"
                )
                return None

            anomaly_start = self.select_anomaly_position(
                effective_duration, anomaly_duration
            )
            anomaly_end = anomaly_start + anomaly_duration

            # Use specified anomaly type or randomly select
            if anomaly_type is None:
                anomaly_type = self.select_anomaly_type()

            # Create anomaly segment
            anomaly_segment = AnomalySegment(
                start_time=anomaly_start,
                end_time=anomaly_end,
                anomaly_type=anomaly_type,
                source_video=anomaly_video,
                description=self.generate_anomaly_description(
                    anomaly_type, anomaly_duration, anomaly_start, anomaly_video
                ),
            )

            # Create output filename with anomaly type suffix
            output_filename = f"sample_{sample_id:06d}_{anomaly_type}.mp4"
            output_path = Path(output_dir) / output_filename

            # Create video with anomaly
            success = self.video_processor.create_video_with_anomaly(
                main_video,
                anomaly_video,
                str(output_path),
                anomaly_segment,
                max_duration=self.config.max_overall_duration,
            )

            if not success:
                return None

            # Create simplified metadata with only essential fields
            metadata = {
                "sample_id": sample_id,
                "main_video": main_video,
                "anomaly_video": anomaly_video,
                "anomaly_type": anomaly_type,
                "anomaly_start_time": round(anomaly_start, 2),
                "anomaly_end_time": round(anomaly_end, 2),
                "anomaly_duration": round(anomaly_duration, 2),
                "output_video": str(output_path),
            }

            return GeneratedSample(
                main_video=main_video,
                output_video=str(output_path),
                anomaly_segment=anomaly_segment,
                metadata=metadata,
            )

        except Exception as e:
            print(f"Error creating anomaly for sample {sample_id}: {e}")
            return None

    def create_single_anomaly_with_retry(
        self,
        main_video: str,
        anomaly_videos: List[str],
        output_dir: str,
        sample_id: int,
        anomaly_type: Optional[str] = None,
        max_retries: Optional[int] = None,
    ) -> Optional[GeneratedSample]:
        """
        Create a single video with inserted anomaly, with retry logic on failure.
        If insertion fails, try different anomaly videos until success or max retries reached.

        Args:
            main_video: Path to main video
            anomaly_videos: List of available anomaly videos to choose from
            output_dir: Output directory
            sample_id: Sample identifier
            anomaly_type: Specific anomaly type to use (if None, randomly select)
            max_retries: Maximum number of retries (default: use config value)

        Returns:
            GeneratedSample if successful, None otherwise
        """
        max_retries = max_retries or self.config.max_retries_per_variant
        tried_videos = []

        for attempt in range(max_retries):
            # Select a suitable anomaly video, excluding already tried ones
            anomaly_video = self.select_suitable_anomaly_video(
                anomaly_videos, main_video, exclude_videos=tried_videos
            )

            if not anomaly_video:
                print(
                    f"  No more suitable anomaly videos available after {attempt} attempts"
                )
                break

            tried_videos.append(anomaly_video)

            # Try to create the anomaly
            sample = self.create_single_anomaly(
                main_video=main_video,
                anomaly_video=anomaly_video,
                output_dir=output_dir,
                sample_id=sample_id,
                anomaly_type=anomaly_type,
            )

            if sample:
                if attempt > 0:
                    print(f"  Succeeded on attempt {attempt + 1}")
                return sample
            else:
                if attempt < max_retries - 1:
                    print(
                        f"  Attempt {attempt + 1} failed, trying different anomaly video..."
                    )

        print(f"  All {max_retries} attempts failed for sample {sample_id}")
        return None

    def _load_existing_metadata(self, metadata_file: str) -> List[Dict[str, Any]]:
        """
        Load existing sample metadata from file if it exists.

        **Contract (2026-01)**:
        - `metadata.json` MUST contain ONLY training/testing sample records.
        - Storage MUST be streaming/incremental append (JSONL / NDJSON: one JSON object per line).
        - No config/statistics/checkpoint/header records are allowed in `metadata.json`.

        Backward compatibility:
        - If `metadata.json` is a legacy JSON dict with `{"samples": [...]}`, it will be read.
        - If `metadata.json` is legacy NDJSON with `type` fields, only sample lines are kept.
        - This function NEVER rewrites `metadata.json`.

        Args:
            metadata_file: Path to metadata JSON file

        Returns:
            List of existing sample metadata
        """
        if not Path(metadata_file).exists():
            return []

        # 1) Try legacy "single JSON" formats first (dict/list).
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "samples" in data:
                samples = data.get("samples", [])
                return samples if isinstance(samples, list) else []
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, IOError, UnicodeDecodeError):
            pass

        # 2) NDJSON / JSONL (streaming lines)
        samples: List[Dict[str, Any]] = []
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # Legacy NDJSON may contain {"type": "..."} lines.
                    if isinstance(obj, dict):
                        obj_type = obj.get("type")
                        if obj_type:
                            if obj_type == "sample":
                                obj = dict(obj)
                                obj.pop("type", None)
                            else:
                                # config/statistics/checkpoint/header -> ignore
                                continue

                        # Extra safety: ignore config-like header records
                        if (
                            "config" in obj
                            and "sample_id" not in obj
                            and "output_video" not in obj
                        ):
                            continue

                        samples.append(obj)
        except (IOError, UnicodeDecodeError):
            return []

        return samples

    def _load_checkpoint(self, checkpoint_file: str) -> Dict[str, Any]:
        """
        Load checkpoint data for resume capability

        Args:
            checkpoint_file: Path to checkpoint JSON file

        Returns:
            Checkpoint dict with 'selected_main_videos', 'max_sample_id', etc.
        """
        if Path(checkpoint_file).exists():
            try:
                with open(checkpoint_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    def _save_checkpoint(
        self,
        checkpoint_file: str,
        selected_main_videos: List[str],
        max_sample_id: int,
        processed_keys: set,
    ) -> None:
        """
        Save checkpoint for resume capability

        Args:
            checkpoint_file: Path to checkpoint JSON file
            selected_main_videos: List of main videos selected for processing
            max_sample_id: Current max sample ID
            processed_keys: Set of processed sample keys
        """
        data = {
            "selected_main_videos": selected_main_videos,
            "max_sample_id": max_sample_id,
            "processed_keys": list(processed_keys),
        }
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _init_metadata_file(
        self, metadata_file: str, all_metadata: List[Dict[str, Any]] = None
    ) -> None:
        """
        (Deprecated) Ensure metadata file exists.

        NOTE: `metadata.json` must be sample-only JSONL/NDJSON and MUST NOT be overwritten.
        This method intentionally does NOT write any header/config/statistics.

        Args:
            metadata_file: Path to metadata JSON file
            all_metadata: Optional existing metadata to migrate (will be appended)
        """
        Path(metadata_file).parent.mkdir(parents=True, exist_ok=True)
        # Create file if absent (no overwrite)
        Path(metadata_file).touch(exist_ok=True)

        # Optional: migrate provided metadata by APPENDING as JSONL
        if all_metadata:
            for sample in all_metadata:
                self._append_sample_metadata(metadata_file, sample)

    def _append_sample_metadata(
        self, metadata_file: str, sample_metadata: Dict[str, Any]
    ) -> None:
        """
        Append a single sample metadata to `metadata.json` as JSONL/NDJSON
        (streaming, incremental append; NEVER overwrite).

        Args:
            metadata_file: Path to metadata JSON file
            sample_metadata: Single sample metadata to append
        """
        # Ensure we never leak non-training fields into metadata.json
        record = dict(sample_metadata)
        record.pop("type", None)
        record.pop("config", None)
        record.pop("statistics", None)

        # Use 'a' mode for append, flush immediately to ensure data is written
        with open(metadata_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def _load_metadata_from_ndjson(self, metadata_file: str) -> List[Dict[str, Any]]:
        """
        (Deprecated) Load all sample records from NDJSON/JSONL file.
        Kept for backward compatibility; prefer `_load_existing_metadata`.

        Args:
            metadata_file: Path to metadata JSON file

        Returns:
            List of sample metadata
        """
        if not Path(metadata_file).exists():
            return []
        samples = []
        with open(metadata_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if isinstance(data, dict) and data.get("type") == "sample":
                    data = dict(data)
                    data.pop("type", None)
                    samples.append(data)
                elif (
                    isinstance(data, dict)
                    and "sample_id" in data
                    and "output_video" in data
                ):
                    samples.append(data)
        return samples

    def _update_statistics_in_header(
        self, metadata_file: str, all_metadata: List[Dict[str, Any]]
    ) -> None:
        """
        (Deprecated) Statistics must NOT be written into `metadata.json`.

        For compatibility, this now writes statistics to a separate file:
        `statistics.json` next to `metadata.json`.

        Args:
            metadata_file: Path to metadata JSON file
            all_metadata: All sample metadata
        """
        statistics_file = str(Path(metadata_file).with_name("statistics.json"))
        statistics = self._calculate_statistics_from_metadata(all_metadata)
        payload = {
            "total_samples": len(all_metadata),
            "statistics": statistics,
        }
        with open(statistics_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _calculate_statistics_from_metadata(
        self, metadata_list: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Calculate statistics from metadata list

        Args:
            metadata_list: List of sample metadata dictionaries

        Returns:
            Statistics dictionary
        """
        if not metadata_list:
            return {}

        # Anomaly type distribution
        type_dist = {}
        for meta in metadata_list:
            anomaly_type = meta.get("anomaly_type", "unknown")
            type_dist[anomaly_type] = type_dist.get(anomaly_type, 0) + 1

        # Anomaly duration statistics
        durations = [meta.get("anomaly_duration", 0) for meta in metadata_list]

        return {
            "total_samples": len(metadata_list),
            "anomaly_type_distribution": type_dist,
            "anomaly_duration_stats": {
                "min": min(durations) if durations else 0,
                "max": max(durations) if durations else 0,
                "mean": round(sum(durations) / len(durations), 2) if durations else 0,
                "median": sorted(durations)[len(durations) // 2] if durations else 0,
            },
        }

    def _save_config_file(self, output_dir: str) -> str:
        """
        Save generation config to a separate file (NOT metadata.json).
        This file is optional but useful for reproducibility.

        Returns:
            Path to config file.
        """
        config_file = str(Path(output_dir) / "config.json")
        path = Path(config_file)
        if not path.exists():
            with open(config_file, "w", encoding="utf-8") as f:
                json.dump(asdict(self.config), f, ensure_ascii=False, indent=2)
        return config_file

    def _save_statistics_file(
        self, output_dir: str, all_metadata: List[Dict[str, Any]]
    ) -> str:
        """
        Save dataset statistics to a separate file (NOT metadata.json).

        Returns:
            Path to statistics file.
        """
        statistics_file = str(Path(output_dir) / "statistics.json")
        payload = self._calculate_statistics_from_metadata(all_metadata)
        with open(statistics_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return statistics_file

    def generate_dataset(
        self,
        main_videos: List[str],
        anomaly_videos: List[str],
        output_dir: str,
        num_samples: int,
    ) -> List[GeneratedSample]:
        """
        Generate dataset with multiple anomaly samples (random types).
        Saves metadata incrementally after each sample.

        Args:
            main_videos: List of main video paths
            anomaly_videos: List of anomaly video paths
            output_dir: Output directory
            num_samples: Number of samples to generate

        Returns:
            List of generated samples
        """
        print(f"Generating {num_samples} anomaly samples...")

        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Save config separately (never in metadata.json)
        self._save_config_file(output_dir)

        # Metadata file path
        metadata_file = str(Path(output_dir) / "metadata.json")

        # Load existing metadata (for resume capability)
        all_metadata = self._load_existing_metadata(metadata_file)
        existing_count = len(all_metadata)

        # Ensure metadata file exists (no overwrite)
        self._init_metadata_file(metadata_file)

        # Get max sample_id from existing metadata
        max_sample_id = 0
        if all_metadata:
            max_sample_id = max(meta.get("sample_id", 0) for meta in all_metadata)

        if existing_count > 0:
            print(
                f"Resuming from {existing_count} existing samples (max sample_id: {max_sample_id})..."
            )

        samples = []
        attempts = 0
        max_attempts = num_samples * 3
        current_sample_id = max_sample_id

        while len(samples) + existing_count < num_samples and attempts < max_attempts:
            # Select random main and anomaly videos
            main_video = random.choice(main_videos)
            anomaly_video = random.choice(anomaly_videos)

            # Skip if same video
            if main_video == anomaly_video:
                attempts += 1
                continue

            current_sample_id += 1
            sample = self.create_single_anomaly(
                main_video, anomaly_video, output_dir, current_sample_id
            )

            if sample:
                samples.append(sample)
                # Add to metadata and save immediately (streaming append)
                all_metadata.append(sample.metadata)
                self._append_sample_metadata(metadata_file, sample.metadata)
                print(
                    f"Generated and saved sample {len(samples) + existing_count}/{num_samples}"
                )

            attempts += 1

        total_generated = len(samples) + existing_count
        # Save statistics separately (never in metadata.json)
        self._save_statistics_file(output_dir, all_metadata)
        print(
            f"Successfully generated {total_generated} samples (metadata saved to {metadata_file})"
        )
        return samples

    def generate_dataset_all_types(
        self,
        main_videos: List[str],
        anomaly_videos: List[str],
        output_dir: str,
        num_main_videos: Optional[int] = None,
    ) -> List[GeneratedSample]:
        """
        Generate dataset where each main video has all anomaly types with multiple variants.
        Each anomaly type generates `variants_per_type` videos using DIFFERENT anomaly videos.
        Uses retry logic when anomaly insertion fails to maximize main video utilization.

        Supports resume: if the output directory contains checkpoint.json, it will:
        1. Use the same main videos that were selected in the previous run
        2. Skip samples that were already successfully generated
        3. Continue from where it left off

        Args:
            main_videos: List of main video paths
            anomaly_videos: List of anomaly video paths
            output_dir: Output directory
            num_main_videos: Number of main videos to process (None = all)

        Returns:
            List of generated samples
        """
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Save config separately (never in metadata.json)
        self._save_config_file(output_dir)

        # File paths
        metadata_file = str(Path(output_dir) / "metadata.json")
        checkpoint_file = str(Path(output_dir) / "checkpoint.json")

        # Load existing metadata
        all_metadata = self._load_existing_metadata(metadata_file)
        existing_count = len(all_metadata)

        # Load checkpoint for resume
        checkpoint = self._load_checkpoint(checkpoint_file)
        saved_main_videos = checkpoint.get("selected_main_videos", None)
        saved_max_sample_id = checkpoint.get("max_sample_id", 0)
        saved_processed_keys = set(checkpoint.get("processed_keys", []))

        # Ensure metadata file exists (no overwrite)
        self._init_metadata_file(metadata_file)

        if saved_main_videos and (existing_count > 0 or saved_processed_keys):
            # Resume mode: use the same main videos from previous run
            print("\n=== RESUME MODE ===")
            print(f"Found checkpoint with {len(saved_main_videos)} main videos")
            print(f"Existing samples in metadata: {existing_count}")
            print(f"Processed keys in checkpoint: {len(saved_processed_keys)}")
            videos_to_process = saved_main_videos

            # Validate that saved videos still exist in main_videos list
            valid_videos = [v for v in saved_main_videos if v in main_videos]
            if len(valid_videos) < len(saved_main_videos):
                print(
                    f"Warning: {len(saved_main_videos) - len(valid_videos)} saved videos no longer available"
                )
                videos_to_process = valid_videos
        else:
            # Fresh start: select main videos
            videos_to_process = main_videos
            if num_main_videos is not None and num_main_videos < len(main_videos):
                videos_to_process = random.sample(main_videos, num_main_videos)
            print("\n=== NEW GENERATION ===")
            print(f"Selected {len(videos_to_process)} main videos for processing")

        variants_per_type = self.config.variants_per_type
        total_expected = (
            len(videos_to_process) * len(self.config.anomaly_types) * variants_per_type
        )

        print(
            f"Generating dataset with all anomaly types for {len(videos_to_process)} main videos..."
        )
        print(f"Anomaly types: {self.config.anomaly_types}")
        print(f"Variants per type: {variants_per_type}")
        print(f"Max retries per variant: {self.config.max_retries_per_variant}")
        print(f"Expected total samples: {total_expected}")

        # Get max sample_id from existing metadata to avoid ID conflicts
        max_sample_id = saved_max_sample_id
        if all_metadata:
            metadata_max_id = max(meta.get("sample_id", 0) for meta in all_metadata)
            max_sample_id = max(max_sample_id, metadata_max_id)
        if max_sample_id > 0:
            print(f"Max existing sample_id: {max_sample_id}")

        # Track processed samples to avoid duplicates
        # Merge from checkpoint and from metadata
        processed_keys = saved_processed_keys.copy()
        for meta in all_metadata:
            variant_idx = meta.get("variant_idx", 0)
            key = f"{meta.get('main_video', '')}_{meta.get('anomaly_type', '')}_{variant_idx}"
            processed_keys.add(key)

        # Check if duration cache is populated (should be pre-loaded)
        if len(self._duration_cache) >= len(anomaly_videos) * 0.9:
            print(
                f"Using pre-loaded duration cache ({len(self._duration_cache)} entries)"
            )
        else:
            print(
                f"Warning: Duration cache has only {len(self._duration_cache)} entries, may need ffprobe calls"
            )

        # Save initial checkpoint (important for fresh start)
        self._save_checkpoint(
            checkpoint_file, videos_to_process, max_sample_id, processed_keys
        )

        samples = []
        sample_id = max_sample_id
        success_count = 0
        fail_count = 0
        skipped_count = 0

        for idx, main_video in enumerate(videos_to_process):
            main_video_name = Path(main_video).stem
            print(
                f"\nProcessing main video {idx + 1}/{len(videos_to_process)}: {main_video_name}"
            )

            # For each anomaly type, generate multiple variants
            for anomaly_type in self.config.anomaly_types:
                for variant_idx in range(variants_per_type):
                    # Check if already processed
                    process_key = f"{main_video}_{anomaly_type}_{variant_idx}"
                    if process_key in processed_keys:
                        skipped_count += 1
                        print(
                            f"  Skipping {anomaly_type} variant {variant_idx + 1} (already exists)"
                        )
                        continue

                    sample_id += 1

                    # Use retry logic to maximize success rate
                    sample = self.create_single_anomaly_with_retry(
                        main_video=main_video,
                        anomaly_videos=anomaly_videos,
                        output_dir=output_dir,
                        sample_id=sample_id,
                        anomaly_type=anomaly_type,
                    )

                    if sample:
                        # Add variant_idx to metadata
                        sample.metadata["variant_idx"] = variant_idx
                        samples.append(sample)
                        all_metadata.append(sample.metadata)
                        processed_keys.add(process_key)
                        success_count += 1

                        # Save metadata (streaming append) and checkpoint
                        self._append_sample_metadata(metadata_file, sample.metadata)
                        self._save_checkpoint(
                            checkpoint_file,
                            videos_to_process,
                            sample_id,
                            processed_keys,
                        )

                        variant_label = (
                            f"v{variant_idx + 1}" if variants_per_type > 1 else ""
                        )
                        print(
                            f"  Generated {anomaly_type} {variant_label}: {len(all_metadata)}/{total_expected}"
                        )
                    else:
                        fail_count += 1
                        print(
                            f"  Failed {anomaly_type} variant {variant_idx + 1} after all retries"
                        )

        print("\n=== Generation Summary ===")
        print(f"Total samples in dataset: {len(all_metadata)}/{total_expected}")
        print(f"Skipped (already existed): {skipped_count}")
        print(f"New samples this run: {success_count}")
        print(f"Failed samples this run: {fail_count}")
        if (success_count + fail_count) > 0:
            print(
                f"Success rate (this run): {success_count / (success_count + fail_count) * 100:.1f}%"
            )
        # Save statistics separately (never in metadata.json)
        self._save_statistics_file(output_dir, all_metadata)
        print(f"Metadata saved to {metadata_file}")
        return samples

    def generate_dataset_all_types_parallel(
        self,
        main_videos: List[str],
        anomaly_videos: List[str],
        output_dir: str,
        num_main_videos: Optional[int] = None,
        num_workers: int = 4,
    ) -> List[GeneratedSample]:
        """
        Generate dataset using multiple processes for parallel execution.
        Each main video is processed in a separate worker process.

        Supports resume: if the output directory contains checkpoint.json, it will:
        1. Use the same main videos that were selected in the previous run
        2. Skip samples that were already successfully generated
        3. Continue from where it left off

        Args:
            main_videos: List of main video paths
            anomaly_videos: List of anomaly video paths
            output_dir: Output directory
            num_main_videos: Number of main videos to process (None = all)
            num_workers: Number of parallel worker processes

        Returns:
            List of generated samples
        """
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Save config separately (never in metadata.json)
        self._save_config_file(output_dir)

        # File paths
        metadata_file = str(Path(output_dir) / "metadata.json")
        checkpoint_file = str(Path(output_dir) / "checkpoint.json")

        # Load existing metadata
        all_metadata = self._load_existing_metadata(metadata_file)
        existing_count = len(all_metadata)

        # Load checkpoint for resume
        checkpoint = self._load_checkpoint(checkpoint_file)
        saved_main_videos = checkpoint.get("selected_main_videos", None)
        saved_max_sample_id = checkpoint.get("max_sample_id", 0)
        saved_processed_keys = set(checkpoint.get("processed_keys", []))

        # Ensure metadata file exists (no overwrite)
        self._init_metadata_file(metadata_file)

        if saved_main_videos and (existing_count > 0 or saved_processed_keys):
            # Resume mode
            print("\n=== RESUME MODE (Parallel) ===")
            print(f"Found checkpoint with {len(saved_main_videos)} main videos")
            print(f"Existing samples in metadata: {existing_count}")
            print(f"Processed keys in checkpoint: {len(saved_processed_keys)}")
            videos_to_process = saved_main_videos

            # Validate that saved videos still exist
            valid_videos = [v for v in saved_main_videos if v in main_videos]
            if len(valid_videos) < len(saved_main_videos):
                print(
                    f"Warning: {len(saved_main_videos) - len(valid_videos)} saved videos no longer available"
                )
                videos_to_process = valid_videos
        else:
            # Fresh start
            videos_to_process = main_videos
            if num_main_videos is not None and num_main_videos < len(main_videos):
                videos_to_process = random.sample(main_videos, num_main_videos)
            print("\n=== NEW GENERATION (Parallel) ===")
            print(f"Selected {len(videos_to_process)} main videos for processing")

        variants_per_type = self.config.variants_per_type
        samples_per_video = len(self.config.anomaly_types) * variants_per_type
        total_expected = len(videos_to_process) * samples_per_video

        print(f"Generating dataset with {num_workers} parallel workers...")
        print(f"Anomaly types: {self.config.anomaly_types}")
        print(f"Variants per type: {variants_per_type}")
        print(f"Max retries per variant: {self.config.max_retries_per_variant}")
        print(f"Expected total samples: {total_expected}")

        # Get max sample_id
        max_sample_id = saved_max_sample_id
        if all_metadata:
            metadata_max_id = max(meta.get("sample_id", 0) for meta in all_metadata)
            max_sample_id = max(max_sample_id, metadata_max_id)

        # Merge processed keys from checkpoint and metadata
        processed_keys = saved_processed_keys.copy()
        for meta in all_metadata:
            variant_idx = meta.get("variant_idx", 0)
            key = f"{meta.get('main_video', '')}_{meta.get('anomaly_type', '')}_{variant_idx}"
            processed_keys.add(key)

        # Filter out fully processed videos
        videos_needing_work = []
        for video in videos_to_process:
            video_keys = [
                f"{video}_{atype}_{vidx}"
                for atype in self.config.anomaly_types
                for vidx in range(variants_per_type)
            ]
            if not all(k in processed_keys for k in video_keys):
                videos_needing_work.append(video)

        if not videos_needing_work:
            print("All videos already processed!")
            return []

        print(
            f"Videos needing work: {len(videos_needing_work)}/{len(videos_to_process)}"
        )

        # Save initial checkpoint
        self._save_checkpoint(
            checkpoint_file, videos_to_process, max_sample_id, processed_keys
        )

        # Prepare config dict for pickling
        config_dict = asdict(self.config)

        # Prepare tasks with pre-allocated sample IDs
        tasks = []
        current_base_id = max_sample_id
        for idx, main_video in enumerate(videos_needing_work):
            # Find original index for consistent ordering
            original_idx = videos_to_process.index(main_video)
            task_args = (
                main_video,
                anomaly_videos,
                output_dir,
                config_dict,
                self._duration_cache.copy(),
                current_base_id,
                processed_keys.copy(),
                original_idx,
                len(videos_to_process),
            )
            tasks.append(task_args)
            current_base_id += samples_per_video

        # Execute in parallel
        new_metadata = []
        new_processed_keys = set()
        completed_count = 0

        print(f"\nStarting parallel processing with {num_workers} workers...")

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            future_to_video = {
                executor.submit(_process_single_main_video, task): task[0]
                for task in tasks
            }

            # Process results as they complete
            if HAS_TQDM:
                pbar = tqdm(total=len(tasks), desc="Processing videos")

            for future in as_completed(future_to_video):
                video = future_to_video[future]
                try:
                    result_metadata, result_keys = future.result()
                    new_metadata.extend(result_metadata)
                    new_processed_keys.update(result_keys)
                    completed_count += 1

                    # Update all_metadata and processed_keys
                    all_metadata.extend(result_metadata)
                    processed_keys.update(result_keys)

                    # Update max_sample_id
                    if result_metadata:
                        batch_max_id = max(
                            m.get("sample_id", 0) for m in result_metadata
                        )
                        max_sample_id = max(max_sample_id, batch_max_id)

                    # Save each result metadata immediately (streaming append)
                    for result_meta in result_metadata:
                        self._append_sample_metadata(metadata_file, result_meta)

                    # Save checkpoint after each video completes
                    self._save_checkpoint(
                        checkpoint_file,
                        videos_to_process,
                        max_sample_id,
                        processed_keys,
                    )

                    if HAS_TQDM:
                        pbar.update(1)
                        pbar.set_postfix({"samples": len(all_metadata)})
                    else:
                        print(
                            f"Completed {completed_count}/{len(tasks)} videos, "
                            f"total samples: {len(all_metadata)}"
                        )

                except Exception as e:
                    print(f"Error processing {video}: {e}")
                    if HAS_TQDM:
                        pbar.update(1)

            if HAS_TQDM:
                pbar.close()

        # Final summary
        print("\n=== Generation Summary (Parallel) ===")
        print(f"Total samples in dataset: {len(all_metadata)}/{total_expected}")
        print(f"New samples this run: {len(new_metadata)}")
        print(f"Videos processed this run: {completed_count}")
        # Save statistics separately (never in metadata.json)
        self._save_statistics_file(output_dir, all_metadata)
        print(f"Metadata saved to {metadata_file}")

        # Convert metadata to GeneratedSample objects for return
        # Note: We don't have the full AnomalySegment info, so we create minimal samples
        samples = []
        for meta in new_metadata:
            sample = GeneratedSample(
                main_video=meta["main_video"],
                output_video=meta["output_video"],
                anomaly_segment=AnomalySegment(
                    start_time=meta["anomaly_start_time"],
                    end_time=meta["anomaly_end_time"],
                    anomaly_type=meta["anomaly_type"],
                    source_video=meta["anomaly_video"],
                    description="",
                ),
                metadata=meta,
            )
            samples.append(sample)

        return samples

    def save_dataset_metadata(
        self, samples: List[GeneratedSample], output_file: str
    ) -> None:
        """
        Save dataset metadata to JSON file

        Args:
            samples: List of generated samples
            output_file: Output JSON file path
        """
        # Guardrail: do not allow writing combined JSON into metadata.json
        if Path(output_file).name == "metadata.json":
            raise ValueError(
                "Refusing to overwrite 'metadata.json'. "
                "Per contract, 'metadata.json' must be sample-only JSONL/NDJSON appended incrementally. "
                "Write combined metadata to a different filename instead."
            )

        metadata = {
            "config": asdict(self.config),
            "samples": [sample.metadata for sample in samples],
            "statistics": self._calculate_statistics(samples),
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        print(f"Dataset metadata saved to {output_file}")

    def _calculate_statistics(self, samples: List[GeneratedSample]) -> Dict[str, Any]:
        """
        Calculate dataset statistics

        Args:
            samples: List of generated samples

        Returns:
            Statistics dictionary
        """
        if not samples:
            return {}

        # Anomaly type distribution
        type_dist = {}
        for sample in samples:
            anomaly_type = sample.metadata["anomaly_type"]
            type_dist[anomaly_type] = type_dist.get(anomaly_type, 0) + 1

        # Anomaly duration statistics
        durations = [sample.metadata["anomaly_duration"] for sample in samples]

        return {
            "total_samples": len(samples),
            "anomaly_type_distribution": type_dist,
            "anomaly_duration_stats": {
                "min": min(durations),
                "max": max(durations),
                "mean": round(sum(durations) / len(durations), 2),
                "median": sorted(durations)[len(durations) // 2],
            },
        }

    def print_statistics(self, samples: List[GeneratedSample]) -> None:
        """
        Print dataset statistics

        Args:
            samples: List of generated samples
        """
        if not samples:
            print("No samples to analyze")
            return

        stats = self._calculate_statistics(samples)

        print("\n=== Dataset Statistics ===")
        print(f"Total samples: {stats['total_samples']}")

        print("\nAnomaly Type Distribution:")
        for anomaly_type, count in stats["anomaly_type_distribution"].items():
            print(f"  {anomaly_type}: {count} samples")

        print("\nAnomaly Duration Statistics:")
        duration_stats = stats["anomaly_duration_stats"]
        print(f"  Min: {duration_stats['min']:.2f}s")
        print(f"  Max: {duration_stats['max']:.2f}s")
        print(f"  Mean: {duration_stats['mean']:.2f}s")
        print(f"  Median: {duration_stats['median']:.2f}s")
